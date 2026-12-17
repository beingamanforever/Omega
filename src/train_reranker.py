"""Stage 2: Pointwise Deep Contextual Cross-Encoder (Qwen3-Reranker-0.6B LoRA / Qwen3-Reranker-4B QLoRA).
Trained with listwise softmax cross-entropy over 1 gold + 15 OOF-mined hard negatives
using ontology-enriched candidate cards and logits_to_keep=1 for A10G VRAM safety.
"""
import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

from src.data_loaders import parse_code_set
from src.ontology import OntologyDB
from src.preprocess import anchor_context

PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct '
    'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
SYS_PROMPT = (
    "Given a clinical mention in note context, decide whether the Document is the exact concept it refers to, "
    "matching laterality, acuity, stage, negation, family/personal history, and semantic type."
)


def format_query(row: dict, system: str, pred_tag: str = "", include_section: bool = True) -> str:
    anchored, _ = anchor_context(row["mention"], row.get("context", ""), window=260)
    sec = (row.get("section") or "") if include_section else ""
    sec_line = f"\nSection: {sec}" if sec and sec != "NONE" else ""
    sc = row.get("subconcept") or pred_tag
    sc_line = f"\nEntity Type: {sc}" if sc else ""
    cues = [k for k, v in row.get("cues", {}).items() if v]
    cue_line = f"\nContext Cues: {', '.join(cues)}" if cues else ""
    return f"Vocabulary: {system}{sec_line}{sc_line}{cue_line}\nMention: {row['mention']}\nContext: {anchored}"


def format_pair(tok, query_str: str, doc_str: str) -> str:
    return f"{PREFIX}<Instruct>: {SYS_PROMPT}\n<Query>: {query_str}\n<Document>: {doc_str}{SUFFIX}"


def score_batch(
    model,
    tok,
    query_str: str,
    docs: list[str],
    yes_id: int,
    no_id: int,
    max_len: int = 448,
    is_seqcls: bool = False,
) -> torch.Tensor:
    if is_seqcls:
        enc = tok([query_str] * len(docs), docs, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc).logits.squeeze(-1)
        return logits.float()
    prompts = [format_pair(tok, query_str, d) for d in docs]
    enc = tok(prompts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
    return (logits[:, yes_id] - logits[:, no_id]).float()


def top_pred_tag(row: dict) -> str:
    tp = row.get("tag_probs") or {}
    return max(tp, key=tp.get) if tp else ""


def build_card_cache(ont: OntologyDB, rows: list[dict]) -> dict[str, str]:
    cards = {}
    for r in rows:
        exp = set(r.get("explicit_codes", []))
        for c in r["cands"]:
            if c not in cards:
                cards[c] = ont.render_card(c, include_code=False)
    return cards


def doc_with_flags(card: str, code: str, explicit_codes: list[str]) -> str:
    if code in explicit_codes:
        return f"{card} [EXPLICIT_CODE_IN_NOTE]"
    return card


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "score"])
    ap.add_argument("--pools", required=True, help="JSONL pools from build_pools.py")
    ap.add_argument("--db", required=True, help="SQLite ontology DB")
    ap.add_argument("--system", required=True, choices=["ICD10CM", "SNOMEDCT_US"])
    ap.add_argument("--model", default="Qwen/Qwen3-Reranker-0.6B")
    ap.add_argument("--adapter", help="Saved LoRA adapter (for score mode)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--neg", type=int, default=15)
    ap.add_argument("--top", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=448)
    ap.add_argument("--no-section", action="store_true", help="Omit Section line to match legacy adapters")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    ont = OntologyDB(Path(args.db), args.system)
    rows = [json.loads(line) for line in open(args.pools, encoding="utf-8")]
    cards = build_card_cache(ont, rows)

    cfg = AutoConfig.from_pretrained(args.model)
    is_seqcls = getattr(cfg, "model_type", "") in ("bert", "roberta", "deberta", "deberta-v2", "electra") or (
        "cross-encoder" in args.model.lower()
    )

    if is_seqcls:
        load_id = args.adapter if (args.mode == "score" and args.adapter) else args.model
        tok = AutoTokenizer.from_pretrained(load_id)
        yes_id = no_id = 0
        model = AutoModelForSequenceClassification.from_pretrained(load_id, num_labels=1).cuda()
    else:
        tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        yes_id = tok.convert_tokens_to_ids("yes")
        no_id = tok.convert_tokens_to_ids("no")

        bnb = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
            if args.qlora
            else None
        )
        if args.qlora:
            base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, quantization_config=bnb, device_map={"": 0})
        else:
            base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).cuda()

    if args.mode == "train":
        if not is_seqcls:
            base.config.use_cache = False
            if args.qlora:
                base = prepare_model_for_kbit_training(base)
                base.gradient_checkpointing_enable()
                base.enable_input_require_grads()
            lora_cfg = LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            model = get_peft_model(base, lora_cfg)

        quizzes = []
        for r in rows:
            g = parse_code_set(r["gold"])
            if r["gold"] in r["cands"]:
                pos = r["gold"]
            else:
                pos_hits = [c for c in r["cands"] if parse_code_set(c) & g]
                if not pos_hits:
                    continue
                pos = pos_hits[0]
            # Mix retrieval hard misses + real ontology siblings/parents
            pool_negs = [c for c in r["cands"] if c != pos and not (parse_code_set(c) & g)]
            sibs = [s for s in ont.siblings(pos, limit=6) + ont.parents(pos)[:2] if s != pos and ont.get_concept(s)]
            for s in sibs:
                if s not in cards:
                    cards[s] = ont.render_card(s, include_code=False)
            negs = list(dict.fromkeys(sibs[:4] + pool_negs))[: args.neg]
            if len(negs) >= 3:
                quizzes.append((r, pos, negs))

        print(f"[Reranker train] {len(quizzes)}/{len(rows)} quizzes constructed", flush=True)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
        total_steps = max(1, (args.epochs * len(quizzes)) // args.accum)
        sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total_steps), total_steps)

        model.train()
        opt.zero_grad()
        for ep in range(1, args.epochs + 1):
            random.shuffle(quizzes)
            tot_loss = 0.0
            for idx, (r, pos, negs) in enumerate(quizzes, 1):
                cands = [pos] + negs
                order = list(range(len(cands)))
                random.shuffle(order)
                q_str = format_query(r, args.system, top_pred_tag(r), include_section=not args.no_section)
                docs = [doc_with_flags(cards[cands[j]], cands[j], r.get("explicit_codes", [])) for j in order]
                sc = score_batch(model, tok, q_str, docs, yes_id, no_id, max_len=args.max_len, is_seqcls=is_seqcls)
                target = torch.tensor([order.index(0)], device="cuda", dtype=torch.long)
                loss = F.cross_entropy(sc[None], target) / args.accum
                loss.backward()
                tot_loss += float(loss.item()) * args.accum
                if idx % args.accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                if idx % 500 == 0:
                    print(f"  ep {ep} {idx}/{len(quizzes)} loss={tot_loss/idx:.4f}", flush=True)
            ep_dir = Path(args.out) / f"epoch_{ep}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ep_dir)
            tok.save_pretrained(ep_dir)
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
        print(f"Saved reranker LoRA -> {args.out}")
        return

    # Score mode
    if not is_seqcls:
        model = PeftModel.from_pretrained(base, args.adapter).eval() if args.adapter else base.eval()
    else:
        model = model.eval()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hit_before = hit_after = 0
    with torch.inference_mode(), open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            cands = r["cands"][: args.top]
            if cands:
                q_str = format_query(r, args.system, top_pred_tag(r), include_section=not args.no_section)
                docs = [doc_with_flags(cards[c], c, r.get("explicit_codes", [])) for c in cands]
                # Score in chunks of 16 to guarantee A10G VRAM stays < 14 GB
                scs = []
                for s in range(0, len(docs), 16):
                    scs.extend(score_batch(model, tok, q_str, docs[s : s + 16], yes_id, no_id, max_len=args.max_len, is_seqcls=is_seqcls).cpu().tolist())
                best_idx = max(range(len(scs)), key=scs.__getitem__)
                hit_before += int(cands[0] == r["gold"])
                hit_after += int(cands[best_idx] == r["gold"])
            else:
                scs = []
            f.write(json.dumps({"id": r["id"], "rr_scores": [round(x, 5) for x in scs]}) + "\n")
    n = max(1, len(rows))
    print(f"[Reranker score {args.system}] n={len(rows)} before={100*hit_before/n:.2f}% -> after={100*hit_after/n:.2f}%")


if __name__ == "__main__":
    main()
