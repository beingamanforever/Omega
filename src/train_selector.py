"""Stage 3: Set-Wise Comparative Attribute-Diff QLoRA Adjudicator (Qwen3-4B-Instruct-2507).
Reads mention in context + top-12 lettered candidates enriched with [DIFF: ...] annotations.
Trains with mandatory candidate shuffling & logits_to_keep=1; supports 2-pass reversed permutation averaging
on low-margin queries at inference. Never generates free-form code strings.
"""
import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup

from src.ontology import OntologyDB
from src.preprocess import anchor_context

LETTERS = "ABCDEFGHIJKL"
SYS_INST = (
    "You are a senior clinical terminologist. Pick the single best {system} concept (A-L) for the [M]...[/M] mention in context. "
    "Strictly match the clinical detail supported by the note: never invent laterality, acuity, severity, or stage; "
    "choose 'unspecified' when the note omits detail; respect negation, family history, and concept type. "
    "Each candidate shows its name, synonyms, ontology path, and [DIFF: ...] cues. Reply with ONLY the single capital letter."
)


def build_prompt(tok, row: dict, cands: list[str], cards: dict[str, str], diffs: dict[str, str], system: str, include_section: bool = True) -> str:
    anchored, _ = anchor_context(row["mention"], row.get("context", ""), window=350)
    sec = (row.get("section") or "") if include_section else ""
    sc = row.get("subconcept") or ""
    tp = row.get("tag_probs") or {}
    lines = []
    if sec and sec != "NONE":
        lines.append(f"Section: {sec}")
    if sc:
        lines.append(f"Entity Type: {sc}")
    if tp:
        top2 = sorted(tp.items(), key=lambda kv: -kv[1])[:2]
        lines.append("Predicted SNOMED Tags: " + ", ".join(f"{k} ({100*v:.0f}%)" for k, v in top2))
    sc_str = ("\n".join(lines) + "\n") if lines else ""
    opts = "\n".join(f"{LETTERS[i]}. {cards[c]} {diffs.get(c, '')}".strip() for i, c in enumerate(cands))
    user = f"{sc_str}Mention: {row['mention']}\nContext: {anchored}\n\nCandidates:\n{opts}\n\nAnswer:"
    msgs = [{"role": "system", "content": SYS_INST.format(system=system)}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def letter_probs(model, tok, prompt: str, letter_ids: list[int], n_cands: int, max_len: int = 1600) -> torch.Tensor:
    enc = tok(prompt, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(**enc, logits_to_keep=1).logits[0, -1, letter_ids[:n_cands]].float()
    return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "score"])
    ap.add_argument("--pools", required=True)
    ap.add_argument("--rerank", help="Optional rerank JSONL to reorder top-12 candidates before selection")
    ap.add_argument("--rerank-b", help="Optional second rerank JSONL for equal-weight z-score candidate ordering")
    ap.add_argument("--db", required=True)
    ap.add_argument("--system", required=True, choices=["ICD10CM", "SNOMEDCT_US"])
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--adapter")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--margin-gate", type=float, default=99.0, help="Only run selector when reranker top1-top2 margin < gate (99=all)")
    ap.add_argument("--two-pass-margin", type=float, default=0.35, help="Run reversed-order 2nd pass when 1st pass top1-top2 prob < threshold")
    ap.add_argument("--no-section", action="store_true", help="Omit Section line to match legacy adapters")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    ont = OntologyDB(Path(args.db), args.system)
    rows = [json.loads(line) for line in open(args.pools, encoding="utf-8")]
    rr_rows = [json.loads(line) for line in open(args.rerank, encoding="utf-8")] if args.rerank else None
    rr_rows_b = [json.loads(line) for line in open(args.rerank_b, encoding="utf-8")] if args.rerank_b else None

    def zscore(scs: list[float]) -> list[float]:
        if not scs:
            return []
        mu = sum(scs) / len(scs)
        var = sum((x - mu) ** 2 for x in scs) / len(scs)
        sd = max(var ** 0.5, 1e-6)
        return [(x - mu) / sd for x in scs]

    # Pre-order candidates by reranker(s) if provided
    ordered_cands = []
    rr_margins = []
    for i, r in enumerate(rows):
        cands = r["cands"]
        sa = rr_rows[i]["rr_scores"] if rr_rows is not None and rr_rows[i]["rr_scores"] else []
        sb = rr_rows_b[i]["rr_scores"] if rr_rows_b is not None and rr_rows_b[i]["rr_scores"] else []
        if sa and sb:
            za, zb = zscore(sa), zscore(sb)
            m_len = min(len(za), len(zb), len(cands))
            comb = [0.5 * za[j] + 0.5 * zb[j] for j in range(m_len)]
            paired = sorted(zip(comb, cands[:m_len]), key=lambda x: -x[0])
            cands = [c for _, c in paired] + [c for c in cands[m_len:]]
            rr_margins.append((paired[0][0] - paired[1][0]) if len(paired) >= 2 else 10.0)
        elif sa:
            paired = sorted(zip(sa, cands[: len(sa)]), key=lambda x: -x[0])
            cands = [c for _, c in paired] + [c for c in cands[len(sa) :]]
            rr_margins.append((paired[0][0] - paired[1][0]) if len(paired) >= 2 else 10.0)
        elif sb:
            paired = sorted(zip(sb, cands[: len(sb)]), key=lambda x: -x[0])
            cands = [c for _, c in paired] + [c for c in cands[len(sb) :]]
            rr_margins.append((paired[0][0] - paired[1][0]) if len(paired) >= 2 else 10.0)
        else:
            rr_margins.append(0.0)
        ordered_cands.append(cands[: args.k])

    cards = {}
    for cs in ordered_cands:
        for c in cs:
            if c not in cards:
                cards[c] = ont.render_card(c, include_code=False)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    letter_ids = [tok.convert_tokens_to_ids(ch) for ch in LETTERS]

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, quantization_config=bnb, device_map={"": 0})

    if args.mode == "train":
        base.config.use_cache = False
        base = prepare_model_for_kbit_training(base)
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
        model = get_peft_model(
            base,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
        )
        train_ex = [(r, cs) for r, cs in zip(rows, ordered_cands) if r["gold"] in cs and len(cs) >= 2]
        print(f"[Selector train] {len(train_ex)}/{len(rows)} rows have gold in top-{args.k}", flush=True)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
        steps = max(1, (args.epochs * len(train_ex)) // args.accum)
        sched = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)

        model.train()
        opt.zero_grad()
        for ep in range(1, args.epochs + 1):
            random.shuffle(train_ex)
            tot_loss = 0.0
            for idx, (r, cs) in enumerate(train_ex, 1):
                shuffled = list(cs)
                random.shuffle(shuffled)  # Mandatory shuffling eliminates position bias
                diffs = ont.attribute_diff(shuffled, r.get("slots", {}), r.get("explicit_codes", []))
                prompt = build_prompt(tok, r, shuffled, cards, diffs, args.system, include_section=not args.no_section)
                logits = letter_probs(model, tok, prompt, letter_ids, len(shuffled))
                target = torch.tensor([shuffled.index(r["gold"])], device="cuda", dtype=torch.long)
                loss = F.cross_entropy(logits[None], target) / args.accum
                loss.backward()
                tot_loss += float(loss.item()) * args.accum
                if idx % args.accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                if idx % 500 == 0:
                    print(f"  ep {ep} {idx}/{len(train_ex)} loss={tot_loss/idx:.4f}", flush=True)
            ep_dir = Path(args.out) / f"epoch_{ep}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ep_dir)
            tok.save_pretrained(ep_dir)
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
        print(f"Saved selector QLoRA -> {args.out}")
        return

    model = PeftModel.from_pretrained(base, args.adapter).eval() if args.adapter else base.eval()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hits = ran = 0
    with torch.inference_mode(), open(out_path, "w", encoding="utf-8") as f:
        for i, (r, cs, margin) in enumerate(zip(rows, ordered_cands, rr_margins)):
            if not cs or margin >= args.margin_gate:
                f.write(json.dumps({"id": r["id"], "cands": cs, "probs": [], "ran": False}) + "\n")
                if cs:
                    hits += int(cs[0] == r["gold"])
                continue
            ran += 1
            diffs = ont.attribute_diff(cs, r.get("slots", {}), r.get("explicit_codes", []))
            p1 = build_prompt(tok, r, cs, cards, diffs, args.system, include_section=not args.no_section)
            pr1 = torch.softmax(letter_probs(model, tok, p1, letter_ids, len(cs)), dim=0).cpu().tolist()

            # 2-pass reversed-order permutation averaging on low-margin queries
            top2 = sorted(pr1, reverse=True)
            if len(top2) >= 2 and (top2[0] - top2[1]) < args.two_pass_margin:
                rev = cs[::-1]
                p2 = build_prompt(tok, r, rev, cards, diffs, args.system, include_section=not args.no_section)
                pr2 = torch.softmax(letter_probs(model, tok, p2, letter_ids, len(rev)), dim=0).cpu().tolist()[::-1]
                pr = [0.5 * (a + b) for a, b in zip(pr1, pr2)]
            else:
                pr = pr1

            best_c = cs[max(range(len(pr)), key=pr.__getitem__)]
            hits += int(best_c == r["gold"])
            f.write(json.dumps({"id": r["id"], "cands": cs, "probs": [round(x, 5) for x in pr], "ran": True}) + "\n")
    print(f"[Selector score {args.system}] ran={ran}/{len(rows)} top1={100*hits/max(1,len(rows)):.2f}%")


if __name__ == "__main__":
    main()
