"""Stage 1 Island B: Query-Only Frozen-Dictionary InfoNCE Adaptation + Cosine Anchor Regularization
+ Degree-Capped Directional Rocchio KB Pooling (parents + top-K cosine children).
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from src.data_loaders import load_askapatient_queries, load_cdc_icd_dict_and_splits, load_hackathon_rows, load_official_queries, parse_code_set
from src.evaluate import evaluate_predictions
from src.ontology import OntologyDB
from src.preprocess import build_mention_views, build_vocab_words
from src.retrieve import dense_topk_concepts, encode_texts


def noisy_text(text: str, rng: random.Random) -> str:
    """Typo/truncation/word-drop noise for dictionary pairs."""
    if len(text) < 6 or rng.random() < 0.45:
        return text
    mode = rng.choice(["swap", "del", "drop_word"])
    if mode == "swap":
        i = rng.randrange(1, len(text) - 1)
        return text[:i] + text[i + 1] + text[i] + text[i + 2 :]
    if mode == "del":
        i = rng.randrange(1, len(text) - 1)
        return text[:i] + text[i + 1 :]
    ws = text.split()
    return " ".join(ws[:-1]) if len(ws) > 2 else text


def build_rocchio_embeddings(
    raw_dict_vecs: np.ndarray,
    alias_concepts: list[list[str]],
    ont: OntologyDB,
    lam: float = 0.15,
    max_deg: int = 16,
    out_memmap: Path | None = None,
) -> np.ndarray:
    """Degree-capped directional Rocchio: (1 - lam) * raw_vec + lam * mean(parents + top cosine children).
    Prevents SNOMED high-degree hub collapse by capping neighbors at max_deg.
    """
    if lam <= 0.0:
        return raw_dict_vecs

    # Representative centroid per concept (mean of its alias vectors)
    c_aliases: dict[str, list[int]] = defaultdict(list)
    for idx, cs in enumerate(alias_concepts):
        for c in cs:
            c_aliases[c].append(idx)

    c_vec: dict[str, np.ndarray] = {}
    for c, idxs in c_aliases.items():
        v = raw_dict_vecs[idxs].astype(np.float32).mean(axis=0)
        n = np.linalg.norm(v)
        if n > 1e-8:
            c_vec[c] = v / n

    n_a, dim = raw_dict_vecs.shape
    if out_memmap is not None:
        out = np.lib.format.open_memmap(str(out_memmap), mode="w+", dtype=np.float16, shape=(n_a, dim))
    else:
        out = np.empty((n_a, dim), dtype=np.float16)

    # Cache neighborhood vector per concept
    nbr_cache: dict[str, np.ndarray | None] = {}
    for c, cv in c_vec.items():
        ps = [p for p in ont.parents(c) if p in c_vec]
        chs = [ch for ch in ont.children(c, limit=64) if ch in c_vec]
        if len(chs) > max_deg - len(ps):
            # Pick top-K closest children by cosine similarity to avoid hub pollution
            scored = sorted(((float(cv @ c_vec[ch]), ch) for ch in chs), reverse=True)
            chs = [ch for _, ch in scored[: max(0, max_deg - len(ps))]]
        nbrs = ps + chs
        if not nbrs:
            nbr_cache[c] = None
        else:
            nv = np.mean([c_vec[x] for x in nbrs], axis=0)
            nn = np.linalg.norm(nv)
            nbr_cache[c] = (nv / nn) if nn > 1e-8 else None

    for idx, cs in enumerate(alias_concepts):
        base = raw_dict_vecs[idx].astype(np.float32)
        nv = nbr_cache.get(cs[0]) if cs else None
        if nv is not None:
            mixed = (1.0 - lam) * base + lam * nv
            norm = np.linalg.norm(mixed)
            out[idx] = (mixed / max(norm, 1e-8)).astype(np.float16)
        else:
            out[idx] = raw_dict_vecs[idx]
    if out_memmap is not None:
        out.flush()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--db-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--system", required=True, choices=["ICD10CM", "SNOMEDCT_US"])
    ap.add_argument("--base-model", default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--tau", type=float, default=0.03)
    ap.add_argument("--anchor-lam", type=float, default=0.05, help="Cosine anchor regularization toward frozen SapBERT")
    ap.add_argument("--dict-mix", type=float, default=0.5, help="Ratio of noisy dictionary queries mixed per epoch")
    ap.add_argument("--extra-medical-data", action="store_true", help="Pre-adapt with CDC Index / COMETA / AskAPatient train pairs")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    data_dir, db_dir, cache_dir, out_dir = Path(args.data_dir), Path(args.db_dir), Path(args.cache_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ont = OntologyDB(db_dir / ("icd10cm.sqlite" if args.system == "ICD10CM" else "snomed.sqlite"), args.system)
    # Load aliases & concepts from SQLite
    rows_al = ont.con.execute("SELECT alias, code FROM aliases ORDER BY id").fetchall()
    aliases = [r[0] for r in rows_al]
    vocab_words = build_vocab_words(aliases)
    concepts = [[r[1]] for r in rows_al]
    cid = {c: i for i, c in enumerate(dict.fromkeys(r[1] for r in rows_al))}
    n_concepts = len(cid)
    if len(rows_al) > 1_000_000:
        args.bs = min(args.bs, 32)
    n_idx = torch.tensor(list(range(len(aliases))), device="cuda")
    c_idx = torch.tensor([cid[r[1]] for r in rows_al], device="cuda")

    tok = AutoTokenizer.from_pretrained(args.base_model)
    frozen = AutoModel.from_pretrained(args.base_model).cuda().eval()

    dict_mm = cache_dir / f"frozen_{args.system}.npy"
    if not dict_mm.exists():
        d_vecs_np = encode_texts(aliases, tok, frozen, "cuda", max_length=28, out_memmap=dict_mm)
    else:
        d_vecs_np = np.load(dict_mm, mmap_mode="r")

    d_vec_gpu = torch.from_numpy(np.asarray(d_vecs_np)).cuda()  # FP16 (~30MB ICD, ~1.5GB SNOMED)

    tr = load_hackathon_rows(data_dir, args.system, "train")
    dv = load_hackathon_rows(data_dir, args.system, "dev")
    tr_codes = {r["gold"] for r in tr}
    tr_counts = Counter(r["gold"] for r in tr)

    # Build mixed training examples: (query_text, gold_cid, weight, alias_mask_name)
    sup_items = []
    for r in tr:
        if r["gold"] in cid:
            mv = build_mention_views(r["mention"], r["context"], vocab_words=vocab_words)
            w = tr_counts[r["gold"]] ** -0.5
            for v in list(dict.fromkeys([mv.abbr, mv.raw, mv.canon]))[:3]:
                if v:
                    sup_items.append((v, cid[r["gold"]], w))

    # Optional legitimate medical corpus pre-adaptation (zero Track A dev/test leakage)
    if args.extra_medical_data:
        extra_pairs = []
        if args.system == "ICD10CM" and (data_dir / "icd10cm/splits/grouped/train.tsv").exists():
            _, _, cdc_tr, _, _ = load_cdc_icd_dict_and_splits(data_dir, split="grouped")
            for r in cdc_tr:
                if r["gold"] in cid:
                    extra_pairs.append((r["mention"], cid[r["gold"]], 0.35))
        elif args.system == "SNOMEDCT_US":
            for co_p in (data_dir / "cometa/splits/stratified_general/train.csv", data_dir / "cometa/splits/stratified_specific/train.csv"):
                if co_p.exists():
                    for r in load_official_queries(co_p):
                        if r["gold"] in cid:
                            extra_pairs.append((r["mention"], cid[r["gold"]], 0.35))
            ap_p = data_dir / "bench/askapatient/AskAPatient.fold-0.train.txt"
            if ap_p.exists():
                for r in load_askapatient_queries(ap_p):
                    if r["gold"] in cid:
                        extra_pairs.append((r["mention"], cid[r["gold"]], 0.35))
        if len(extra_pairs) > 12000:
            extra_pairs = rng.sample(extra_pairs, 12000)
        print(f"[TrainRetriever {args.system}] Added {len(extra_pairs)} extra medical corpus pairs", flush=True)
        sup_items.extend(extra_pairs)

    # Dictionary self-alignment pairs across ALL codes (protects unseen codes!)
    dict_items = []
    n_dict_sample = max(len(sup_items), int(len(sup_items) * args.dict_mix / max(1e-6, 1.0 - args.dict_mix)))
    sampled_al = rng.sample(rows_al, min(len(rows_al), n_dict_sample))
    for al, code in sampled_al:
        if code in cid:
            dict_items.append((noisy_text(al, rng), cid[code], 1.0))

    # Pre-encode frozen query vectors for cosine anchor regularization
    all_tr_texts = [x[0] for x in sup_items] + [x[0] for x in dict_items]
    with torch.no_grad():
        anchor_vecs = encode_texts(all_tr_texts, tok, frozen, "cuda", max_length=32, batch_size=512)
    del frozen
    torch.cuda.empty_cache()

    train_pool = []
    for idx_t, (txt, g_id, w) in enumerate(sup_items):
        train_pool.append((txt, g_id, w, anchor_vecs[idx_t]))
    off = len(sup_items)
    for idx_t, (txt, g_id, w) in enumerate(dict_items):
        train_pool.append((txt, g_id, w, anchor_vecs[off + idx_t]))

    model = AutoModel.from_pretrained(args.base_model).cuda().train()
    steps_per_ep = (len(train_pool) + args.bs - 1) // args.bs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.08 * steps_per_ep * args.epochs), steps_per_ep * args.epochs)

    best_score = -1.0
    dv_mentions = [build_mention_views(r["mention"], r["context"], vocab_words=vocab_words).abbr for r in dv]

    for ep in range(1, args.epochs + 1):
        rng.shuffle(train_pool)
        tot_loss = 0.0
        for s in range(0, len(train_pool), args.bs):
            batch = train_pool[s : s + args.bs]
            texts = [b[0] for b in batch]
            targets = torch.tensor([b[1] for b in batch], device="cuda", dtype=torch.long)
            weights = torch.tensor([b[2] for b in batch], device="cuda", dtype=torch.float32)
            weights = weights / weights.mean()
            anch = torch.from_numpy(np.stack([b[3] for b in batch])).cuda().float()

            t = tok(texts, padding=True, truncation=True, max_length=36, return_tensors="pt").to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = F.normalize(model(**t).last_hidden_state[:, 0].float(), dim=-1)
            # Full-dictionary InfoNCE via concept max-pooling
            sim_al = (q.half() @ d_vec_gpu.T)  # (B, n_aliases)
            c_logits = torch.full((len(batch), n_concepts), -1e4, device="cuda", dtype=sim_al.dtype)
            c_logits.scatter_reduce_(1, c_idx.expand(len(batch), -1), sim_al[:, n_idx], "amax")
            ce = F.cross_entropy(c_logits.float() / args.tau, targets, reduction="none")
            anchor_loss = (1.0 - (q * anch).sum(dim=-1)).mean()
            loss = (ce * weights).mean() + args.anchor_lam * anchor_loss

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.item())

        # Eval on DEV
        model.eval()
        qv = encode_texts(dv_mentions, tok, model, "cuda", max_length=36)
        preds, _ = dense_topk_concepts(qv, d_vecs_np, concepts, top_k=64)
        res = evaluate_predictions(dv, preds, train_codes=tr_codes, train_code_counts=tr_counts)
        score_key = 0.5 * res["acc@1"] + 0.3 * res.get("unseen_acc@1", res["acc@1"]) + 0.2 * res["recall@64"]
        print(
            f"[Ep {ep}] loss={tot_loss/steps_per_ep:.4f} | DEV acc@1={res['acc@1']*100:.2f}% "
            f"unseen={res.get('unseen_acc@1',0)*100:.2f}% r@10={res['recall@10']*100:.2f}% r@64={res['recall@64']*100:.2f}%",
            flush=True,
        )
        if score_key > best_score:
            best_score = score_key
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
            (out_dir / "dev_eval.json").write_text(json.dumps(res, indent=2))
        model.train()

    print(f"Best model saved to {out_dir} (composite={best_score:.4f})")


if __name__ == "__main__":
    main()
