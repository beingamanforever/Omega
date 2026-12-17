"""Build 5-channel candidate pools (Exact/Code + BM25s + Char-TFIDF + SapBERT/Rocchio + BioLORD + Group-OOF kNN)
with SNOMED semantic-tag diversity quota and 1-hop ontology expansion.
Writes compact JSONL candidate pools on NVMe for Stage 2/3/4.
"""
import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.data_loaders import load_hackathon_rows
from src.evaluate import evaluate_predictions
from src.ontology import OntologyDB
from src.preprocess import build_mention_views, build_vocab_words
from src.retrieve import (
    build_bm25_and_char,
    dense_topk_concepts,
    encode_texts,
    knn_memory_scores,
    lexical_topk,
    load_encoder,
    norm_key,
    rrf_fuse,
)
from src.train_retriever import build_rocchio_embeddings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--db-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--system", required=True, choices=["ICD10CM", "SNOMEDCT_US"])
    ap.add_argument("--part", required=True, choices=["train", "dev", "test"])
    ap.add_argument("--sapbert-q", default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
    ap.add_argument("--sapbert-d", default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
    ap.add_argument("--biolord", default="FremyCompany/BioLORD-2023")
    ap.add_argument("--rocchio-lam", type=float, default=0.0)
    ap.add_argument("--tag-clf", help="Optional path to tag_clf.pt for SNOMED semantic-tag quota")
    ap.add_argument("--no-tag-section", action="store_true", help="Omit Section prefix when scoring legacy TagClassifier")
    ap.add_argument("--rewrites", help="Optional PILOT query_rewrite JSONL (std + hypernym)")
    ap.add_argument("--depth", type=int, default=120)
    ap.add_argument("--keep", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    data_dir, db_dir, cache_dir = Path(args.data_dir), Path(args.db_dir), Path(args.cache_dir)
    ont = OntologyDB(db_dir / ("icd10cm.sqlite" if args.system == "ICD10CM" else "snomed.sqlite"), args.system)

    rows_al = ont.con.execute("SELECT alias, code FROM aliases ORDER BY id").fetchall()
    aliases = [r[0] for r in rows_al]
    vocab_words = build_vocab_words(aliases)
    concepts = [[r[1]] for r in rows_al]
    exact_map: dict[str, list[str]] = collections.defaultdict(list)
    for al, c in rows_al:
        k = norm_key(al)
        if k and c not in exact_map[k]:
            exact_map[k].append(c)

    tr_rows = load_hackathon_rows(data_dir, args.system, "train")
    q_rows = tr_rows if args.part == "train" else load_hackathon_rows(data_dir, args.system, args.part)
    tr_codes = {r["gold"] for r in tr_rows}
    tr_counts = collections.Counter(r["gold"] for r in tr_rows)

    q_views = [build_mention_views(r["mention"], r["context"], vocab_words=vocab_words) for r in q_rows]
    q_primary = [mv.abbr for mv in q_views]
    tr_primary = [build_mention_views(r["mention"], r["context"], vocab_words=vocab_words).abbr for r in tr_rows]

    # 1. Exact & Explicit-Code channel
    exact_cands = []
    for mv in q_views:
        hits = []
        for v in mv.views:
            for c in exact_map.get(norm_key(v), []):
                if c not in hits:
                    hits.append(c)
        if args.system == "ICD10CM":
            for ec in mv.explicit_codes:
                if ont.get_concept(ec) and ec not in hits:
                    hits.insert(0, ec)
        exact_cands.append(hits[: args.depth])

    # 2. Fast BM25s + Char TF-IDF
    bm, ch_vec, ch_mat = build_bm25_and_char(aliases)
    bm_cands, ch_cands = lexical_topk(q_primary, bm, ch_vec, ch_mat, concepts, top_k=args.depth)
    del bm, ch_mat

    # 3. SapBERT (+ optional degree-capped Rocchio)
    sap_tok, sap_q_model = load_encoder(args.sapbert_q, "cuda")
    raw_sap_mm = cache_dir / f"frozen_{args.system}.npy"
    if not raw_sap_mm.exists():
        _, sap_d_model = load_encoder(args.sapbert_d, "cuda")
        d_sap = encode_texts(aliases, sap_tok, sap_d_model, "cuda", max_length=28, out_memmap=raw_sap_mm)
        del sap_d_model
    else:
        d_sap = np.load(raw_sap_mm, mmap_mode="r")

    if args.rocchio_lam > 0.0:
        roc_mm = cache_dir / f"rocchio_{args.system}_{args.rocchio_lam:.2f}.npy"
        if not roc_mm.exists():
            d_sap_eval = build_rocchio_embeddings(d_sap, concepts, ont, lam=args.rocchio_lam, out_memmap=roc_mm)
        else:
            d_sap_eval = np.load(roc_mm, mmap_mode="r")
    else:
        d_sap_eval = d_sap

    q_sap_vecs = encode_texts(q_primary, sap_tok, sap_q_model, "cuda", max_length=36)
    sap_cands, sap_scores = dense_topk_concepts(q_sap_vecs, d_sap_eval, concepts, top_k=args.depth)

    # Multi-view dense max-pooling over distinct spelled/split views
    alt_queries, alt_owners = [], []
    for i, mv in enumerate(q_views):
        seen_v = {q_primary[i].lower()}
        for v in (mv.spelled, mv.split):
            vl = v.strip().lower()
            if vl and vl not in seen_v:
                seen_v.add(vl)
                alt_queries.append(v)
                alt_owners.append(i)
    if alt_queries:
        q_alt_vecs = encode_texts(alt_queries, sap_tok, sap_q_model, "cuda", max_length=36)
        _, alt_scores = dense_topk_concepts(q_alt_vecs, d_sap_eval, concepts, top_k=args.depth)
        touched = set()
        for qi, asc in zip(alt_owners, alt_scores):
            touched.add(qi)
            for c, sc in asc.items():
                if sc > sap_scores[qi].get(c, -1.0):
                    sap_scores[qi][c] = sc
        for qi in touched:
            sap_cands[qi] = [c for c, _ in sorted(sap_scores[qi].items(), key=lambda x: (-x[1], x[0]))[: args.depth]]

    # Optional Island D PILOT local query-rewrite channel (strictly RRF recall channel; does NOT alter sap_scores)
    rw_cands = [[] for _ in q_rows]
    if args.rewrites and Path(args.rewrites).exists():
        rw_rows = [json.loads(l) for l in open(args.rewrites, encoding="utf-8")]
        rw_std = [rw.get("std") or r["mention"] for rw, r in zip(rw_rows, q_rows)]
        q_rw_vecs = encode_texts(rw_std, sap_tok, sap_q_model, "cuda", max_length=36)
        rw_dense, _ = dense_topk_concepts(q_rw_vecs, d_sap_eval, concepts, top_k=args.depth)
        for i, std_txt in enumerate(rw_std):
            ex_rw = exact_map.get(norm_key(std_txt), [])
            rw_cands[i] = list(dict.fromkeys(ex_rw + rw_dense[i]))[: args.depth]

    # 3b. Group-OOF kNN memory (using adapted query vectors)
    tr_sap_vecs = q_sap_vecs if args.part == "train" else encode_texts(tr_primary, sap_tok, sap_q_model, "cuda", max_length=36)
    knn_votes, knn_max_sim = knn_memory_scores(
        q_sap_vecs, [r["mention"] for r in q_rows], [r["cluster"] for r in q_rows], tr_sap_vecs, tr_rows, k=20
    )
    del sap_q_model
    torch.cuda.empty_cache()

    # 4. Orthogonal BioLORD-2023 dense retrieval
    bio_cands = [[] for _ in q_rows]
    bio_scores = [{} for _ in q_rows]
    if args.biolord and args.biolord.lower() != "none":
        bio_tok, bio_model = load_encoder(args.biolord, "cuda")
        bio_mm = cache_dir / f"biolord_{args.system}.npy"
        if not bio_mm.exists():
            d_bio = encode_texts(aliases, bio_tok, bio_model, "cuda", max_length=32, pooling="mean", out_memmap=bio_mm)
        else:
            d_bio = np.load(bio_mm, mmap_mode="r")
        q_bio = encode_texts(q_primary, bio_tok, bio_model, "cuda", max_length=36, pooling="mean")
        bio_cands, bio_scores = dense_topk_concepts(q_bio, d_bio, concepts, top_k=args.depth)
        del bio_model
        torch.cuda.empty_cache()

    # Optional SNOMED semantic-tag classifier predictions
    tag_preds = [{} for _ in q_rows]
    if args.system == "SNOMEDCT_US" and args.tag_clf and Path(args.tag_clf).exists():
        from src.train_tag_classifier import TagClassifier, format_tag_input
        ckpt = torch.load(args.tag_clf, map_location="cpu")
        t_tok = AutoTokenizer.from_pretrained(ckpt["base_model"]) if False else load_encoder(ckpt["base_model"], "cpu")[0]
        clf = TagClassifier(ckpt["base_model"], len(ckpt["labels"]))
        clf.load_state_dict(ckpt["state"])
        clf = clf.cuda().eval()
        texts = [format_tag_input(r["mention"], r["context"], r["subconcept"], section=q_views[i].section, include_section=not args.no_tag_section) for i, r in enumerate(q_rows)]
        with torch.no_grad():
            for s in range(0, len(texts), 64):
                enc = t_tok(texts[s : s + 64], padding=True, truncation=True, max_length=160, return_tensors="pt").to("cuda")
                probs = torch.softmax(clf(enc["input_ids"], enc["attention_mask"]).float(), dim=-1).cpu().numpy()
                for j, pr in enumerate(probs):
                    tag_preds[s + j] = {lbl: float(p) for lbl, p in zip(ckpt["labels"], pr)}
        del clf
        torch.cuda.empty_cache()

    # Fuse channels + 1-hop ontology expansion -> top args.keep
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_pools = []
    with open(out_path, "w", encoding="utf-8") as f:
        for i, r in enumerate(q_rows):
            knn_ranked = sorted(knn_votes[i], key=lambda c: (-knn_votes[i][c], c))[: args.depth]
            rankings = [exact_cands[i], sap_cands[i], bio_cands[i], bm_cands[i], ch_cands[i], knn_ranked]
            weights = [1.8, 1.5, 0.9, 1.0, 0.8, 1.2]
            if args.rewrites:
                rankings.append(rw_cands[i])
                weights.append(0.60)
            fused = rrf_fuse(rankings, weights=weights, k=60)

            # Semantic-tag diversity quota for SNOMED (guarantee >=4 slots for top-predicted semantic tags)
            if args.system == "SNOMEDCT_US" and tag_preds[i]:
                top_tags = [t for t, _ in sorted(tag_preds[i].items(), key=lambda x: -x[1])[:2]]
                quota = []
                for tg in top_tags:
                    cnt = 0
                    for c in fused:
                        info = ont.get_concept(c)
                        if info and info.get("semantic_tag") == tg and c not in quota:
                            quota.append(c)
                            cnt += 1
                            if cnt >= 6:
                                break
                fused = list(dict.fromkeys(fused[:40] + quota + fused[40:]))[:48]
            else:
                fused = fused[:48]

            # 1-hop ontology expansion around top-6 fused hits
            pool = list(fused)
            pool_set = set(pool)
            for seed_c in fused[:6]:
                nbrs = ont.parents(seed_c)[:2] + ont.siblings(seed_c, limit=4) + ont.children(seed_c, limit=4)
                for nb in nbrs:
                    if nb not in pool_set and ont.get_concept(nb):
                        pool.append(nb)
                        pool_set.add(nb)
                    if len(pool) >= args.keep:
                        break
                if len(pool) >= args.keep:
                    break
            pool = pool[: args.keep]
            all_pools.append(pool)

            # Per-channel rank & score arrays aligned to pool
            rank_maps = {
                "exact": {c: j for j, c in enumerate(exact_cands[i])},
                "sap": {c: j for j, c in enumerate(sap_cands[i])},
                "bio": {c: j for j, c in enumerate(bio_cands[i])},
                "bm25": {c: j for j, c in enumerate(bm_cands[i])},
                "char": {c: j for j, c in enumerate(ch_cands[i])},
                "knn": {c: j for j, c in enumerate(knn_ranked)},
            }
            rec = {
                "id": r["id"],
                "mention": r["mention"],
                "context": r["context"],
                "gold": r["gold"],
                "subconcept": r["subconcept"],
                "cluster": r["cluster"],
                "cands": pool,
                "ranks": {ch: [rm.get(c, -1) for c in pool] for ch, rm in rank_maps.items()},
                "sap_scores": [round(sap_scores[i].get(c, 0.0), 5) for c in pool],
                "bio_scores": [round(bio_scores[i].get(c, 0.0), 5) for c in pool],
                "knn_scores": [round(knn_votes[i].get(c, 0.0), 5) for c in pool],
                "knn_max_sim": round(knn_max_sim[i], 5),
                "explicit_codes": q_views[i].explicit_codes,
                "section": q_views[i].section,
                "canon": q_views[i].canon,
                "combos": q_views[i].combos or [],
                "slots": q_views[i].slots,
                "cues": q_views[i].cues,
                "tag_probs": tag_preds[i],
            }
            f.write(json.dumps(rec) + "\n")

    res = evaluate_predictions(q_rows, all_pools, train_codes=tr_codes, train_code_counts=tr_counts)
    print(
        f"[Pools {args.system}/{args.part}] n={res['n']} fused_top1={res['acc@1']*100:.2f}% "
        f"r@7={res.get('recall@7',0)*100:.2f}% r@10={res['recall@10']*100:.2f}% r@64={res['recall@64']*100:.2f}% "
        f"unseen_top1={res.get('unseen_acc@1',0)*100:.2f}% unseen_r@64={res.get('unseen_recall@64',0)*100:.2f}% "
        f"({time.time()-t0:.1f}s)",
        flush=True,
    )
    Path(str(out_path) + ".metrics.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
