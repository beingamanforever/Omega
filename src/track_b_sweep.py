"""Track B Official Frozen-KB Benchmark Sweep (Zero Temporal/Cross-KB Leakage).
Evaluates N0 zero-shot SapBERT vs DEV-gated Score-Level Fusion (Frozen SapBERT + Query-Adapted SapBERT
+ BioLORD-2023 + Exact Match + Char-TFIDF + Train-Only kNN) using exact alias-level official BioEL scoring.
"""
import argparse
import collections
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from src.data_loaders import (
    load_askapatient_queries,
    load_cdc_icd_dict_and_splits,
    load_medmentions_st21pv,
    load_official_dict,
    load_official_queries,
    load_umls2017_st21pv_dict,
    parse_code_set,
)
from src.evaluate import evaluate_official_bioel
from src.preprocess import build_mention_views
from src.retrieve import (
    build_bm25_and_char,
    encode_texts,
    knn_memory_scores,
    load_encoder,
    norm_key,
)


def dense_topk_with_aids(
    query_vecs: np.ndarray,
    dict_vecs: np.ndarray,
    alias_concepts: list[list[str]],
    top_k: int = 32,
    chunk_size: int = 250_000,
    query_chunk: int = 256,
    device: str = "cuda",
) -> tuple[list[dict[str, float]], list[dict[str, int]], list[list[int]]]:
    """Chunked GPU matmul returning per-concept max score, winning alias ID, and raw top-20 alias IDs."""
    n_q = len(query_vecs)
    n_d = len(dict_vecs)
    alias_top_k = min(max(top_k * 3, 128), n_d)
    cand_scores: list[dict[str, float]] = [{} for _ in range(n_q)]
    best_aids: list[dict[str, int]] = [{} for _ in range(n_q)]
    raw_top_aids: list[list[int]] = [[] for _ in range(n_q)]

    for qs in range(0, n_q, query_chunk):
        qe = min(n_q, qs + query_chunk)
        q_t = torch.from_numpy(np.asarray(query_vecs[qs:qe])).to(device=device, dtype=torch.float16)
        best_vals = None
        best_idx = None
        for ds in range(0, n_d, chunk_size):
            de = min(n_d, ds + chunk_size)
            d_t = torch.from_numpy(np.asarray(dict_vecs[ds:de])).to(device=device, dtype=torch.float16)
            sims = q_t @ d_t.T
            k_c = min(alias_top_k, de - ds)
            vals, idx = torch.topk(sims, k=k_c, dim=1)
            idx = idx + ds
            if best_vals is None:
                best_vals, best_idx = vals, idx
            else:
                cat_v = torch.cat([best_vals, vals], dim=1)
                cat_i = torch.cat([best_idx, idx], dim=1)
                vals2, pos2 = torch.topk(cat_v, k=min(alias_top_k, cat_v.shape[1]), dim=1)
                best_vals = vals2
                best_idx = torch.gather(cat_i, 1, pos2)
        v_np = best_vals.float().cpu().numpy()
        i_np = best_idx.cpu().numpy()
        for b in range(qe - qs):
            qi = qs + b
            raw_top_aids[qi] = [int(x) for x in i_np[b][:20]]
            c_sc: dict[str, float] = {}
            c_aid: dict[str, int] = {}
            for idx_a, sc in zip(i_np[b], v_np[b]):
                ia = int(idx_a)
                fsc = float(sc)
                for c in alias_concepts[ia]:
                    if c not in c_sc or fsc > c_sc[c]:
                        c_sc[c] = fsc
                        c_aid[c] = ia
            ordered = sorted(c_sc.items(), key=lambda x: (-x[1], x[0]))[:top_k]
            cand_scores[qi] = dict(ordered)
            best_aids[qi] = {c: c_aid[c] for c, _ in ordered}
    return cand_scores, best_aids, raw_top_aids


def char_topk_scores(
    queries: list[str],
    char_vec,
    char_mat,
    alias_concepts: list[list[str]],
    top_k: int = 32,
    bs: int = 128,
) -> tuple[list[dict[str, float]], list[dict[str, int]]]:
    """Return per-query concept max char 3-4 gram cosine similarity and best alias ID."""
    n = len(queries)
    q_ch = char_vec.transform([q.lower() for q in queries])
    k_ch = min(top_k * 3, max(1, char_mat.shape[0] - 1))
    out_sc: list[dict[str, float]] = []
    out_aid: list[dict[str, int]] = []
    for s in range(0, n, bs):
        sims = (q_ch[s : s + bs] @ char_mat.T).tocsr()
        for ri in range(sims.shape[0]):
            st, en = sims.indptr[ri], sims.indptr[ri + 1]
            row_i, row_d = sims.indices[st:en], sims.data[st:en]
            if len(row_d) > k_ch:
                sel = np.argpartition(-row_d, k_ch)[:k_ch]
                row_i, row_d = row_i[sel], row_d[sel]
            order = row_i[np.argsort(-row_d)]
            vals = row_d[np.argsort(-row_d)]
            c_sc: dict[str, float] = {}
            c_aid: dict[str, int] = {}
            for idx_a, sc_f in zip(order, vals):
                sc = float(sc_f)
                if sc <= 0:
                    continue
                ia = int(idx_a)
                for c in alias_concepts[ia]:
                    if c not in c_sc or sc > c_sc[c]:
                        c_sc[c] = sc
                        c_aid[c] = ia
            ordered = sorted(c_sc.items(), key=lambda x: (-x[1], x[0]))[:top_k]
            out_sc.append(dict(ordered))
            out_aid.append({c: c_aid[c] for c, _ in ordered})
    return out_sc, out_aid


def tune_query_encoder_official(
    train_queries: list[dict],
    dev_queries: list[dict],
    aliases: list[str],
    concepts: list[list[str]],
    base_model: str,
    out_dir: Path,
    d_vecs_np: np.ndarray | None = None,
    epochs: int = 4,
    bs: int = 64,
    lr: float = 2e-5,
    tau: float = 0.03,
    anchor_lam: float = 0.05,
    max_train_items: int = 24000,
    seed: int = 13,
) -> Path:
    """Query-only InfoNCE adaptation on frozen official dictionary (zero test leakage)."""
    if (out_dir / "model.safetensors").exists() and (out_dir / "config.json").exists():
        return out_dir
    rng = random.Random(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(aliases) > 600_000:
        bs = min(bs, 32)

    cid = {}
    pairs = []
    for ai, cs in enumerate(concepts):
        for c in cs:
            if c not in cid:
                cid[c] = len(cid)
            pairs.append((ai, cid[c]))
    by_code = collections.defaultdict(list)
    for c, idx in cid.items():
        for x in parse_code_set(c):
            by_code[x].append(idx)

    n_idx = torch.tensor([p[0] for p in pairs], device="cuda")
    c_idx = torch.tensor([p[1] for p in pairs], device="cuda")
    n_concepts = len(cid)

    tok = AutoTokenizer.from_pretrained(base_model)
    frozen = AutoModel.from_pretrained(base_model).cuda().eval()
    if d_vecs_np is None:
        d_vecs_np = encode_texts(aliases, tok, frozen, "cuda", max_length=28)
    d_vec_gpu = torch.from_numpy(np.asarray(d_vecs_np)).cuda()

    tr_items = []
    for q in train_queries:
        g_ids = sorted({idx for x in parse_code_set(q["gold"]) for idx in by_code.get(x, [])})
        if not g_ids:
            continue
        for part in q["parts"]:
            tr_items.append((part, g_ids[0]))
    if len(tr_items) > max_train_items:
        tr_items = rng.sample(tr_items, max_train_items)

    n_dict = min(len(aliases), max(len(tr_items) // 2, 500))
    for ai in rng.sample(list(range(len(aliases))), n_dict):
        tr_items.append((aliases[ai].lower(), cid[concepts[ai][0]]))

    with torch.no_grad():
        anch_np = encode_texts([x[0] for x in tr_items], tok, frozen, "cuda", max_length=28)
    del frozen
    torch.cuda.empty_cache()

    pool = [(txt, g, anch_np[i]) for i, (txt, g) in enumerate(tr_items)]
    model = AutoModel.from_pretrained(base_model).cuda().train()
    steps = max(1, (len(pool) + bs - 1) // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.08 * steps * epochs), steps * epochs)

    best_acc = -1.0
    dv_eval_q = dev_queries[:1500] if len(dev_queries) > 1500 else dev_queries
    dv_parts = list(dict.fromkeys(p for q in dv_eval_q for p in q["parts"]))
    for ep in range(1, epochs + 1):
        rng.shuffle(pool)
        for s in range(0, len(pool), bs):
            b = pool[s : s + bs]
            enc = tok([x[0] for x in b], padding=True, truncation=True, max_length=32, return_tensors="pt").to("cuda")
            tgt = torch.tensor([x[1] for x in b], device="cuda", dtype=torch.long)
            anch = torch.from_numpy(np.stack([x[2] for x in b])).cuda().float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = F.normalize(model(**enc).last_hidden_state[:, 0].float(), dim=-1)
            sim = q.half() @ d_vec_gpu.T
            clog = torch.full((len(b), n_concepts), -1e4, device="cuda", dtype=sim.dtype)
            clog.scatter_reduce_(1, c_idx.expand(len(b), -1), sim[:, n_idx], "amax")
            loss = F.cross_entropy(clog.float() / tau, tgt) + anchor_lam * (1.0 - (q * anch).sum(dim=-1)).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        model.eval()
        qv = encode_texts(dv_parts, tok, model, "cuda", max_length=32)
        ranked_ids = {}
        qt = torch.from_numpy(qv).cuda().half()
        for i in range(0, len(dv_parts), 256):
            if len(aliases) <= 500_000:
                ids = torch.topk(qt[i : i + 256] @ d_vec_gpu.T, k=min(20, len(aliases)), dim=1).indices.cpu().tolist()
            else:
                qb = qt[i : i + 256]
                best_sc = torch.full((len(qb), 20), -1e4, device="cuda", dtype=torch.float16)
                best_ix = torch.zeros((len(qb), 20), device="cuda", dtype=torch.long)
                for ds in range(0, len(aliases), 250_000):
                    de = min(len(aliases), ds + 250_000)
                    sc_b, ix_b = torch.topk(qb @ d_vec_gpu[ds:de].T, k=min(20, de - ds), dim=1)
                    comb_sc = torch.cat([best_sc, sc_b], dim=1)
                    comb_ix = torch.cat([best_ix, ix_b + ds], dim=1)
                    best_sc, keep = torch.topk(comb_sc, k=20, dim=1)
                    best_ix = torch.gather(comb_ix, 1, keep)
                ids = best_ix.cpu().tolist()
            for p, r_ids in zip(dv_parts[i : i + 256], ids):
                ranked_ids[p] = r_ids
        ev = evaluate_official_bioel(dv_eval_q, ranked_ids, concepts) if dv_eval_q else {"strict_acc1": float(ep)}
        if ev["strict_acc1"] >= best_acc:
            best_acc = ev["strict_acc1"]
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
        model.train()
    del model, d_vec_gpu
    torch.cuda.empty_cache()
    return out_dir


def prepare_dict_cache(
    aliases: list[str],
    concepts: list[list[str]],
    sap_d_model: str = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext",
    biolord_model: str | None = "FremyCompany/BioLORD-2023",
    cache_prefix: Path | None = None,
) -> dict:
    """Build or load lexical + frozen SapBERT + BioLORD caches for an official KB."""
    concept_to_alias: dict[str, int] = {}
    for ai, cs in enumerate(concepts):
        for c in cs:
            concept_to_alias.setdefault(c, ai)
    exact_map: dict[str, list[str]] = collections.defaultdict(list)
    exact_aid: dict[str, dict[str, int]] = collections.defaultdict(dict)
    for ai, (al, cs) in enumerate(zip(aliases, concepts)):
        k = norm_key(al)
        for c in cs:
            if c not in exact_map[k]:
                exact_map[k].append(c)
                exact_aid[k][c] = ai

    _, ch_vec, ch_mat = build_bm25_and_char(aliases)

    sap_mm = Path(f"{cache_prefix}_sap.npy") if cache_prefix else None
    s_tok, s_d = load_encoder(sap_d_model, "cuda")
    if sap_mm and sap_mm.exists():
        d_sap = np.load(sap_mm, mmap_mode="r")
    else:
        d_sap = encode_texts(aliases, s_tok, s_d, "cuda", max_length=28, out_memmap=sap_mm)
    del s_d
    torch.cuda.empty_cache()

    d_bio = None
    if biolord_model:
        bio_mm = Path(f"{cache_prefix}_bio.npy") if cache_prefix else None
        if bio_mm and bio_mm.exists():
            d_bio = np.load(bio_mm, mmap_mode="r")
        else:
            b_tok, b_mod = load_encoder(biolord_model, "cuda")
            d_bio = encode_texts(aliases, b_tok, b_mod, "cuda", max_length=32, pooling="mean", out_memmap=bio_mm)
            del b_mod
            torch.cuda.empty_cache()

    return {
        "aliases": aliases,
        "concepts": concepts,
        "concept_to_alias": concept_to_alias,
        "exact_map": exact_map,
        "exact_aid": exact_aid,
        "ch_vec": ch_vec,
        "ch_mat": ch_mat,
        "d_sap": d_sap,
        "d_bio": d_bio,
        "sap_d_model": sap_d_model,
        "biolord_model": biolord_model,
    }


def extract_query_features(
    queries: list[dict],
    dict_bundle: dict,
    sap_q_model: str,
    knn_train_q: list[dict] | None,
    allow_knn: bool = True,
    use_biolord: bool = True,
) -> tuple[list[str], dict[str, dict[str, tuple[list[float], int]]], dict[str, list[int]]]:
    """Compute per-(part, concept) 6-channel similarity vectors + winning alias IDs + N0 raw alias IDs."""
    concepts = dict_bundle["concepts"]
    concept_to_alias = dict_bundle["concept_to_alias"]
    exact_map = dict_bundle["exact_map"]
    exact_aid = dict_bundle["exact_aid"]
    unique_parts = list(dict.fromkeys(p for q in queries for p in q["parts"]))

    # 1. Exact views
    ex_sets = []
    ex_aids = []
    for p in unique_parts:
        mv = build_mention_views(p)
        hits = {}
        for v in mv.views:
            nk = norm_key(v)
            for c in exact_map.get(nk, []):
                if c not in hits:
                    hits[c] = exact_aid[nk][c]
        ex_sets.append(set(hits.keys()))
        ex_aids.append(hits)

    # 2. Char TF-IDF
    ch_sc, ch_aid = char_topk_scores(unique_parts, dict_bundle["ch_vec"], dict_bundle["ch_mat"], concepts, top_k=32)

    # 3. Frozen N0 SapBERT
    zs_tok, zs_mod = load_encoder(dict_bundle["sap_d_model"], "cuda")
    q_zs = encode_texts(unique_parts, zs_tok, zs_mod, "cuda", max_length=25)
    zs_sc, zs_aid, raw_n0_aids = dense_topk_with_aids(q_zs, dict_bundle["d_sap"], concepts, top_k=32)
    n0_ranked = dict(zip(unique_parts, raw_n0_aids))
    del zs_mod
    torch.cuda.empty_cache()

    # 4. Query-adapted SapBERT + Train-only kNN
    sq_tok, sq_mod = load_encoder(sap_q_model, "cuda")
    q_sq = encode_texts(unique_parts, sq_tok, sq_mod, "cuda", max_length=32)
    sq_sc, sq_aid, _ = dense_topk_with_aids(q_sq, dict_bundle["d_sap"], concepts, top_k=32)

    knn_sc = [{} for _ in unique_parts]
    if allow_knn and knn_train_q:
        tr_parts = [p for q in knn_train_q for p in q["parts"]]
        tr_rows = [{"mention": p, "gold": q["gold"], "cluster": q["cluster"]} for q in knn_train_q for p in q["parts"]]
        tr_vecs = encode_texts(tr_parts, sq_tok, sq_mod, "cuda", max_length=32)
        knn_votes, _ = knn_memory_scores(q_sq, unique_parts, [f"q_{i}" for i in range(len(unique_parts))], tr_vecs, tr_rows, k=20)
        knn_sc = knn_votes
    del sq_mod
    torch.cuda.empty_cache()

    # 5. BioLORD-2023 orthogonal channel
    bio_sc = [{} for _ in unique_parts]
    bio_aid = [{} for _ in unique_parts]
    if use_biolord and dict_bundle["d_bio"] is not None:
        b_tok, b_mod = load_encoder(dict_bundle["biolord_model"], "cuda")
        q_bio = encode_texts(unique_parts, b_tok, b_mod, "cuda", max_length=32, pooling="mean")
        bio_sc, bio_aid, _ = dense_topk_with_aids(q_bio, dict_bundle["d_bio"], concepts, top_k=32)
        del b_mod
        torch.cuda.empty_cache()

    feats: dict[str, dict[str, tuple[list[float], int]]] = {}
    for i, p in enumerate(unique_parts):
        pool_c = set(zs_sc[i]) | set(sq_sc[i]) | set(bio_sc[i]) | set(ch_sc[i]) | ex_sets[i] | set(knn_sc[i])
        p_map = {}
        for c in pool_c:
            aid = next(
                (m[c] for m in (zs_aid[i], sq_aid[i], ex_aids[i], bio_aid[i], ch_aid[i]) if c in m),
                concept_to_alias.get(c, 0),
            )
            vec = [
                zs_sc[i].get(c, 0.0),
                sq_sc[i].get(c, 0.0),
                bio_sc[i].get(c, 0.0),
                1.0 if c in ex_sets[i] else 0.0,
                ch_sc[i].get(c, 0.0),
                min(1.0, knn_sc[i].get(c, 0.0)),
            ]
            p_map[c] = (vec, aid)
        feats[p] = p_map
    return unique_parts, feats, n0_ranked


def score_with_weights(
    unique_parts: list[str],
    feats: dict[str, dict[str, tuple[list[float], int]]],
    n0_ranked: dict[str, list[int]],
    w: tuple[float, ...],
) -> dict[str, list[int]]:
    if w == (1.0, 0.0, 0.0, 0.0, 0.0, 0.0):
        return n0_ranked
    out = {}
    w0, w1, w2, w3, w4, w5 = w
    for p in unique_parts:
        scored = []
        for c, (v, aid) in feats[p].items():
            sc = w0 * v[0] + w1 * v[1] + w2 * v[2] + w3 * v[3] + w4 * v[4] + w5 * v[5]
            scored.append((sc, aid, c))
        scored.sort(key=lambda x: (-x[0], x[2]))
        # Keep unique top-20 alias IDs
        aids = []
        seen = set()
        for _, aid, _ in scored:
            if aid not in seen:
                seen.add(aid)
                aids.append(aid)
            if len(aids) >= 20:
                break
        out[p] = aids
    return out


def coordinate_search_dev(
    dev_q: list[dict],
    unique_parts: list[str],
    feats: dict[str, dict[str, tuple[list[float], int]]],
    n0_ranked: dict[str, list[int]],
    concepts: list[list[str]],
    allow_knn: bool = True,
    use_biolord: bool = True,
) -> tuple[tuple[float, ...], dict]:
    """Coordinate descent on official DEV starting strictly from N0 zero-shot SapBERT (1,0,0,0,0,0)."""
    best_w = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    best_ev = evaluate_official_bioel(dev_q, n0_ranked, concepts)
    best_key = (best_ev["strict_acc1"], best_ev["lenient_acc1"], best_ev["strict_acc5"])

    grids = [
        [0.0, 0.4, 0.8, 1.0],
        [0.0, 0.5, 1.0, 1.5],
        [0.0, 0.3, 0.6, 0.9] if use_biolord else [0.0],
        [0.0, 0.15, 0.3, 0.6],
        [0.0, 0.15, 0.35],
        [0.0, 0.25, 0.5, 0.8] if allow_knn else [0.0],
    ]
    for _ in range(2):
        for dim, vals in enumerate(grids):
            for val in vals:
                cand_w = list(best_w)
                cand_w[dim] = val
                if sum(cand_w) <= 0:
                    continue
                rk = score_with_weights(unique_parts, feats, n0_ranked, tuple(cand_w))
                ev = evaluate_official_bioel(dev_q, rk, concepts)
                k = (ev["strict_acc1"], ev["lenient_acc1"], ev["strict_acc5"])
                if k > best_key:
                    best_key = k
                    best_w = cand_w
                    best_ev = ev
    return tuple(best_w), best_ev


def eval_suite(
    name: str,
    dict_bundle: dict,
    train_q: list[dict],
    dev_q: list[dict],
    test_q: list[dict],
    trdev_q: list[dict],
    sap_q_model: str,
    allow_knn: bool = True,
    use_biolord: bool = True,
) -> dict:
    t0 = time.time()
    concepts = dict_bundle["concepts"]
    if dev_q:
        dv_parts, dv_feats, dv_n0 = extract_query_features(dev_q, dict_bundle, sap_q_model, train_q, allow_knn=allow_knn, use_biolord=use_biolord)
        best_w, dev_ev = coordinate_search_dev(dev_q, dv_parts, dv_feats, dv_n0, concepts, allow_knn=allow_knn, use_biolord=use_biolord)
    else:
        best_w = (0.8, 1.0, 0.4 if use_biolord else 0.0, 0.3, 0.2, 0.4 if allow_knn else 0.0)
        dev_ev = {}

    te_parts, te_feats, te_n0 = extract_query_features(test_q, dict_bundle, sap_q_model, trdev_q, allow_knn=allow_knn, use_biolord=use_biolord)
    res_n0 = evaluate_official_bioel(test_q, te_n0, concepts)
    res_om = evaluate_official_bioel(test_q, score_with_weights(te_parts, te_feats, te_n0, best_w), concepts)
    res_om["n0_zs"] = res_n0
    res_om["weights"] = list(best_w)
    res_om["dev_best"] = dev_ev
    res_om["seconds"] = round(time.time() - t0, 1)
    print(
        f"[Track B {name}] n={res_om['n']} | N0_zs str@1={res_n0['strict_acc1']:.2f} len@1={res_n0['lenient_acc1']:.2f} "
        f"-> Omega str@1={res_om['strict_acc1']:.2f} len@1={res_om['lenient_acc1']:.2f} @5={res_om['strict_acc5']:.2f} "
        f"w={list(best_w)} ({res_om['seconds']}s)",
        flush=True,
    )
    return res_om


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-medmentions", action="store_true")
    args = ap.parse_args()

    data_dir, cache_dir = Path(args.data_dir), Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = {}

    # 1. BioSyn benchmarks: NCBI-Disease, BC5CDR-Disease, BC5CDR-Chemical
    for bname in ("ncbi-disease", "bc5cdr-disease", "bc5cdr-chemical"):
        bdir = data_dir / "bench" / bname
        if not (bdir / "test_dictionary.txt").exists():
            continue
        aliases, concepts = load_official_dict(bdir / "test_dictionary.txt")
        tr_q = load_official_queries(bdir / "processed_train")
        dv_q = load_official_queries(bdir / "processed_dev")
        te_q = load_official_queries(bdir / "processed_test")
        trdev_q = load_official_queries(bdir / "processed_traindev") if (bdir / "processed_traindev").exists() else (tr_q + dv_q)
        bundle = prepare_dict_cache(aliases, concepts, cache_prefix=cache_dir / f"tb_{bname}")
        q_dir = tune_query_encoder_official(tr_q, dv_q, aliases, concepts, "cambridgeltl/SapBERT-from-PubMedBERT-fulltext", cache_dir / f"tb_q_{bname}", d_vecs_np=bundle["d_sap"], epochs=4)
        results[bname] = eval_suite(bname, bundle, tr_q, dv_q, te_q, trdev_q, str(q_dir))

    # 2. COMETA (stratified_general, stratified_specific, zeroshot_general)
    co_dir = data_dir / "cometa"
    if (co_dir / "COMETA_id_sf_dictionary.txt").exists():
        aliases, concepts = load_official_dict(co_dir / "COMETA_id_sf_dictionary.txt")
        co_bundle = prepare_dict_cache(aliases, concepts, cache_prefix=cache_dir / "tb_cometa")
        for sp in ("stratified_general", "stratified_specific", "zeroshot_general"):
            sp_dir = co_dir / "splits" / sp
            if not (sp_dir / "test.csv").exists():
                continue
            tr_q = load_official_queries(sp_dir / "train.csv")
            dv_q = load_official_queries(sp_dir / "dev.csv")
            te_q = load_official_queries(sp_dir / "test.csv")
            q_dir = tune_query_encoder_official(tr_q, dv_q, aliases, concepts, "cambridgeltl/SapBERT-from-PubMedBERT-fulltext", cache_dir / f"tb_q_cometa_{sp}", d_vecs_np=co_bundle["d_sap"], epochs=4)
            # Train-only memory: COMETA dev covers nearly every test mention, so a dev memory turns test into lookup.
            results[f"cometa-{sp}"] = eval_suite(f"cometa-{sp}", co_bundle, tr_q, dv_q, te_q, tr_q, str(q_dir), allow_knn=("zeroshot" not in sp))

    # 3. AskAPatient 10-fold CV
    ap_dir = data_dir / "bench" / "askapatient"
    if (ap_dir / "AskAPatient.dict.txt").exists():
        aliases, concepts = load_official_dict(ap_dir / "AskAPatient.dict.txt")
        ap_bundle = prepare_dict_cache(aliases, concepts, cache_prefix=cache_dir / "tb_askapatient")
        fold_om, fold_n0 = [], []
        for f_idx in range(10):
            tr_q = load_askapatient_queries(ap_dir / f"AskAPatient.fold-{f_idx}.train.txt")
            dv_q = load_askapatient_queries(ap_dir / f"AskAPatient.fold-{f_idx}.validation.txt")
            te_q = load_askapatient_queries(ap_dir / f"AskAPatient.fold-{f_idx}.test.txt")
            q_dir = tune_query_encoder_official(tr_q, dv_q, aliases, concepts, "cambridgeltl/SapBERT-from-PubMedBERT-fulltext", cache_dir / f"tb_q_ap_f{f_idx}", d_vecs_np=ap_bundle["d_sap"], epochs=3)
            ev = eval_suite(f"askapatient-f{f_idx}", ap_bundle, tr_q, dv_q, te_q, tr_q, str(q_dir))  # train-only memory, as published
            fold_om.append(ev["strict_acc1"])
            fold_n0.append(ev["n0_zs"]["strict_acc1"])
        results["askapatient-10fold"] = {
            "n_folds": 10,
            "strict_acc1_mean": round(float(np.mean(fold_om)), 2),
            "strict_acc1_std": round(float(np.std(fold_om)), 2),
            "n0_zs_mean": round(float(np.mean(fold_n0)), 2),
            "folds": fold_om,
        }
        print(f"[Track B askapatient-10fold] N0_zs={np.mean(fold_n0):.2f} -> Omega={np.mean(fold_om):.2f} ± {np.std(fold_om):.2f}", flush=True)

    # 4. CDC FY2027 ICD-10-CM Index (strict Tabular-only dictionary, ZERO Index phrases)
    for sp in ("grouped", "unseen_code"):
        sp_dir = data_dir / "icd10cm" / "splits" / sp
        if not (sp_dir / "test.tsv").exists():
            continue
        aliases, concepts, tr_q, dv_q, te_q = load_cdc_icd_dict_and_splits(data_dir, split=sp)
        icd_bundle = prepare_dict_cache(aliases, concepts, cache_prefix=cache_dir / "tb_cdc_icd")
        q_dir = tune_query_encoder_official(tr_q, dv_q, aliases, concepts, "cambridgeltl/SapBERT-from-PubMedBERT-fulltext", cache_dir / f"tb_q_cdc_{sp}", d_vecs_np=icd_bundle["d_sap"], epochs=3)
        results[f"cdc-icd-index-{sp}"] = eval_suite(f"cdc-icd-index-{sp}", icd_bundle, tr_q, dv_q, te_q, tr_q + dv_q, str(q_dir), allow_knn=(sp != "unseen_code"))

    # 5. MedMentions ST21pv (strictly frozen UMLS 2017AA ENG ST21pv dictionary)
    if not args.skip_medmentions and (data_dir / "medmentions" / "st21pv.txt.gz").exists():
        aliases, concepts = load_umls2017_st21pv_dict(data_dir)
        tr_q, dv_q, te_q = load_medmentions_st21pv(data_dir)
        mm_bundle = prepare_dict_cache(aliases, concepts, biolord_model=None, cache_prefix=cache_dir / "tb_mm_st21pv")
        q_dir = tune_query_encoder_official(tr_q, dv_q, aliases, concepts, "cambridgeltl/SapBERT-from-PubMedBERT-fulltext", cache_dir / "tb_q_mm_st21pv", d_vecs_np=mm_bundle["d_sap"], epochs=2, max_train_items=30000)
        results["medmentions-st21pv"] = eval_suite("medmentions-st21pv", mm_bundle, tr_q, dv_q, te_q, tr_q + dv_q, str(q_dir), allow_knn=True, use_biolord=False)

    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved Track B results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
