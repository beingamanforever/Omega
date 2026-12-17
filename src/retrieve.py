"""Out-of-core 5-channel hybrid candidate retrieval (Exact/Code + BM25s + Char-TFIDF + SapBERT + BioLORD + Group-OOF kNN)
with specificity-conflict guard, semantic-tag diversity quota, and 1-hop ontology expansion.
"""
import collections
import json
import re
from pathlib import Path

import bm25s
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoTokenizer

from src.data_loaders import norm_code, parse_code_set
from src.preprocess import build_mention_views, extract_slots


def norm_key(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(s or "").lower()))


def load_encoder(model_name_or_path: str, device: str = "cuda"):
    tok = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModel.from_pretrained(model_name_or_path).to(device).eval()
    return tok, model


@torch.inference_mode()
def encode_texts(
    texts: list[str],
    tok,
    model,
    device: str = "cuda",
    max_length: int = 32,
    batch_size: int = 512,
    pooling: str = "cls",
    out_memmap: Path | None = None,
) -> np.ndarray:
    """Encode texts in deterministic batches, returning L2-normalized float16 array (or memmap on disk)."""
    n = len(texts)
    dim = model.config.hidden_size
    if out_memmap is not None:
        out_memmap.parent.mkdir(parents=True, exist_ok=True)
        arr = np.lib.format.open_memmap(str(out_memmap), mode="w+", dtype=np.float16, shape=(n, dim))
    else:
        arr = np.empty((n, dim), dtype=np.float16)

    for i in range(0, n, batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device == "cuda" else torch.no_grad():
            out = model(**enc)
            if pooling == "mean":
                mask = enc["attention_mask"].unsqueeze(-1).float()
                emb = (out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            else:
                emb = out.last_hidden_state[:, 0].float()
            emb = F.normalize(emb, dim=-1)
        arr[i : i + len(batch)] = emb.cpu().numpy().astype(np.float16)
    if out_memmap is not None:
        arr.flush()
    return arr


@torch.inference_mode()
def dense_topk_concepts(
    query_vecs: np.ndarray,
    dict_vecs: np.ndarray,
    alias_concepts: list[list[str]],
    top_k: int = 100,
    chunk_size: int = 250_000,
    query_chunk: int = 256,
    device: str = "cuda",
) -> tuple[list[list[str]], list[dict[str, float]]]:
    """Exact chunked GPU matmul over FP16 dictionary memmap; aggregates max score per concept."""
    n_q = len(query_vecs)
    n_d = len(dict_vecs)
    cand_codes: list[list[str]] = [[] for _ in range(n_q)]
    cand_scores: list[dict[str, float]] = [{} for _ in range(n_q)]
    alias_top_k = min(max(top_k * 3, 200), n_d)

    for qs in range(0, n_q, query_chunk):
        qe = min(n_q, qs + query_chunk)
        q_t = torch.from_numpy(np.asarray(query_vecs[qs:qe])).to(device=device, dtype=torch.float16)
        best_vals = None
        best_idx = None
        for ds in range(0, n_d, chunk_size):
            de = min(n_d, ds + chunk_size)
            d_t = torch.from_numpy(np.asarray(dict_vecs[ds:de])).to(device=device, dtype=torch.float16)
            sims = q_t @ d_t.T  # (qb, chunk)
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
            c_best: dict[str, float] = {}
            for idx_a, sc in zip(i_np[b], v_np[b]):
                for c in alias_concepts[int(idx_a)]:
                    if c not in c_best or sc > c_best[c]:
                        c_best[c] = float(sc)
            ordered = sorted(c_best.items(), key=lambda x: (-x[1], x[0]))[:top_k]
            cand_codes[qi] = [c for c, _ in ordered]
            cand_scores[qi] = dict(ordered)
    return cand_codes, cand_scores


def build_bm25_and_char(aliases: list[str]):
    """Build fast vectorized bm25s index + sparse char 3-4 gram TF-IDF matrix."""
    tokenized = bm25s.tokenize([norm_key(a) for a in aliases], stopwords=None, show_progress=False)
    bm = bm25s.BM25()
    bm.index(tokenized, show_progress=False)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), dtype=np.float32, min_df=2)
    char_mat = char_vec.fit_transform([a.lower() for a in aliases])
    return bm, char_vec, char_mat


def lexical_topk(
    queries: list[str],
    bm,
    char_vec: TfidfVectorizer,
    char_mat,
    alias_concepts: list[list[str]],
    top_k: int = 100,
    bs: int = 64,
) -> tuple[list[list[str]], list[list[str]]]:
    """Return (bm25_concepts, char_concepts) per query."""
    n = len(queries)
    q_tok = bm25s.tokenize([norm_key(q) for q in queries], stopwords=None, show_progress=False)
    k_bm = min(top_k * 2, len(alias_concepts))
    bm_res, bm_sc = bm.retrieve(q_tok, k=k_bm, show_progress=False)
    bm_out: list[list[str]] = []
    for i in range(n):
        seen = []
        seen_set = set()
        for idx_a, sc in zip(bm_res[i], bm_sc[i]):
            if sc <= 0:
                continue
            for c in alias_concepts[int(idx_a)]:
                if c not in seen_set:
                    seen_set.add(c)
                    seen.append(c)
            if len(seen) >= top_k:
                break
        bm_out.append(seen[:top_k])

    q_ch = char_vec.transform([q.lower() for q in queries])
    ch_out: list[list[str]] = []
    k_ch = min(top_k * 2, char_mat.shape[0] - 1)
    for s in range(0, n, bs):
        sims = (q_ch[s : s + bs] @ char_mat.T).toarray()
        top_idx = np.argpartition(-sims, k_ch, axis=1)[:, :k_ch]
        for row_s, row_i in zip(sims, top_idx):
            order = row_i[np.argsort(-row_s[row_i])]
            seen = []
            seen_set = set()
            for idx_a in order:
                if row_s[idx_a] <= 0:
                    continue
                for c in alias_concepts[int(idx_a)]:
                    if c not in seen_set:
                        seen_set.add(c)
                        seen.append(c)
                if len(seen) >= top_k:
                    break
            ch_out.append(seen[:top_k])
    return bm_out, ch_out


def knn_memory_scores(
    q_vecs: np.ndarray,
    q_mentions: list[str],
    q_clusters: list[str],
    train_vecs: np.ndarray,
    train_rows: list[dict],
    k: int = 20,
    tau: float = 0.07,
) -> tuple[list[dict[str, float]], list[float]]:
    """Chunk-grouped Leave-One-Group-Out kNN over training mentions WITH specificity-conflict guard."""
    if len(train_rows) == 0:
        return [{} for _ in q_mentions], [0.0 for _ in q_mentions]

    q_t = torch.from_numpy(np.asarray(q_vecs, dtype=np.float32))
    tr_t = torch.from_numpy(np.asarray(train_vecs, dtype=np.float32))
    sims = q_t @ tr_t.T  # (n_q, n_tr)
    tr_clusters = [r["cluster"] for r in train_rows]
    tr_golds = [r["gold"] for r in train_rows]
    tr_slots = [extract_slots(r["mention"], "") for r in train_rows]

    out_scores: list[dict[str, float]] = []
    max_sims: list[float] = []
    top_m = min(k * 4, len(train_rows))
    vals, idxs = torch.topk(sims, k=top_m, dim=1)

    for i in range(len(q_mentions)):
        q_cl = q_clusters[i]
        q_sl = extract_slots(q_mentions[i], "")
        kept = []
        for idx_tr, sc in zip(idxs[i].tolist(), vals[i].tolist()):
            if tr_clusters[idx_tr] == q_cl:
                continue  # Strict chunk-grouped exclusion
            # Specificity-conflict guard: if query has modifier absent or different in train mention, penalize/skip
            tsl = tr_slots[idx_tr]
            conflict = False
            for sk in ("laterality", "acuity", "severity", "stage", "diabetes_type"):
                if sk in q_sl and q_sl[sk] != tsl.get(sk):
                    conflict = True
                    break
            if conflict:
                continue
            kept.append((tr_golds[idx_tr], sc))
            if len(kept) >= k:
                break
        if not kept:
            out_scores.append({})
            max_sims.append(0.0)
            continue
        m_sim = max(sc for _, sc in kept)
        max_sims.append(float(m_sim))
        exps = np.exp((np.array([sc for _, sc in kept]) - m_sim) / tau)
        exps /= exps.sum()
        vote: dict[str, float] = collections.defaultdict(float)
        for (g, _), w in zip(kept, exps):
            vote[g] += float(w)
        out_scores.append(dict(vote))
    return out_scores, max_sims


def rrf_fuse(rankings: list[list[str]], weights: list[float] | None = None, k: int = 60) -> list[str]:
    scores: dict[str, float] = collections.defaultdict(float)
    ws = weights or [1.0] * len(rankings)
    for r, w in zip(rankings, ws):
        for idx, c in enumerate(r):
            scores[c] += w / (k + idx + 1)
    return sorted(scores, key=lambda c: (-scores[c], c))
