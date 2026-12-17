"""Leak-free evaluation suite: lenient + strict Acc@k, 95% cluster bootstrap CIs, unseen/rare/common slices,
AURC / Precision@Coverage, and automated Error Autopsy.
"""
from collections import Counter

import numpy as np

from src.data_loaders import parse_code_set


def bootstrap_ci(hits: np.ndarray, clusters: list[str], n_boot: int = 1000, seed: int = 13) -> tuple[float, float]:
    """95% percentile bootstrap CI resampling whole document/chunk clusters."""
    hits = np.asarray(hits, dtype=float)
    if len(hits) == 0:
        return 0.0, 0.0
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(clusters):
        groups.setdefault(c, []).append(i)
    grp_vals = [hits[idx] for idx in groups.values()]
    m = len(grp_vals)
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        pick = rng.integers(0, m, size=m)
        sample = np.concatenate([grp_vals[i] for i in pick])
        stats[b] = sample.mean()
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def evaluate_predictions(
    rows: list[dict],
    ranked_codes: list[list[str]],
    train_codes: set[str] | None = None,
    train_code_counts: Counter | None = None,
    confidences: list[float] | None = None,
    ks: tuple[int, ...] = (1, 5, 7, 10, 32, 64),
) -> dict:
    """Evaluate ranked code predictions (strict exact-code match) with unseen/rare/common & risk-coverage."""
    n = len(rows)
    hits_by_k = {k: np.zeros(n, dtype=float) for k in ks}
    clusters = [r.get("cluster", str(i)) for i, r in enumerate(rows)]
    unseen_mask = np.zeros(n, dtype=bool)
    rare_mask = np.zeros(n, dtype=bool)
    common_mask = np.zeros(n, dtype=bool)

    for i, (r, preds) in enumerate(zip(rows, ranked_codes)):
        gold_set = parse_code_set(r["gold"])
        for k in ks:
            top_k = preds[:k]
            hits_by_k[k][i] = float(any(bool(parse_code_set(c) & gold_set) for c in top_k))
        if train_codes is not None:
            is_seen = bool(gold_set & train_codes)
            if not is_seen:
                unseen_mask[i] = True
            elif train_code_counts:
                cnt = max(train_code_counts[g] for g in gold_set)
                if cnt <= 5:
                    rare_mask[i] = True
                else:
                    common_mask[i] = True

    lo1, hi1 = bootstrap_ci(hits_by_k[1], clusters)
    out = {
        "n": n,
        "acc@1": float(hits_by_k[1].mean()) if n else 0.0,
        "acc@1_ci95": [round(lo1, 4), round(hi1, 4)],
    }
    for k in ks:
        if k != 1:
            out[f"recall@{k}"] = float(hits_by_k[k].mean()) if n else 0.0

    if train_codes is not None:
        for name, m in [("unseen", unseen_mask), ("rare", rare_mask), ("common", common_mask)]:
            if m.any():
                out[f"{name}_n"] = int(m.sum())
                out[f"{name}_acc@1"] = float(hits_by_k[1][m].mean())
                if 64 in hits_by_k:
                    out[f"{name}_recall@64"] = float(hits_by_k[64][m].mean())

    if confidences is not None and n > 0:
        conf = np.asarray(confidences, dtype=float)
        order = np.argsort(-conf)
        sorted_hits = hits_by_k[1][order]
        cov_table = {}
        for cov in (1.0, 0.9, 0.8, 0.6, 0.5, 0.45):
            keep = max(1, int(round(cov * n)))
            cov_table[f"{int(cov*100)}%"] = round(float(sorted_hits[:keep].mean()), 4)
        # AURC (Area Under Risk-Coverage Curve, lower is better)
        risks = 1.0 - np.cumsum(sorted_hits) / np.arange(1, n + 1)
        out["precision_at_coverage"] = cov_table
        out["aurc"] = round(float(risks.mean()), 4)
    return out


def evaluate_official_bioel(
    queries: list[dict],
    ranked_name_ids: dict[str, list[int]],
    concepts: list[list[str]],
) -> dict:
    """Official BioSyn/SapBERT lenient & strict Acc@1 / Acc@5 scoring (handles composite mentions)."""
    res = {"lenient_at1": 0, "lenient_at5": 0, "strict_at1": 0, "strict_at5": 0, "n": len(queries)}
    for q in queries:
        g = parse_code_set(q["gold"])
        ok_l1 = ok_l5 = ok_s1 = ok_s5 = True
        for part in q["parts"]:
            ids = ranked_name_ids[part]
            name_codes = [set().union(*(parse_code_set(c) for c in concepts[idx])) for idx in ids[:5]]
            top_concepts = list(dict.fromkeys(c for idx in ids[:20] for c in concepts[idx]))[:5]
            l_hits = [bool(cs & g) for cs in name_codes]
            s_hits = [bool(parse_code_set(c) & g) for c in top_concepts]
            ok_l1 &= bool(l_hits and l_hits[0])
            ok_l5 &= any(l_hits)
            ok_s1 &= bool(s_hits and s_hits[0])
            ok_s5 &= any(s_hits)
        res["lenient_at1"] += int(ok_l1)
        res["lenient_at5"] += int(ok_l5)
        res["strict_at1"] += int(ok_s1)
        res["strict_at5"] += int(ok_s5)
    n = max(1, res["n"])
    return {
        "n": res["n"],
        "lenient_acc1": round(100.0 * res["lenient_at1"] / n, 2),
        "lenient_acc5": round(100.0 * res["lenient_at5"] / n, 2),
        "strict_acc1": round(100.0 * res["strict_at1"] / n, 2),
        "strict_acc5": round(100.0 * res["strict_at5"] / n, 2),
    }


def error_autopsy(
    rows: list[dict],
    pools: list[list[str]],
    preds: list[str],
    ont,
    system: str,
) -> dict:
    """Bucket every top-1 error into retrieval_miss, wrong_specificity, same_tag_near, diff_top_level, or wrong_pick."""
    counts = Counter()
    for r, pool, pred in zip(rows, pools, preds):
        gold = r["gold"]
        if pred == gold:
            counts["correct"] += 1
            continue
        if gold not in pool:
            counts["retrieval_miss"] += 1
            continue
        counts["selection_error"] += 1
        g_parents = set(ont.parents(gold))
        p_parents = set(ont.parents(pred))
        if gold in p_parents or pred in g_parents:
            counts["wrong_specificity_parent_child"] += 1
        elif g_parents & p_parents:
            counts["sibling_confusion"] += 1
        elif system == "SNOMEDCT_US":
            gi, pi = ont.get_concept(gold), ont.get_concept(pred)
            if gi and pi and gi.get("semantic_tag") == pi.get("semantic_tag"):
                counts["same_semantic_tag_other"] += 1
            else:
                counts["wrong_semantic_tag"] += 1
        else:
            if gold[:3] == pred[:3]:
                counts["same_3char_category"] += 1
            else:
                counts["diff_3char_category"] += 1
    return dict(counts)
