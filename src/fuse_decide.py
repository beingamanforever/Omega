"""Stage 4: Cross-Fitted OOF Meta-Fusion (LightGBM + L2-Logistic) with Unseen-Code kNN Dropout,
Asymmetric NLM SNOMED<->ICD-10-CM Coupling, Billable/Specificity Policy, and Calibrated Abstention.
"""
import argparse
import collections
import itertools
import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loaders import load_hackathon_rows, parse_code_set
from src.evaluate import error_autopsy, evaluate_predictions
from src.ontology import OntologyDB
from src.postprocess import assemble_coder_list, extract_post_features, fit_saps_conformal, saps_set_size, scores_to_probs
from src.preprocess import anchor_context_spans, clean_text, detect_section, extract_slots
from src.retrieve import norm_key


def zscore_map(scs_map: dict[str, float]) -> dict[str, float]:
    if not scs_map:
        return {}
    vals = np.fromiter(scs_map.values(), dtype=np.float32)
    sd = float(vals.std())
    mu = float(vals.mean())
    if sd < 1e-6:
        return {k: 0.0 for k in scs_map}
    return {k: float((v - mu) / sd) for k, v in scs_map.items()}


def build_feature_matrix(
    pools: list[dict],
    rerank_06: list[dict] | None,
    rerank_4b: list[dict] | None,
    selector: list[dict] | None,
    ont: OntologyDB,
    system: str,
    train_mem: dict[str, collections.Counter],
    other_top5: list[list[tuple[str, float]]] | None = None,
    sn_ont: OntologyDB | None = None,
    cooc_map: dict[tuple[str, str], float] | None = None,
    sc_tag_prior: dict[str, dict[str, float]] | None = None,
    sec_tag_prior: dict[str, dict[str, float]] | None = None,
    tag_prior: dict[str, float] | None = None,
):
    """Build per-(query, candidate) feature matrix + gold labels + group indices."""
    X_rows, y_rows, grp_rows, cand_lists = [], [], [], []
    for qi, r in enumerate(pools):
        cands = r["cands"]
        cand_lists.append(cands)
        post_feats = extract_post_features(
            r,
            cands,
            ont,
            system,
            sc_tag_prior=sc_tag_prior,
            sec_tag_prior=sec_tag_prior,
            tag_prior=tag_prior,
        )
        n_c = len(cands)
        m_low = norm_key(r["mention"])
        m_words = set(m_low.split())
        mem_cnts = train_mem.get(m_low, {})
        mem_tot = sum(mem_cnts.values())
        mem_unanimous = float(len(mem_cnts) == 1 and mem_tot >= 2)

        rr06_map = {c: s for c, s in zip(cands, rerank_06[qi]["rr_scores"])} if rerank_06 and rerank_06[qi]["rr_scores"] else {}
        rr4b_map = {c: s for c, s in zip(cands, rerank_4b[qi]["rr_scores"])} if rerank_4b and rerank_4b[qi]["rr_scores"] else {}
        rr06_z = zscore_map(rr06_map)
        rr4b_z = zscore_map(rr4b_map)
        sel_map = {c: p for c, p in zip(selector[qi]["cands"], selector[qi]["probs"])} if selector and selector[qi]["probs"] else {}

        rr06_max = max(rr06_map.values()) if rr06_map else 0.0
        rr4b_max = max(rr4b_map.values()) if rr4b_map else 0.0
        sel_max = max(sel_map.values()) if sel_map else 0.0

        tag_probs = r.get("tag_probs") or {}
        top_tag = max(tag_probs, key=tag_probs.get) if tag_probs else ""
        sc_priors = (sc_tag_prior or {}).get(r.get("subconcept", ""), {})
        q_slots = r.get("slots") or {}
        explicit_set = set(r.get("explicit_codes", []))
        ranks = r["ranks"]
        o_hits = other_top5[qi] if other_top5 else []

        for ci, c in enumerate(cands):
            info = ont.get_concept(c) or {}
            pname = info.get("pref_name", "")
            c_words = set(norm_key(pname).split())
            jaccard = len(m_words & c_words) / max(1, len(m_words | c_words))
            exact_lex = float(m_low == norm_key(pname))

            # Retrieval channel reciprocal ranks
            ch_feats = []
            for ch in ("exact", "sap", "bio", "bm25", "char", "knn"):
                rk = ranks.get(ch, [-1] * n_c)[ci]
                ch_feats.append(1.0 / (1.0 + rk) if rk >= 0 else 0.0)

            sap_s = r["sap_scores"][ci] if ci < len(r["sap_scores"]) else 0.0
            bio_s = r["bio_scores"][ci] if ci < len(r["bio_scores"]) else 0.0
            knn_s = r["knn_scores"][ci] if ci < len(r["knn_scores"]) else 0.0
            mem_share = mem_cnts.get(c, 0) / mem_tot if mem_tot > 0 else 0.0

            rr06_s = rr06_map.get(c, np.nan)
            rr06_gap = (rr06_s - rr06_max) if not np.isnan(rr06_s) else np.nan
            rr4b_s = rr4b_map.get(c, np.nan)
            rr4b_gap = (rr4b_s - rr4b_max) if not np.isnan(rr4b_s) else np.nan
            z_vals = [m[c] for m in (rr06_z, rr4b_z) if c in m]
            rr_z_avg = float(sum(z_vals) / len(z_vals)) if z_vals else np.nan
            sel_p = sel_map.get(c, 0.0)
            sel_gap = sel_p - sel_max

            # Ontology & clinical slot compatibility features
            c_slots = extract_slots(pname)
            slot_match = sum(1.0 for k in ("laterality", "acuity", "severity", "stage") if k in q_slots and q_slots[k] == c_slots.get(k))
            slot_conflict = sum(1.0 for k in ("laterality", "acuity", "severity", "stage") if k in q_slots and k in c_slots and q_slots[k] != c_slots[k])
            is_unspec = float("unspecified" in pname.lower())
            is_bill = float(info.get("is_billable", 1))
            exp_match = float(c in explicit_set)
            sem_tag = info.get("semantic_tag", "")
            tag_prob = tag_probs.get(sem_tag, 0.0) if system == "SNOMEDCT_US" else 1.0
            sc_prior = sc_priors.get(sem_tag, 0.0) if system == "SNOMEDCT_US" else 1.0
            is_top1_tag = float(bool(top_tag and sem_tag == top_tag)) if system == "SNOMEDCT_US" else 1.0

            # Asymmetric NLM SNOMED<->ICD coupling + co-occurrence
            nlm_score = 0.0
            cooc_score = 0.0
            if o_hits and sn_ont is not None:
                if system == "SNOMEDCT_US":
                    targets = dict(sn_ont.nlm_icd_targets(c))
                    for oc, om in o_hits:
                        if oc in targets:
                            nlm_score = max(nlm_score, (1.0 if targets[oc] else 0.6) * om)
                        if cooc_map:
                            cooc_score = max(cooc_score, cooc_map.get((oc, c), 0.0) * om)
                else:
                    for oc, om in o_hits:
                        targets = dict(sn_ont.nlm_icd_targets(oc))
                        if c in targets:
                            nlm_score = max(nlm_score, (1.0 if targets[c] else 0.6) * om)
                        if cooc_map:
                            cooc_score = max(cooc_score, cooc_map.get((c, oc), 0.0) * om)

            feat = ch_feats + [
                1.0 / (1.0 + ci),
                sap_s,
                bio_s,
                knn_s,
                r.get("knn_max_sim", 0.0),
                mem_share,
                np.log1p(mem_tot),
                mem_unanimous,
                exact_lex,
                jaccard,
                rr06_s,
                rr06_gap,
                rr4b_s,
                rr4b_gap,
                sel_p,
                sel_gap,
                slot_match,
                slot_conflict,
                is_unspec,
                is_bill,
                exp_match,
                tag_prob,
                nlm_score,
                cooc_score,
                sc_prior,
                is_top1_tag,
                rr_z_avg,
            ] + post_feats[ci]
            X_rows.append(feat)
            y_rows.append(int(c == r["gold"]))
            grp_rows.append(qi)

    return np.asarray(X_rows, dtype=np.float32), np.asarray(y_rows, dtype=np.int32), np.asarray(grp_rows, dtype=np.int32), cand_lists


def fit_stacker(X: np.ndarray, y: np.ndarray, grp: np.ndarray, seed: int = 13):
    """Fit LightGBM classifier + L2-Logistic + LGBMRanker@10 with 50% kNN dropout augmentation."""
    MEM_IDX = [5, 9, 10, 11, 12, 13]
    X_drop = X.copy()
    X_drop[:, MEM_IDX] = 0.0
    X_aug = np.vstack([X, X_drop])
    y_aug = np.concatenate([y, y])

    clf = lgb.LGBMClassifier(
        n_estimators=220,
        learning_rate=0.04,
        num_leaves=23,
        min_child_samples=30,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    clf.fit(X_aug, y_aug)
    lr = make_pipeline(
        SimpleImputer(strategy="constant", fill_value=0.0),
        StandardScaler(),
        LogisticRegression(C=0.25, max_iter=500, random_state=seed),
    )
    lr.fit(X_aug, y_aug)

    grp_counts = [sum(1 for _ in g) for _, g in itertools.groupby(grp)]
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        lambdarank_truncation_level=10,
        n_estimators=220,
        learning_rate=0.04,
        num_leaves=23,
        min_child_samples=30,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    ranker.fit(X_aug, y_aug, group=grp_counts + grp_counts)
    return (clf, lr, ranker)


def predict_stacker(
    model_bundle,
    X: np.ndarray,
    lr_weight: float = 0.25,
    grp: np.ndarray | None = None,
    rank_weight: float = 0.0,
) -> np.ndarray:
    if isinstance(model_bundle, tuple):
        clf = model_bundle[0]
        lr = model_bundle[1]
        ranker = model_bundle[2] if len(model_bundle) > 2 else None
        base = (1.0 - lr_weight) * clf.predict_proba(X)[:, 1] + lr_weight * lr.predict_proba(X)[:, 1]
        if ranker is None or rank_weight <= 0.0:
            return base
        r_raw = ranker.predict(X)
        # Blend per-query min-max normalized ranker score [0,1] into base probabilities
        r_norm = np.zeros_like(base)
        g_arr = np.zeros(len(X), dtype=np.int32) if grp is None else grp
        start = 0
        for _, g in itertools.groupby(g_arr):
            ln = sum(1 for _ in g)
            sl = slice(start, start + ln)
            seg = r_raw[sl]
            lo, hi = float(seg.min()), float(seg.max())
            r_norm[sl] = (seg - lo) / max(hi - lo, 1e-6)
            start += ln
        return (1.0 - rank_weight) * base + rank_weight * r_norm
    return model_bundle.predict_proba(X)[:, 1]


def build_cooc_map(data_dir: Path) -> dict[tuple[str, str], float]:
    """Learn empirical ICD10CM <-> SNOMEDCT_US chunk co-occurrence strictly from TRAIN rows."""
    icd_tr = load_hackathon_rows(data_dir, "ICD10CM", "train")
    sn_tr = load_hackathon_rows(data_dir, "SNOMEDCT_US", "train")
    by_cl_icd = collections.defaultdict(list)
    by_cl_sn = collections.defaultdict(list)
    for r in icd_tr:
        by_cl_icd[r["cluster"]].append((norm_key(r["mention"]), r["gold"]))
    for r in sn_tr:
        by_cl_sn[r["cluster"]].append((norm_key(r["mention"]), r["gold"]))
    pair_cnt = collections.Counter()
    icd_cnt = collections.Counter()
    sn_cnt = collections.Counter()
    for cl, i_list in by_cl_icd.items():
        s_list = by_cl_sn.get(cl, [])
        if not s_list:
            continue
        for m_i, ic in i_list:
            icd_cnt[ic] += 1
        for m_s, sc in s_list:
            sn_cnt[sc] += 1
        for m_i, ic in i_list:
            for m_s, sc in s_list:
                pair_cnt[(ic, sc)] += 2.0 if m_i == m_s else 1.0
    out = {}
    for (ic, sc), cnt in pair_cnt.items():
        if cnt >= 2.0:
            denom = max(1.0, icd_cnt[ic] + sn_cnt[sc])
            out[(ic, sc)] = min(1.0, float(cnt) / denom)
    return out


def build_other_top5(rows: list[dict], other_preds: list[dict] | None) -> list[list[tuple[str, float]]]:
    if not other_preds:
        return [[] for _ in rows]
    by_span: dict[tuple[str, str], list[tuple[str, float]]] = {}
    by_cl: dict[str, dict[str, float]] = collections.defaultdict(dict)
    for p in other_preds:
        top5 = [(c, float(pr)) for c, pr in p.get("top5", [])]
        by_span[(p["cluster"], norm_key(p["mention"]))] = top5
        cl_map = by_cl[p["cluster"]]
        for c, pr in top5:
            cl_map[c] = max(cl_map.get(c, 0.0), pr * 0.5)
    out = []
    for r in rows:
        merged = dict(by_cl.get(r["cluster"], {}))
        for c, pr in by_span.get((r["cluster"], norm_key(r["mention"])), []):
            merged[c] = max(merged.get(c, 0.0), pr)
        hits = sorted(merged.items(), key=lambda x: -x[1])[:8]
        out.append(hits)
    return out


def save_combined_summary(out_dir: Path, split: str) -> None:
    p_icd_ev = out_dir / f"{split}_eval_ICD10CM.json"
    p_sn_ev = out_dir / f"{split}_eval_SNOMEDCT_US.json"
    p_icd_pr = out_dir / f"{split}_preds_ICD10CM.jsonl"
    p_sn_pr = out_dir / f"{split}_preds_SNOMEDCT_US.jsonl"
    if not (p_icd_ev.exists() and p_sn_ev.exists() and p_icd_pr.exists() and p_sn_pr.exists()):
        return
    e_i = json.loads(p_icd_ev.read_text())
    e_s = json.loads(p_sn_ev.read_text())
    i_preds = [json.loads(l) for l in open(p_icd_pr, encoding="utf-8")]
    s_preds = [json.loads(l) for l in open(p_sn_pr, encoding="utf-8")]
    by_cl_icd = collections.defaultdict(list)
    by_cl_sn = collections.defaultdict(list)
    for r in i_preds:
        by_cl_icd[(r["cluster"], norm_key(r["mention"]))].append(r)
    for r in s_preds:
        by_cl_sn[(r["cluster"], norm_key(r["mention"]))].append(r)
    shared_n = both_ok = 0
    for k, ilist in by_cl_icd.items():
        slist = by_cl_sn.get(k, [])
        if ilist and slist:
            shared_n += 1
            i_ok = any(r["top5"] and r["top5"][0][0] == r["gold"] for r in ilist)
            s_ok = any(r["top5"] and r["top5"][0][0] == r["gold"] for r in slist)
            both_ok += int(i_ok and s_ok)
    n_i, n_s = e_i["n"], e_s["n"]
    summary = {
        "split": split,
        "icd_n": n_i,
        "icd_acc1": round(e_i["acc@1"], 4),
        "icd_unseen_acc1": round(e_i.get("unseen_acc@1", 0.0), 4),
        "snomed_n": n_s,
        "snomed_all_acc1": round(e_s["acc@1"], 4),
        "snomed_diag_acc1": round(e_s.get("diag_acc@1", 0.0), 4),
        "snomed_unseen_acc1": round(e_s.get("unseen_acc@1", 0.0), 4),
        "micro_headline": round((n_i * e_i["acc@1"] + n_s * e_s["acc@1"]) / max(1, n_i + n_s), 4),
        "macro_headline": round(0.5 * (e_i["acc@1"] + e_s["acc@1"]), 4),
        "shared_span_n": shared_n,
        "both_correct": round(both_ok / max(1, shared_n), 4) if shared_n else 0.0,
    }
    (out_dir / f"combined_eval_{split}.json").write_text(json.dumps(summary, indent=2))
    print(f"[Combined {split.upper()}] {summary}", flush=True)


def postprocess_rank(
    cands: list[str],
    probs: np.ndarray,
    ont: OntologyDB,
    system: str,
    legacy_headers: set[str],
    mention_slots: dict[str, str],
) -> tuple[list[str], float, list[tuple[str, float]]]:
    """Legal billable code enforcement + supported specificity post-processing."""
    if len(cands) == 0:
        return [], 0.0, []
    exps = np.exp(probs - probs.max())
    norm_p = exps / max(float(exps.sum()), 1e-12)
    prob_by_code = {c: float(p) for c, p in zip(cands, norm_p)}

    order = np.argsort(-probs)
    ranked = [cands[i] for i in order]
    if system == "ICD10CM" and ranked:
        best = ranked[0]
        info = ont.get_concept(best) or {}
        if not info.get("is_billable", 1) and best not in legacy_headers:
            unspec = info.get("unspec_child", "")
            kids = set(ont.children(best, limit=32))
            kid_cands = [c for c in ranked if c in kids]
            if kid_cands and any(k in mention_slots for k in ("laterality", "stage", "acuity")):
                best = kid_cands[0]
            elif unspec:
                best = unspec
            if best in ranked:
                ranked.remove(best)
            ranked.insert(0, best)
    p_norm = prob_by_code.get(ranked[0], float(norm_p[order[0]]))
    top5 = [(c, round(prob_by_code.get(c, p_norm * 0.5), 5)) for c in ranked[:5]]
    return ranked, p_norm, top5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--db-dir", required=True)
    ap.add_argument("--system", required=True, choices=["ICD10CM", "SNOMEDCT_US"])
    ap.add_argument("--dev-pools", required=True)
    ap.add_argument("--dev-rr06")
    ap.add_argument("--dev-rr4b")
    ap.add_argument("--dev-sel")
    ap.add_argument("--other-dev-preds")
    ap.add_argument("--test-pools")
    ap.add_argument("--test-rr06")
    ap.add_argument("--test-rr4b")
    ap.add_argument("--test-sel")
    ap.add_argument("--other-test-preds")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    data_dir, db_dir, out_dir = Path(args.data_dir), Path(args.db_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ont = OntologyDB(db_dir / ("icd10cm.sqlite" if args.system == "ICD10CM" else "snomed.sqlite"), args.system)
    sn_ont = OntologyDB(db_dir / "snomed.sqlite", "SNOMEDCT_US") if (db_dir / "snomed.sqlite").exists() else None

    tr_rows = load_hackathon_rows(data_dir, args.system, "train")
    tr_codes = {r["gold"] for r in tr_rows}
    tr_counts = collections.Counter(r["gold"] for r in tr_rows)
    train_mem = collections.defaultdict(collections.Counter)
    legacy_headers = set()
    sc_tag_counts = collections.defaultdict(collections.Counter)
    sec_tag_counts = collections.defaultdict(collections.Counter)
    tag_counts = collections.Counter()
    for r in tr_rows:
        train_mem[norm_key(r["mention"])][r["gold"]] += 1
        info = ont.get_concept(r["gold"])
        if args.system == "ICD10CM":
            if info and not info.get("is_billable", 1):
                legacy_headers.add(r["gold"])
        elif info and info.get("semantic_tag"):
            tg = info["semantic_tag"]
            tag_counts[tg] += 1
            if r.get("subconcept"):
                sc_tag_counts[r["subconcept"]][tg] += 1
            _, _, ms, _ = anchor_context_spans(r["mention"], r.get("context", ""), window=120)
            sec = detect_section(clean_text(r.get("context", "")), ms)
            sec_tag_counts[sec][tg] += 1
    sc_tag_prior = {
        sc: {t: cnt / max(1, sum(cnts.values())) for t, cnt in cnts.items()} for sc, cnts in sc_tag_counts.items()
    }
    sec_tag_prior = {
        sec: {t: cnt / max(1, sum(cnts.values())) for t, cnt in cnts.items()} for sec, cnts in sec_tag_counts.items()
    }
    tot_tags = max(1, sum(tag_counts.values()))
    tag_prior = {t: cnt / tot_tags for t, cnt in tag_counts.items()}
    cooc_map = build_cooc_map(data_dir)

    def _channels_top1(row: dict) -> list[str]:
        ranks_d = row.get("ranks") or {}
        c_list = row.get("cands") or []
        hits = []
        for ch in ("exact", "sap", "bio", "knn"):
            for c, rk in zip(c_list, ranks_d.get(ch, [])):
                if rk == 0 and c not in hits:
                    hits.append(c)
        return hits

    def load_jsonl(p):
        return [json.loads(line) for line in open(p, encoding="utf-8")] if p and Path(p).exists() else None

    dv_pools = load_jsonl(args.dev_pools)
    dv_rr06 = load_jsonl(args.dev_rr06)
    dv_rr4b = load_jsonl(args.dev_rr4b)
    dv_sel = load_jsonl(args.dev_sel)
    dv_other = build_other_top5(dv_pools, load_jsonl(args.other_dev_preds))

    X_dev, y_dev, grp_dev, cands_dev = build_feature_matrix(
        dv_pools,
        dv_rr06,
        dv_rr4b,
        dv_sel,
        ont,
        args.system,
        train_mem,
        other_top5=dv_other,
        sn_ont=sn_ont,
        cooc_map=cooc_map,
        sc_tag_prior=sc_tag_prior,
        sec_tag_prior=sec_tag_prior,
        tag_prior=tag_prior,
    )

    # 5-fold chunk-grouped OOF on DEV; compare pure LightGBM vs +L2-LR vs +LGBMRanker@10
    clusters = [r["cluster"] for r in dv_pools]
    row_clusters = np.array([clusters[g] for g in grp_dev])
    folds = list(GroupKFold(n_splits=5).split(X_dev, y_dev, row_clusters))
    fold_models = [fit_stacker(X_dev[tr_idx], y_dev[tr_idx], grp_dev[tr_idx], seed=args.seed) for tr_idx, _ in folds]

    def eval_oof(lr_w_cand: float, rk_w_cand: float, lambda_div_cand: float = 0.0):
        raw_scores = np.zeros(len(y_dev), dtype=np.float32)
        for (_, va_idx), m in zip(folds, fold_models):
            raw_scores[va_idx] = predict_stacker(m, X_dev[va_idx], lr_weight=lr_w_cand, grp=grp_dev[va_idx], rank_weight=rk_w_cand)
        ranked_l, confs_l, top5_l, hits_l, probs_l, granks_l = [], [], [], [], [], []
        for qi, r in enumerate(dv_pools):
            idx = np.flatnonzero(grp_dev == qi)
            sc_vec = raw_scores[idx]
            norm_p = scores_to_probs(sc_vec, temp=0.12)
            p_map = {c: float(p) for c, p in zip(cands_dev[qi], norm_p)}
            rk, cf, t5 = assemble_coder_list(
                cands_dev[qi],
                sc_vec,
                ont,
                args.system,
                legacy_headers,
                r,
                channels_top1=_channels_top1(r),
                lambda_div=lambda_div_cand,
                sec_tag_prior=sec_tag_prior,
                sc_tag_prior=sc_tag_prior,
            )
            ranked_l.append(rk)
            confs_l.append(cf)
            top5_l.append(t5)
            hits_l.append(int(rk[0] == r["gold"]) if rk else 0)
            probs_l.append([p_map.get(c, 0.0) for c in rk[:10]])
            granks_l.append(rk.index(r["gold"]) + 1 if r["gold"] in rk[:10] else 0)
        iso_m = IsotonicRegression(out_of_bounds="clip").fit(confs_l, hits_l)
        cal = iso_m.predict(confs_l).tolist()
        res = evaluate_predictions(dv_pools, ranked_l, train_codes=tr_codes, train_code_counts=tr_counts, confidences=cal)
        return res, ranked_l, top5_l, cal, iso_m, probs_l, granks_l

    cands_cfg = [(0.0, 0.0), (0.25, 0.0), (0.25, 0.25), (0.25, 0.45)]
    best_cfg = cands_cfg[0]
    best_out = eval_oof(*best_cfg, lambda_div_cand=0.0)
    best_key = (
        round(best_out[0]["acc@1"], 4),
        round(best_out[0].get("recall@10", 0.0), 4),
        round(best_out[0].get("recall@7", 0.0), 4),
        -best_out[0].get("aurc", 1.0),
    )
    for lr_c, rk_c in cands_cfg[1:]:
        cand_out = eval_oof(lr_c, rk_c, lambda_div_cand=0.0)
        cand_key = (
            round(cand_out[0]["acc@1"], 4),
            round(cand_out[0].get("recall@10", 0.0), 4),
            round(cand_out[0].get("recall@7", 0.0), 4),
            -cand_out[0].get("aurc", 1.0),
        )
        if cand_key > best_key:
            best_key = cand_key
            best_cfg = (lr_c, rk_c)
            best_out = cand_out

    lr_w, rk_w = best_cfg
    # Tune Top-1-Locked coder-list diversity MMR vs pure score on OOF
    lambda_div = 0.0
    for lam_c in (0.25,):
        cand_out = eval_oof(lr_w, rk_w, lambda_div_cand=lam_c)
        cand_key = (
            round(cand_out[0]["acc@1"], 4),
            round(cand_out[0].get("recall@10", 0.0), 4),
            round(cand_out[0].get("recall@7", 0.0), 4),
            -cand_out[0].get("aurc", 1.0),
        )
        if cand_key > best_key:
            best_key = cand_key
            lambda_div = lam_c
            best_out = cand_out

    dv_res, dv_ranked, dv_top5, dv_cal_confs, iso, dv_oof_probs, dv_gold_ranks = best_out
    saps_stats = fit_saps_conformal(dv_oof_probs, dv_gold_ranks)
    dv_res["saps_conformal"] = saps_stats
    print(f"  [Blend check {args.system}] selected lr_w={lr_w}, rank_w={rk_w}, lambda_div={lambda_div}, SAPS={saps_stats}", flush=True)

    dv_res["error_autopsy"] = error_autopsy(dv_pools, cands_dev, [rk[0] if rk else "" for rk in dv_ranked], ont, args.system)
    if args.system == "SNOMEDCT_US":
        diag_idx = [i for i, r in enumerate(dv_pools) if r["subconcept"] == "DiagnosisCode"]
        diag_res = evaluate_predictions([dv_pools[i] for i in diag_idx], [dv_ranked[i] for i in diag_idx], train_codes=tr_codes)
        dv_res["diag_acc@1"] = diag_res["acc@1"]
        dv_res["diag_n"] = diag_res["n"]

    print(
        f"[Fuse DEV {args.system}] n={dv_res['n']} acc@1={dv_res['acc@1']*100:.2f}% "
        f"r@5={dv_res.get('recall@5',0)*100:.2f}% r@7={dv_res.get('recall@7',0)*100:.2f}% "
        f"r@10={dv_res.get('recall@10',0)*100:.2f}% r@64={dv_res.get('recall@64',0)*100:.2f}% "
        f"ci={dv_res['acc@1_ci95']} unseen={dv_res.get('unseen_acc@1',0)*100:.2f}% "
        f"aurc={dv_res.get('aurc',0):.4f} cov50={dv_res['precision_at_coverage']['50%']*100:.1f}%",
        flush=True,
    )
    print("  Autopsy:", dv_res["error_autopsy"])
    (out_dir / f"dev_eval_{args.system}.json").write_text(json.dumps(dv_res, indent=2))
    with open(out_dir / f"dev_preds_{args.system}.jsonl", "w", encoding="utf-8") as f:
        for r, t5, cf in zip(dv_pools, dv_top5, dv_cal_confs):
            f.write(json.dumps({"id": r["id"], "cluster": r["cluster"], "mention": r["mention"], "gold": r["gold"], "conf": round(float(cf), 5), "top5": t5}) + "\n")
    save_combined_summary(out_dir, "dev")

    # Fit final stacker on all DEV and save
    final_clf = fit_stacker(X_dev, y_dev, grp_dev, seed=args.seed)
    pickle.dump(
        {
            "clf": final_clf,
            "lr_weight": lr_w,
            "rank_weight": rk_w,
            "lambda_div": lambda_div,
            "iso": iso,
            "saps": saps_stats,
            "legacy_headers": legacy_headers,
            "sc_tag_prior": sc_tag_prior,
            "sec_tag_prior": sec_tag_prior,
            "tag_prior": tag_prior,
            "cooc_map": cooc_map,
        },
        open(out_dir / f"stacker_{args.system}.pkl", "wb"),
    )

    # Optional frozen TEST evaluation (run ONCE at end!)
    if args.test_pools:
        te_pools = load_jsonl(args.test_pools)
        te_rr06 = load_jsonl(args.test_rr06)
        te_rr4b = load_jsonl(args.test_rr4b)
        te_sel = load_jsonl(args.test_sel)
        te_other = build_other_top5(te_pools, load_jsonl(args.other_test_preds))
        X_te, _, grp_te, cands_te = build_feature_matrix(
            te_pools,
            te_rr06,
            te_rr4b,
            te_sel,
            ont,
            args.system,
            train_mem,
            other_top5=te_other,
            sn_ont=sn_ont,
            cooc_map=cooc_map,
            sc_tag_prior=sc_tag_prior,
            sec_tag_prior=sec_tag_prior,
            tag_prior=tag_prior,
        )
        te_raw = predict_stacker(final_clf, X_te, lr_weight=lr_w, grp=grp_te, rank_weight=rk_w)
        te_ranked, te_confs, te_top5, te_probs_l, te_granks = [], [], [], [], []
        for qi, r in enumerate(te_pools):
            idx = np.flatnonzero(grp_te == qi)
            sc_vec = te_raw[idx]
            norm_p = scores_to_probs(sc_vec, temp=0.12)
            p_map = {c: float(p) for c, p in zip(cands_te[qi], norm_p)}
            ranked, conf, t5 = assemble_coder_list(
                cands_te[qi],
                sc_vec,
                ont,
                args.system,
                legacy_headers,
                r,
                channels_top1=_channels_top1(r),
                lambda_div=lambda_div,
                sec_tag_prior=sec_tag_prior,
                sc_tag_prior=sc_tag_prior,
            )
            te_ranked.append(ranked)
            te_confs.append(float(iso.predict([conf])[0]))
            te_top5.append(t5)
            te_probs_l.append([p_map.get(c, 0.0) for c in ranked[:10]])
            te_granks.append(ranked.index(r["gold"]) + 1 if r["gold"] in ranked[:10] else 0)
        te_res = evaluate_predictions(te_pools, te_ranked, train_codes=tr_codes, train_code_counts=tr_counts, confidences=te_confs)
        sz90 = [saps_set_size(pr, saps_stats["q90"], lam=saps_stats["lam"], max_k=10) for pr in te_probs_l]
        sz95 = [saps_set_size(pr, saps_stats["q95"], lam=saps_stats["lam"], max_k=10) for pr in te_probs_l]
        te_res["saps_conformal"] = {
            "cov90_emp": round(sum(1 for rk, sz in zip(te_granks, sz90) if 1 <= rk <= sz) / max(1, len(te_pools)), 4),
            "avg_size90": round(float(np.mean(sz90)), 2) if sz90 else 1.0,
            "cov95_emp": round(sum(1 for rk, sz in zip(te_granks, sz95) if 1 <= rk <= sz) / max(1, len(te_pools)), 4),
            "avg_size95": round(float(np.mean(sz95)), 2) if sz95 else 1.0,
        }
        te_res["error_autopsy"] = error_autopsy(te_pools, cands_te, [rk[0] if rk else "" for rk in te_ranked], ont, args.system)
        if args.system == "SNOMEDCT_US":
            diag_idx = [i for i, r in enumerate(te_pools) if r["subconcept"] == "DiagnosisCode"]
            diag_res = evaluate_predictions([te_pools[i] for i in diag_idx], [te_ranked[i] for i in diag_idx], train_codes=tr_codes)
            te_res["diag_acc@1"] = diag_res["acc@1"]
        print(
            f"[FROZEN TEST {args.system}] n={te_res['n']} acc@1={te_res['acc@1']*100:.2f}% "
            f"r@5={te_res.get('recall@5',0)*100:.2f}% r@7={te_res.get('recall@7',0)*100:.2f}% "
            f"r@10={te_res.get('recall@10',0)*100:.2f}% r@64={te_res.get('recall@64',0)*100:.2f}% "
            f"ci={te_res['acc@1_ci95']} unseen={te_res.get('unseen_acc@1',0)*100:.2f}%",
            flush=True,
        )
        (out_dir / f"test_eval_{args.system}.json").write_text(json.dumps(te_res, indent=2))
        with open(out_dir / f"test_preds_{args.system}.jsonl", "w", encoding="utf-8") as f:
            for r, t5, cf in zip(te_pools, te_top5, te_confs):
                f.write(json.dumps({"id": r["id"], "cluster": r["cluster"], "mention": r["mention"], "gold": r["gold"], "conf": round(float(cf), 5), "top5": t5}) + "\n")
        save_combined_summary(out_dir, "test")


if __name__ == "__main__":
    main()
