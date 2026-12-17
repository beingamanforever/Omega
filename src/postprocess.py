"""Stage 4 Clinical Post-Processing & Top-7/Top-10 Coder List Optimization:
- ICD-10-CM Official Coding Guidelines (Supported Specificity, Sec I.A.15 'with', <excludes1>, History Guard, 7th-char Episode, Billable)
- SNOMED CT US Semantic-Tag PMI, BELHD Homonym Collision, Unsupported Modifier Ratio (UMR), RF2 Replacement
- Top-1-Locked Ontology-Aware Coverage Reranking (#2..#10) maximizing R@7/R@10 with ZERO Acc@1 regression
- Deterministic SAPS Conformal Prediction Sets for finite-sample coverage guarantees
"""
import math
import re

import numpy as np

from src.ontology import OntologyDB
from src.preprocess import anchor_context_spans, clean_text, detect_section, extract_slots

GENERIC_STOP = {
    "of", "the", "in", "on", "at", "for", "to", "a", "an", "and", "or", "by", "as",
    "disease", "disorder", "finding", "syndrome", "condition", "nos", "unspecified",
    "other", "not", "elsewhere", "classified", "without", "with", "due",
}
EPISODE_7TH = {"initial": "A", "subsequent": "D", "sequela": "S"}


def _content_tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]{2,}", (text or "").lower()) if t not in GENERIC_STOP}


def _extract_cand_episode(code: str, pname: str) -> str:
    if len(code) == 7 and code[-1] in ("A", "D", "S"):
        return {"A": "initial", "D": "subsequent", "S": "sequela"}[code[-1]]
    pl = pname.lower()
    if "initial encounter" in pl:
        return "initial"
    if "subsequent encounter" in pl:
        return "subsequent"
    if "sequela" in pl:
        return "sequela"
    return ""


def calibrated_tag_probs(
    row: dict,
    sec_tag_prior: dict[str, dict[str, float]] | None = None,
    sc_tag_prior: dict[str, dict[str, float]] | None = None,
) -> dict[str, float]:
    """Blend TagClf probabilities with section-header & subconcept priors."""
    tp = dict(row.get("tag_probs") or {})
    sec = row.get("section", "NONE")
    sc = row.get("subconcept", "")
    sec_p = (sec_tag_prior or {}).get(sec, {})
    sc_p = (sc_tag_prior or {}).get(sc, {})
    tags = set(tp) | set(sec_p) | set(sc_p)
    if not tags:
        return {}
    out = {}
    for t in tags:
        p = max(tp.get(t, 0.01), 1e-4)
        s1 = max(sec_p.get(t, 0.05), 1e-3)
        s2 = max(sc_p.get(t, 0.05), 1e-3)
        logit = math.log(p) + (0.35 * math.log(s1) if sec_p else 0.0) + (0.35 * math.log(s2) if sc_p else 0.0)
        out[t] = math.exp(logit)
    z = sum(out.values()) or 1.0
    return {t: v / z for t, v in out.items()}


def extract_post_features(
    row: dict,
    cands: list[str],
    ont: OntologyDB,
    system: str,
    sc_tag_prior: dict[str, dict[str, float]] | None = None,
    sec_tag_prior: dict[str, dict[str, float]] | None = None,
    tag_prior: dict[str, float] | None = None,
) -> list[list[float]]:
    """Compute 14 structured clinical post-processing features per candidate."""
    ctx_raw = row.get("context", "")
    _, local_win, ms, _ = anchor_context_spans(row["mention"], ctx_raw, window=120)
    section = row.get("section") or (detect_section(clean_text(ctx_raw), ms) if ctx_raw else "NONE")
    row_eff = row if row.get("section") else {**row, "section": section}
    m_tokens = _content_tokens(row["mention"])
    w_tokens = m_tokens | _content_tokens(local_win)
    q_slots = row.get("slots") or extract_slots(row["mention"], local_win)
    cues = row.get("cues") or {}
    combos = row.get("combos") or []
    combo_tokens = set()
    for cb in combos:
        combo_tokens |= _content_tokens(cb)

    cal_tp = calibrated_tag_probs(row_eff, sec_tag_prior=sec_tag_prior, sc_tag_prior=sc_tag_prior)
    sec_p_map = (sec_tag_prior or {}).get(section, {})
    top15_infos = [(c, ont.get_concept(c) or {}) for c in cands[:15]]

    # Detect BELHD homonym collisions among top-15 candidates
    name_tags = {}
    for _, inf in top15_infos:
        pn = re.sub(r"[^a-z0-9 ]", "", (inf.get("pref_name") or "").lower()).strip()
        tg = inf.get("semantic_tag", "")
        if pn and tg:
            name_tags.setdefault(pn, set()).add(tg)

    top20_set = set(cands[:20])
    out = []
    for c in cands:
        info = ont.get_concept(c) or {}
        pname = info.get("pref_name", "")
        pname_l = pname.lower()
        c_toks = _content_tokens(pname)

        # ICD-10-CM features (6 dims)
        s_match = s_conf = s_halluc = s_unspec = excl1_hit = ia15_hit = hist_cmp = ep7 = 0.0
        if system == "ICD10CM":
            c_slots = extract_slots(pname)
            c_ep = _extract_cand_episode(c, pname)
            if c_ep:
                c_slots["episode"] = c_ep
            c_unspec = ("unspecified" in pname_l)
            for k in ("laterality", "acuity", "severity", "episode", "trimester"):
                qv, cv = q_slots.get(k, ""), c_slots.get(k, "")
                if qv and cv:
                    if qv == cv:
                        s_match += 1.0
                    else:
                        s_conf += 1.0
                elif not qv and cv:
                    s_halluc += 1.0
                elif not qv and c_unspec:
                    s_unspec = 1.0
            if q_slots.get("episode") and c_ep:
                ep7 = 1.0 if q_slots["episode"] == c_ep else -1.0

            notes_raw = info.get("notes_json", "")
            if notes_raw and not cues.get("negation", False):
                import json as _json
                notes = _json.loads(notes_raw)
                for ex1 in notes.get("excludes1", []):
                    ex_toks = _content_tokens(ex1) - c_toks
                    if len(ex_toks) >= 2 and len(ex_toks & _content_tokens(local_win)) >= 2:
                        excl1_hit = 1.0
                        break
            if (" with " in pname_l or " due to " in pname_l) and combo_tokens:
                if len(c_toks & combo_tokens) >= max(2, len(combo_tokens) // 2):
                    ia15_hit = 1.0
            # Scoped history compatibility with active-disease guard
            if cues.get("family_history"):
                hist_cmp = 1.0 if c[:3] in ("Z80", "Z81", "Z82", "Z83", "Z84") else -0.5
            elif cues.get("personal_history_resolved"):
                hist_cmp = 1.0 if c[:3] in ("Z85", "Z86", "Z87") else 0.0
            elif c[:3] in ("Z85", "Z86", "Z87"):
                hist_cmp = -0.5  # Penalize Z85-Z87 when active chronic PMH wasn't marked resolved

        # SNOMED CT US features (6 dims)
        tag_pmi = sec_tp_v = is_hom = umr = unsup_child = is_rep = 0.0
        if system == "SNOMEDCT_US":
            tg = info.get("semantic_tag", "")
            base_pr = max((tag_prior or {}).get(tg, 0.05), 0.01)
            cal_p = max(cal_tp.get(tg, 0.02), 0.02)
            tag_pmi = math.log(cal_p) - math.log(base_pr)
            sec_tp_v = float(sec_p_map.get(tg, 0.0))
            pn_key = re.sub(r"[^a-z0-9 ]", "", pname_l).strip()
            is_hom = 1.0 if len(name_tags.get(pn_key, ())) >= 2 else 0.0
            unsup = c_toks - w_tokens
            umr = len(unsup) / max(1, len(c_toks) + 1)
            # Parent-child unsupported specificity check
            for p in ont.parents(c):
                if p in top20_set:
                    p_info = ont.get_concept(p) or {}
                    p_toks = _content_tokens(p_info.get("pref_name", ""))
                    diff_toks = c_toks - p_toks
                    if diff_toks and diff_toks.issubset(unsup):
                        unsup_child = 1.0
                        break
            is_rep = 1.0 if info.get("replaced_by") else 0.0

        out.append([s_match, s_conf, s_halluc, s_unspec, excl1_hit, ia15_hit, hist_cmp, ep7, tag_pmi, sec_tp_v, is_hom, umr, unsup_child, is_rep])
    return out


def _sim_ont(c1: str, c2: str, ont: OntologyDB, system: str, tok_cache: dict[str, set[str]], sib_cache: dict[str, set[str]]) -> float:
    t1 = tok_cache.get(c1)
    if t1 is None:
        t1 = _content_tokens((ont.get_concept(c1) or {}).get("pref_name", ""))
        tok_cache[c1] = t1
    t2 = tok_cache.get(c2)
    if t2 is None:
        t2 = _content_tokens((ont.get_concept(c2) or {}).get("pref_name", ""))
        tok_cache[c2] = t2
    jacc = len(t1 & t2) / max(1, len(t1 | t2))
    same_grp = False
    if system == "ICD10CM":
        same_grp = len(c1) >= 3 and len(c2) >= 3 and c1[:3] == c2[:3]
    else:
        if c1 not in sib_cache:
            sib_cache[c1] = set(ont.parents(c1))
        if c2 not in sib_cache:
            sib_cache[c2] = set(ont.parents(c2))
        same_grp = bool(sib_cache[c1] & sib_cache[c2])
    return 0.5 * jacc + (0.5 if same_grp else 0.0)


def scores_to_probs(raw_scores: np.ndarray, temp: float = 0.12) -> np.ndarray:
    """Convert raw stacker scores into temperature-scaled normalized probabilities."""
    scores = np.asarray(raw_scores, dtype=np.float64)
    if scores.size == 0:
        return np.array([], dtype=np.float64)
    exps = np.exp((scores - scores.max()) / max(temp, 1e-6))
    return exps / max(float(exps.sum()), 1e-12)


def assemble_coder_list(
    cands: list[str],
    raw_scores: np.ndarray,
    ont: OntologyDB,
    system: str,
    legacy_headers: set[str],
    row: dict,
    channels_top1: list[str] | None = None,
    lambda_div: float = 0.25,
    p_min: float = 0.005,
    sec_tag_prior: dict[str, dict[str, float]] | None = None,
    sc_tag_prior: dict[str, dict[str, float]] | None = None,
) -> tuple[list[str], float, list[tuple[str, float]]]:
    """Enforce legal #1 (billable policy) and assemble Top-1-Locked ontology-aware Top-10 suggestion list."""
    if not cands:
        return [], 0.0, []
    scores = np.asarray(raw_scores, dtype=np.float64)
    norm_p = scores_to_probs(scores, temp=0.12)
    prob_by_code = {c: float(p) for c, p in zip(cands, norm_p)}

    # Base ranking sorted strictly by score descending (tie-break by code)
    base_order = sorted(range(len(cands)), key=lambda i: (-float(scores[i]), cands[i]))
    ranked_base = [cands[i] for i in base_order]

    mention_slots = row.get("slots") or {}
    if system == "ICD10CM" and ranked_base:
        best = ranked_base[0]
        info = ont.get_concept(best) or {}
        if not info.get("is_billable", 1) and best not in legacy_headers:
            unspec = info.get("unspec_child", "")
            kids = set(ont.children(best, limit=32))
            kid_cands = [c for c in ranked_base if c in kids]
            if kid_cands and any(k in mention_slots for k in ("laterality", "stage", "acuity")):
                best = kid_cands[0]
            elif unspec:
                best = unspec
            if best in ranked_base:
                ranked_base.remove(best)
            ranked_base.insert(0, best)

    # Hard-lock #1 (guaranteed 0.0% Acc@1 regression!)
    selected = [ranked_base[0]]
    if len(ranked_base) >= 2 and lambda_div <= 0.0:
        # Pure score mode (no diversity rerank)
        p_top1 = prob_by_code.get(selected[0], float(norm_p[base_order[0]]))
        top5 = [(c, round(prob_by_code.get(c, p_top1 * 0.5), 5)) for c in ranked_base[:5]]
        return ranked_base, p_top1, top5

    pool32 = set(ranked_base[:32])
    # Guard 1: Granularity backup of #1 (immediate parent or unspec_child in #2..#5)
    top1 = selected[0]
    info1 = ont.get_concept(top1) or {}
    backups = list(ont.parents(top1)[:2])
    if system == "ICD10CM" and info1.get("unspec_child"):
        backups.append(info1["unspec_child"])
    for b in backups:
        if b in pool32 and b not in selected and prob_by_code.get(b, 0.0) >= p_min:
            selected.append(b)
            break

    # Keep #2 raw runner-up if not already chosen as backup
    if len(ranked_base) >= 2 and ranked_base[1] not in selected:
        selected.insert(1, ranked_base[1])

    # Guard 2 (SNOMED): 2nd-best calibrated semantic tag backup
    if system == "SNOMEDCT_US":
        cal_tp = calibrated_tag_probs(row, sec_tag_prior=sec_tag_prior, sc_tag_prior=sc_tag_prior)
        t1 = info1.get("semantic_tag", "")
        for tg, tp_val in sorted(cal_tp.items(), key=lambda x: -x[1])[:3]:
            if tg == t1 or tp_val < 0.15:
                continue
            cand_tg = next((c for c in ranked_base[:32] if c not in selected and (ont.get_concept(c) or {}).get("semantic_tag") == tg and prob_by_code.get(c, 0.0) >= p_min), None)
            if cand_tg:
                selected.append(cand_tg)
                break

    # Guard 3: Multi-channel recall protection (exact / sapbert_q / biolord top-1 hits inside #2..#10)
    if channels_top1:
        top25 = set(ranked_base[:25])
        for ch_c in channels_top1:
            if len(selected) >= 8:
                break
            if ch_c in top25 and ch_c not in selected and prob_by_code.get(ch_c, 0.0) >= p_min:
                selected.append(ch_c)

    # Fill remaining slots up to #10 via Pinned Ontology-Aware MMR
    tok_cache, sib_cache = {}, {}
    rem = [c for c in ranked_base[:40] if c not in selected]
    while len(selected) < min(10, len(ranked_base)) and rem:
        best_c, best_val = None, -1e18
        for c in rem:
            pc = max(prob_by_code.get(c, 1e-6), 1e-6)
            max_sim = max(_sim_ont(c, s, ont, system, tok_cache, sib_cache) for s in selected)
            val = (1.0 - lambda_div) * math.log(pc) - lambda_div * max_sim
            if val > best_val:
                best_val = val
                best_c = c
        if best_c is None:
            break
        selected.append(best_c)
        rem.remove(best_c)

    sel_set = set(selected)
    final_ranked = selected + [c for c in ranked_base if c not in sel_set]
    p_top1 = prob_by_code.get(final_ranked[0], float(norm_p[base_order[0]]))
    top5 = [(c, round(prob_by_code.get(c, p_top1 * 0.5), 5)) for c in final_ranked[:5]]
    return final_ranked, p_top1, top5


def fit_saps_conformal(
    oof_probs: list[list[float]],
    gold_ranks: list[int],
    alphas: tuple[float, ...] = (0.10, 0.05),
    lam: float = 0.15,
) -> dict:
    """Calibrate deterministic SAPS conformal quantiles on chunk-grouped OOF folds."""
    scores = []
    for probs, rk in zip(oof_probs, gold_ranks):
        if not probs or rk <= 0:
            scores.append(1e6)
            continue
        p1 = float(probs[0])
        # Deterministic u=0.5 midpoint so conformal sets are 100% reproducible
        e = 0.5 * p1 if rk == 1 else (p1 + lam * (rk - 2 + 0.5))
        scores.append(e)
    arr = np.sort(np.asarray(scores, dtype=float))
    n = max(1, len(arr))
    out = {}
    for a in alphas:
        q_lvl = min(1.0, math.ceil((n + 1) * (1.0 - a)) / n)
        q_hat = float(np.quantile(arr, q_lvl))
        cov_tag = f"{int(round((1 - a) * 100))}"
        sizes = [saps_set_size(pr, q_hat, lam=lam, max_k=10) for pr in oof_probs]
        emp_cov = sum(1 for rk, sz in zip(gold_ranks, sizes) if 1 <= rk <= sz) / n
        out[f"q{cov_tag}"] = round(q_hat, 5)
        out[f"cov{cov_tag}_emp"] = round(emp_cov, 4)
        out[f"avg_size{cov_tag}"] = round(float(np.mean(sizes)), 2) if sizes else 1.0
    out["lam"] = lam
    return out


def saps_set_size(probs: list[float], q_hat: float, lam: float = 0.15, max_k: int = 10) -> int:
    """Return smallest SAPS prediction set size k in 1..max_k satisfying E(k) <= q_hat."""
    if not probs:
        return 1
    p1 = float(probs[0])
    k_out = 1
    for k in range(1, min(max_k, len(probs)) + 1):
        e = 0.5 * p1 if k == 1 else (p1 + lam * (k - 2 + 0.5))
        if e <= q_hat:
            k_out = k
        else:
            break
    return k_out
