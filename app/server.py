"""BioSyn-style Clinical Term Mapping FastAPI Backend + Deterministic Batch CLI Engine."""
import collections
import csv
import io
import json
import os
import pickle
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data_loaders import dotted_icd, load_hackathon_rows
from src.fuse_decide import build_feature_matrix, predict_stacker
from src.ontology import OntologyDB
from src.postprocess import assemble_coder_list, saps_set_size, scores_to_probs
from src.preprocess import build_mention_views, build_vocab_words
from src.retrieve import build_bm25_and_char, dense_topk_concepts, encode_texts, lexical_topk, load_encoder, norm_key, rrf_fuse
from src.train_reranker import doc_with_flags, format_query, score_batch
from src.train_tag_classifier import TagClassifier, format_tag_input

ROOT = Path(__file__).resolve().parents[1]
NVME = Path(os.environ.get("NVME", str(ROOT)))
DATA_DIR = Path(os.environ.get("TERMMAP_DATA", str(NVME / "data")))
DB_DIR = Path(os.environ.get("TERMMAP_DB", str(NVME / "db")))
CACHE_DIR = Path(os.environ.get("TERMMAP_CACHE", str(NVME / "cache")))
MODELS_DIR = Path(os.environ.get("TERMMAP_MODELS", str(NVME / "models")))

app = FastAPI(title="TermMap-Omega Clinical Term Mapping Engine", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")

_ENGINE = {}
_COOC_CACHE = None


class MapRequest(BaseModel):
    mention: str
    context: str = ""
    vocabulary: str = "dual"  # dual | ICD10CM | SNOMEDCT_US
    top_k: int = 10
    subconcept: str = ""
    mode: str = "fast"  # fast | sota


def _find_stacker_path(system: str) -> Path | None:
    sub = "uncoupled"
    cands = [
        MODELS_DIR / f"stacker_{system}.pkl",
        NVME / "runs" / "final_test" / f"stacker_{system}.pkl",
        ROOT / "artifacts" / "models" / "final_test" / f"stacker_{system}.pkl",
        ROOT / "artifacts" / "metrics" / "final_test" / f"stacker_{system}.pkl",
        NVME / "runs" / "island_v2" / sub / f"stacker_{system}.pkl",
        ROOT / "artifacts" / "metrics" / "island_v2" / sub / f"stacker_{system}.pkl",
        ROOT / "artifacts" / "metrics" / "island_c" / sub / f"stacker_{system}.pkl",
    ]
    return next((p for p in cands if p.exists()), None)


def get_system_engine(system: str):
    if system in _ENGINE:
        return _ENGINE[system]
    db_path = DB_DIR / ("icd10cm.sqlite" if system == "ICD10CM" else "snomed.sqlite")
    if not db_path.exists():
        raise RuntimeError(f"Missing ontology DB: {db_path}")
    ont = OntologyDB(db_path, system)
    rows_al = ont.con.execute("SELECT alias, code FROM aliases ORDER BY id").fetchall()
    aliases = [r[0] for r in rows_al]
    vocab_words = build_vocab_words(aliases)
    concepts = [[r[1]] for r in rows_al]
    exact_map = {}
    for al, c in rows_al:
        k = norm_key(al)
        exact_map.setdefault(k, [])
        if c not in exact_map[k]:
            exact_map[k].append(c)

    bm, ch_vec, ch_mat = build_bm25_and_char(aliases)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ret_order = (
        (MODELS_DIR / f"sapbert_q_{system}_v2", MODELS_DIR / f"sapbert_q_{system}", MODELS_DIR / f"retriever_{system}")
        if system == "ICD10CM"
        else (MODELS_DIR / f"sapbert_q_{system}", MODELS_DIR / f"sapbert_q_{system}_v2", MODELS_DIR / f"retriever_{system}")
    )
    adapted_dir = next((p for p in ret_order if p.exists()), None)
    q_model_path = str(adapted_dir) if adapted_dir else "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
    sap_tok, sap_q = load_encoder(q_model_path, device)

    raw_mm = CACHE_DIR / f"frozen_{system}.npy"
    roc_12 = CACHE_DIR / f"rocchio_{system}_0.12.npy"
    roc_15 = CACHE_DIR / f"rocchio_{system}_0.15.npy"
    if roc_12.exists():
        d_sap = np.load(roc_12, mmap_mode="r")
    elif roc_15.exists():
        d_sap = np.load(roc_15, mmap_mode="r")
    elif raw_mm.exists():
        d_sap = np.load(raw_mm, mmap_mode="r")
    else:
        _, sap_d = load_encoder("cambridgeltl/SapBERT-from-PubMedBERT-fulltext", device)
        d_sap = encode_texts(aliases, sap_tok, sap_d, device, max_length=28, out_memmap=raw_mm)
        del sap_d

    # Optional BioLORD-2023
    bio_mm = CACHE_DIR / f"biolord_{system}.npy"
    bio_bundle = None
    if bio_mm.exists():
        b_tok, b_mod = load_encoder("FremyCompany/BioLORD-2023", device)
        bio_bundle = (b_tok, b_mod, np.load(bio_mm, mmap_mode="r"))

    # Optional SNOMED semantic tag classifier (prefer matched island_b TagClf for clean SNOMED SQLite)
    tag_bundle = None
    tag_pt = next((p for p in (MODELS_DIR / "tag_clf_SNOMEDCT_US" / "tag_clf.pt", MODELS_DIR / "tag_clf_SNOMEDCT_US_v2" / "tag_clf.pt") if p.exists()), None)
    if system == "SNOMEDCT_US" and tag_pt is not None:
        ckpt = torch.load(tag_pt, map_location="cpu")
        t_tok = AutoTokenizer.from_pretrained(ckpt["base_model"])
        clf = TagClassifier(ckpt["base_model"], len(ckpt["labels"]))
        clf.load_state_dict(ckpt["state"])
        tag_bundle = (t_tok, clf.to(device).eval(), ckpt["labels"], "v2" in str(tag_pt))

    # Fast MedCPT Cross-Encoder (prefer v2 for ICD10CM, b for SNOMEDCT_US)
    medcpt_bundle = None
    med_order = (
        (MODELS_DIR / f"rr_medcpt_v2_{system}", MODELS_DIR / f"rr_medcpt_b_{system}")
        if system == "ICD10CM"
        else (MODELS_DIR / f"rr_medcpt_b_{system}", MODELS_DIR / f"rr_medcpt_v2_{system}")
    )
    med_dir = next((p for p in med_order if p.exists()), None)
    if med_dir is not None and device == "cuda":
        m_tok = AutoTokenizer.from_pretrained(str(med_dir))
        m_mod = AutoModelForSequenceClassification.from_pretrained(str(med_dir), num_labels=1).to(device).eval()
        medcpt_bundle = (m_tok, m_mod, "v2" in str(med_dir))

    # Optional OOF Stacker + Train memory
    stacker_bundle = None
    st_path = _find_stacker_path(system)
    if st_path is not None:
        stacker_bundle = pickle.load(open(st_path, "rb"))

    train_mem = collections.defaultdict(collections.Counter)
    if (DATA_DIR / "hackathon" / "hackathon_train.csv").exists():
        for r in load_hackathon_rows(DATA_DIR, system, "train"):
            train_mem[norm_key(r["mention"])][r["gold"]] += 1

    _ENGINE[system] = {
        "ont": ont,
        "aliases": aliases,
        "vocab_words": vocab_words,
        "concepts": concepts,
        "exact_map": exact_map,
        "bm": bm,
        "ch_vec": ch_vec,
        "ch_mat": ch_mat,
        "sap_tok": sap_tok,
        "sap_q": sap_q,
        "d_sap": d_sap,
        "bio": bio_bundle,
        "tag_clf": tag_bundle,
        "medcpt": medcpt_bundle,
        "stacker": stacker_bundle,
        "train_mem": train_mem,
        "device": device,
    }
    return _ENGINE[system]


@torch.inference_mode()
def map_single(mention: str, context: str, system: str, top_k: int = 10, mode: str = "fast", subconcept: str = "") -> dict:
    eng = get_system_engine(system)
    ont: OntologyDB = eng["ont"]
    mv = build_mention_views(mention, context, vocab_words=eng["vocab_words"])
    device = eng["device"]

    exact_hits = []
    for v in mv.views:
        for c in eng["exact_map"].get(norm_key(v), []):
            if c not in exact_hits:
                exact_hits.append(c)
    if system == "ICD10CM":
        for ec in mv.explicit_codes:
            if ont.get_concept(ec) and ec not in exact_hits:
                exact_hits.insert(0, ec)

    bm_hits, ch_hits = lexical_topk([mv.abbr], eng["bm"], eng["ch_vec"], eng["ch_mat"], eng["concepts"], top_k=50)
    sap_queries = list(dict.fromkeys(v for v in (mv.abbr, mv.spelled, mv.split) if v.strip())) or [mv.abbr]
    q_sap_all = encode_texts(sap_queries, eng["sap_tok"], eng["sap_q"], device, max_length=36)
    sap_hits_all, sap_sc_all = dense_topk_concepts(q_sap_all, eng["d_sap"], eng["concepts"], top_k=50, device=device)
    merged_sap_sc = dict(sap_sc_all[0])
    for sc_map in sap_sc_all[1:]:
        for c, val in sc_map.items():
            if val > merged_sap_sc.get(c, -1.0):
                merged_sap_sc[c] = val
    sap_sc = [merged_sap_sc]
    sap_hits = [[c for c, _ in sorted(merged_sap_sc.items(), key=lambda x: (-x[1], x[0]))[:50]]]

    bio_hits, bio_sc = [[]], [{}]
    if eng["bio"] is not None:
        b_tok, b_mod, d_bio = eng["bio"]
        q_bio = encode_texts([mv.abbr], b_tok, b_mod, device, max_length=36, pooling="mean")
        bio_hits, bio_sc = dense_topk_concepts(q_bio, d_bio, eng["concepts"], top_k=50, device=device)

    tag_probs = {}
    if eng["tag_clf"] is not None:
        t_tok, t_mod, t_labels, tag_sec = eng["tag_clf"]
        enc_t = t_tok([format_tag_input(mention, context, subconcept, section=mv.section, include_section=tag_sec)], padding=True, truncation=True, max_length=160, return_tensors="pt").to(device)
        pr_t = torch.softmax(t_mod(enc_t["input_ids"], enc_t["attention_mask"]).float(), dim=-1)[0].cpu().tolist()
        tag_probs = {lbl: float(p) for lbl, p in zip(t_labels, pr_t)}

    fused = rrf_fuse([exact_hits[:50], sap_hits[0], bio_hits[0], bm_hits[0], ch_hits[0]], weights=[1.8, 1.5, 0.9, 1.0, 0.8])[: max(top_k, 32)]

    # Fast MedCPT Cross-Encoder scoring on top-16
    med_scores = []
    row_dict = {
        "id": "0",
        "mention": mention,
        "context": context,
        "gold": "",
        "subconcept": subconcept,
        "section": mv.section,
        "canon": mv.canon,
        "combos": mv.combos or [],
        "cluster": context,
        "cands": fused,
        "ranks": {
            "exact": [{c: j for j, c in enumerate(exact_hits[:50])}.get(c, -1) for c in fused],
            "sap": [{c: j for j, c in enumerate(sap_hits[0])}.get(c, -1) for c in fused],
            "bio": [{c: j for j, c in enumerate(bio_hits[0])}.get(c, -1) for c in fused],
            "bm25": [{c: j for j, c in enumerate(bm_hits[0])}.get(c, -1) for c in fused],
            "char": [{c: j for j, c in enumerate(ch_hits[0])}.get(c, -1) for c in fused],
            "knn": [-1] * len(fused),
        },
        "sap_scores": [float(sap_sc[0].get(c, 0.0)) for c in fused],
        "bio_scores": [float(bio_sc[0].get(c, 0.0)) for c in fused],
        "knn_scores": [0.0] * len(fused),
        "knn_max_sim": 0.0,
        "explicit_codes": mv.explicit_codes,
        "slots": mv.slots,
        "cues": mv.cues,
        "tag_probs": tag_probs,
    }
    if eng["medcpt"] is not None and fused:
        m_tok, m_mod, med_sec = eng["medcpt"]
        top_t = max(tag_probs, key=tag_probs.get) if tag_probs else ""
        q_str = format_query(row_dict, system, top_t, include_section=med_sec)
        docs = [doc_with_flags(ont.render_card(c, include_code=False), c, mv.explicit_codes) for c in fused[:16]]
        sc_t = score_batch(m_mod, m_tok, q_str, docs, 0, 0, max_len=384, is_seqcls=True)
        med_scores = sc_t.cpu().tolist()

    channels_top1 = []
    for lst in (exact_hits, sap_hits[0], bio_hits[0]):
        if lst and lst[0] not in channels_top1:
            channels_top1.append(lst[0])

    rec_k_90, rec_k_95 = None, None
    stacker = eng["stacker"] if mode == "sota" else None
    if stacker is not None and fused:
        sn_ont = _ENGINE["SNOMEDCT_US"]["ont"] if "SNOMEDCT_US" in _ENGINE else None
        rr4b_arg = [{"rr_scores": med_scores}] if med_scores else None
        X_one, _, _, _ = build_feature_matrix(
            [row_dict],
            None,
            rr4b_arg,
            None,
            ont,
            system,
            eng["train_mem"],
            sn_ont=sn_ont,
            cooc_map=stacker.get("cooc_map"),
            sc_tag_prior=stacker.get("sc_tag_prior"),
            sec_tag_prior=stacker.get("sec_tag_prior"),
            tag_prior=stacker.get("tag_prior"),
        )
        raw_probs = predict_stacker(
            stacker["clf"],
            X_one,
            lr_weight=stacker.get("lr_weight", 0.0),
            rank_weight=stacker.get("rank_weight", 0.0),
        )
        ranked, top_conf, _ = assemble_coder_list(
            fused,
            raw_probs,
            ont,
            system,
            stacker.get("legacy_headers", set()),
            row_dict,
            channels_top1=channels_top1,
            lambda_div=stacker.get("lambda_div", 0.25),
            sec_tag_prior=stacker.get("sec_tag_prior"),
            sc_tag_prior=stacker.get("sc_tag_prior"),
        )
        cal_top = float(stacker["iso"].predict([top_conf])[0])
        norm_p = scores_to_probs(raw_probs, temp=0.12)
        prob_map = {c: float(p) for c, p in zip(fused, norm_p)}
        ranked_probs = [prob_map.get(c, 0.0) for c in ranked[:10]]
        saps_cfg = stacker.get("saps")
        if saps_cfg and ranked_probs:
            rec_k_90 = saps_set_size(ranked_probs, saps_cfg["q90"], lam=saps_cfg.get("lam", 0.15), max_k=10)
            rec_k_95 = saps_set_size(ranked_probs, saps_cfg["q95"], lam=saps_cfg.get("lam", 0.15), max_k=10)
        prob_map[ranked[0]] = cal_top
        pairs = [(c, prob_map.get(c, 0.0)) for c in ranked]
    else:
        med_map = {c: s for c, s in zip(fused[:16], med_scores)}
        if med_map:
            m_vals = np.array(list(med_map.values()), dtype=float)
            sd = max(float(m_vals.std()), 1e-6)
            mu = float(m_vals.mean())
            med_z = {c: (s - mu) / sd for c, s in med_map.items()}
        else:
            med_z = {}
        scored = []
        for idx, c in enumerate(fused):
            s = (
                sap_sc[0].get(c, 0.4) * 2.2
                + bio_sc[0].get(c, 0.4) * 1.0
                + (0.6 if c in exact_hits else 0.0)
                + 1.0 / (idx + 2.0)
                + 0.7 * med_z.get(c, 0.0)
            )
            scored.append((s, c))
        scored.sort(key=lambda x: (-x[0], x[1]))
        ranked_codes = [c for _, c in scored]
        arr = np.array([s for s, _ in scored], dtype=float)
        probs = scores_to_probs(arr, temp=0.35)
        ranked, top_conf, _ = assemble_coder_list(
            ranked_codes,
            arr,
            ont,
            system,
            set(),
            row_dict,
            channels_top1=channels_top1,
            lambda_div=0.25,
        )
        prob_map = dict(zip(ranked_codes, probs.tolist()))
        pairs = [(c, prob_map.get(c, top_conf)) for c in ranked]

    results = []
    sn_ont = _ENGINE["SNOMEDCT_US"]["ont"] if "SNOMEDCT_US" in _ENGINE else None
    for c, p in pairs[:top_k]:
        info = ont.get_concept(c) or {}
        als = ont.get_aliases(c, limit=4)
        channels = []
        if c in exact_hits:
            channels.append("exact")
        if c in sap_hits[0][:20]:
            channels.append("sapbert_q")
        if c in bio_hits[0][:20]:
            channels.append("biolord")
        if c in bm_hits[0][:20]:
            channels.append("bm25")
        if c in ch_hits[0][:20]:
            channels.append("char")
        if med_scores and c in fused[:16]:
            channels.append("medcpt")
        crosswalk = [dotted_icd(t) for t, _ in sn_ont.nlm_icd_targets(c)[:3]] if (sn_ont and system == "SNOMEDCT_US") else []
        results.append({
            "rank": len(results) + 1,
            "code": dotted_icd(c) if system == "ICD10CM" else c,
            "preferred_name": info.get("pref_name", c),
            "confidence": round(float(p), 4),
            "semantic_tag": info.get("semantic_tag", ""),
            "is_billable": bool(info.get("is_billable", 1)) if system == "ICD10CM" else True,
            "ontology_path": ont.ancestor_path(c, max_hops=4),
            "synonyms": als,
            "channels": channels,
            "nlm_icd10_crosswalk": crosswalk,
        })

    top_conf = results[0]["confidence"] if results else 0.0
    return {
        "system": system,
        "mention_views": {"raw": mv.raw, "cleaned": mv.cleaned, "abbr": mv.abbr, "spelled": mv.spelled, "split": mv.split, "canon": mv.canon},
        "section": mv.section,
        "slots": mv.slots,
        "cues": mv.cues,
        "anchored_context": mv.anchored_context,
        "abstain_review": top_conf < 0.35,
        "recommended_k_90": rec_k_90,
        "recommended_k_95": rec_k_95,
        "candidates": results,
    }


@app.on_event("startup")
def _warmup_on_startup():
    if os.environ.get("TERMMAP_PRELOAD", "1") == "1":
        for sys_name in ("ICD10CM", "SNOMEDCT_US"):
            try:
                get_system_engine(sys_name)
            except Exception as exc:
                print(f"[Warmup] Skipped {sys_name}: {exc}", flush=True)


@app.get("/", response_class=HTMLResponse)
def home():
    return (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    return {"status": "ok", "cuda": torch.cuda.is_available(), "loaded_systems": list(_ENGINE.keys())}


@app.get("/api/benchmarks")
def benchmarks():
    for p in (
        ROOT / "artifacts" / "metrics" / "all_benchmarks.json",
        NVME / "runs" / "final_test" / "all_benchmarks.json",
        ROOT / "artifacts" / "metrics" / "n0_baseline.json",
    ):
        if p.exists():
            return json.loads(p.read_text())
    return {}


@app.post("/api/map")
def api_map(req: MapRequest):
    if not req.mention.strip():
        raise HTTPException(status_code=400, detail="mention is required")
    systems = ["ICD10CM", "SNOMEDCT_US"] if req.vocabulary == "dual" else [req.vocabulary]
    out = {
        sys_name: map_single(
            req.mention, req.context, sys_name, top_k=min(max(req.top_k, 1), 20), mode=req.mode, subconcept=req.subconcept
        )
        for sys_name in systems
    }
    return JSONResponse({"query": req.mention, "vocabulary": req.vocabulary, "mode": req.mode, "results": out})


@app.post("/api/batch")
async def api_batch(file: UploadFile = File(...)):
    raw = (await file.read()).decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(raw))
    out_buf = io.StringIO()
    writer = csv.writer(out_buf)
    writer.writerow(["chunk_id", "clinical_entity", "icd10cm_code", "snomed_code", "confidence_icd", "confidence_snomed", "review_flag"])
    for i, r in enumerate(reader):
        cid = str(r.get("chunk_id", i))
        ent = r.get("clinical_entity") or r.get("entity") or ""
        ctx = r.get("chunk_text", "")
        icd_r = map_single(ent, ctx, "ICD10CM", top_k=5)
        sn_r = map_single(ent, ctx, "SNOMEDCT_US", top_k=5)
        ic = icd_r["candidates"][0] if icd_r["candidates"] else {"code": "", "confidence": 0.0}
        sc = sn_r["candidates"][0] if sn_r["candidates"] else {"code": "", "confidence": 0.0}
        flag = icd_r["abstain_review"] or sn_r["abstain_review"]
        writer.writerow([cid, ent, str(ic["code"]), str(sc["code"]), ic["confidence"], sc["confidence"], int(flag)])
    out_buf.seek(0)
    return StreamingResponse(iter([out_buf.getvalue()]), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=predictions.csv"})
