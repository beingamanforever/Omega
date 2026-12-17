"""Unit tests for TermMap-Omega preprocessing, splits, ontology, and evaluation."""
import sqlite3
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loaders import chunk_split, dotted_icd, norm_code
from src.evaluate import bootstrap_ci, evaluate_official_bioel, evaluate_predictions
from src.ontology import OntologyDB
from src.postprocess import assemble_coder_list, fit_saps_conformal, saps_set_size
from src.preprocess import (
    anchor_context_spans,
    build_mention_views,
    canonicalize_luinorm,
    clean_text,
    detect_section,
    extract_note_abbreviations,
    guarded_spell,
)


def test_preprocess_views_and_protection():
    ctx = "Past medical history of Congestive heart failure (CHF) and left knee osteoarthritis. No chest pain."
    mv = build_mention_views("CHF", ctx)
    assert "congestive heart failure" in mv.abbr
    assert mv.cues["negation"] is False  # Clause-scoped: "No chest pain." must NOT bleed onto CHF
    assert mv.slots["laterality"] == "left"
    assert "[M]CHF[/M]" in mv.anchored_context

    mv_cp = build_mention_views("chest pain", ctx)
    assert mv_cp.cues["negation"] is True

    # Pseudo-negation & active vs resolved history
    mv_dm = build_mention_views("diabetes", "Assessment and Plan: Type 2 diabetes without complications.")
    assert mv_dm.cues["negation"] is False
    assert mv_dm.section == "ASSESSMENT_PLAN"

    mv_pmh = build_mention_views("hypertension", "PMH: hypertension on lisinopril.")
    assert mv_pmh.cues["personal_history_resolved"] is False
    mv_res = build_mention_views("pneumonia", "History of resolved pneumonia in 2019.")
    assert mv_res.cues["personal_history_resolved"] is True

    # Antipair guard & LuiNorm
    vocab = {"hyperthermia", "hypothermia", "hypertension", "hypotension", "pneumonia"}
    assert guarded_spell("hypothermia", vocab) == "hypothermia"
    assert guarded_spell("hypotension", vocab) == "hypotension"
    canon, _ = canonicalize_luinorm("Bilateral Pleural Effusions")
    assert "effusion" in canon

    _, _, ms, _ = anchor_context_spans("asthma", "Discharge Diagnosis:\nAsthma exacerbation")
    assert detect_section(clean_text("Discharge Diagnosis:\nAsthma exacerbation"), ms) == "ASSESSMENT_PLAN"

    # Ambiguous MS should resolve differently by context
    ms_neuro = build_mention_views("MS", "Brain MRI shows demyelinating plaques consistent with MS.")
    ms_card = build_mention_views("MS", "Echo shows severe mitral valve stenosis (MS).")
    assert ms_neuro.abbr == "multiple sclerosis"
    assert "mitral" in ms_card.abbr and "stenosis" in ms_card.abbr

    # Concatenated token + clinical qualifiers protected
    mv2 = build_mention_views("chronickidney dis stg 3", "Patient has chronickidney dis stg 3.", {"chronic", "kidney"})
    assert "chronic kidney" in mv2.split
    assert mv2.slots["stage"] == "3"
    assert "3" in mv2.spelled


def test_note_abbr():
    m = extract_note_abbreviations("Dx: Type 2 diabetes mellitus (T2DM) and Acute kidney injury (AKI).")
    assert m["t2dm"] == "type 2 diabetes mellitus"
    assert m["aki"] == "acute kidney injury"


def test_codes_and_splits():
    assert norm_code("ICD10CM", "e11.65") == "E1165"
    assert dotted_icd("E1165") == "E11.65"
    assert dotted_icd("I10") == "I10"
    assert chunk_split("note A") == chunk_split("note A")


def test_eval_metrics():
    rows = [
        {"gold": "E1165", "cluster": "c1"},
        {"gold": "I10", "cluster": "c2"},
        {"gold": "N1830", "cluster": "c3"},
    ]
    preds = [["E1165", "E119"], ["I11", "I10"], ["N189", "N1830"]]
    res = evaluate_predictions(rows, preds, train_codes={"E1165", "I10"}, train_code_counts=Counter({"E1165": 10, "I10": 2}), confidences=[0.95, 0.70, 0.40], ks=(1, 5))
    assert abs(res["acc@1"] - 1 / 3) < 1e-6
    assert abs(res["recall@5"] - 1.0) < 1e-6
    assert res["unseen_n"] == 1 and res["unseen_acc@1"] == 0.0
    assert res["precision_at_coverage"]["33%" if "33%" in res["precision_at_coverage"] else "50%"] >= 0.5
    lo, hi = bootstrap_ci([1, 0, 1], ["a", "b", "c"], n_boot=50)
    assert 0.0 <= lo <= hi <= 1.0

    bio = evaluate_official_bioel(
        [{"parts": ["a", "b"], "gold": "D1"}],
        {"a": [0, 1], "b": [2, 1]},
        [["D1"], ["D2"], ["D1|D3"]],
    )
    assert bio["lenient_acc1"] == 100.0 and bio["strict_acc1"] == 100.0


def test_postprocess_top1_lock_and_saps():
    with tempfile.TemporaryDirectory() as td:
        dbp = Path(td) / "icd.sqlite"
        con = sqlite3.connect(dbp)
        con.executescript(
            """
            CREATE TABLE concepts (
                code TEXT PRIMARY KEY, system TEXT, pref_name TEXT, semantic_tag TEXT,
                parent TEXT, is_billable INTEGER, unspec_child TEXT, replaced_by TEXT, notes_json TEXT
            );
            CREATE TABLE aliases (id INTEGER PRIMARY KEY AUTOINCREMENT, alias TEXT, code TEXT, source TEXT);
            INSERT INTO concepts VALUES ('E119','ICD10CM','Type 2 diabetes mellitus without complications','','E11',1,'','','');
            INSERT INTO concepts VALUES ('E1165','ICD10CM','Type 2 diabetes mellitus with hyperglycemia','','E11',1,'','','');
            INSERT INTO concepts VALUES ('E118','ICD10CM','Type 2 diabetes mellitus with unspecified complications','','E11',1,'','','');
            """
        )
        con.commit()
        con.close()
        ont = OntologyDB(dbp, "ICD10CM")
        cands = ["E1165", "E119", "E118"]
        scores = np.array([3.0, 1.5, 1.0], dtype=np.float32)
        rk0, _, _ = assemble_coder_list(cands, scores, ont, "ICD10CM", set(), {"mention": "t2dm", "context": ""}, lambda_div=0.0)
        rk1, _, _ = assemble_coder_list(
            cands, scores, ont, "ICD10CM", set(), {"mention": "t2dm", "context": ""}, channels_top1=["E118"], lambda_div=0.25
        )
        assert rk0[0] == "E1165" and rk1[0] == "E1165"
        assert set(rk1) == set(cands)

    saps = fit_saps_conformal([[0.85, 0.10, 0.05], [0.55, 0.30, 0.15], [0.40, 0.35, 0.25]], [1, 2, 1])
    assert saps["cov90_emp"] >= 0.66
    assert 1 <= saps_set_size([0.50, 0.30, 0.20], saps["q90"], lam=saps["lam"], max_k=10) <= 10


if __name__ == "__main__":
    test_preprocess_views_and_protection()
    test_note_abbr()
    test_codes_and_splits()
    test_eval_metrics()
    test_postprocess_top1_lock_and_saps()
    print("ALL TESTS PASSED")
