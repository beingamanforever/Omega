"""Slice 0 Baseline N0 runner: verify zero-shot SapBERT parity on Track A DEV and Track B official splits."""
import argparse
import json
from collections import Counter
from pathlib import Path

from src.data_loaders import load_clinical_rows, load_official_dict, load_official_queries
from src.evaluate import evaluate_official_bioel, evaluate_predictions
from src.retrieve import dense_topk_concepts, encode_texts, load_encoder


def run_track_a_baseline(data_dir: Path, cache_dir: Path, model_name: str, split: str = "dev", pooling: str = "cls") -> dict:
    import pandas as pd
    tok, model = load_encoder(model_name, "cuda")
    results = {}
    for system in ("ICD10CM", "SNOMEDCT_US"):
        if system == "ICD10CM":
            df = pd.read_excel(data_dir / "clinical" / "icd10cm_codes.xlsx", dtype=str).dropna()
            df = df[~df["Code"].str.contains("-")]
            aliases = [str(x).strip() for x in df["Description"]]
            concepts = [[str(c).replace(".", "").upper()] for c in df["Code"]]
        else:
            df = pd.read_excel(data_dir / "clinical" / "SNOMEDCT_US_codes_and_descriptions.xlsx", sheet_name="SNOMED codes", dtype=str).dropna()
            aliases = [str(x).strip() for x in df["description"]]
            concepts = [[str(c).strip()] for c in df["snomed_code"]]

        tr = load_clinical_rows(data_dir, system, "train")
        dv = load_clinical_rows(data_dir, system, split)
        train_codes = {r["gold"] for r in tr}
        train_counts = Counter(r["gold"] for r in tr)

        dict_mm = cache_dir / f"zs_{model_name.replace('/', '__')}_{system}.npy"
        d_vecs = encode_texts(aliases, tok, model, "cuda", max_length=25, pooling=pooling, out_memmap=dict_mm)
        q_vecs = encode_texts([r["mention"] for r in dv], tok, model, "cuda", max_length=25, pooling=pooling)
        preds, _ = dense_topk_concepts(q_vecs, d_vecs, concepts, top_k=64)
        res = evaluate_predictions(dv, preds, train_codes=train_codes, train_code_counts=train_counts)
        if system == "SNOMEDCT_US":
            diag_idx = [i for i, r in enumerate(dv) if r["subconcept"] == "DiagnosisCode"]
            diag_res = evaluate_predictions([dv[i] for i in diag_idx], [preds[i] for i in diag_idx], train_codes=train_codes)
            res["diag_acc@1"] = diag_res["acc@1"]
            res["diag_n"] = diag_res["n"]
        results[system] = res
        print(f"[Track A {split} {system} ZS {model_name}] n={res['n']} acc@1={res['acc@1']*100:.2f}% r@64={res['recall@64']*100:.2f}% unseen={res.get('unseen_acc@1',0)*100:.2f}%")
    return results


def run_track_b_baseline(data_dir: Path, model_name: str) -> dict:
    tok, model = load_encoder(model_name, "cuda")
    bench = data_dir / "bench"
    jobs = [
        ("ncbi-disease", bench / "ncbi-disease/test_dictionary.txt", bench / "ncbi-disease/processed_test_askapatient" if False else bench / "ncbi-disease/processed_test"),
        ("bc5cdr-disease", bench / "bc5cdr-disease/test_dictionary.txt", bench / "bc5cdr-disease/processed_test"),
        ("bc5cdr-chemical", bench / "bc5cdr-chemical/test_dictionary.txt", bench / "bc5cdr-chemical/processed_test"),
        ("cometa-stratified_general", data_dir / "cometa/COMETA_id_sf_dictionary.txt", data_dir / "cometa/splits/stratified_general/test.csv"),
    ]
    out = {}
    for name, dpath, qpath in jobs:
        if not dpath.exists() or not qpath.exists():
            print(f"[SKIP] {name}: missing {dpath} or {qpath}")
            continue
        aliases, concepts = load_official_dict(dpath)
        queries = load_official_queries(qpath)
        unique_parts = list(dict.fromkeys(p for q in queries for p in q["parts"]))
        d_vecs = encode_texts(aliases, tok, model, "cuda", max_length=25)
        q_vecs = encode_texts(unique_parts, tok, model, "cuda", max_length=25)
        # Rank alias IDs directly for lenient/strict parity check
        import torch
        q_t = torch.from_numpy(q_vecs).cuda().half()
        d_t = torch.from_numpy(d_vecs).cuda().half()
        ranked_ids = {}
        for i in range(0, len(unique_parts), 256):
            sims = q_t[i : i + 256] @ d_t.T
            ids = torch.topk(sims, k=min(20, len(aliases)), dim=1).indices.cpu().tolist()
            for p, r_ids in zip(unique_parts[i : i + 256], ids):
                ranked_ids[p] = r_ids
        res = evaluate_official_bioel(queries, ranked_ids, concepts)
        out[name] = res
        print(f"[Track B {name}] n={res['n']} lenient@1={res['lenient_acc1']:.2f} @5={res['lenient_acc5']:.2f} | strict@1={res['strict_acc1']:.2f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="cambridgeltl/SapBERT-from-PubMedBERT-fulltext")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--pooling", default="cls", choices=["cls", "mean"])
    ap.add_argument("--track-a-only", action="store_true")
    args = ap.parse_args()
    out = {
        "track_a": run_track_a_baseline(Path(args.data_dir), Path(args.cache_dir), args.model, args.split, args.pooling),
    }
    if not args.track_a_only:
        out["track_b"] = run_track_b_baseline(Path(args.data_dir), args.model)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("Saved baseline N0 ->", args.out)


if __name__ == "__main__":
    main()
