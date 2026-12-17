"""Deterministic one-command batch predictor & strict schema validator."""
import argparse
import csv
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from app.server import get_system_engine, map_single


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_csv")
    ap.add_argument("output_csv")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--mode", default="fast", choices=["fast", "sota"])
    args = ap.parse_args()

    random.seed(13)
    np.random.seed(13)
    torch.manual_seed(13)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(13)

    # Warm up both engines deterministically
    icd_ont = get_system_engine("ICD10CM")["ont"]
    sn_ont = get_system_engine("SNOMEDCT_US")["ont"]

    with open(args.input_csv, newline="", encoding="utf-8", errors="replace") as f:
        rows = list(csv.DictReader(f))

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    latencies_ms = []
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["chunk_id", "clinical_entity", "icd10cm_code", "snomed_code"])
        for i, r in enumerate(rows):
            t0 = time.perf_counter()
            cid = str(r.get("chunk_id", i))
            ent = str(r.get("clinical_entity") or r.get("entity") or "")
            ctx = str(r.get("chunk_text") or "")
            icd_res = map_single(ent, ctx, "ICD10CM", top_k=args.top_k, mode=args.mode)["candidates"]
            sn_res = map_single(ent, ctx, "SNOMEDCT_US", top_k=args.top_k, mode=args.mode)["candidates"]
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            icd_code = icd_res[0]["code"] if icd_res else ""
            sn_code = str(sn_res[0]["code"]) if sn_res else ""
            assert icd_code and icd_ont.get_concept(icd_code.replace(".", "").upper()), f"Illegal ICD: {icd_code}"
            assert sn_code and sn_ont.get_concept(sn_code), f"Illegal SNOMED: {sn_code}"
            w.writerow([cid, ent, icd_code, sn_code])

    if latencies_ms:
        arr = np.asarray(latencies_ms)
        print(
            f"Validated & wrote {len(rows)} predictions -> {out_path} | "
            f"p50={np.percentile(arr, 50):.1f}ms p95={np.percentile(arr, 95):.1f}ms (dual)"
        )
    else:
        print(f"Validated & wrote 0 predictions -> {out_path}")


if __name__ == "__main__":
    main()
