"""Build out-of-core SQLite ontologies + verify coverage on Track A codes."""
import argparse
import json
from pathlib import Path

from src.data_loaders import load_clinical_rows
from src.ontology import OntologyDB, build_icd_sqlite, build_snomed_sqlite


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--db-dir", required=True)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    db_dir = Path(args.db_dir)

    icd_stats = build_icd_sqlite(data_dir, db_dir / "icd10cm.sqlite")
    print("ICD SQLite:", icd_stats)
    sn_stats = build_snomed_sqlite(data_dir, db_dir / "snomed.sqlite")
    print("SNOMED SQLite:", sn_stats)

    # Coverage check needs the labelled clinical mentions, which are not public.
    if not (data_dir / "clinical" / "mentions.csv").exists():
        return

    # Verify RF2 parent & NLM crosswalk coverage on Track A codes
    icd_ont = OntologyDB(db_dir / "icd10cm.sqlite", "ICD10CM")
    sn_ont = OntologyDB(db_dir / "snomed.sqlite", "SNOMEDCT_US")

    icd_rows = load_clinical_rows(data_dir, "ICD10CM", "all")
    sn_rows = load_clinical_rows(data_dir, "SNOMEDCT_US", "all")

    icd_cov = sum(bool(icd_ont.get_concept(r["gold"])) for r in icd_rows)
    sn_cov = sum(bool(sn_ont.get_concept(r["gold"])) for r in sn_rows)
    sn_par = sum(bool(sn_ont.parents(r["gold"])) for r in sn_rows)
    sn_nlm = sum(bool(sn_ont.nlm_icd_targets(r["gold"])) for r in sn_rows)
    print(f"Track A ICD coverage: {icd_cov}/{len(icd_rows)} ({100*icd_cov/len(icd_rows):.2f}%)")
    print(f"Track A SNOMED coverage: {sn_cov}/{len(sn_rows)} ({100*sn_cov/len(sn_rows):.2f}%)")
    print(f"Track A SNOMED RF2 IS-A parent coverage: {sn_par}/{len(sn_rows)} ({100*sn_par/len(sn_rows):.2f}%)")
    print(f"Track A SNOMED NLM ICD-10 map coverage: {sn_nlm}/{len(sn_rows)} ({100*sn_nlm/len(sn_rows):.2f}%)")

    # Save aggregate summary
    out = {
        "icd_sqlite": icd_stats,
        "snomed_sqlite": sn_stats,
        "track_a_icd_cov": icd_cov / len(icd_rows),
        "track_a_snomed_cov": sn_cov / len(sn_rows),
        "track_a_snomed_rf2_parent_cov": sn_par / len(sn_rows),
        "track_a_snomed_nlm_map_cov": sn_nlm / len(sn_rows),
    }
    (db_dir / "ontology_stats.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
