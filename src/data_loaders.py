"""Unified dataset loaders for Track A (Dual Clinical Terminologies) and Track B (Official BioEL benchmarks)."""
import collections
import csv
import glob
import gzip
import os
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

csv.field_size_limit(10_000_000)

ST21PV_TUIS = {
    "T005", "T007", "T017", "T022", "T031", "T033", "T037", "T038", "T058", "T062", "T074",
    "T082", "T091", "T092", "T097", "T098", "T103", "T168", "T170", "T201", "T204",
}


def norm_code(system: str, code: str) -> str:
    c = str(code or "").strip()
    if system in ("ICD10CM", "icd10cm"):
        return c.replace(".", "").upper()
    return c


def dotted_icd(code: str) -> str:
    c = str(code or "").strip().replace(".", "").upper()
    return c if len(c) <= 3 else f"{c[:3]}.{c[3:]}"


def parse_code_set(field: str) -> set[str]:
    return {x.strip() for x in str(field or "").replace("+", "|").split("|") if x.strip()}


def chunk_split(chunk_text: str) -> str:
    """Deterministic CRC32 chunk-grouped 70/15/15 split by clinical note chunk."""
    b = zlib.crc32(str(chunk_text or "").encode("utf-8")) % 100
    return "train" if b < 70 else "dev" if b < 85 else "test"


def load_hackathon_rows(data_dir: Path, system: str, part: str = "all") -> list[dict]:
    """Load Track A rows for coding_system in {'ICD10CM', 'SNOMEDCT_US'} and part in {'train', 'dev', 'test', 'all'}."""
    import pandas as pd
    df = pd.read_csv(data_dir / "hackathon" / "hackathon_train.csv", dtype=str).fillna("")
    df = df[df["coding_system"] == system]
    out = []
    for idx, r in df.iterrows():
        sp = chunk_split(r["chunk_text"])
        if part != "all" and sp != part:
            continue
        out.append({
            "id": str(idx),
            "mention": r["entity"].strip(),
            "context": r["chunk_text"].strip(),
            "gold": norm_code(system, r["code"]),
            "subconcept": r["subconcept"].strip(),
            "display": r["display"].strip(),
            "split": sp,
            "cluster": r["chunk_text"],
        })
    return out


def split_field(field: str, hierarchy_nodes: set[str] | frozenset[str] = ()) -> list[str]:
    """Split composite dictionary entries on hierarchy nodes (BioSyn/SapBERT convention)."""
    ids = list(dict.fromkeys(field.replace("+", "|").split("|")))
    keep = [c for c in ids if c in hierarchy_nodes]
    if len(keep) < 2:
        return [field]
    alias = [c for c in ids if c not in hierarchy_nodes]
    return ["|".join([c] + alias) for c in keep]


def load_official_dict(path: Path, hierarchy_nodes: set[str] | frozenset[str] = ()) -> tuple[list[str], list[list[str]]]:
    """Load official 'code||name' dictionary without cross-KB contamination."""
    by_name: dict[str, list[str]] = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or "||" not in line:
                continue
            field, name = line.split("||", 1)
            if field.lower() == "cui-less":
                continue
            seen = by_name.setdefault(name.lower(), [])
            for c in split_field(field, hierarchy_nodes):
                if c not in seen:
                    seen.append(c)
    return list(by_name.keys()), list(by_name.values())


def load_official_queries(path: Path, specific: bool | None = None) -> list[dict]:
    """Load BioSyn (.concept dir), COMETA (.csv), or 'code||mention' query files."""
    rows = []
    p = Path(path)
    use_spec = ("specific" in str(p).lower()) if specific is None else specific
    if p.is_dir():
        for fn in sorted(glob.glob(str(p / "*.concept"))):
            pmid = Path(fn).stem
            with open(fn, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if not line.strip():
                        continue
                    x = line.strip().split("||")
                    code = x[4].strip()
                    if code.lower() == "cui-less":
                        continue
                    parts = [m.strip().lower() for m in x[3].replace("+", "|").split("|") if m.strip()]
                    rows.append({
                        "id": f"{pmid}:{x[1]}",
                        "mention": x[3].strip(),
                        "parts": parts,
                        "context": "",
                        "gold": code,
                        "cluster": pmid,
                        "semantic_type": x[2].strip() if len(x) > 2 else "",
                    })
    elif p.suffix == ".csv":
        with open(p, encoding="utf-8", errors="replace") as f:
            for i, r in enumerate(csv.DictReader(f, delimiter="\t")):
                if use_spec:
                    code = (r.get("Specific SNOMED ID") or r.get("General SNOMED ID") or "").strip()
                else:
                    code = (r.get("General SNOMED ID") or r.get("Specific SNOMED ID") or "").strip()
                if not code or code.lower() == "cui-less":
                    continue
                term = r["Term"].strip()
                rows.append({
                    "id": str(i),
                    "mention": term,
                    "parts": [term.lower()],
                    "context": r.get("Example", "").strip(),
                    "gold": code,
                    "cluster": r.get("Example", term)[:80],
                    "semantic_type": "",
                })
    else:
        with open(p, encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line or "||" not in line:
                    continue
                c, m = line.split("||", 1)
                if c.strip().lower() == "cui-less":
                    continue
                rows.append({
                    "id": str(i),
                    "mention": m.strip(),
                    "parts": [m.strip().lower()],
                    "context": "",
                    "gold": c.strip(),
                    "cluster": str(i),
                    "semantic_type": "",
                })
    return rows


def load_askapatient_queries(path: Path) -> list[dict]:
    """Load AskAPatient tab-delimited rows: code\\tcanonical\\tmention."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 3:
                continue
            code, _, mention = cols[0].strip(), cols[1].strip(), cols[2].strip()
            if not code or not mention:
                continue
            rows.append({
                "id": str(i),
                "mention": mention,
                "parts": [mention.lower()],
                "context": "",
                "gold": code,
                "cluster": f"{code}_{i}",
                "semantic_type": "",
            })
    return rows


def load_medmentions_st21pv(data_dir: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Load official MedMentions ST21pv train/dev/test splits from PubTator gzip + PMID files."""
    mm_dir = data_dir / "medmentions"
    tr_pmids = {l.strip() for l in open(mm_dir / "pmids_trng.txt", encoding="utf-8") if l.strip()}
    dv_pmids = {l.strip() for l in open(mm_dir / "pmids_dev.txt", encoding="utf-8") if l.strip()}
    te_pmids = {l.strip() for l in open(mm_dir / "pmids_test.txt", encoding="utf-8") if l.strip()}
    tr, dv, te = [], [], []
    with gzip.open(mm_dir / "st21pv.txt.gz", "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line or "|t|" in line or "|a|" in line:
                continue
            cols = line.split("\t")
            if len(cols) < 6:
                continue
            pmid, start, _, mention, tui, cui_raw = cols[:6]
            cui = cui_raw.replace("UMLS:", "").strip()
            if not cui:
                continue
            rec = {
                "id": f"{pmid}:{start}",
                "mention": mention.strip(),
                "parts": [mention.strip().lower()],
                "context": "",
                "gold": cui,
                "cluster": pmid,
                "semantic_type": tui.strip(),
            }
            if pmid in tr_pmids:
                tr.append(rec)
            elif pmid in dv_pmids:
                dv.append(rec)
            elif pmid in te_pmids:
                te.append(rec)
    return tr, dv, te


def load_umls2017_st21pv_dict(data_dir: Path) -> tuple[list[str], list[list[str]]]:
    """Load frozen UMLS 2017AA ENG dictionary restricted strictly to ST21pv semantic types."""
    umls = data_dir / "umls2017"
    st21_cuis = set()
    with open(umls / "MRSTY.RRF", encoding="utf-8", errors="replace") as f:
        for line in f:
            cols = line.split("|")
            if len(cols) >= 2 and cols[1] in ST21PV_TUIS:
                st21_cuis.add(cols[0])
    by_name: dict[str, list[str]] = {}
    with open(umls / "MRCONSO.RRF", encoding="utf-8", errors="replace") as f:
        for line in f:
            cols = line.split("|")
            if len(cols) >= 15 and cols[1] == "ENG" and cols[0] in st21_cuis:
                cui, name = cols[0], cols[14].strip()
                if not name:
                    continue
                low = name.lower()
                seen = by_name.setdefault(low, [])
                if cui not in seen:
                    seen.append(cui)
    return list(by_name.keys()), list(by_name.values())


def load_cdc_icd_dict_and_splits(data_dir: Path, split: str = "grouped") -> tuple[list[str], list[list[str]], list[dict], list[dict], list[dict]]:
    """Load CDC FY2027 Tabular-only dictionary (ZERO Index phrases) + CDC Index TSV splits."""
    root = data_dir / "icd10cm"
    codes_txt = root / "code_descriptions" / "icd10cm-code-descriptions-2027" / "icd10cm-codes-2027.txt"
    tab_xml = root / "table_and_index" / "icd10cm-table-and-index-2027" / "icd10cm-tabular_-2027.xml"
    by_name: dict[str, list[str]] = {}
    billable = set()
    for line in open(codes_txt, encoding="utf-8", errors="replace"):
        parts = line.rstrip("\n").split(None, 1)
        if len(parts) < 2:
            continue
        code = norm_code("ICD10CM", parts[0])
        title = parts[1].strip()
        billable.add(code)
        seen = by_name.setdefault(title.lower(), [])
        if code not in seen:
            seen.append(code)
    if tab_xml.exists():
        for diag in ET.parse(tab_xml).getroot().iter("diag"):
            c_raw = diag.findtext("name") or ""
            code = norm_code("ICD10CM", c_raw)
            if code in billable and diag.find("diag") is None:
                for note in diag.findall("inclusionTerm/note"):
                    txt = "".join(note.itertext()).strip()
                    if txt:
                        seen = by_name.setdefault(txt.lower(), [])
                        if code not in seen:
                            seen.append(code)

    def read_tsv(p: Path) -> list[dict]:
        out = []
        with open(p, encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                term = r["Term"].strip()
                code = norm_code("ICD10CM", r["Specific ICD10CM Code"])
                out.append({
                    "id": str(r["ID"]),
                    "mention": term,
                    "parts": [term.lower()],
                    "context": "",
                    "gold": code,
                    "cluster": r.get("Main Term", term),
                    "semantic_type": "",
                })
        return out

    sp_dir = root / "splits" / split
    return (
        list(by_name.keys()),
        list(by_name.values()),
        read_tsv(sp_dir / "train.tsv"),
        read_tsv(sp_dir / "dev.tsv"),
        read_tsv(sp_dir / "test.tsv"),
    )
