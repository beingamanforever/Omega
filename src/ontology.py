"""Out-of-core SQLite-backed clinical ontologies (ICD-10-CM FY2027, SNOMED CT US 2026-09 RF2, MeSH 2016)
plus ontology candidate cards and pairwise attribute diffs.
"""
import collections
import glob
import json
import re
import sqlite3
import xml.etree.ElementTree as ET
from pathlib import Path

from src.data_loaders import norm_code, parse_code_set
from src.preprocess import extract_slots

IS_A_TYPE = "116680003"
SAME_AS_REFSET = "900000000000527005"
REPLACED_BY_REFSET = "900000000000526001"
NOTE_TAGS = ["inclusionTerm", "includes", "excludes1", "excludes2", "codeFirst", "useAdditionalCode"]
UMLS_SYN_SABS = {"ICD10CM", "SNOMEDCT_US", "CHV", "MSH", "MDR", "NCI", "CSP"}


def load_umls_bridged_synonyms(
    umls_dir: Path,
    target_sab: str,
    valid_codes: set[str],
    max_codes_per_cui: int = 2,
    max_per_code: int = 6,
) -> dict[str, list[str]]:
    """Stream UMLS 2017AA MRCONSO.RRF in 2 passes to bridge unambiguous English medical synonyms."""
    mrconso = umls_dir / "MRCONSO.RRF"
    if not mrconso.exists():
        return {}
    cui_codes: dict[str, set[str]] = collections.defaultdict(set)
    with open(mrconso, encoding="utf-8", errors="replace") as f:
        for line in f:
            cols = line.split("|")
            if len(cols) >= 15 and cols[11] == target_sab:
                nc = norm_code(target_sab, cols[13])
                if nc in valid_codes:
                    cui_codes[cols[0]].add(nc)
    unambig = {cui: list(codes) for cui, codes in cui_codes.items() if 1 <= len(codes) <= max_codes_per_cui}
    del cui_codes
    if not unambig:
        return {}

    out: dict[str, list[str]] = collections.defaultdict(list)
    seen: dict[str, set[str]] = collections.defaultdict(set)
    with open(mrconso, encoding="utf-8", errors="replace") as f:
        for line in f:
            cols = line.split("|")
            if len(cols) < 15 or cols[1] != "ENG" or cols[11] not in UMLS_SYN_SABS:
                continue
            codes = unambig.get(cols[0])
            if not codes:
                continue
            txt = " ".join(cols[14].strip().split())
            if len(txt) < 3 or len(txt) > 100:
                continue
            low = txt.lower()
            for c in codes:
                if len(out[c]) < max_per_code and low not in seen[c]:
                    seen[c].add(low)
                    out[c].append(txt)
    return out


def build_icd_sqlite(data_dir: Path, db_path: Path) -> dict:
    """Compile supplied icd10cm_codes.xlsx + CDC FY2027 Tabular & Index XML into SQLite (<100 MB RAM)."""
    import pandas as pd

    hack_xlsx = data_dir / "hackathon" / "icd10cm_codes.xlsx"
    tabular_xml = data_dir / "icd10cm/table_and_index/icd10cm-table-and-index-2027/icd10cm-tabular_-2027.xml"
    index_dir = data_dir / "icd10cm/table_and_index/icd10cm-table-and-index-2027"
    index_xml = index_dir / "icd10cm-index-2027.xml"
    eindex_xml = index_dir / "icd10cm-eindex-2027.xml"
    neoplasm_xml = index_dir / "icd10cm-neoplasm-2027.xml"
    drug_xml = index_dir / "icd10cm-drug-2027.xml"
    order_txt = data_dir / "icd10cm/code_descriptions/icd10cm-code-descriptions-2027/icd10cm-order-2027.txt"

    billable_set = set()
    order_long = {}
    if order_txt.exists():
        with open(order_txt, encoding="utf-8", errors="replace") as f:
            for line in f:
                if len(line) < 78:
                    continue
                c = line[6:13].strip().upper()
                if line[14:15] == "1":
                    billable_set.add(c)
                ld = line[77:].strip()
                if c and ld:
                    order_long[c] = ld

    df = pd.read_excel(hack_xlsx, dtype=str).dropna()
    df = df[~df["Code"].str.contains("-")]
    supplied = {}
    for c, d in zip(df["Code"], df["Description"]):
        nc = norm_code("ICD10CM", c)
        supplied.setdefault(nc, str(d).strip())

    # Parse CDC FY2027 tabular tree
    nodes = {}
    children = collections.defaultdict(list)
    notes_map = collections.defaultdict(dict)

    def add_node(code, title, parent, elem=None):
        if parent == code:
            parent = None
        if code in nodes:
            return
        nodes[code] = (title, parent)
        if parent:
            children[parent].append(code)
        if elem is not None:
            for t in NOTE_TAGS:
                vals = ["".join(n.itertext()).strip() for n in elem.findall(f"{t}/note")]
                if vals:
                    notes_map[code][t] = vals

    def walk_diag(diag, parent):
        code = diag.findtext("name").replace(".", "").upper()
        add_node(code, (diag.findtext("desc") or "").strip(), parent, diag)
        for ch in diag.findall("diag"):
            walk_diag(ch, code)

    if tabular_xml.exists():
        root = ET.parse(tabular_xml).getroot()
        for ch in root.findall("chapter"):
            cid = f"CH_{ch.findtext('name')}"
            add_node(cid, (ch.findtext("desc") or "").strip(), None)
            for sec in ch.findall("section"):
                sid = sec.get("id")
                add_node(sid, (sec.findtext("desc") or "").strip(), cid)
                for d in sec.findall("diag"):
                    walk_diag(d, sid)

    # Ensure every supplied code sits in the tree (7th-char extensions attach to longest prefix)
    for code, desc in supplied.items():
        if code not in nodes:
            parent = next((code[:k] for k in range(len(code) - 1, 2, -1) if code[:k] in nodes), None)
            add_node(code, desc, parent)

    # Collect aliases: supplied description + CDC full long description + leaf inclusion terms + CDC Index/EIndex/Neoplasm/Drug
    aliases = collections.defaultdict(list)
    for c, d in supplied.items():
        aliases[c].append((d, "supplied"))
        if c in order_long:
            aliases[c].append((order_long[c], "cdc_long"))
    for c, nm in notes_map.items():
        if c in supplied and not children.get(c):
            for inc in nm.get("inclusionTerm", []):
                aliases[c].append((inc, "inclusion"))

    def clean_idx_title(elem) -> str:
        title_el = elem.find("title")
        if title_el is None:
            return ""
        raw = " ".join("".join(title_el.itertext()).split())
        return re.sub(r"([A-Za-z0-9])\(", r"\1 (", raw)

    def parse_index_xml(xml_path: Path, src_tag: str):
        if not xml_path.exists():
            return
        idx_root = ET.parse(xml_path).getroot()

        def walk_idx(elem, prefix):
            t = clean_idx_title(elem)
            path = f"{prefix}, {t}".strip(", ") if t else prefix
            code_el = elem.find("code")
            if code_el is not None and code_el.text:
                nc = norm_code("ICD10CM", code_el.text)
                if nc in supplied and not nc.endswith("-"):
                    aliases[nc].append((path, src_tag))
            for sub in elem.findall("term"):
                walk_idx(sub, path)

        for mt in idx_root.iter("mainTerm"):
            walk_idx(mt, "")

    def parse_table_xml(xml_path: Path, src_tag: str):
        if not xml_path.exists():
            return
        tbl_root = ET.parse(xml_path).getroot()
        col_heads = {}
        hd = tbl_root.find("indexHeading")
        if hd is not None:
            for h in hd.findall("head"):
                if h.get("col") and h.text:
                    col_heads[h.get("col")] = " ".join(h.text.split())

        def walk_tbl(elem, prefix):
            t = clean_idx_title(elem)
            path = f"{prefix}, {t}".strip(", ") if t else prefix
            for cell in elem.findall("cell"):
                txt = (cell.text or "").strip()
                if not txt or txt == "--":
                    continue
                nc = norm_code("ICD10CM", txt)
                if nc in supplied and not nc.endswith("-"):
                    ch = col_heads.get(cell.get("col", ""), "")
                    phrase = f"{path} ({ch})" if ch else path
                    aliases[nc].append((phrase, src_tag))
            for sub in elem.findall("term"):
                walk_tbl(sub, path)

        for mt in tbl_root.iter("mainTerm"):
            walk_tbl(mt, "")

    parse_index_xml(index_xml, "cdc_index")
    parse_index_xml(eindex_xml, "cdc_eindex")
    parse_table_xml(neoplasm_xml, "cdc_neoplasm")
    parse_table_xml(drug_xml, "cdc_drug")

    umls_syns = load_umls_bridged_synonyms(data_dir / "umls2017", "ICD10CM", set(supplied.keys()), max_codes_per_cui=2, max_per_code=6)
    for c, syns in umls_syns.items():
        for syn in syns:
            aliases[c].append((syn, "umls_syn"))

    # Iterative pre-order intervals for O(1) tree ancestor checks (cycle-safe)
    tin, tout = {}, {}
    timer = 0
    seen_dfs = set()
    roots = [c for c, (_, p) in nodes.items() if p is None]
    for r in roots:
        stack = [(r, False)]
        while stack:
            u, exiting = stack.pop()
            if exiting:
                tout[u] = timer
                continue
            if u in seen_dfs:
                continue
            seen_dfs.add(u)
            timer += 1
            tin[u] = timer
            stack.append((u, True))
            for v in reversed(children.get(u, [])):
                if v not in seen_dfs:
                    stack.append((v, False))

    # Parent -> billable 'unspecified' child map
    unspec_child = {}
    for p, chs in children.items():
        for c in chs:
            title = nodes[c][0].lower()
            if c in supplied and (c in billable_set or not children.get(c)) and ("unspecified" in title or c.endswith("9")):
                unspec_child.setdefault(p, c)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    cur.executescript("""
        CREATE TABLE concepts (
            code TEXT PRIMARY KEY,
            pref_name TEXT,
            parent TEXT,
            is_supplied INTEGER,
            is_billable INTEGER,
            tin INTEGER,
            tout INTEGER,
            unspec_child TEXT,
            notes_json TEXT
        );
        CREATE TABLE aliases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            code TEXT,
            alias TEXT,
            alias_low TEXT,
            source TEXT
        );
        CREATE INDEX idx_aliases_code ON aliases(code);
        CREATE INDEX idx_aliases_low ON aliases(alias_low);
        CREATE INDEX idx_concepts_parent ON concepts(parent);
    """)
    for c, (title, parent) in nodes.items():
        is_sup = int(c in supplied)
        is_bill = int(c in billable_set or (is_sup and not children.get(c)))
        cur.execute(
            "INSERT INTO concepts VALUES (?,?,?,?,?,?,?,?,?)",
            (c, title, parent, is_sup, is_bill, tin.get(c, 0), tout.get(c, 0), unspec_child.get(c, ""), json.dumps(notes_map.get(c, {}))),
        )
    seen_al = set()
    for c, lst in aliases.items():
        for a, src in lst:
            al = str(a).strip()
            low = al.lower()
            if low and (c, low) not in seen_al:
                seen_al.add((c, low))
                cur.execute("INSERT INTO aliases(code, alias, alias_low, source) VALUES (?,?,?,?)", (c, al, low, src))
    con.commit()
    con.close()
    return {"concepts": len(nodes), "supplied": len(supplied), "aliases": len(seen_al), "unspec_parents": len(unspec_child)}


def build_snomed_sqlite(data_dir: Path, db_path: Path, include_extra_syns: bool = False) -> dict:
    """Compile supplied SNOMEDCT_US xlsx + RF2 IS-A DAG + NLM SNOMED->ICD-10-CM Extended Map into SQLite."""
    import pandas as pd

    sn_xlsx = data_dir / "hackathon" / "SNOMEDCT_US_codes_and_descriptions.xlsx"
    df = pd.read_excel(sn_xlsx, sheet_name="SNOMED codes", dtype=str).dropna()

    concepts = {}
    aliases = collections.defaultdict(list)
    tags = {}
    for code_raw, desc_raw in zip(df["snomed_code"], df["description"]):
        c = str(code_raw).strip()
        d = str(desc_raw).strip()
        if not c or not d:
            continue
        m = re.search(r"\(([a-z][a-z /-]+)\)$", d)
        if m and c not in tags:
            tags[c] = m.group(1)
            concepts[c] = re.sub(r"\s*\([a-z][a-z /-]+\)$", "", d).strip()
        elif c not in concepts:
            concepts[c] = d
        aliases[c].append((d, "supplied"))

    # Parse SNOMED CT US RF2 active descriptions, IS-A relationships, replacements, and NLM ICD-10-CM Extended Map
    sn_dir = data_dir / "snomed"
    desc_files = sorted(glob.glob(str(sn_dir / "**/sct2_Description_Snapshot-en*.txt"), recursive=True))
    rel_files = sorted(glob.glob(str(sn_dir / "**/sct2_Relationship_Snapshot*.txt"), recursive=True))
    map_files = sorted(glob.glob(str(sn_dir / "**/der2_iisssccRefset_ExtendedMapSnapshot*.txt"), recursive=True))
    assoc_files = sorted(glob.glob(str(sn_dir / "**/der2_cRefset_AssociationSnapshot*.txt"), recursive=True))

    if include_extra_syns:
        if desc_files:
            with open(desc_files[-1], encoding="utf-8", errors="replace") as f:
                next(f)
                for line in f:
                    cols = line.rstrip("\n").split("\t")
                    if len(cols) >= 8 and cols[2] == "1" and cols[4] in concepts:
                        term = cols[7].strip()
                        if term and len(term) <= 140:
                            aliases[cols[4]].append((term, "rf2_syn"))

        umls_syns = load_umls_bridged_synonyms(data_dir / "umls2017", "SNOMEDCT_US", set(concepts.keys()), max_codes_per_cui=2, max_per_code=6)
        for c, syns in umls_syns.items():
            for syn in syns:
                aliases[c].append((syn, "umls_syn"))

    isa_edges = []
    if rel_files:
        with open(rel_files[-1], encoding="utf-8", errors="replace") as f:
            next(f)
            for line in f:
                cols = line.rstrip("\n").split("\t")
                if len(cols) >= 8 and cols[2] == "1" and cols[7] == IS_A_TYPE:
                    isa_edges.append((cols[4], cols[5]))  # (child, parent)

    replaced = {}
    if assoc_files:
        with open(assoc_files[-1], encoding="utf-8", errors="replace") as f:
            next(f)
            for line in f:
                cols = line.rstrip("\n").split("\t")
                if len(cols) >= 7 and cols[2] == "1" and cols[4] in (SAME_AS_REFSET, REPLACED_BY_REFSET):
                    replaced[cols[5]] = cols[6]

    nlm_map = []
    if map_files:
        with open(map_files[-1], encoding="utf-8", errors="replace") as f:
            next(f)
            for line in f:
                cols = line.rstrip("\n").split("\t")
                # cols: id effectiveTime active moduleId refsetId referencedComponentId mapGroup mapPriority mapRule mapAdvice mapTarget correlationId ...
                if len(cols) >= 11 and cols[2] == "1":
                    sct_id, grp, prio, rule, target = cols[5], int(cols[6]), int(cols[7]), cols[8].strip(), cols[10].strip()
                    if target and target != "#" and grp == 1:
                        is_uncond = int(rule in ("TRUE", "OTHERWISE TRUE", ""))
                        nlm_map.append((sct_id, norm_code("ICD10CM", target), grp, prio, is_uncond))

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(str(db_path))
    cur = con.cursor()
    cur.executescript("""
        CREATE TABLE concepts (
            code TEXT PRIMARY KEY,
            pref_name TEXT,
            semantic_tag TEXT,
            replaced_by TEXT
        );
        CREATE TABLE aliases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            code TEXT,
            alias TEXT,
            alias_low TEXT,
            source TEXT
        );
        CREATE TABLE isa (
            child TEXT,
            parent TEXT
        );
        CREATE TABLE nlm_map (
            sct_code TEXT,
            icd_code TEXT,
            map_group INTEGER,
            map_priority INTEGER,
            is_unconditional INTEGER
        );
        CREATE INDEX idx_sn_al_code ON aliases(code);
        CREATE INDEX idx_sn_al_low ON aliases(alias_low);
        CREATE INDEX idx_isa_child ON isa(child);
        CREATE INDEX idx_isa_parent ON isa(parent);
        CREATE INDEX idx_nlm_sct ON nlm_map(sct_code);
        CREATE INDEX idx_nlm_icd ON nlm_map(icd_code);
    """)
    for c, pname in concepts.items():
        cur.execute("INSERT INTO concepts VALUES (?,?,?,?)", (c, pname, tags.get(c, ""), replaced.get(c, "")))
    seen_al = set()
    for c, lst in aliases.items():
        for a, src in lst:
            al = re.sub(r"\s*\([a-z][a-z /-]+\)$", "", str(a).strip()).strip()
            low = al.lower()
            if low and (c, low) not in seen_al:
                seen_al.add((c, low))
                cur.execute("INSERT INTO aliases(code, alias, alias_low, source) VALUES (?,?,?,?)", (c, al, low, src))
    cur.executemany("INSERT INTO isa VALUES (?,?)", isa_edges)
    cur.executemany("INSERT INTO nlm_map VALUES (?,?,?,?,?)", nlm_map)
    con.commit()
    con.close()
    return {"concepts": len(concepts), "aliases": len(seen_al), "isa_edges": len(isa_edges), "nlm_map": len(nlm_map)}


class OntologyDB:
    """Low-RAM read-only SQLite wrapper for candidate ontology cards, neighbors, and attribute diffs."""

    def __init__(self, db_path: Path, system: str):
        self.db_path = db_path
        self.system = system
        self.con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
        self.con.row_factory = sqlite3.Row

    def get_concept(self, code: str) -> dict | None:
        r = self.con.execute("SELECT * FROM concepts WHERE code=?", (code,)).fetchone()
        return dict(r) if r else None

    def get_aliases(self, code: str, limit: int = 5) -> list[str]:
        rows = self.con.execute("SELECT alias FROM aliases WHERE code=? ORDER BY length(alias) ASC LIMIT ?", (code, limit)).fetchall()
        return [r[0] for r in rows]

    def parents(self, code: str) -> list[str]:
        if self.system == "ICD10CM":
            r = self.con.execute("SELECT parent FROM concepts WHERE code=?", (code,)).fetchone()
            return [r[0]] if r and r[0] else []
        rows = self.con.execute("SELECT parent FROM isa WHERE child=?", (code,)).fetchall()
        return [r[0] for r in rows]

    def children(self, code: str, limit: int = 16) -> list[str]:
        if self.system == "ICD10CM":
            rows = self.con.execute("SELECT code FROM concepts WHERE parent=? LIMIT ?", (code, limit)).fetchall()
            return [r[0] for r in rows]
        rows = self.con.execute("SELECT child FROM isa WHERE parent=? LIMIT ?", (code, limit)).fetchall()
        return [r[0] for r in rows]

    def siblings(self, code: str, limit: int = 12) -> list[str]:
        ps = self.parents(code)
        if not ps:
            return []
        if self.system == "ICD10CM":
            rows = self.con.execute("SELECT code FROM concepts WHERE parent=? AND code!=? LIMIT ?", (ps[0], code, limit)).fetchall()
            return [r[0] for r in rows]
        rows = self.con.execute("SELECT DISTINCT child FROM isa WHERE parent=? AND child!=? LIMIT ?", (ps[0], code, limit)).fetchall()
        return [r[0] for r in rows]

    def ancestor_path(self, code: str, max_hops: int = 3) -> list[str]:
        path = []
        cur = code
        for _ in range(max_hops):
            ps = self.parents(cur)
            if not ps:
                break
            p = ps[0]
            info = self.get_concept(p)
            if info and info["pref_name"]:
                path.append(info["pref_name"])
            cur = p
        return path[::-1]

    def nlm_icd_targets(self, sct_code: str) -> list[tuple[str, int]]:
        if self.system != "SNOMEDCT_US":
            return []
        rows = self.con.execute(
            "SELECT icd_code, is_unconditional FROM nlm_map WHERE sct_code=? ORDER BY is_unconditional DESC, map_priority ASC",
            (sct_code,),
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def render_card(self, code: str, include_code: bool = False) -> str:
        """Structured ontology card for reranker/selector (descriptions + aliases + ancestor path + semantic tag)."""
        info = self.get_concept(code)
        if not info:
            return code
        als = self.get_aliases(code, limit=3)
        name_str = " | ".join(dict.fromkeys([info["pref_name"]] + als))
        path = self.ancestor_path(code, max_hops=3)
        path_str = " > ".join(path)
        tag = info.get("semantic_tag", "")
        parts = [name_str]
        if tag:
            parts.append(f"({tag})")
        if path_str:
            parts.append(f"[{path_str}]")
        if include_code:
            parts.append(f"#{code}")
        return " ".join(parts)

    def attribute_diff(self, candidates: list[str], mention_slots: dict[str, str], explicit_codes: list[str]) -> dict[str, str]:
        """Compute concise [DIFF: ...] tags highlighting pairwise distinctions within a candidate pool."""
        cset = set(candidates)
        diffs = {}
        for c in candidates:
            info = self.get_concept(c)
            if not info:
                diffs[c] = ""
                continue
            pname = info["pref_name"]
            c_slots = extract_slots(pname)
            tags = []
            for sk in ("laterality", "acuity", "severity", "stage"):
                if sk in mention_slots and sk in c_slots:
                    tags.append(f"{sk}:{'MATCH' if mention_slots[sk]==c_slots[sk] else 'CONFLICT('+c_slots[sk]+')'}")
                elif sk in c_slots:
                    tags.append(f"{sk}:{c_slots[sk]}")
            if self.system == "ICD10CM":
                if "unspecified" in pname.lower():
                    tags.append("specificity:unspecified")
                if not info.get("is_billable", 1):
                    tags.append("non-billable-header")
                if c in explicit_codes:
                    tags.append("EXPLICIT-CODE-IN-NOTE")
            else:
                if info.get("semantic_tag"):
                    tags.append(f"type:{info['semantic_tag']}")
            ps = [p for p in self.parents(c) if p in cset]
            if ps:
                tags.append("child-of-pool-cand")
            diffs[c] = f"[DIFF: {'; '.join(tags)}]" if tags else ""
        return diffs
