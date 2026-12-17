"""SOTA Guarded Multi-View Clinical Preprocessing:
- EHR Section Header Detection (KIRIs signal)
- Clause-Scoped ConText / NegEx with PSEUDO & TERMINATE barriers
- Multi-tier clinical abbreviation + context-gated acronym disambiguation
- Vocab-backed multi-token DP word splitting + antipair-guarded OCR/spell repair
- NLM LuiNorm lexical canonicalization (US/UK, Roman->Arabic, eponyms, comma/prep inversion)
- Clinical attribute slot parsing + ICD-10-CM Section I.A.15 'with' combination synthesis
"""
import difflib
import re
from dataclasses import dataclass

# Expanded unambiguous clinical abbreviations & shorthands (~160 high-precision entries)
UNAMBIGUOUS_ABBR = {
    "htn": "hypertension",
    "dm": "diabetes mellitus",
    "dm2": "type 2 diabetes mellitus",
    "t2dm": "type 2 diabetes mellitus",
    "t1dm": "type 1 diabetes mellitus",
    "iddm": "type 1 diabetes mellitus",
    "niddm": "type 2 diabetes mellitus",
    "chf": "congestive heart failure",
    "hfref": "heart failure with reduced ejection fraction",
    "hfpef": "heart failure with preserved ejection fraction",
    "cad": "coronary artery disease",
    "ckd": "chronic kidney disease",
    "esrd": "end stage renal disease",
    "aki": "acute kidney injury",
    "arf": "acute renal failure",
    "crf": "chronic renal failure",
    "copd": "chronic obstructive pulmonary disease",
    "afib": "atrial fibrillation",
    "a-fib": "atrial fibrillation",
    "aflut": "atrial flutter",
    "dvt": "deep vein thrombosis",
    "vte": "venous thromboembolism",
    "cva": "cerebrovascular accident",
    "tia": "transient ischemic attack",
    "ich": "intracerebral hemorrhage",
    "sah": "subarachnoid hemorrhage",
    "sdh": "subdural hematoma",
    "mi": "myocardial infarction",
    "nstemi": "non-st elevation myocardial infarction",
    "stemi": "st elevation myocardial infarction",
    "acs": "acute coronary syndrome",
    "gerd": "gastroesophageal reflux disease",
    "osa": "obstructive sleep apnea",
    "bph": "benign prostatic hyperplasia",
    "uti": "urinary tract infection",
    "uri": "upper respiratory infection",
    "lri": "lower respiratory infection",
    "cap": "community acquired pneumonia",
    "hap": "hospital acquired pneumonia",
    "pna": "pneumonia",
    "ards": "acute respiratory distress syndrome",
    "sle": "systemic lupus erythematosus",
    "ibd": "inflammatory bowel disease",
    "ibs": "irritable bowel syndrome",
    "sbo": "small bowel obstruction",
    "ugib": "upper gastrointestinal bleeding",
    "lgib": "lower gastrointestinal bleeding",
    "gib": "gastrointestinal bleeding",
    "pvd": "peripheral vascular disease",
    "pad": "peripheral arterial disease",
    "hld": "hyperlipidemia",
    "dys": "dyslipidemia",
    "oa": "osteoarthritis",
    "ddd": "degenerative disc disease",
    "djd": "degenerative joint disease",
    "dka": "diabetic ketoacidosis",
    "hhs": "hyperosmolar hyperglycemic state",
    "nash": "nonalcoholic steatohepatitis",
    "nafld": "nonalcoholic fatty liver disease",
    "masld": "metabolic dysfunction associated steatotic liver disease",
    "cirr": "cirrhosis",
    "cabg": "coronary artery bypass graft",
    "pci": "percutaneous coronary intervention",
    "ptca": "percutaneous transluminal coronary angioplasty",
    "tka": "total knee arthroplasty",
    "tha": "total hip arthroplasty",
    "orif": "open reduction internal fixation",
    "turp": "transurethral resection of prostate",
    "egd": "esophagogastroduodenoscopy",
    "ercp": "endoscopic retrograde cholangiopancreatography",
    "ekg": "electrocardiogram",
    "ecg": "electrocardiogram",
    "tte": "transthoracic echocardiogram",
    "tee": "transesophageal echocardiogram",
    "eeg": "electroencephalogram",
    "emg": "electromyography",
    "cbc": "complete blood count",
    "bmp": "basic metabolic panel",
    "cmp": "comprehensive metabolic panel",
    "lft": "liver function test",
    "tsh": "thyroid stimulating hormone",
    "hba1c": "hemoglobin a1c",
    "a1c": "hemoglobin a1c",
    "cxr": "chest x-ray",
    "mri": "magnetic resonance imaging",
    "cta": "computed tomography angiography",
    "bx": "biopsy",
    "dx": "diagnosis",
    "hx": "history",
    "h/o": "history of",
    "fhx": "family history",
    "pmh": "past medical history",
    "psh": "past surgical history",
    "fx": "fracture",
    "sx": "symptoms",
    "tx": "treatment",
    "rx": "prescription",
    "sob": "shortness of breath",
    "doe": "dyspnea on exertion",
    "ams": "altered mental status",
    "loc": "loss of consciousness",
    "cp": "chest pain",
    "ha": "headache",
    "nv": "nausea and vomiting",
    "n/v": "nausea and vomiting",
    "abd": "abdominal",
    "bilat": "bilateral",
    "b/l": "bilateral",
    "lt": "left",
    "rt": "right",
    "w/": "with",
    "w/o": "without",
    "c/o": "complaining of",
    "s/p": "status post",
    "r/o": "rule out",
    "d/t": "due to",
    "2/2": "due to",
    "f/u": "follow up",
    "fu": "follow up",
    "stg": "stage",
    "dis": "disease",
    "dz": "disease",
    "inf": "infection",
    "eval": "evaluation",
    "rle": "right lower extremity",
    "lle": "left lower extremity",
    "rue": "right upper extremity",
    "lue": "left upper extremity",
    "rul": "right upper lobe",
    "rml": "right middle lobe",
    "rll": "right lower lobe",
    "lul": "left upper lobe",
    "lll": "left lower lobe",
    "ruq": "right upper quadrant",
    "rlq": "right lower quadrant",
    "luq": "left upper quadrant",
    "llq": "left lower quadrant",
}

ANATOMY_AFTER_LR = (
    r"(?:eye|ear|arm|leg|hand|foot|knee|hip|shoulder|wrist|ankle|breast|lung|kidney|"
    r"ureter|ovary|testis|femur|tibia|radius|ulna|humerus|clavicle|rib|lobe|side|upper|"
    r"lower|middle|pleural|carotid|renal|femoral|iliac|mca|aca|pca|ica)"
)

# Ambiguous acronyms: strictly case/standalone-gated + context cues (multiple senses emitted if unclear)
AMBIGUOUS_ABBR_CUES = {
    "ms": [
        (r"\b(neuro|brain|demyelin|relaps|optic neuritis|lesion|mri|plaque)\b", "multiple sclerosis"),
        (r"\b(mitral|valve|murmur|echo|cardiac|stenosis|regurg)\b", "mitral stenosis"),
        (r"\b(morphine|pain|analges|iv|mg|dose)\b", "morphine sulfate"),
        (r"\b(mental status|awake|alert|oriented|confusion)\b", "mental status"),
    ],
    "ra": [
        (r"\b(joint|arthritis|synov|rf|anti-ccp|rheum|hand|wrist|swelling)\b", "rheumatoid arthritis"),
        (r"\b(atrium|atrial|cardiac|echo|chamber|pressure)\b", "right atrium"),
        (r"\b(oxygen|o2|sat|spo2|room|breat|l/min|nasal)\b", "room air"),
    ],
    "pe": [
        (r"\b(embol|dvt|ctpa|d-dimer|chest|pleurit|anticoag|clot|pulmonary|dyspnea|sob)\b", "pulmonary embolism"),
        (r"\b(physical|exam|vital|auscult|tenderness|general)\b", "physical examination"),
        (r"\b(effusion|pleural|thoracentesis)\b", "pleural effusion"),
    ],
    "pd": [
        (r"\b(tremor|bradykinesia|rigidity|levodopa|carbidopa|neuro|gait|parkinson)\b", "parkinson disease"),
        (r"\b(dialysis|peritoneal|renal|ckd|esrd|catheter)\b", "peritoneal dialysis"),
    ],
    "ca": [
        (r"\b(calcium|serum|mg/dl|electrolyte|ionized|hypercalc|hypocalc)\b", "calcium"),
        (r"\b(cancer|carcinoma|tumor|malig|biopsy|oncol|stage|metasta)\b", "carcinoma"),
        (r"\b(arrest|cpr|code blue|resuscit)\b", "cardiac arrest"),
    ],
    "mg": [
        (r"\b(myasthenia|ptosis|diplopia|acetylcholine|thymoma)\b", "myasthenia gravis"),
        (r"\b(magnesium|serum|electrolyte|meq|mmol)\b", "magnesium"),
    ],
    "as": [
        (r"\b(aortic|valve|stenosis|murmur|echo|systolic)\b", "aortic stenosis"),
        (r"\b(ankylos|spondyl|spine|back|hla-?b27)\b", "ankylosing spondylitis"),
    ],
    "mr": [
        (r"\b(mitral|regurg|valve|echo|murmur)\b", "mitral regurgitation"),
        (r"\b(mri|magnetic|imaging|scan)\b", "magnetic resonance imaging"),
    ],
    "ar": [
        (r"\b(aortic|regurg|valve|diastolic|murmur)\b", "aortic regurgitation"),
        (r"\b(rhinitis|allergic|nasal|sneez|histamine)\b", "allergic rhinitis"),
    ],
    "hd": [
        (r"\b(dialysis|hemodialysis|fistula|ckd|esrd|renal)\b", "hemodialysis"),
        (r"\b(hodgkin|lymphoma|reed-sternberg|biopsy)\b", "hodgkin disease"),
        (r"\b(huntington|chorea|trinucleotide)\b", "huntington disease"),
    ],
    "cf": [
        (r"\b(cystic|fibrosis|cftr|sweat|pancreatic|pseudomonas)\b", "cystic fibrosis"),
        (r"\b(heart|cardiac|ejection|failure)\b", "cardiac failure"),
    ],
    "pt": [
        (r"\b(physical therapy|rehab|gait|ambulat|rom|exercise)\b", "physical therapy"),
        (r"\b(inr|ptt|coag|bleed|warfarin|prothrombin)\b", "prothrombin time"),
    ],
    "ed": [
        (r"\b(erectile|impoten|sildenafil|tadalafil|urolog)\b", "erectile dysfunction"),
        (r"\b(emergency|triage|presented|admitted)\b", "emergency department"),
    ],
    "rf": [
        (r"\b(renal|kidney|creatinine|dialysis|ckd)\b", "renal failure"),
        (r"\b(respiratory|hypox|hypercapn|ventilat|intubat)\b", "respiratory failure"),
        (r"\b(rheumatoid|anti-ccp|arthritis|titer)\b", "rheumatoid factor"),
    ],
}

PROTECTED_TOKENS = re.compile(
    r"^(?:\d+(?:\.\d+)?|[<>±]+|i{1,3}|iv|v|vi{0,3}|left|right|bilateral|no|without|with|"
    r"type|stage|grade|acute|chronic|t1dm|t2dm|b12|h1n1|covid19|a1c|hba1c|c[1-7]|l[1-5]|t[1-9]|s[1-5])$",
    re.I,
)
ANTIPAIRS = [
    ("hyper", "hypo"),
    ("ilium", "ileum"),
    ("ureter", "urethra"),
    ("peroneal", "perineal"),
    ("left", "right"),
    ("myeloma", "melanoma"),
    ("afferent", "efferent"),
    ("systolic", "diastolic"),
]
ICD_CODE_RE = re.compile(r"\b([A-TV-Z][0-9][0-9AB](?:\.[0-9A-TV-Z]{1,4})?)\b")
PAREN_DEF_RE = re.compile(r"([A-Za-z][A-Za-z0-9 ,/-]{2,70}?)\s*\(([A-Z][A-Za-z0-9/-]{1,10})\)")

SECTION_PATTERNS = [
    ("FHX", re.compile(r"\b(?:family\s+(?:medical\s+)?(?:history|hx)|fhx|f\.?h\.?)\s*:", re.I)),
    ("PSH", re.compile(r"\b(?:past\s+surgical\s+(?:history|hx)|surgical\s+(?:history|hx)|psh|pshx|procedures?|operations?)\s*:", re.I)),
    ("PMH", re.compile(r"\b(?:past\s+medical\s+(?:history|hx)|medical\s+history|pmh|pmhx|problem\s+list|comorbidities)\s*:", re.I)),
    ("SHX", re.compile(r"\b(?:social\s+(?:history|hx)|shx)\s*:", re.I)),
    ("MEDS", re.compile(r"\b(?:medications?|home\s+meds?|current\s+meds?|discharge\s+meds?|prescriptions?)\s*:", re.I)),
    ("ALLERGY", re.compile(r"\b(?:allerg(?:y|ies)|adverse\s+reactions?)\s*:", re.I)),
    ("ASSESSMENT_PLAN", re.compile(r"\b(?:assessment(?:\s*(?:and|&|/)\s*plan)?|a\s*/\s*p|impression(?:\s*(?:and|&|/)\s*plan)?|discharge\s+diagnos(?:is|es)|primary\s+diagnos(?:is|es)|diagnos(?:is|es)|plan)\s*:", re.I)),
    ("HPI_CC", re.compile(r"\b(?:history\s+of\s+present\s+illness|hpi|chief\s+complaint|cc|reason\s+for\s+(?:visit|admission|consult))\s*:", re.I)),
    ("ROS", re.compile(r"\b(?:review\s+of\s+systems|ros)\s*:", re.I)),
    ("PE", re.compile(r"\b(?:physical\s+exam(?:ination)?|exam|pe|vitals?|objective)\s*:", re.I)),
    ("LABS_IMG", re.compile(r"\b(?:labs?|laboratory|imaging|radiology|ekg|ecg|echo|pathology|microbiology|studies|results?)\s*:", re.I)),
]

SLOT_PATTERNS = {
    "laterality": [
        ("bilateral", re.compile(r"\b(bilateral|bilat|b/l|both sides?|rle/lle|rue/lue)\b", re.I)),
        ("left", re.compile(r"\b(left|lt|lle|lue|lul|lll|luq|llq)\b", re.I)),
        ("right", re.compile(r"\b(right|rt|rle|rue|rul|rml|rll|ruq|rlq)\b", re.I)),
    ],
    "acuity": [
        ("acute_on_chronic", re.compile(r"\bacute[- ]on[- ]chronic\b", re.I)),
        ("acute", re.compile(r"\b(acute|sudden|new onset)\b", re.I)),
        ("subacute", re.compile(r"\bsubacute\b", re.I)),
        ("chronic", re.compile(r"\b(chronic|longstanding|persistent)\b", re.I)),
    ],
    "severity": [
        ("severe", re.compile(r"\b(severe|profound|critical)\b", re.I)),
        ("moderate", re.compile(r"\bmoderate\b", re.I)),
        ("mild", re.compile(r"\b(mild|minimal|slight)\b", re.I)),
    ],
    "episode": [
        ("initial", re.compile(r"\b(initial encounter|initial visit|new injury|new fracture|ed visit)\b", re.I)),
        ("subsequent", re.compile(r"\b(subsequent encounter|follow[- ]?up|f/u|healing|routine check|cast change)\b", re.I)),
        ("sequela", re.compile(r"\b(sequela|late effect|malunion|nonunion)\b", re.I)),
    ],
}

# Clause-scoped ConText / NegEx triggers
SENT_SPLIT_RE = re.compile(
    r"(?<!\bdr)(?<!\bmr)(?<!\bms)(?<!\bvs)(?<!\bst)(?<!\bpt)(?<!\bno)(?<!\bq)"
    r"(?<!\bb\.i)(?<!\bt\.i)(?<!\bq\.i)\.(?:\s+|$)|[;!?]\s+|\n+",
    re.I,
)
PSEUDO_NEG_RE = re.compile(
    r"\b(?:no\s+(?:significant\s+)?(?:change|interval\s+change|difference|increase|decrease|improvement|worsening|further|new)|"
    r"not\s+(?:rule\s+out|ruled\s+out|only|necessarily|exclude|certain)|cannot\s+(?:rule\s+out|exclude)|"
    r"gram[- ]negative|negative\s+(?:for\s+change|attitude|pressure)|without\s+(?:difficulty|change|significant\s+change))\b",
    re.I,
)
TERMINATE_RE = re.compile(
    r"\b(?:but|however|although|though|yet|except|aside\s+from|apart\s+from|other\s+than|whereas|while|"
    r"instead|nevertheless|still|which\s+(?:shows?|demonstrates?|reveals?)|reports?|presents?\s+with|"
    r"positive\s+for|consistent\s+with|dx|diagnosed\s+with|assessment|impression)\b|"
    r"[,:]\s*(?=(?:and\s+)?(?:has|with|positive|elevated|worsening|new|acute|chronic|history\s+of|s/p))",
    re.I,
)
NEG_FWD_RE = re.compile(
    r"\b(?:no|not|denies|denied|deny|negative\s+for|without|w/o|free\s+of|absent|absence\s+of|"
    r"rules?\s+out|ruled\s+out|never\s+had|unremarkable\s+for|no\s+(?:evidence|sign|signs|history|h/o|hx)\s+of)\b",
    re.I,
)
NEG_BWD_RE = re.compile(r"\b(?:ruled\s+out|is\s+absent|absent|negative|neg|not\s+seen|not\s+present|not\s+identified|not\s+detected|excluded|unlikely|denied)\b|\(-\)", re.I)
UNCERTAIN_FWD_RE = re.compile(r"\b(?:possible|possibly|probable|probably|likely|suspected|suspect|suspicious\s+for|questionable|equivocal|unclear|cannot\s+rule\s+out|r/o|rule\s+out|ddx|versus|vs\.?)\b", re.I)
UNCERTAIN_BWD_RE = re.compile(r"\b(?:suspected|possible|unlikely|questionable|pending)\b|\(\?\)|\+/-", re.I)
HIST_FWD_RE = re.compile(r"\b(?:history\s+of|hx\s+of|h/o|past\s+history\s+of|pmh\s+of|prior|previous|previously|remote|resolved|former|formerly|childhood)\b", re.I)
RESOLVED_CUE_RE = re.compile(r"\b(?:resolved|in\s+remission|ned|no\s+evidence\s+of\s+disease|eradicated|cured|old|prior|former|s/p|status\s+post)\b", re.I)
STATUS_POST_RE = re.compile(r"\b(?:status\s+post|s/p|post[- ]op(?:erative)?)\b", re.I)
FAMILY_FWD_RE = re.compile(r"\b(?:family\s+history|fhx|f\.?h\.?|mother|father|maternal|paternal|sister|brother|sibling|parent|grandmother|grandfather|aunt|uncle)\b", re.I)
SCREENING_RE = re.compile(r"\b(?:screening|questionnaire|phq-?9|gad-?7|audit-?c|mammogram|colonoscopy\s+screening)\b", re.I)

ROMAN_NUM = {"i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5", "vi": "6", "vii": "7", "viii": "8", "ix": "9", "x": "10"}
UK_US_RULES = [
    (re.compile(r"\boedem", re.I), "edem"),
    (re.compile(r"\banaemi", re.I), "anemi"),
    (re.compile(r"haemorrhag", re.I), "hemorrhag"),
    (re.compile(r"\bhaem", re.I), "hem"),
    (re.compile(r"\boesophag", re.I), "esophag"),
    (re.compile(r"\bpaediatr", re.I), "pediatr"),
    (re.compile(r"\bgynaec", re.I), "gynec"),
    (re.compile(r"\bfoet", re.I), "fet"),
    (re.compile(r"diarrhoe", re.I), "diarrhe"),
    (re.compile(r"dyspnoe", re.I), "dyspne"),
    (re.compile(r"apnoe", re.I), "apne"),
    (re.compile(r"leukaemi", re.I), "leukemi"),
    (re.compile(r"\btumour", re.I), "tumor"),
    (re.compile(r"\borthopaed", re.I), "orthoped"),
    (re.compile(r"\bcaesarean", re.I), "cesarean"),
    (re.compile(r"anaesthes", re.I), "anesthes"),
    (re.compile(r"aetiolog", re.I), "etiolog"),
    (re.compile(r"coeliac", re.I), "celiac"),
    (re.compile(r"oestrogen", re.I), "estrogen"),
    (re.compile(r"septicaem", re.I), "septicem"),
    (re.compile(r"uraemi", re.I), "uremi"),
    (re.compile(r"ischaemi", re.I), "ischemi"),
    (re.compile(r"\b([a-z]+)isation\b", re.I), r"\1ization"),
]
IRREGULAR_SINGULAR = {
    "metastases": "metastasis", "stenoses": "stenosis", "diagnoses": "diagnosis",
    "thromboses": "thrombosis", "necroses": "necrosis", "fibroses": "fibrosis",
    "cirrhoses": "cirrhosis", "thrombi": "thrombus", "emboli": "embolus",
    "calculi": "calculus", "bronchi": "bronchus", "vertebrae": "vertebra",
    "diverticula": "diverticulum", "polyps": "polyp", "ulcers": "ulcer",
    "fractures": "fracture", "nodes": "node", "lesions": "lesion", "cysts": "cyst",
}
DOSAGE_STRIP_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|l|meq|units?|iu|mmhg|bpm)\b|\b(?:po|iv|im|sq|sc|prn|bid|tid|qid|qd|q\d+h|daily)\b",
    re.I,
)


@dataclass
class MentionViews:
    raw: str
    cleaned: str
    abbr: str
    spelled: str
    split: str
    views: list[str]
    slots: dict[str, str]
    cues: dict[str, bool]
    explicit_codes: list[str]
    anchored_context: str
    section: str = "NONE"
    canon: str = ""
    combos: list[str] | None = None


def build_vocab_words(aliases: list[str]) -> set[str]:
    """Extract lowercase alpha domain vocabulary words (>=2 chars) from ontology aliases."""
    vocab = set()
    for al in aliases:
        for w in re.findall(r"[a-z]{2,}", al.lower()):
            vocab.add(w)
    vocab.update({"chronic", "kidney", "disease", "heart", "failure", "chest", "pain", "stage", "type", "left", "right", "acute"})
    return vocab


def clean_text(text: str) -> str:
    s = re.sub(r"<[^>]+>", " ", str(text or ""))
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\xa0", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_note_abbreviations(context: str) -> dict[str, str]:
    """Ab3P / Schwartz-Hearst style parenthetical definition extractor."""
    out = {}
    if not context:
        return out
    for full, abbr in PAREN_DEF_RE.findall(context):
        a = abbr.strip().lower()
        words = [w for w in re.split(r"[\s,;:]+", clean_text(full).lower()) if w]
        if not (2 <= len(a) <= 10) or len(words) < 2:
            continue
        best = None
        for start in range(max(0, len(words) - len(a) - 3), len(words) - 1):
            if words[start] and words[start][0] == a[0]:
                cand = " ".join(words[start:])
                if len(words) - start >= 2:
                    best = cand
        if best:
            out[a] = best
    return out


def expand_abbreviations(cleaned: str, context: str = "", raw_mention: str = "") -> tuple[str, list[str]]:
    """Expand unambiguous shorthand + context-gated ambiguous acronyms (returns primary, alt_senses)."""
    note_map = extract_note_abbreviations(context)
    ctx_low = (context or "").lower()
    raw_tokens = re.findall(r"[A-Za-z0-9]+(?:[/-][A-Za-z0-9]+)*|[^\w\s]", raw_mention or cleaned)
    tokens = re.findall(r"[A-Za-z0-9]+(?:[/-][A-Za-z0-9]+)*|[^\w\s]", cleaned)
    out = []
    alt_variants = []
    is_single_tok = len([t for t in tokens if t.isalnum()]) == 1
    for idx, tok in enumerate(tokens):
        low = tok.lower()
        raw_tok = raw_tokens[idx] if idx < len(raw_tokens) else tok
        nxt = tokens[idx + 1].lower() if idx + 1 < len(tokens) else ""
        if low in note_map:
            out.append(note_map[low])
        elif low in ("l", "r") and re.match(rf"^{ANATOMY_AFTER_LR}$", nxt):
            out.append("left" if low == "l" else "right")
        elif low in AMBIGUOUS_ABBR_CUES and (raw_tok.isupper() or is_single_tok or not ctx_low):
            chosen = None
            other_senses = []
            for pat, exp in AMBIGUOUS_ABBR_CUES[low]:
                if re.search(pat, ctx_low):
                    if chosen is None:
                        chosen = exp
                    else:
                        other_senses.append(exp)
                else:
                    other_senses.append(exp)
            if chosen is not None:
                out.append(chosen)
            elif low in UNAMBIGUOUS_ABBR:
                out.append(UNAMBIGUOUS_ABBR[low])
            else:
                out.append(AMBIGUOUS_ABBR_CUES[low][0][1])
                for s_alt in other_senses[:1]:
                    alt_variants.append(cleaned.replace(tok, s_alt, 1))
        elif low in UNAMBIGUOUS_ABBR:
            out.append(UNAMBIGUOUS_ABBR[low])
        else:
            out.append(tok)
    res = re.sub(r"\s+([,;:.%])", r"\1", " ".join(out)).strip()
    return res, alt_variants


def split_concatenated(text: str, vocab_words: set[str] | None = None) -> str:
    """Split CamelCase, alpha-digit boundaries (protecting clinical codes), and Viterbi 2-3 way OOV splits."""
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    # Only split alpha-digit if token isn't protected like t2dm/b12/a1c
    tmp = []
    for tok in s.split():
        if PROTECTED_TOKENS.match(tok):
            tmp.append(tok)
        else:
            t2 = re.sub(r"([a-zA-Z])(\d)", r"\1 \2", tok)
            t2 = re.sub(r"(\d)([a-zA-Z])", r"\1 \2", t2)
            tmp.extend(t2.split())
    if not vocab_words:
        return re.sub(r"\s+", " ", " ".join(tmp)).strip()

    out = []
    for tok in tmp:
        low = tok.lower()
        if len(low) >= 9 and low.isalpha() and low not in vocab_words:
            # DP split into up to 3 vocab words (>=3 chars each, or >=2 at end)
            n = len(low)
            dp: dict[int, list[str] | None] = {0: []}
            for i in range(n):
                if i not in dp or dp[i] is None or len(dp[i]) >= 3:
                    continue
                for j in range(i + 2, n + 1):
                    w = low[i:j]
                    if (len(w) >= 3 or (j == n and len(w) >= 2)) and w in vocab_words:
                        cand = dp[i] + [w]
                        if j not in dp or len(cand) < len(dp[j]):
                            dp[j] = cand
            if n in dp and dp[n] and len(dp[n]) >= 2:
                out.extend(dp[n])
            else:
                out.append(tok)
        else:
            out.append(tok)
    return " ".join(out)


def _is_antipair(a: str, b: str) -> bool:
    for x, y in ANTIPAIRS:
        if (x in a and y in b) or (y in a and x in b):
            return True
    return False


def guarded_spell(text: str, vocab_words: set[str] | None = None) -> str:
    """OOV-only conservative OCR & edit-distance spell fix blocking clinical antipairs."""
    if not vocab_words:
        return text
    out = []
    for tok in text.split():
        low = tok.lower()
        if low in vocab_words or PROTECTED_TOKENS.match(low):
            out.append(tok)
            continue
        # Targeted OCR digits/ligatures inside mostly-alpha tokens
        ocr = low.replace("rn", "m").replace("vv", "w")
        if re.search(r"[a-z][01][a-z]", ocr):
            ocr = re.sub(r"(?<=[a-z])0(?=[a-z])", "o", ocr)
            ocr = re.sub(r"(?<=[a-z])1(?=[a-z])", "i", ocr)
        if ocr != low and ocr in vocab_words and not _is_antipair(low, ocr):
            out.append(ocr)
            continue
        if len(low) >= 6 and low.isalpha():
            cands = [w for w in vocab_words if w and w[0] == low[0] and abs(len(w) - len(low)) <= 1]
            matches = difflib.get_close_matches(low, cands, n=1, cutoff=0.86)
            if matches and not _is_antipair(low, matches[0]):
                out.append(matches[0])
            else:
                out.append(tok)
        else:
            out.append(tok)
    return " ".join(out)


def canonicalize_luinorm(text: str) -> tuple[str, list[str]]:
    """Deterministic LuiNorm canonicalization: UK->US, Roman->Arabic, eponyms, singularize, reorder, dosage strip."""
    s = text.lower().strip()
    for pat, rep in UK_US_RULES:
        s = pat.sub(rep, s)
    s = re.sub(
        r"\b(type|stage|grade|class|nyha|degree|factor|phase|tier)\s+(i{1,3}|iv|v|vi{0,3}|ix|x)\b",
        lambda m: f"{m.group(1)} {ROMAN_NUM.get(m.group(2).lower(), m.group(2))}",
        s,
        flags=re.I,
    )
    s = re.sub(r"\b([a-z]{3,})['’]s\b", r"\1", s)
    words = [IRREGULAR_SINGULAR.get(w, w) for w in s.split()]
    canon = " ".join(words)
    alts = [canon]
    # Comma-inversion flip: "fracture, left radius" -> "left radius fracture"
    m_comma = re.match(r"^([^,]{2,45}),\s*([^,]{2,45})$", canon)
    if m_comma:
        alts.append(f"{m_comma.group(2).strip()} {m_comma.group(1).strip()}")
    # Prepositional inversion: "cancer of breast" -> "breast cancer"
    m_of = re.match(r"^([a-z\s]{3,35}?)\s+of\s+(?:the\s+)?([a-z\s]{3,35})$", canon)
    if m_of:
        alts.append(f"{m_of.group(2).strip()} {m_of.group(1).strip()}")
    # Strip dose/route noise if present
    no_dose = re.sub(r"\s+", " ", DOSAGE_STRIP_RE.sub("", canon)).strip()
    if no_dose and len(no_dose) >= 3 and no_dose != canon:
        alts.append(no_dose)
    return canon, list(dict.fromkeys(a for a in alts if a and a != text.lower().strip()))


def anchor_context_spans(mention: str, chunk_text: str, window: int = 300) -> tuple[str, str, int, int]:
    """Return (anchored_full_window, tight_local_window_100, m_start, m_end) in cleaned chunk."""
    if not chunk_text:
        return mention, "", 0, 0
    m_clean = clean_text(mention)
    ctx_clean = clean_text(chunk_text)
    pat = re.compile(r"(?<!\w)" + re.escape(m_clean) + r"(?!\w)", re.I)
    match = pat.search(ctx_clean) or re.search(re.escape(m_clean), ctx_clean, re.I)
    if not match:
        win = ctx_clean[: 2 * window]
        return f"{m_clean} || {win}", win[:160], 0, 0
    ms, me = match.start(), match.end()
    s, e = max(0, ms - window), min(len(ctx_clean), me + window)
    ls, le = max(0, ms - 100), min(len(ctx_clean), me + 100)
    anchored = f"{ctx_clean[s:ms]}[M]{ctx_clean[ms:me]}[/M]{ctx_clean[me:e]}"
    local = ctx_clean[ls:le]
    return anchored, local, ms, me


def anchor_context(mention: str, chunk_text: str, window: int = 300) -> tuple[str, str]:
    """Return (anchored_full_window, tight_local_window_100) preserving 2-tuple signature."""
    anchored, local, _, _ = anchor_context_spans(mention, chunk_text, window=window)
    return anchored, local


def detect_section(chunk_clean: str, m_start: int) -> str:
    """Detect nearest preceding EHR section header before mention offset."""
    if not chunk_clean:
        return "NONE"
    prefix = chunk_clean[:m_start] if m_start > 0 else chunk_clean
    best_pos, best_tag = -1, "NONE"
    for tag, pat in SECTION_PATTERNS:
        for m in pat.finditer(prefix):
            if m.start() >= best_pos:
                best_pos, best_tag = m.start(), tag
    return best_tag


def extract_cues_scoped(chunk_clean: str, m_start: int, m_end: int, section: str) -> tuple[dict[str, bool], str]:
    """Clause-scoped ConText / NegEx extraction with PSEUDO masking & TERMINATE barriers."""
    if not chunk_clean or m_end <= m_start:
        # Fallback to short prefix if mention not matched inside chunk
        sent = chunk_clean[:160]
        left, right = sent, ""
    else:
        # Find local sentence bounds around [m_start, m_end]
        sent_start = 0
        for m in SENT_SPLIT_RE.finditer(chunk_clean[:m_start]):
            sent_start = m.end()
        sent_end = len(chunk_clean)
        m_after = SENT_SPLIT_RE.search(chunk_clean, pos=m_end)
        if m_after:
            sent_end = m_after.start()
        sent = chunk_clean[sent_start:sent_end]
        rel_s, rel_e = m_start - sent_start, m_end - sent_start
        masked = PSEUDO_NEG_RE.sub(lambda mm: " " * len(mm.group(0)), sent)
        left_raw = masked[:rel_s]
        right_raw = masked[rel_e:]
        # Cut left at last terminator; cut right at first terminator
        term_left = list(TERMINATE_RE.finditer(left_raw))
        if term_left:
            left_raw = left_raw[term_left[-1].end() :]
        term_right = TERMINATE_RE.search(right_raw)
        if term_right:
            right_raw = right_raw[: term_right.start()]
        # Token cap: 10 if comma/'or' list, else 6 left tokens; 4 right tokens
        l_toks = left_raw.split()
        cap_l = 10 if ("," in left_raw or " or " in left_raw.lower() or "/" in left_raw) else 6
        left = " ".join(l_toks[-cap_l:])
        right = " ".join(right_raw.split()[:4])

    neg = bool(NEG_FWD_RE.search(left) or NEG_BWD_RE.search(right))
    unc = bool(UNCERTAIN_FWD_RE.search(left) or UNCERTAIN_BWD_RE.search(right))
    hist = bool(HIST_FWD_RE.search(left) or section == "PMH")
    sp = bool(STATUS_POST_RE.search(left))
    fam = bool(FAMILY_FWD_RE.search(left) or section == "FHX")
    # Chronic disease guard: personal_history_resolved requires explicit resolved/remission/s/p cue (not bare PMH)
    hist_resolved = bool((HIST_FWD_RE.search(left) and RESOLVED_CUE_RE.search(left + " " + right)) or (sp and "malignan" in sent.lower()) or RESOLVED_CUE_RE.search(left))
    scr = bool(SCREENING_RE.search(sent))
    return {
        "negation": neg,
        "uncertain": unc,
        "family_history": fam,
        "personal_history": hist,
        "personal_history_resolved": hist_resolved,
        "status_post": sp,
        "screening": scr,
    }, sent


def extract_slots(mention: str, local_context: str = "") -> dict[str, str]:
    text = f"{mention} {local_context}".strip()
    slots = {}
    for k, rules in SLOT_PATTERNS.items():
        for val, pat in rules:
            if pat.search(mention) or (local_context and pat.search(local_context)):
                slots[k] = val
                break
    m_stage = re.search(r"\b(?:stage|stg)\s*([1-5][ab]?|[iv]{1,3})\b", text, re.I)
    if m_stage:
        st = m_stage.group(1).lower()
        slots["stage"] = ROMAN_NUM.get(st, st)
    m_type = re.search(r"\btype\s*([12]|i{1,2})\b", text, re.I)
    if m_type:
        t = m_type.group(1).lower()
        slots["diabetes_type"] = "1" if t in ("1", "i") else "2"
    m_trim = re.search(r"\b(?:(1st|first)|(2nd|second)|(3rd|third))\s+trimester\b", text, re.I)
    if m_trim:
        slots["trimester"] = "1" if m_trim.group(1) else "2" if m_trim.group(2) else "3"
    m_ga = re.search(r"\b(\d{1,2})\s*(?:w|wk|wks|weeks?)(?:\s*\d/7)?\s*(?:ga|gestation)\b", text, re.I)
    if m_ga:
        slots["gestation_wks"] = m_ga.group(1)
    m_bmi = re.search(r"\bbmi\s*(?:of\s*)?(\d{2}(?:\.\d)?)\b", text, re.I)
    if m_bmi:
        slots["bmi"] = m_bmi.group(1)
    return slots


def synthesize_ia15_combos(mention_low: str, local_sent: str, slots: dict[str, str]) -> list[str]:
    """ICD-10-CM Section I.A.15 'with' presumed-causality combination queries (never links DM+HTN)."""
    combos = []
    sent_l = local_sent.lower()
    if any(k in mention_low for k in ("diabetes", "dm", "t2dm", "t1dm")):
        dtype = f"type {slots['diabetes_type']} " if "diabetes_type" in slots else ""
        for kw, comp in (
            ("ckd", "chronic kidney disease"),
            ("nephropath", "nephropathy"),
            ("neuropath", "neuropathy"),
            ("retinopath", "retinopathy"),
            ("foot ulcer", "foot ulcer"),
            ("ulcer", "skin ulcer"),
            ("angiopath", "peripheral angiopathy"),
            ("pad", "peripheral angiopathy"),
            ("ketoacidosis", "ketoacidosis"),
        ):
            if kw in sent_l and kw not in mention_low:
                combos.append(f"{dtype}diabetes mellitus with {comp}".strip())
    elif any(k in mention_low for k in ("hypertension", "htn", "hypertensive")):
        has_hf = any(k in sent_l for k in ("heart failure", "chf", "hfref", "hfpef"))
        has_ckd = any(k in sent_l for k in ("ckd", "chronic kidney", "renal failure", "esrd"))
        if has_hf and has_ckd:
            combos.append("hypertensive heart and chronic kidney disease")
        elif has_hf and "heart" not in mention_low:
            combos.append("hypertensive heart disease with heart failure")
        elif has_ckd and "kidney" not in mention_low:
            combos.append("hypertensive chronic kidney disease")
    return combos[:2]


def build_mention_views(mention: str, chunk_text: str = "", vocab_words: set[str] | None = None, window: int = 300) -> MentionViews:
    raw = str(mention or "").strip()
    cleaned = clean_text(raw).lower()
    ctx_clean = clean_text(chunk_text)
    anchored, local, ms, me = anchor_context_spans(raw, ctx_clean, window=window)
    section = detect_section(ctx_clean, ms)
    cues, local_sent = extract_cues_scoped(ctx_clean, ms, me, section)
    slots = extract_slots(raw, local)

    split_v = split_concatenated(cleaned, vocab_words)
    abbr_v, alt_senses = expand_abbreviations(split_v, ctx_clean, raw_mention=raw)
    spelled_v = guarded_spell(abbr_v, vocab_words)
    canon_v, canon_alts = canonicalize_luinorm(spelled_v)
    combos = synthesize_ia15_combos(canon_v, local_sent, slots)
    explicit_codes = list(dict.fromkeys(c.replace(".", "").upper() for c in ICD_CODE_RE.findall(f"{raw} {local_sent}")))

    views = list(dict.fromkeys(v for v in ([raw, cleaned, abbr_v, spelled_v, split_v, canon_v] + canon_alts + alt_senses + combos) if v))
    return MentionViews(
        raw=raw,
        cleaned=cleaned,
        abbr=abbr_v,
        spelled=spelled_v,
        split=split_v,
        views=views,
        slots=slots,
        cues=cues,
        explicit_codes=explicit_codes,
        anchored_context=anchored,
        section=section,
        canon=canon_v,
        combos=combos,
    )
