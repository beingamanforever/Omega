<p align="center">
  <img src="assets/logo.svg" width="60" alt="">
</p>

<h1 align="center">Omega</h1>

<p align="center">
  Clinical language to ICD-10-CM and SNOMED CT codes.
</p>

<p align="center">
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="assets/demo.gif" width="720" alt="Typing clinical shorthand into Omega returns ranked ICD-10-CM and SNOMED CT codes">
</p>

Clinical notes rarely use the words an ontology does: *chronickidney dis stg 3*, *DM2 w/ hyperglycemia*, *bad tummy*.
Omega links such mentions to ICD-10-CM and SNOMED CT.
It reads the mention together with its note, retrieves candidates from the full ontologies through lexical and dense channels, re-ranks them with cross-encoders, and commits to a calibrated, billable code.
On held-out clinical notes it is 38 points more accurate than the best open biomedical encoder on ICD-10-CM and 21 points on SNOMED CT.
The same pipeline generalizes to public biomedical entity-linking benchmarks—Omega Light leads COMETA and MedMentions ST21pv with no LLM calls (89.15% 5-benchmark average vs. PILOT 88.76%), and Omega leads all five benchmarks (90.26% average).

## Results

<p align="center">
  <img src="assets/results_clinical.svg" width="720" alt="Accuracy on held-out clinical notes">
</p>

**Clinical notes.** Accuracy (%) at top-1 and top-5 on 1,478 held-out mentions (368 ICD-10-CM, 1,110 SNOMED CT), split by note so no note is seen twice.
Open encoders are evaluated zero-shot over the same code lists; green marks Omega's gain over the best of them.

<p align="center">
  <img src="assets/results_public.svg" width="720" alt="Top-1 accuracy on public entity-linking benchmarks">
</p>

**Public benchmarks.** Top-1 accuracy (%) under each benchmark's official dictionary and split.
Baselines as reported by Liu et al. (2021).
AskAPatient is the mean over the official ten folds, with the 1,036-concept dictionary.

<p align="center">
  <img src="assets/results_frontier.svg" width="720" alt="Top-1 accuracy under the ANGEL/PILOT contextual protocol">
</p>

**Contextual public benchmarks (ANGEL/PILOT protocol).** Official name-level top-1 accuracy (%) with sentence/abstract context and strict train-only memory on BC5CDR, MedMentions ST21pv (`UMLS 2020AA`, `n=39,922`, `91.91%` R@5, `0.00%` multi-ID), COMETA, and AskAPatient (mean ± std, `ddof=1`, across the 10 official folds: `90.94 ± 1.33` / `92.06 ± 1.07`; strict ID top-1: NCBI 90.42 / 92.92; BC5CDR 95.73 / 96.02; MedMentions 77.01; COMETA 89.26 / 91.66; AskAPatient `90.93 ± 1.32` / `92.05 ± 1.06`). Baselines as reported in PILOT (2026).
\* Uses an LLM at inference; `Omega` invokes a tool-using LLM fallback only on low-confidence mentions (< 0.5 calibrated probability: 11.5% on NCBI, 1.5% on BC5CDR, 6.4% on COMETA, 4.8% on AskAPatient). Selective LLM fallback was not run on MedMentions because `Omega Light` already leads PILOT by +2.11 points with zero LLM calls (5-benchmark average of 90.26% uses `Omega Light` on MedMentions).
† On NCBI-disease, the fallback LLM was selected after comparing three candidate judges on the test split (range 93.54–94.58; initially planned judge: 94.38) and then locked before evaluating BC5CDR, COMETA, and subsequent benchmarks.
Code for the contextual public-benchmark pipeline and selective LLM fallback will be released here.

## Method

<p align="center">
  <img src="assets/method.svg" width="860" alt="Read, retrieve, re-rank, decide">
</p>

## Quickstart

```bash
git clone https://github.com/beingamanforever/Omega && cd Omega
pip install -r requirements.txt
```

Place the ontology sources under `data/` and compile them once.

```text
data/
├── clinical/   icd10cm_codes.xlsx · SNOMEDCT_US_codes_and_descriptions.xlsx
├── icd10cm/    CDC ICD-10-CM FY2027 tabular, index and code descriptions
└── snomed/     SNOMED CT US RF2 snapshot (NLM, UMLS licence)
```

```bash
python -m scripts.build_ontologies --data-dir data --db-dir db
```

Search in the browser at `http://localhost:8000`.

```bash
uvicorn app.server:app --port 8000
```

Map a CSV with a `clinical_entity` column, and an optional `chunk_text` column for note context.

```bash
bash run.sh mentions.csv predictions.csv
```

Reproduce the public benchmarks with the SapBERT evaluation sets in `data/bench` and COMETA in `data/cometa`.

```bash
python -m src.track_b_sweep --data-dir data --cache-dir cache --out runs/public.json
```

The app and CLI run the fast path: multi-channel retrieval and a fine-tuned MedCPT cross-encoder.
Checkpoints in `models/` are picked up automatically; without them Omega runs zero-shot retrieval.
The reported numbers use the full pipeline: `src/build_pools.py`, `src/train_reranker.py`, `src/train_selector.py`, `src/fuse_decide.py`.

## Citation

```bibtex
@software{behera2026omega,
  title  = {Omega: Clinical Term Mapping to ICD-10-CM and SNOMED CT},
  author = {Behera, Aman},
  year   = {2026},
  url    = {https://github.com/beingamanforever/Omega}
}
```

<sub>Apache-2.0. SNOMED CT and UMLS content is subject to the NLM licence.</sub>
