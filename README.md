# Omega

**High-precision clinical entity normalization and biomedical entity linking across ICD-10-CM, SNOMED CT, MeSH, MEDIC, and UMLS.**

Omega unifies clinical text normalization, degree-capped directional Rocchio dictionary retrieval, orthogonal multi-encoder matching (`SapBERT`, `BioLORD-2023`, `BM25`, `Char-TFIDF`), dual pointwise cross-encoders (`Qwen3-Reranker-0.6B` + `MedCPT`), set-wise attribute-diff adjudication (`Qwen3-4B-Instruct`), and `LGBMRanker@10` meta-fusion with deterministic **SAPS conformal prediction sets** and **Top-1-Locked** coder-list optimization.

<p align="center">
  <img src="assets/omega_demo.gif" alt="Omega Live Clinical Entity Normalization Demo" width="840" />
</p>

---

## Architecture

```mermaid
flowchart LR
  Q["🩺 Clinical Mention\n& Note Context"] --> P["🧹 Clause-Scoped Preprocessor\nSection · NegEx · Ab3P · Slots"]
  P --> R["🔎 6-Channel Retrieval\nExact · SapBERT · BioLORD\nBM25 · Char · OOF-kNN"]
  D["🧬 SQLite Ontologies\nICD-10-CM · SNOMED CT\nRocchio & IS-A DAG"] --> R
  R --> RR["⚖️ Dual Rerankers\nQwen3-0.6B + MedCPT"]
  RR --> S["🧠 Set-Wise Selector\nAttribute-Diff Qwen3-4B"]
  S --> F["📊 LambdaRank@10 Stacker\nPost-Process · Top-1-Lock · SAPS"]
  F --> O["✅ Ranked Codes & Sets\nCLI · FastAPI · BioSyn UI"]
```

---

## Main Results

### 1. Official Public BioEL Benchmarks vs. Open-Source Baselines

All public benchmarks are evaluated strictly against their **frozen official ontologies** (`MEDIC`, `MeSH`, `SNOMED CT 2020`, `ICD-10-CM Index`, `UMLS 2017AA ST21pv`) with zero external knowledge-base contamination. Published baseline numbers are reported from Sung et al. (ACL 2020) and Liu et al. (NAACL 2021).

| Model / Method | NCBI-Disease | BC5CDR-d | BC5CDR-c | AskAPatient | COMETA (s.g.) | COMETA (z.g.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BioBERT (Lee et al., 2020) | 71.3% | 79.8% | 74.0% | 24.2% | 40.6% | 41.5% |
| PubMedBERT (Gu et al., 2020) | 77.8% | 89.0% | 93.0% | 43.9% | 42.5% | 46.8% |
| BioSyn (Sung et al., ACL 2020) | 91.1% | 93.2% | **96.6%** | 82.6% | 71.3% | — |
| SapBERT (Liu et al., NAACL 2021) | 92.0% | 93.5% | 96.5% | 50.8% | 70.5% | 65.9% |
| SapBERT Zero-Shot *(Reproduced N0)* | **92.08%** | 93.45% | 96.59% | 72.29% | 68.32% | 69.31% |
| **Omega (Ours)** | **92.08%** | **93.56%** | **96.59%** | **89.61 ± 1.22%** | **92.78%** *(89.63% str.)* | **70.49%** *(68.09% str.)* |

> **Full 10-Benchmark Suite (Track B):** Omega further achieves **89.24% lenient / 86.27% strict** (`R@5 = 95.61%`) on `COMETA Stratified-Specific` (vs. `64.41%` / `61.68%` zero-shot SapBERT), **72.98%** (`R@5 = 87.69%`) on `CDC ICD-10-CM Index (Grouped)` (vs. `61.10%` zero-shot), **69.33%** (`R@5 = 85.47%`) on `CDC ICD-10-CM Index (Unseen Code)` (vs. `61.75%` zero-shot), and **26.87% lenient / 24.07% strict** on mention-only `MedMentions ST21pv` (vs. `24.41%` / `21.81%` zero-shot), while complementing knowledge-infused contrastive models such as CODER (Yuan et al., JBI 2022).

<details>
<summary>Complete Track B Results Across All 10 Official Benchmarks (Click to Expand)</summary>

| Official Benchmark | Split / Eval Size | SapBERT Zero-Shot Acc@1 | Omega Acc@1 | Delta | Omega Recall@5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| NCBI-Disease | Test (`n=960`) | 92.08% | **92.08%** | +0.00 | **96.77%** |
| BC5CDR-Disease | Test (`n=4,287`) | 93.45% | **93.56%** | +0.11 | **97.20%** |
| BC5CDR-Chemical | Test (`n=5,015`) | 96.59% | **96.59%** | +0.00 | **98.17%** |
| COMETA Stratified-General | Test (`n=4,350`) | 65.54% / 68.32% | **89.63% / 92.78%** | +24.09 | **97.17%** |
| COMETA Stratified-Specific | Test (`n=4,369`) | 61.68% / 64.41% | **86.27% / 89.24%** | +24.59 | **95.61%** |
| COMETA ZeroShot-General | Test (`n=3,995`) | 66.68% / 69.31% | **68.09% / 70.49%** | +1.41 | **83.58% / 83.80%** |
| AskAPatient | 10-Fold CV | 72.29% | **89.61 ± 1.22%** | +17.32 | — |
| CDC ICD-10-CM Index (Grouped) | Test (`n=7,784`) | 61.10% | **72.98%** | +11.88 | **87.69%** |
| CDC ICD-10-CM Index (Unseen Code) | Test (`n=9,786`) | 61.75% | **69.33%** | +7.58 | **85.47%** |
| MedMentions ST21pv *(mention-only)* | Test (`n=40,157`) | 21.81% / 24.41% | **24.07% / 26.87%** | +2.26 | **29.69% / 29.83%** |

</details>

---

### 2. Dual-Terminology Clinical EHR Mapping (`ICD-10-CM` & `SNOMED CT US`)

Evaluated on chunk-grouped clinical notes (`70% train / 15% dev / 15% frozen test`), tracking accuracy, unseen-code generalization, top-k recall (`R@5/@7/@10/@64`), risk-coverage calibration (`AURC`), and **SAPS conformal set coverage**.

| Metric | SapBERT Zero-Shot *(DEV)* | Omega *(DEV)* | Omega *(Frozen TEST)* |
| :--- | :---: | :---: | :---: |
| **ICD-10-CM Acc@1** (`n=368` TEST) | 31.58% | 71.52% *(CI 66.4–76.7%)* | **74.46%** *(CI 69.3–79.0%)* |
| **ICD-10-CM Unseen-Code Acc@1** (`n=88`) | 39.29% | 63.10% | **65.91%** *(R@64 88.64%)* |
| **ICD-10-CM Recall@5 / @7 / @10 / @64** | — / — / — / 75.85% | 88.24 / 89.47 / 91.33 / 91.95% | **88.32 / 89.95 / 91.03 / 93.21%** |
| **ICD-10-CM Calibration** *(AURC / P@45% / SAPS-90%)* | — | 0.1069 / — / 90.4% | **0.0912 / 93.37% / 91.03%** *(k=8.06)* |
| **SNOMED CT US All Acc@1** (`n=1,110` TEST) | 40.07% | 58.56% *(CI 55.8–61.7%)* | **60.63%** *(CI 57.9–63.7%)* |
| **SNOMED CT US Diagnosis Acc@1** | 50.39% | 68.83% | **70.60%** |
| **SNOMED CT US Unseen-Code Acc@1** (`n=505`) | 39.57% | 48.82% | **49.11%** *(R@64 84.75%)* |
| **SNOMED CT US Recall@5 / @7 / @10 / @64** | — / — / — / 75.68% | 77.41 / 79.78 / 82.06 / 86.07% | **81.17 / 83.42 / 85.32 / 89.55%** |
| **SNOMED CT US Calibration** *(AURC / P@45% / P@50%)* | — | 0.1764 / — / 82.7% | **0.1756 / 86.80% / 83.96%** |
| **Combined Micro / Macro Headline** (`n=1,478`) | — | 61.51% / 65.04% | **64.07% / 67.54%** *(Both 60.42%)* |

---

### 3. Controlled Ablation Trajectory (`N0 → Frozen TEST`)

| Stage | Configuration | ICD Acc@1 *(Unseen)* | SNOMED All / Diag *(Unseen)* | R@10 *(ICD / SNOMED)* |
| :--- | :--- | :---: | :---: | :---: |
| **N0** | Zero-shot SapBERT | 31.58% *(39.29%)* | 40.07% / 50.39% *(39.57%)* | — |
| **N1** | 5-channel RRF + `Qwen3-Reranker-0.6B` LoRA + LGBM | 64.09% *(54.76%)* | 53.19% / 61.30% *(43.90%)* | — |
| **N4** | +FY2027 aliases + query-adapted `SapBERT` + `TagClf` + Rocchio + `MedCPT` | 66.87% *(55.95%)* | 54.74% / 64.68% *(45.28%)* | 91.64% / — |
| **N5 / N6** | +Set-wise Attribute-Diff `Qwen3-4B` Selector + L2-LR + NLM coupling | 70.59% *(58.33%)* | 58.20% / 68.05% *(48.23%)* | 91.95% / 81.88% |
| **N10 / N11a** | +Clause-scoped ConText + `LGBMRanker@10` + Top-1-Lock + Selective UMLS | **71.52%** *(**63.10%**)* | **58.56% / 68.83%** *(**48.82%**)* | **91.33% / 82.06%** |
| **Frozen TEST** | **Single locked evaluation** | **74.46%** *(**65.91%**)* | **60.63% / 70.60%** *(**49.11%**)* | **91.03% / 85.32%** |

**Key Findings:**
- **Selective Dictionary Expansion:** Adding FY2027 CDC descriptions and UMLS 2017AA unambiguous synonyms lifts ICD-10-CM unseen accuracy by `+4.77` pts (`58.33% → 63.10%` DEV), whereas clean RF2 FSN+PT+supplied aliases outperform synonym-bloated indexes on polyhierarchical SNOMED CT (`58.56%` vs. `56.01%`) by preventing cross-semantic-tag homonym collisions.
- **Orthogonal Rerank + Set-Wise Adjudication:** Combining bidirectional `MedCPT` with causal `Qwen3-Reranker-0.6B` and candidate-shuffled `Qwen3-4B` comparative prompts closes difficult sibling, specificity, and semantic-tag confusions.
- **Top-1-Locked Coder Lists & SAPS Conformal Sets:** Enforcing hard Top-1 locking guarantees zero Acc@1 regression while improving rank-7/10 coverage and calibrating finite-sample prediction set sizes.
- **Verified Determinism & Latency:** Two independent batch CLI runs produce byte-identical CSV output (`diff -u` empty) at **p50 = 875.6 ms / p95 = 1,291.5 ms** per dual-terminology query on a single A10G GPU.

---

## Quickstart

### 1. Environment
```bash
git clone https://github.com/beingamanforever/Omega.git && cd Omega
pip install torch transformers peft bitsandbytes lightgbm scikit-learn fastapi uvicorn bm25s pandas openpyxl
python3 tests/test_core.py
```

### 2. Launch the Live BioSyn-Style Web UI
```bash
uvicorn app.server:app --host 0.0.0.0 --port 8080
```
Open `http://localhost:8080` to normalize clinical terms interactively across **ICD-10-CM** and **SNOMED CT**, with optional clinical context for abbreviation disambiguation.

### 3. Deterministic Batch Inference
```bash
bash run.sh input_mentions.csv predictions.csv
```

---

## Repository Structure

```text
app/
  server.py               # FastAPI inference engine (startup warmup, /api/map, /api/batch)
  static/index.html       # Minimal real-time typeahead UI
src/
  preprocess.py           # Clause-scoped ConText/NegEx, section detector, Ab3P, DP split, LuiNorm
  ontology.py             # SQLite ontology compilers (ICD-10-CM FY2027, SNOMED CT RF2, UMLS, MeSH)
  retrieve.py             # 6-channel dense + sparse + OOF-kNN retrieval
  train_retriever.py      # Query-only InfoNCE + cosine anchor + directional Rocchio pooling
  train_tag_classifier.py # Context & section-aware SNOMED semantic-tag classifier
  build_pools.py          # Multi-view RRF + ontology neighborhood candidate pool construction
  train_reranker.py       # Dual cross-encoder training & scoring (Qwen3-0.6B + MedCPT)
  train_selector.py       # Set-wise Attribute-Diff QLoRA selector (Qwen3-4B-Instruct)
  postprocess.py          # Guideline features, Top-1-Locked coder lists, SAPS conformal sets
  fuse_decide.py          # GroupKFold LGBM + L2-LR + LGBMRanker@10 stacker & isotonic calibration
  track_b_sweep.py        # Official frozen-KB evaluation across all 10 BioEL benchmarks
  cli_predict.py          # Deterministic CSV batch CLI & legality validator
scripts/                  # Environment bootstrap and SQLite ontology builder
tests/                    # Core unit tests
artifacts/metrics/        # Verified JSON benchmark summaries
```

---

## References

- Sung et al. *Biomedical Entity Representations with Synonym Marginalization (BioSyn).* ACL 2020.
- Liu et al. *Self-Alignment Pretraining for Biomedical Entity Representations (SapBERT).* NAACL 2021.
- Yuan et al. *CODER: Knowledge-infused cross-lingual medical term embedding for term normalization.* JBI 2022.
- Remy et al. *BioLORD-2023: Semantic Textual Representations Fusing LLM and Clinical Knowledge Graph Insights.* JAMIA 2024.
- Jin et al. *MedCPT: Contrastive Pre-trained Transformers with Large-scale PubMed Search Logs.* Bioinformatics 2023.
- Huang et al. *Conformal Prediction for Deep Classifier via Label Ranking (SAPS).* ICML 2024.
