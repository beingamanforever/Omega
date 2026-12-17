# Omega

Clinical term mapping and biomedical entity linking across **ICD-10-CM**, **SNOMED CT**, **MeSH**, **MEDIC**, and **UMLS**.

<p align="center">
  <img src="assets/omega_demo.gif" alt="Omega Live Clinical Term Mapping Demo" width="820" />
</p>

## Benchmarks

### Public BioEL Benchmarks *(Frozen Official Dictionaries, Acc@1 %)*

| Model | NCBI-Disease | BC5CDR-d | BC5CDR-c | AskAPatient | COMETA (s.g.) | COMETA (z.g.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BioBERT | 71.3% | 79.8% | 74.0% | 24.2% | 40.6% | 41.5% |
| PubMedBERT | 77.8% | 89.0% | 93.0% | 43.9% | 42.5% | 46.8% |
| BioSyn | 91.1% | 93.2% | **96.6%** | 82.6% | 71.3% | — |
| SapBERT | 92.0% | 93.5% | 96.5% | 50.8% | 70.5% | 65.9% |
| SapBERT Zero-Shot *(Repro)* | **92.08%** | 93.45% | 96.59% | 72.29% | 68.32% | 69.31% |
| **Omega** | **92.08%** | **93.56%** | **96.59%** | **89.61 ± 1.22%** | **92.78%** *(89.63% str.)* | **70.49%** *(68.09% str.)* |

<details>
<summary>All 10 Official Public BioEL Splits (including CDC ICD-10-CM Index &amp; MedMentions ST21pv)</summary>

| Benchmark | Split | SapBERT Zero-Shot | Omega Acc@1 | Recall@5 |
| :--- | :---: | :---: | :---: | :---: |
| NCBI-Disease | Test (`960`) | 92.08% | **92.08%** | 96.77% |
| BC5CDR-Disease | Test (`4,287`) | 93.45% | **93.56%** | 97.20% |
| BC5CDR-Chemical | Test (`5,015`) | 96.59% | **96.59%** | 98.17% |
| COMETA Stratified-General | Test (`4,350`) | 65.54% / 68.32% | **89.63% / 92.78%** | 97.17% |
| COMETA Stratified-Specific | Test (`4,369`) | 61.68% / 64.41% | **86.27% / 89.24%** | 95.61% |
| COMETA ZeroShot-General | Test (`3,995`) | 66.68% / 69.31% | **68.09% / 70.49%** | 83.58% / 83.80% |
| AskAPatient | 10-Fold CV | 72.29% | **89.61 ± 1.22%** | — |
| CDC ICD-10-CM Index (Grouped) | Test (`7,784`) | 61.10% | **72.98%** | 87.69% |
| CDC ICD-10-CM Index (Unseen Code) | Test (`9,786`) | 61.75% | **69.33%** | 85.47% |
| MedMentions ST21pv *(mention-only)* | Test (`40,157`) | 21.81% / 24.41% | **24.07% / 26.87%** | 29.69% / 29.83% |

</details>

### Clinical EHR Mapping *(ICD-10-CM + SNOMED CT US)*

| Vocabulary | SapBERT Zero-Shot *(Acc@1)* | Omega Frozen TEST *(Acc@1)* | Unseen Acc@1 | R@7 | R@10 | R@64 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ICD-10-CM** (`n=368`) | 31.58% | **74.46%** | **65.91%** | 89.95% | **91.03%** | 93.21% |
| **SNOMED CT US** (`n=1,110`) | 40.07% *(50.39% diag)* | **60.63%** *(70.60% diag)* | **49.11%** | 83.42% | **85.32%** | 89.55% |
| **Combined Micro / Macro** | — | **64.07% / 67.54%** | — | — | — | — |

## Quickstart

```bash
git clone https://github.com/beingamanforever/Omega.git && cd Omega
pip install torch transformers peft bitsandbytes lightgbm scikit-learn fastapi uvicorn bm25s pandas openpyxl
uvicorn app.server:app --host 0.0.0.0 --port 8080   # Live web UI at http://localhost:8080
bash run.sh input_mentions.csv predictions.csv     # Deterministic batch CSV CLI
```
