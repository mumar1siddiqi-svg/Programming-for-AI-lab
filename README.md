# 🛡️ Explainable Multi-View Spam Email Detection System

> **CSC-227(L) Programming for AI — Fall 2026 | Section II | Group 4**  
> Explainable Multi-View Spam Email Detection Using Advanced NLP, Classical Machine Learning, SHAP/LIME Explainability, Adversarial Robustness Analysis, and 3D Interactive Visualization.

## Key Highlights
- **Dimension 1 — Advanced NLP:** Unicode/leetspeak/spacing deobfuscation, separate Subject & Body TF-IDF (word 1–2 n-grams + character 3–5 n-grams), and urgency/promotional/deception linguistic scoring.
- **Dimension 2 — 4-View Email Forensics:** 64 engineered features spanning **Text/NLP (19)**, **Sender Metadata (13)**, **URL Forensics (13)**, and **Structural/HTML/Headers (19)** parsed from real full RFC-822 emails.
- **Dimension 3 — Explainable AI (SHAP + LIME):** Global SHAP view attribution, real-time local SHAP feature contributions, color-coded LIME token highlights, and plain-English threat summaries.
- **Dimension 4 — Defensive Adversarial Robustness:** Benchmarks and live interactive stress-testing across 5 wording perturbations (Synonym Paraphrase, Leetspeak, Spacing Injection, Benign Padding, Combined Evasion).
- **Dimension 5 — 3D Visualization & Unified Streamlit UI:** Interactive 6-tab Threat Intelligence Dashboard connecting all models, live XAI, adversarial simulator, rotatable 3D PCA space, cross-dataset benchmark, and live threshold optimizer.

## Best Results (Apache SpamAssassin Public Corpus, `4,513` RFC-822 Emails)
| Best Model | F1-Score | ROC-AUC | PR-AUC | Precision | Recall | FPR |
|---|---:|---:|---:|---:|---:|---:|
| **Multinomial Naive Bayes (Multi-View)** | **0.9764** | **0.9981** | **0.9970** | **0.9724** | **0.9805** | **1.84%** |

## Project Structure
```text
├── app/
│   ├── dashboard.py              # 6-tab interactive Streamlit UI (everything connected)
│   └── ui_components.py          # Plotly charts, 3D explorer, presets, styling
├── src/
│   ├── config.py                 # Paths, lexicons, feature groups
│   ├── data/
│   │   ├── download_datasets.py  # SpamAssassin + Enron-Spam downloader
│   │   └── email_parser.py       # Full RFC-822 / MIME / HTML / URL parser
│   ├── features/
│   │   ├── nlp_preprocessing.py  # Deobfuscation, lemmatization, lexicon scoring
│   │   ├── multiview_extractor.py# 64 features across 4 Email Views + diagnostics
│   │   └── feature_fusion.py     # Leak-free scikit-learn Multi-View fusion transformer
│   ├── models/
│   │   ├── train_pipeline.py     # 5 Classical ML models, 5-fold CV, 95% Bootstrap CI
│   │   └── predictor.py          # Unified inference + live SHAP/LIME/Adversarial engine
│   ├── explainability/
│   │   └── xai_engine.py         # Global & Local SHAP + Local LIME
│   └── evaluation/
│       ├── adversarial.py        # 5 controlled defensive wording perturbations
│       ├── projection_3d.py      # TruncatedSVD + PCA 3D feature projections
│       └── experiments.py        # Master runner for all 6 research experiments
├── scripts/
│   ├── run_all.py                # End-to-end training & experiment pipeline
│   └── generate_simple_docs.py   # Generates plain-English Word & Markdown docs
├── docs/
│   ├── Simple_Project_Document.docx
│   └── Simple_Project_Guide.md
├── tests/
│   └── test_pipeline.py          # Automated pytest unit & integration tests
└── requirements.txt
```

## Quick Start
```powershell
# 1. Run end-to-end training & all 6 experiments (downloads public datasets if absent)
.venv\Scripts\python.exe -m scripts.run_all

# 2. Launch the interactive Threat Intelligence Dashboard
.venv\Scripts\python.exe -m streamlit run app/dashboard.py

# 3. Run automated verification tests
.venv\Scripts\python.exe -m pytest -v
```
