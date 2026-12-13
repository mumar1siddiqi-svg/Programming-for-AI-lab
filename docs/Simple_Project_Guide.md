# Explainable Multi-View Spam Email Detection System
### Very Simple Plain-English Guide for Presentation, Demo & Viva

**Course:** CSC-227(L) – Programming for AI | **Section II** | **Group 4** | **Fall 2026**  
**Members:** Muhammad Umar Siddiqi (15959), Muhammad Huzaifa Sohail (16118), Muhammad Arbaz (15967), Syed Hassnain Ali Shah (16141), Ali Raza (16102)

---

## 1. The Big Idea in One Minute
A basic spam detector only looks at words in an email and says **Spam** or **Not Spam**. Spammers can easily trick it by changing a few letters.

Our **Advanced System** acts like a digital security detective that inspects an email from **4 Views at once**:
1. **Text / NLP View:** Reads the Subject and Body separately, fixes disguised letters (`FR33` → `free`), and checks for urgency, promotional hype, and password-bait language.
2. **Sender View:** Checks who sent it — suspicious website endings (`.xyz`, `.top`), random digits in the username, or a mismatched `Reply-To` address.
3. **URL View:** Checks every link — raw IP links (`http://192.168...`), link shorteners (`bit.ly`), or tricky HTML links where the visible text lies about the real destination.
4. **Structural View:** Checks how the email is built — hidden CSS text, embedded HTML `<form>`/`<script>`, missing headers (`Message-ID`), or legitimate `List-Unsubscribe` headers.

Then it **explains WHY** using **SHAP + LIME**, **tests itself against tricky wording changes** (Adversarial Robustness), and shows everything in an **interactive 3D map and live web dashboard**.

---

## 2. Key Real Numbers (From Our Actual Runs)
- **Primary Real Dataset:** Apache SpamAssassin Public Corpus (**4,513** full RFC-822 emails: 2,720 Ham including tricky HTML Hard-Ham + 1,793 Spam).
- **Secondary Generalization Dataset:** Enron-Spam (**2,472** corporate emails, never seen during training).
- **Best Multi-View Model:** **Multinomial Naive Bayes**
  - **F1-Score:** `0.9764` (95% CI: `0.9643` – `0.9868`)
  - **Accuracy:** `98.12%` | **Precision:** `0.9724` | **Recall:** `0.9805`
  - **ROC-AUC:** `0.9981` | **PR-AUC:** `0.9970`
  - **False Positive Rate (FPR):** `1.84%` (Hard-Ham Newsletter FPR: `17.54%`)
  - **Inference Speed:** `1.938 ms` per email
- **Global SHAP View Contributions:** **Text / NLP View:** `57.5%` | **Sender View:** `12.6%` | **URL View:** `9.7%` | **Structural View:** `20.2%`
- **Adversarial Robustness (Avg Recall Under 5 Attacks):** Multi-View LR `96.5%` vs Text-Only LR `96.3%`.

### Model Comparison Table (Text-Only vs. Multi-View)
| Classical ML Model | Text-Only F1 | Multi-View F1 | MV ROC-AUC | MV PR-AUC | MV FPR | 5-Fold CV F1 |
|---|---:|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.9747 | 0.9764 | 0.9981 | 0.9970 | 1.84% | 0.9686 |
| Logistic Regression | 0.9820 | 0.9666 | 0.9911 | 0.9795 | 2.21% | 0.9711 |
| Linear SVM | 0.9820 | 0.9706 | 0.9918 | 0.9790 | 1.65% | 0.9752 |
| Random Forest | 0.9739 | 0.9763 | 0.9981 | 0.9971 | 1.47% | 0.9750 |
| XGBoost | 0.9723 | 0.9763 | 0.9988 | 0.9981 | 1.47% | 0.9795 |

### Threshold Operating Presets (Experiment 6)
| Preset Mode | Threshold | Precision | Recall | F1-Score | False Positive Rate |
|---|---:|---:|---:|---:|---:|
| Balanced (Best F1) | `0.45` | `0.9725` | `0.9833` | `0.9778` | `1.84%` |
| Enterprise Low-FPR | `0.90` | `0.9830` | `0.9666` | `0.9747` | `1.10%` |
| Strict High-Recall | `0.45` | `0.9725` | `0.9833` | `0.9778` | `1.84%` |

---

## 3. How to Give a 5-Minute Live Demo to Your Teacher
1. Run the dashboard: `.venv\Scripts\python.exe -m streamlit run app/dashboard.py`
2. **Tab 1 (Live Email Analyzer):** Load *Phishing Bank Alert* -> click **Analyze Email Threat**. Show the 4-View Radar Chart, Local SHAP bars, and LIME red/green highlighted words. Then switch to *Legitimate HTML Tech Newsletter* to show it avoids false alarms!
3. **Tab 2 (Model Benchmark):** Show Text-Only vs Multi-View across all 5 classical ML models, 5-fold CV, ROC/PR curves, and Confusion Matrix.
4. **Tab 3 (Global XAI):** Show the SHAP donut chart proving all 4 views contribute real evidence.
5. **Tab 4 (Adversarial Robustness Lab):** Pick a spam email, choose *Combined Multi-Technique Evasion*, and run the **Live Stress Test** to show Multi-View catching disguised spam.
6. **Tab 5 (3D Explorer):** Rotate the 3D email space, switch between Text-Only and Multi-View, and hover over individual email dots.
7. **Tab 6 (Cross-Dataset & Thresholds):** Show Enron-Spam zero-shot generalization and move the sidebar threshold slider to watch the live confusion matrix adapt!
