# 🏫 SMUSD Early Warning System

An open-source early warning tool built in partnership with **San Marcos Unified School District (SMUSD)** to identify English Learner (EL) students at risk of becoming **Long-Term English Learners (LTELs)** — students who remain in EL status for 6 or more years without reclassifying.

Built by the UC San Diego Rady School of Management MSBA Capstone Team (2025–2026), this tool uses CatBoost machine learning models trained on ~6,000 student-year records across three anchor years (2021–2024). It routes students into three independent model streams by grade level, auto-computes all derived features from raw district exports, and provides SHAP-based explanations for every flagged student so counselors understand *why* a student was flagged — not just *that* they were flagged.

**Built with:** Python · CatBoost · Streamlit · SHAP · scikit-learn · pandas

---

## 📌 Background

California Education Code defines a Long-Term English Learner as a student who has been enrolled in California schools for more than 6 years and has not yet reclassified to Fluent English Proficient status. LTELs face disproportionate risks of academic disengagement, course failure, and not graduating on time.

This tool gives counselors and EL coordinators a data-driven way to identify students showing early LTEL risk patterns — before they reach the 6-year threshold — so interventions can happen when they're most effective.

---

## 🏗️ Architecture

The system uses three independently tuned CatBoost models, one per grade band:

| Stream | Grades | Key Signals | AUC | Recall | Precision |
|---|---|---|---|---|---|
| Elementary | 1–5 | Lexile score, Lexile trajectory, years in EL | 0.872 | 85.6% | 41.2% |
| Middle School | 6–8 | Lexile score, SPED status, years in EL | 0.876 | 84.8% | 51.9% |
| High School | 9–12 | Absence trajectory, CAASPP ELA score | 0.646 | 82.6% | 12.4% |

Each model was tuned using `RandomizedSearchCV` with 100 iterations and 5-fold `StratifiedGroupKFold` cross-validation. The optimization metric is **F2** (weighted toward recall) — reflecting the district's priority of catching as many at-risk students as possible over minimizing false alarms.

---

## 🚀 Setup

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/smusd-early-warning-system.git
cd smusd-early-warning-system
```

### 2. Install dependencies
```bash
pip install streamlit catboost xgboost scikit-learn shap joblib pandas numpy
```

### 3. Add model files
The three trained model pipelines are included in the `models/` folder:
```
models/
├── model_elem.pkl    # Elementary CatBoost pipeline
├── model_mid.pkl     # Middle School CatBoost pipeline
└── model_hs.pkl      # High School CatBoost pipeline
```

To retrain models from scratch, run the full v21 notebook and export using:
```python
import joblib, os
os.makedirs("models", exist_ok=True)
joblib.dump(tuned_elem_pipe, "models/model_elem.pkl")
joblib.dump(tuned_mid_pipe,  "models/model_mid.pkl")
joblib.dump(tuned_hs_pipe,   "models/model_hs.pkl")
```

### 4. Run the app
```bash
streamlit run app.py
```

---

## 📂 Input File Format

Upload a CSV with **one row per student per year**. The app auto-computes all derived features — no preprocessing needed.

### Always required
| Column | Description |
|---|---|
| `perm_id` | Unique student identifier |
| `grade_level_code` | Numeric grade level (1–12) |
| `years_in_el` | Years enrolled in EL program |
| `sped_flag` | Special education status — 0/1 or Y/N |

### Elementary & Middle School (add these)
| Column | Description |
|---|---|
| `lexile_score` | iReady Lexile score |
| `absences` | Total absences that year |

### High School (add these instead)
| Column | Description |
|---|---|
| `caaspp_ela_score` | CAASPP ELA scaled score |
| `absences` | Total absences that year |

### Optional but recommended
| Column | Description |
|---|---|
| `school_year` | Year of record (e.g. 2023) — enables year-over-year change features |
| `first_name` | Appears in output table |
| `last_name` | Appears in output table |

> **Note:** Missing values are filled with training-set medians automatically. Change features (`lexile_change`, `absence_change`) require multi-year data with a `school_year` column — without it, they are estimated from training averages.

---

## 🔍 What the App Auto-Computes

From your raw inputs the app automatically derives all model features:

| Computed Feature | How | Stream |
|---|---|---|
| `lexile_z_prior` | Lexile z-scored within grade level | Elem + Mid |
| `lexile_change` | YoY change in z-scored Lexile | Elem + Mid |
| `lexile_z_x_years` | Lexile z-score × years in EL | Elem + Mid |
| `lexile_change_x_years` | Lexile change × years in EL | Elem + Mid |
| `absences_log1p` | log(absences + 1) | All |
| `absence_change` | YoY change in log absences | All |
| `absences_x_years` | Log absences × years in EL | Elem + HS |
| `caaspp_z_prior` | CAASPP ELA z-scored within grade | HS only |

---

## 🧠 SHAP Explanations

For every student flagged at risk, the app generates a SHAP explanation showing the top 5 factors that drove their risk score — and how much each one contributed. Red bars increase risk, green bars decrease it.

SHAP (SHapley Additive exPlanations) measures each factor's individual contribution to the risk score. Instead of a black box that just says "this student is at risk," counselors see exactly why — for example: *"flagged mainly because Lexile score is 1.8 standard deviations below grade peers and student has been in EL for 7 years."*

---

## 🗂️ Repo Structure

```
smusd-early-warning-system/
├── app.py                          # Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── models/
│   ├── model_elem.pkl              # Elementary model
│   ├── model_mid.pkl               # Middle School model
│   └── model_hs.pkl                # High School model
├── demo_elementary_1000.csv        # Synthetic demo data — Elementary
├── demo_middleschool_1000.csv      # Synthetic demo data — Middle School
└── demo_highschool_1000.csv        # Synthetic demo data — High School
```

---

## 🔒 Privacy

- **No student data is stored or transmitted externally.** All uploaded files are processed in memory and cleared when the browser session ends.
- Demo files contain entirely synthetic data — no real student records.
- For production use with real student records, we recommend running the app locally on district servers so data never leaves the district network.

---

## 📊 Demo Data

Three synthetic demo files are included for testing:

| File | Rows | Students | Grades |
|---|---|---|---|
| `demo_elementary_1000.csv` | 1,000 | 500 | 1–5 |
| `demo_middleschool_1000.csv` | 1,000 | 500 | 6–8 |
| `demo_highschool_1000.csv` | 1,000 | 500 | 9–12 |

All files include two school years (2022 + 2023) per student, realistic missing data rates, and feature distributions calibrated to match the real SMUSD cohort statistics.

---

## 👥 Team

Built by the **UC San Diego Rady School of Management MSBA Capstone Team**, in partnership with San Marcos Unified School District.

| Name | Role |
|---|---|
| Ruby Rodriguez | Team Lead · Modeling · App Development |
| Hans Dong | Data Engineering · EDA |
| Qingyao Sun | Feature Engineering · Modeling |
| Paola Montejo | Data Analysis · Visualization |
| Peirong Zhang | Modeling · Evaluation |

**Program:** Master of Science in Business Analytics (MSBA) · 2025–2026
**Advisor:** UC San Diego Rady School of Management
**Client:** San Marcos Unified School District

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
