"""
SMUSD Early Warning System — Streamlit App v5
Fixed expander label visibility + full aesthetic refresh.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(
    page_title="SMUSD Early Warning System",
    page_icon="🏫",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY  = "#002147"
GOLD  = "#C99700"
LIGHT = "#EEF1F5"
WHITE = "#FFFFFF"
RED   = "#C0392B"
GREEN = "#1A7A4A"
CARD  = "#FFFFFF"
BORDER= "#D0D7E3"

st.markdown(f"""
<style>
    /* ── Global ── */
    .stApp {{ background-color: {LIGHT}; font-family: 'Inter', sans-serif; }}
    .block-container {{ padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1200px; }}

    /* ── Header ── */
    .header-banner {{
        background: linear-gradient(135deg, {NAVY} 0%, #003580 100%);
        padding: 1.4rem 2rem; border-radius: 12px;
        margin-bottom: 1.5rem; display: flex; align-items: center;
        justify-content: space-between;
        box-shadow: 0 4px 12px rgba(0,33,71,0.25);
    }}
    .header-title {{ color: {WHITE}; font-size: 1.6rem; font-weight: 800;
        margin: 0; letter-spacing: -0.3px; }}
    .header-subtitle {{ color: {GOLD}; font-size: 0.88rem;
        margin: 0.25rem 0 0 0; font-weight: 500; }}
    .header-badge {{
        background: {GOLD}; color: {NAVY}; padding: 0.35rem 1rem;
        border-radius: 20px; font-size: 0.75rem; font-weight: 800;
        letter-spacing: 0.5px; white-space: nowrap;
    }}

    /* ── Metric cards ── */
    .metric-card {{
        background: {CARD}; border-radius: 12px; padding: 1.1rem 1.3rem;
        border-left: 5px solid {GOLD}; box-shadow: 0 2px 8px rgba(0,0,0,0.07);
        margin-bottom: 0.8rem;
    }}
    .metric-value {{ font-size: 2.2rem; font-weight: 900; color: {NAVY}; line-height: 1; }}
    .metric-label {{ font-size: 0.75rem; color: #666; margin-top: 0.3rem;
        text-transform: uppercase; letter-spacing: 0.8px; font-weight: 600; }}

    /* ── Section headers ── */
    .section-header {{
        color: {NAVY}; font-size: 1.1rem; font-weight: 800;
        border-bottom: 3px solid {GOLD}; padding-bottom: 0.4rem;
        margin-bottom: 1rem; margin-top: 0.5rem;
    }}

    /* ── Info / warning boxes ── */
    .info-box {{
        background: {CARD}; border: 1px solid {BORDER}; border-radius: 10px;
        padding: 1rem 1.3rem; margin-bottom: 1rem;
        font-size: 0.88rem; color: #2c2c2c; line-height: 1.6;
    }}
    .note-box {{
        background: #FFF8E7; border: 1px solid #F0D070; border-radius: 10px;
        padding: 0.9rem 1.2rem; margin-bottom: 1rem;
        font-size: 0.85rem; color: #5a4000;
    }}

    /* ── SHAP expanders — CRITICAL FIX ── */
    /* Force expander header text to always be dark and visible */
    .streamlit-expanderHeader {{
        background-color: {NAVY} !important;
        border-radius: 8px !important;
        padding: 0.7rem 1rem !important;
        margin-bottom: 4px !important;
        border: none !important;
    }}
    .streamlit-expanderHeader p,
    .streamlit-expanderHeader span,
    .streamlit-expanderHeader div {{
        color: {WHITE} !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
    }}
    .streamlit-expanderHeader svg {{
        fill: {WHITE} !important;
        stroke: {WHITE} !important;
    }}
    .streamlit-expanderContent {{
        background: {CARD} !important;
        border: 1px solid {BORDER} !important;
        border-radius: 0 0 8px 8px !important;
        padding: 1rem 1.2rem !important;
    }}

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {{
        background: {NAVY} !important;
    }}
    [data-testid="stSidebar"] * {{
        color: {WHITE} !important;
    }}
    [data-testid="stSidebar"] .section-header {{
        color: {GOLD} !important;
        border-bottom-color: {GOLD} !important;
    }}
    [data-testid="stSidebar"] .info-box {{
        background: rgba(255,255,255,0.08) !important;
        border-color: rgba(255,255,255,0.15) !important;
        color: #ccd6f6 !important;
    }}
    [data-testid="stSidebar"] hr {{
        border-color: rgba(255,255,255,0.15) !important;
    }}

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {{
        background: {CARD}; border-radius: 10px; padding: 4px;
        border: 1px solid {BORDER}; gap: 4px;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px; padding: 0.5rem 1.2rem;
        font-weight: 600; color: #555;
    }}
    .stTabs [aria-selected="true"] {{
        background: {NAVY} !important; color: {WHITE} !important;
    }}

    /* ── Tables ── */
    [data-testid="stDataFrame"] {{ border-radius: 10px; overflow: hidden; }}

    /* ── Buttons ── */
    .stButton > button {{
        background: {NAVY}; color: {WHITE}; border: none;
        border-radius: 8px; font-weight: 700; padding: 0.6rem 1.2rem;
        transition: background 0.2s;
    }}
    .stButton > button:hover {{ background: #003580; }}
    .stDownloadButton > button {{
        border-radius: 8px; font-weight: 600;
    }}

    /* ── File uploader ── */
    [data-testid="stFileUploader"] {{
        background: {CARD}; border: 2px dashed {BORDER};
        border-radius: 10px; padding: 1rem;
    }}

    /* ── Footer ── */
    .footer {{
        text-align: center; color: #888; font-size: 0.75rem;
        margin-top: 2.5rem; padding-top: 1rem;
        border-top: 1px solid {BORDER};
    }}

    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}

    /* ── Force widget labels and main content text to be visible ── */
    section[data-testid="stMain"] [data-testid="stWidgetLabel"] p,
    section[data-testid="stMain"] [data-testid="stWidgetLabel"] span,
    section[data-testid="stMain"] .stSelectbox label,
    section[data-testid="stMain"] .stToggle label p,
    section[data-testid="stMain"] .stFileUploader label {{
        color: #1a1a2e !important;
    }}

    /* ── Spinner / loading text ── */
    [data-testid="stSpinner"] p,
    [data-testid="stSpinner"] span,
    .stSpinner p,
    .stSpinner span,
    div[data-testid="stSpinner"] > div > p {{
        color: #002147 !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
    }}
    /* Spinner animation color */
    [data-testid="stSpinner"] svg circle {{
        stroke: #002147 !important;
    }}
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────
MODEL_DIR = Path("models")

FEATURES = {
    "Elementary": [
        "years_in_el", "absences_log1p", "sped_flag",
        "lexile_z_prior", "lexile_z_x_years", "lexile_change",
        "lexile_change_x_years", "absences_x_years", "absence_change",
    ],
    "Middle School": [
        "years_in_el", "absences_log1p", "sped_flag",
        "lexile_z_prior", "lexile_z_x_years", "lexile_change",
        "lexile_change_x_years", "absence_change",
    ],
    "High School": [
        "caaspp_z_prior", "sped_flag", "absences_log1p",
        "years_in_el", "absences_x_years", "absence_change",
    ],
}

FEAT_LABELS = {
    "lexile_z_prior":         "Lexile score vs grade peers",
    "lexile_z_x_years":       "Low Lexile × years in EL",
    "lexile_change":          "Lexile trajectory (year-over-year)",
    "lexile_change_x_years":  "Declining Lexile × years in EL",
    "absences_log1p":         "Total absences",
    "absence_change":         "Absence trend (year-over-year)",
    "absences_x_years":       "High absences × years in EL",
    "sped_flag":              "Special education status",
    "years_in_el":            "Years in EL program",
    "caaspp_z_prior":         "CAASPP ELA score vs grade peers",
}

THRESHOLDS = {
    "Elementary":    0.60,
    "Middle School": 0.65,
    "High School":   0.35,
}

def grade_to_stream(grade):
    if grade in range(1, 6):  return "Elementary"
    if grade in range(6, 9):  return "Middle School"
    if grade in range(9, 13): return "High School"
    return None

def find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

# ── Preprocessing ──────────────────────────────────────────────
def preprocess(df_raw, app_warnings):
    df = df_raw.copy()
    id_col      = find_col(df, ["perm_id", "student_id", "id"])
    grade_col   = "grade_level_code"
    year_col    = find_col(df, ["school_year", "year", "academic_year", "sy"])
    lexile_col  = find_col(df, ["lexile_score", "lexile", "iready_lexile", "lexile_prior"])
    absence_col = find_col(df, ["absences", "absences_total", "total_absences", "absences_prior"])
    caaspp_col  = find_col(df, ["caaspp_ela_score", "caaspp_ela_prior", "caaspp_prior", "caaspp_ela"])
    sped_col    = find_col(df, ["sped_flag", "special_ed", "sped", "iep_flag"])
    yrs_col     = find_col(df, ["years_in_el", "el_years", "years_el"])

    df["years_in_el"] = pd.to_numeric(df[yrs_col], errors="coerce") if yrs_col else np.nan

    if sped_col:
        if df[sped_col].dtype == object:
            df["sped_flag"] = df[sped_col].map(
                {"Y":1,"N":0,"y":1,"n":0,"Yes":1,"No":0,"YES":1,"NO":0,"1":1,"0":0}
            ).fillna(0)
        else:
            df["sped_flag"] = pd.to_numeric(df[sped_col], errors="coerce").fillna(0)
    else:
        df["sped_flag"] = 0
        app_warnings.append("⚠️ No SPED column found — defaulting to 0 for all students.")

    if absence_col:
        df["_absences_raw"] = pd.to_numeric(df[absence_col], errors="coerce").fillna(0)
        df["absences_log1p"] = np.log1p(df["_absences_raw"])
    else:
        df["absences_log1p"] = np.nan
        df["_absences_raw"]  = np.nan
        app_warnings.append("⚠️ No absences column found — filled with training median.")

    if lexile_col:
        df["_lexile_raw"] = pd.to_numeric(df[lexile_col], errors="coerce")
        df["lexile_z_prior"] = df.groupby(grade_col)["_lexile_raw"].transform(
            lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 0 else np.nan
        )
    else:
        df["_lexile_raw"]    = np.nan
        df["lexile_z_prior"] = np.nan

    if caaspp_col:
        df["_caaspp_raw"] = pd.to_numeric(df[caaspp_col], errors="coerce")
        df["caaspp_z_prior"] = df.groupby(grade_col)["_caaspp_raw"].transform(
            lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 0 else np.nan
        )
    else:
        df["caaspp_z_prior"] = np.nan

    multi_year = False
    if year_col and id_col:
        df["_year_num"] = pd.to_numeric(df[year_col], errors="coerce")
        if (df.groupby(id_col)["_year_num"].nunique() > 1).any():
            multi_year = True

    if multi_year:
        df = df.sort_values([id_col, "_year_num"])
        df["_lexile_z_lag"] = df.groupby(id_col)["lexile_z_prior"].shift(1)
        df["_abs_log_lag"]  = df.groupby(id_col)["absences_log1p"].shift(1)
        df["lexile_change"]  = df["lexile_z_prior"] - df["_lexile_z_lag"]
        df["absence_change"] = df["absences_log1p"] - df["_abs_log_lag"]
        df = df.sort_values("_year_num", ascending=False).drop_duplicates(
            subset=[id_col], keep="first"
        )
        app_warnings.append("ℹ️ Multi-year data detected — change features computed from actual student history.")
    else:
        df["lexile_change"]  = np.nan
        df["absence_change"] = np.nan
        app_warnings.append(
            "ℹ️ Single-year data — change features estimated from district training averages. "
            "Add a `school_year` column with multiple years for more accurate predictions."
        )

    df["lexile_z_x_years"]      = df["lexile_z_prior"]  * df["years_in_el"]
    df["lexile_change_x_years"] = df["lexile_change"]   * df["years_in_el"]
    df["absences_x_years"]      = df["absences_log1p"]  * df["years_in_el"]
    df["grade_level_code"]      = pd.to_numeric(df[grade_col], errors="coerce")
    df["_stream"] = df["grade_level_code"].apply(
        lambda g: grade_to_stream(int(g)) if pd.notna(g) else None
    )

    return df, multi_year, id_col


# ── SHAP ──────────────────────────────────────────────────────
def get_shap_explanation(model, X_row, feature_names, top_n=5):
    try:
        import shap
        explainer   = shap.TreeExplainer(model.named_steps["m"])
        X_transformed = model.named_steps["pre"].transform(X_row)
        shap_vals   = explainer.shap_values(X_transformed)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        shap_vals = shap_vals[0]
        pairs = sorted(zip(feature_names, shap_vals),
                       key=lambda x: abs(x[1]), reverse=True)[:top_n]
        result = []
        for feat, sv in pairs:
            label   = FEAT_LABELS.get(feat, feat)
            raw_val = X_row[feat].values[0] if feat in X_row.columns else None
            result.append((label, float(sv), raw_val))
        return result
    except Exception:
        return []


# ── Load models ───────────────────────────────────────────────
@st.cache_resource
def load_models():
    models = {}
    for stream, fname in [
        ("Elementary",    "model_elem.pkl"),
        ("Middle School", "model_mid.pkl"),
        ("High School",   "model_hs.pkl"),
    ]:
        path = MODEL_DIR / fname
        if path.exists():
            models[stream] = joblib.load(path)
    return models

models      = load_models()
models_loaded = len(models) == 3

# ── Header ────────────────────────────────────────────────────
st.markdown(f"""
<div class="header-banner">
    <div>
        <p class="header-title">🏫 SMUSD Early Warning System</p>
        <p class="header-subtitle">
            English Learner · Long-Term Risk Identification · San Marcos Unified School District
        </p>
    </div>
    <div class="header-badge">UC SAN DIEGO · RADY SCHOOL</div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f'<p class="section-header" style="color:{GOLD}; border-bottom-color:{GOLD}">⚙️ About</p>',
                unsafe_allow_html=True)
    st.markdown(f"""
    <div class="info-box">
        Upload a student CSV export. The app auto-computes all
        derived features, routes each student to the correct model
        by grade, and flags those at risk of becoming
        <strong>Long-Term English Learners (LTELs)</strong> —
        then explains <em>why</em> each student was flagged.
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"<p style='color:{GOLD}; font-weight:700; font-size:0.85rem; margin-bottom:0.4rem;'>MODEL STATUS</p>",
                unsafe_allow_html=True)
    for stream in ["Elementary", "Middle School", "High School"]:
        if stream in models:
            st.markdown(f"<span style='color:#90EE90; font-size:0.85rem'>✅ {stream}</span>",
                        unsafe_allow_html=True)
        else:
            st.markdown(f"<span style='color:#FF8080; font-size:0.85rem'>⚠️ {stream} — not found</span>",
                        unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f"<p style='color:{GOLD}; font-weight:700; font-size:0.85rem; margin-bottom:0.4rem;'>THRESHOLDS</p>",
                unsafe_allow_html=True)
    for stream, thr in THRESHOLDS.items():
        st.markdown(f"<span style='color:#ccd6f6; font-size:0.83rem'>{stream}: <strong>{thr}</strong></span>",
                    unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f"""
    <div style='font-size:0.78rem; color:#8899BB; line-height:1.7;'>
        <strong style='color:{GOLD}'>Model:</strong> CatBoost (v21)<br>
        <strong style='color:{GOLD}'>AUC:</strong> 0.872 Elem · 0.876 Mid · 0.646 HS<br>
        <strong style='color:{GOLD}'>Team:</strong> Rodriguez · Dong · Sun · Montejo · Zhang<br>
        <strong style='color:{GOLD}'>Program:</strong> MSBA · Rady School of Management
    </div>
    """, unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📂  Upload & Score", "📊  Results", "ℹ️  About the Model"])

# ──────────────────────────────────────────────────────────────
# TAB 1 — Upload
# ──────────────────────────────────────────────────────────────
with tab1:
    st.markdown('<p class="section-header">Upload Student Data</p>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="info-box">
        <strong>Format:</strong> One row per student per year — the app handles all feature
        computation automatically.<br><br>
        <strong>Always required:</strong>&nbsp;
        <code>perm_id</code> &nbsp;·&nbsp; <code>grade_level_code</code> &nbsp;·&nbsp;
        <code>years_in_el</code> &nbsp;·&nbsp; <code>sped_flag</code> (0/1 or Y/N)<br><br>
        <strong>Elementary &amp; Middle School:</strong>&nbsp;
        <code>lexile_score</code> &nbsp;·&nbsp; <code>absences</code><br><br>
        <strong>High School:</strong>&nbsp;
        <code>caaspp_ela_score</code> &nbsp;·&nbsp; <code>absences</code><br><br>
        <strong>Optional but recommended:</strong>&nbsp;
        <code>school_year</code> — enables year-over-year change features &nbsp;·&nbsp;
        <code>first_name</code> &nbsp;·&nbsp; <code>last_name</code>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file:
        try:
            df_raw = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded **{len(df_raw):,} records** from {uploaded_file.name}")

            show_preview = st.toggle("Show data preview", value=False)
            if show_preview:
                st.dataframe(df_raw.head(10), use_container_width=True)

            id_col_raw = find_col(df_raw, ["perm_id", "student_id", "id"])
            name_cols  = [c for c in ["first_name", "last_name", "name"] if c in df_raw.columns]

            if "grade_level_code" not in df_raw.columns:
                st.error("❌ Column `grade_level_code` not found.")
            elif id_col_raw is None:
                st.error("❌ No student ID column found. Please include `perm_id` or `student_id`.")
            elif not models_loaded:
                st.error("❌ Models not loaded. See sidebar.")
            else:
                if st.button("🔍  Run Risk Assessment", type="primary", use_container_width=True):
                    app_warnings = []
                    with st.spinner("Computing features and scoring students..."):
                        df_proc, multi_year, id_col = preprocess(df_raw, app_warnings)
                        results, shap_data, skipped = [], {}, 0

                        for stream in ["Elementary", "Middle School", "High School"]:
                            subset = df_proc[df_proc["_stream"] == stream].copy()
                            if len(subset) == 0: continue
                            if stream not in models:
                                skipped += len(subset); continue

                            feats = FEATURES[stream]
                            for f in [x for x in feats if x not in subset.columns]:
                                subset[f] = np.nan

                            X     = subset[feats]
                            pipe  = models[stream]
                            probs = pipe.predict_proba(X)[:, 1]
                            thr   = THRESHOLDS[stream]

                            for idx, (prob, flag) in enumerate(zip(probs, probs >= thr)):
                                row = subset.iloc[idx]
                                sid = row[id_col]
                                entry = {
                                    "Student ID": sid,
                                    "Grade":      int(row["grade_level_code"]),
                                    "Stream":     stream,
                                    "Risk Score": round(float(prob), 3),
                                    "At Risk":    "⚠️ At Risk" if flag else "✅ On Track",
                                }
                                for nc in name_cols:
                                    entry[nc.replace("_"," ").title()] = row.get(nc, "")
                                results.append(entry)
                                if flag:
                                    shap_data[sid] = get_shap_explanation(
                                        pipe, X.iloc[[idx]], feats, top_n=5
                                    )

                    for w in app_warnings:
                        if w.startswith("ℹ️"):
                            st.markdown(f'<div style="background:#E8F0FE;border:1px solid #4A7CCA;border-radius:8px;padding:0.8rem 1rem;color:#1a1a2e;font-size:0.88rem;margin-bottom:0.5rem;">{w}</div>', unsafe_allow_html=True)
                        else:
                            st.markdown(f'<div style="background:#FFF3CD;border:1px solid #E6A817;border-radius:8px;padding:0.8rem 1rem;color:#5a3e00;font-size:0.88rem;margin-bottom:0.5rem;">{w}</div>', unsafe_allow_html=True)

                    if results:
                        st.session_state["results_df"] = pd.DataFrame(results)
                        st.session_state["shap_data"]  = shap_data
                        st.session_state["skipped"]    = skipped
                        n_flagged = sum(1 for r in results if r["At Risk"] == "⚠️ At Risk")
                        st.success(
                            f"✅ Scored **{len(results):,} students** — "
                            f"**{n_flagged}** flagged at risk. "
                            f"Switch to the **Results** tab."
                        )
                    else:
                        st.error("No students could be scored. Check your data columns.")

        except Exception as e:
            st.error(f"Error: {e}")
            st.exception(e)

    else:
        st.markdown('<p class="section-header">Template Downloads</p>', unsafe_allow_html=True)
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.markdown('<p style="color:#1a1a2e;font-weight:700;font-size:0.9rem;margin-bottom:0.3rem;">Elementary / Middle (single year)</p>', unsafe_allow_html=True)
            st.download_button("⬇️ Download",
                data=pd.DataFrame(columns=["perm_id","first_name","last_name",
                    "grade_level_code","years_in_el","sped_flag",
                    "lexile_score","absences"]).to_csv(index=False),
                file_name="template_elem_mid_single.csv", mime="text/csv",
                use_container_width=True)
        with col_b:
            st.markdown('<p style="color:#1a1a2e;font-weight:700;font-size:0.9rem;margin-bottom:0.3rem;">Elementary / Middle (multi-year)</p>', unsafe_allow_html=True)
            st.download_button("⬇️ Download",
                data=pd.DataFrame(columns=["perm_id","first_name","last_name",
                    "grade_level_code","school_year","years_in_el","sped_flag",
                    "lexile_score","absences"]).to_csv(index=False),
                file_name="template_elem_mid_multi.csv", mime="text/csv",
                use_container_width=True)
        with col_c:
            st.markdown('<p style="color:#1a1a2e;font-weight:700;font-size:0.9rem;margin-bottom:0.3rem;">High School</p>', unsafe_allow_html=True)
            st.download_button("⬇️ Download",
                data=pd.DataFrame(columns=["perm_id","first_name","last_name",
                    "grade_level_code","school_year","years_in_el","sped_flag",
                    "caaspp_ela_score","absences"]).to_csv(index=False),
                file_name="template_hs.csv", mime="text/csv",
                use_container_width=True)

# ──────────────────────────────────────────────────────────────
# TAB 2 — Results
# ──────────────────────────────────────────────────────────────
with tab2:
    if "results_df" not in st.session_state:
        st.markdown(f"""
        <div class="note-box">
            📁 Upload and score a file in the <strong>Upload &amp; Score</strong> tab first.
        </div>
        """, unsafe_allow_html=True)
    else:
        df_res    = st.session_state["results_df"]
        shap_data = st.session_state.get("shap_data", {})
        at_risk   = df_res[df_res["At Risk"] == "⚠️ At Risk"]
        on_track  = df_res[df_res["At Risk"] == "✅ On Track"]

        # Metrics
        st.markdown('<p class="section-header">Summary</p>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{len(df_res):,}</div><div class="metric-label">Students Scored</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="metric-card" style="border-color:{RED}"><div class="metric-value" style="color:{RED}">{len(at_risk):,}</div><div class="metric-label">Flagged At Risk</div></div>', unsafe_allow_html=True)
        with c3:
            pct = len(at_risk)/len(df_res)*100 if len(df_res) > 0 else 0
            st.markdown(f'<div class="metric-card"><div class="metric-value">{pct:.1f}%</div><div class="metric-label">Flag Rate</div></div>', unsafe_allow_html=True)
        with c4:
            st.markdown(f'<div class="metric-card" style="border-color:{GREEN}"><div class="metric-value" style="color:{GREEN}">{len(on_track):,}</div><div class="metric-label">On Track</div></div>', unsafe_allow_html=True)

        # Stream breakdown
        st.markdown('<p class="section-header">Flags by Stream</p>', unsafe_allow_html=True)
        stream_summary = (
            df_res.groupby("Stream")
            .apply(lambda x: pd.Series({
                "Total Students":  len(x),
                "Flagged At Risk": (x["At Risk"] == "⚠️ At Risk").sum(),
                "Flag Rate":       f"{(x['At Risk'] == '⚠️ At Risk').mean()*100:.1f}%",
                "Avg Risk Score":  f"{x['Risk Score'].mean():.3f}",
            }))
            .reset_index()
        )
        st.dataframe(stream_summary, use_container_width=True, hide_index=True)

        # Filters
        st.markdown('<p class="section-header">Student List</p>', unsafe_allow_html=True)
        cf1, cf2, cf3 = st.columns(3)
        with cf1:
            filter_risk = st.selectbox("Filter by status",
                ["All Students", "At Risk Only", "On Track Only"])
        with cf2:
            filter_stream = st.selectbox("Filter by stream",
                ["All Streams"] + sorted(df_res["Stream"].unique().tolist()))
        with cf3:
            sort_by = st.selectbox("Sort by",
                ["Risk Score (highest first)", "Grade", "Stream", "Student ID"])

        df_display = df_res.copy()
        if filter_risk == "At Risk Only":
            df_display = df_display[df_display["At Risk"] == "⚠️ At Risk"]
        elif filter_risk == "On Track Only":
            df_display = df_display[df_display["At Risk"] == "✅ On Track"]
        if filter_stream != "All Streams":
            df_display = df_display[df_display["Stream"] == filter_stream]

        sc, sa = {"Risk Score (highest first)":("Risk Score",False),
                  "Grade":("Grade",True),"Stream":("Stream",True),
                  "Student ID":("Student ID",True)}[sort_by]
        df_display = df_display.sort_values(sc, ascending=sa)

        st.markdown(f'<p style="color:#1a1a2e;font-size:0.9rem;margin:0.3rem 0;">Showing <strong style="color:#002147;">{len(df_display):,}</strong> students</p>', unsafe_allow_html=True)
        st.dataframe(df_display, use_container_width=True, hide_index=True)

        # Downloads
        st.markdown("---")
        cd1, cd2 = st.columns(2)
        with cd1:
            st.download_button("⬇️ Download All Results (CSV)",
                data=df_res.to_csv(index=False),
                file_name="smusd_risk_all_students.csv",
                mime="text/csv", use_container_width=True)
        with cd2:
            # Build SHAP-enriched CSV — all flagged students with top 5 factors
            at_risk_shap = at_risk.copy()
            for n in range(1, 6):
                at_risk_shap[f"Factor {n}"]    = ""
                at_risk_shap[f"Direction {n}"] = ""
                at_risk_shap[f"Value {n}"]     = ""
            for i, row in at_risk_shap.iterrows():
                sid         = row["Student ID"]
                explanation = shap_data.get(sid, [])
                for n, (feat_label, sv, raw_val) in enumerate(explanation[:5], start=1):
                    at_risk_shap.at[i, f"Factor {n}"]    = feat_label
                    at_risk_shap.at[i, f"Direction {n}"] = "Increases risk" if sv > 0 else "Decreases risk"
                    at_risk_shap.at[i, f"Value {n}"]     = (str(round(raw_val, 2))
                        if isinstance(raw_val, float) and not np.isnan(raw_val) else "")
            st.download_button("⬇️ Download At-Risk Students + SHAP Explanations (CSV)",
                data=at_risk_shap.to_csv(index=False),
                file_name="smusd_risk_flagged_students_with_shap.csv",
                mime="text/csv", use_container_width=True, type="primary")

        # ── SHAP section ───────────────────────────────────────
        if shap_data:
            st.markdown("---")
            st.markdown('<p class="section-header">🔍 Why Were These Students Flagged?</p>',
                        unsafe_allow_html=True)
            st.markdown(f"""
            <div class="info-box">
                Each card below explains the top factors driving that student's risk score.
                <strong style="color:{RED}">Red bars</strong> = factors that increase LTEL risk.
                <strong style="color:{GREEN}">Green bars</strong> = factors that decrease risk.
                Bar length shows how much each factor contributed.
                Use these to guide your first conversation with the student.
            </div>
            """, unsafe_allow_html=True)

            flagged_display = df_display[df_display["At Risk"] == "⚠️ At Risk"]
            if len(flagged_display) == 0:
                st.markdown('<div style="background:#E8F0FE;border:1px solid #4A7CCA;border-radius:8px;padding:0.8rem 1rem;color:#1a1a2e;font-size:0.88rem;">No at-risk students in current filter view.</div>', unsafe_allow_html=True)
            else:
                show_n = min(20, len(flagged_display))
                if len(flagged_display) > 20:
                    st.markdown(f"""<div class="note-box">
                        Showing explanations for the top {show_n} highest-risk students
                        of {len(flagged_display)} flagged. Filter by stream to see others.
                    </div>""", unsafe_allow_html=True)

                # Build all SHAP cards as one HTML block — no Streamlit expanders
                for _, row in flagged_display.head(show_n).iterrows():
                    sid = row["Student ID"]
                    name_parts = [str(row[c]) for c in ["First Name","Last Name"]
                                  if c in row and pd.notna(row[c]) and str(row[c]).strip()]
                    display_name = " ".join(name_parts) if name_parts else "Student " + str(sid)
                    explanation  = shap_data.get(sid, [])
                    stream_tag   = row["Stream"]
                    grade_tag    = int(row["Grade"])
                    score_tag    = row["Risk Score"]

                    # ── Build card as clean single-line string ──
                    h  = '<div style="border:2px solid #002147;border-radius:10px;'
                    h += 'margin-bottom:1rem;overflow:hidden;'
                    h += 'box-shadow:0 2px 8px rgba(0,33,71,0.12);">'
                    h += '<div style="background:#002147;padding:0.75rem 1.1rem;'
                    h += 'display:flex;justify-content:space-between;'
                    h += 'align-items:center;flex-wrap:wrap;gap:0.5rem;">'
                    h += '<span style="font-weight:700;font-size:0.95rem;color:#FFFFFF;">'
                    h += "⚠️ &nbsp;" + display_name + "</span>"
                    h += '<span style="font-size:0.82rem;color:#C99700;font-weight:600;">'
                    h += "Grade " + str(grade_tag) + " &nbsp;·&nbsp; "
                    h += stream_tag + " &nbsp;·&nbsp; Risk Score: " + str(score_tag)
                    h += "</span></div>"
                    h += '<div style="background:#FFFFFF;padding:0.9rem 1.1rem;">'

                    if not explanation:
                        h += '<p style="color:#666;font-size:0.85rem;margin:0;">'
                        h += "SHAP explanation not available for this student.</p>"
                    else:
                        h += '<p style="color:#002147;font-size:0.84rem;'
                        h += 'font-weight:700;margin:0 0 0.7rem 0;">'
                        h += "Top factors driving this student's LTEL risk:</p>"
                        for feat_label, sv, raw_val in explanation:
                            direction = "🔴 Increases risk" if sv > 0 else "🟢 Decreases risk"
                            bar_width = min(160, int(abs(sv) * 420))
                            bar_color = "#C0392B" if sv > 0 else "#1A7A4A"
                            val_str   = (str(round(raw_val, 2))
                                         if isinstance(raw_val, float)
                                         and not np.isnan(raw_val) else "n/a")
                            h += '<div style="display:flex;align-items:center;gap:12px;'
                            h += 'padding:0.45rem 0;border-bottom:1px solid #eef0f4;">'
                            h += '<div style="width:230px;font-size:0.84rem;'
                            h += 'color:#1a1a2e;font-weight:600;flex-shrink:0;">'
                            h += feat_label + "</div>"
                            h += '<div style="background:' + bar_color + ';'
                            h += 'width:' + str(bar_width) + 'px;height:13px;'
                            h += 'border-radius:5px;min-width:6px;flex-shrink:0;"></div>'
                            h += '<div style="font-size:0.8rem;color:#444;'
                            h += 'white-space:nowrap;">' + direction
                            h += " &nbsp;·&nbsp; value: <strong style='color:#222;'>"
                            h += val_str + "</strong></div></div>"

                    h += "</div></div>"
                    st.markdown(h, unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
# TAB 3 — About
# ──────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<p class="section-header">About the Early Warning System</p>',
                unsafe_allow_html=True)
    st.markdown(f"""
    <div class="info-box">
        This tool identifies English Learner (EL) students at risk of becoming
        <strong>Long-Term English Learners (LTELs)</strong> — students who remain in EL
        status for 6 or more years without reclassifying.<br><br>
        The model was trained on historical reclassification outcomes from SMUSD students
        across three anchor years (2021–2024). A student flagged as "at risk" shows patterns
        similar to students who did <em>not</em> reclassify in that history — putting them on
        a path toward LTEL status. <strong>This is an early warning, not a label.</strong>
        The goal is to identify students early enough that counselors and teachers can
        intervene <em>before</em> LTEL status is reached.
    </div>
    """, unsafe_allow_html=True)

    ca, cb = st.columns(2)
    with ca:
        st.markdown('<p style="color:#002147;font-weight:800;font-size:1rem;margin-bottom:0.5rem;">Model Performance (v21)</p>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({
            "Stream":    ["Elementary (Gr 1–5)","Middle School (Gr 6–8)","High School (Gr 9–12)"],
            "Algorithm": ["CatBoost","CatBoost","CatBoost"],
            "AUC":       [0.872, 0.876, 0.646],
            "Recall":    ["85.6%","84.8%","82.6%"],
            "Precision": ["41.2%","51.9%","12.4%"],
            "Threshold": [0.60, 0.65, 0.35],
        }), use_container_width=True, hide_index=True)

        st.markdown('<p style="color:#002147;font-weight:800;font-size:1rem;margin-bottom:0.5rem;">What SHAP means</p>', unsafe_allow_html=True)
        st.markdown(f"""<div class="info-box">
            SHAP explains <em>why</em> each student was flagged. For every at-risk student
            it shows which factors pushed the risk score up (🔴) or down (🟢) and by how much.
            Instead of a black box, counselors see: <em>"This student was flagged mainly
            because their Lexile score is well below grade level and they've been in EL for
            7 years."</em>
        </div>""", unsafe_allow_html=True)

    with cb:
        st.markdown('<p style="color:#002147;font-weight:800;font-size:1rem;margin-bottom:0.5rem;">Top risk factors by stream</p>', unsafe_allow_html=True)
        st.markdown('''
<div style="color:#1a1a2e; font-size:0.88rem; line-height:1.8;">
<p style="color:#002147;font-weight:800;margin:0.7rem 0 0.3rem 0;">Elementary (Gr 1–5)</p>
<ol style="margin:0; padding-left:1.2rem; color:#1a1a2e;">
<li>Lexile score vs grade peers</li>
<li>Low Lexile × years in EL</li>
<li>Special education status</li>
<li>Lexile trajectory (year-over-year)</li>
<li>Absence trend</li>
</ol>
<p style="color:#002147;font-weight:800;margin:0.7rem 0 0.3rem 0;">Middle School (Gr 6–8)</p>
<ol style="margin:0; padding-left:1.2rem; color:#1a1a2e;">
<li>Lexile score vs grade peers</li>
<li>Low Lexile × years in EL</li>
<li>Special education status <em>(stronger here)</em></li>
<li>Declining Lexile × years in EL</li>
<li>Years in EL program</li>
</ol>
<p style="color:#002147;font-weight:800;margin:0.7rem 0 0.3rem 0;">High School (Gr 9–12)</p>
<ol style="margin:0; padding-left:1.2rem; color:#1a1a2e;">
<li>Absence trend year-over-year <em>(#1 driver)</em></li>
<li>High absences × years in EL</li>
<li>CAASPP ELA score vs grade peers</li>
<li>Special education status</li>
<li>Years in EL program</li>
</ol>
<p style="color:#555; font-style:italic; margin-top:0.7rem; font-size:0.82rem;">
No Lexile for HS — attendance takes over as the primary signal.</p>
</div>''', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f"""<div class="info-box">
        <strong>High School flags:</strong> The HS model has lower precision (~12%) due to a
        small at-risk population and no Lexile data for grades 9–12. Use HS flags as a
        starting point for conversation, not a definitive label.<br><br>
        <strong>This tool assists — it does not decide.</strong> Combine flags with teacher
        observations and student conversations before planning interventions.<br><br>
        <strong>Data stays on your servers.</strong> No student data is stored or transmitted
        externally. Everything is processed in memory and cleared when you close the browser.
    </div>""", unsafe_allow_html=True)

st.markdown(f"""
<div class="footer">
    SMUSD Early Warning System &nbsp;·&nbsp; Rady MSBA Capstone Team &nbsp;·&nbsp;
    UC San Diego 2025–2026<br>
    Ruby Rodriguez · Hans Dong · Qingyao Sun · Paola Montejo · Peirong Zhang
</div>
""", unsafe_allow_html=True)
