"""
app.py - DataSleuth Streamlit dashboard.

Run with:  streamlit run app.py

This file only handles the user interface. All analysis lives in
analyzer.py and all repair logic lives in cleaner.py.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analyzer as az
import cleaner as cl

# --------------------------------------------------------------------------
# Page setup and styling
# --------------------------------------------------------------------------
st.set_page_config(page_title="DataSleuth \u2013 Intelligent Dataset Auditor "
                              "& ML Readiness Assistant",
                   page_icon=":material/search:",
                   layout="wide", initial_sidebar_state="expanded")

PRIMARY = "#4F46E5"
SEVERITY_ICON = {"High": "High", "Medium": "Medium", "Low": "Low"}
PAGES = ["Dataset Explorer", "Health Score", "Data Detective",
         "Auto-Repair", "ML Readiness"]

# Theme-aware styling. No page/text colours are hardcoded: text inherits the
# active Streamlit theme (light or dark) and surfaces use translucent neutral
# tones that read correctly on either background. Only the hero banner is a
# fixed brand gradient, with white text chosen for contrast on that gradient.
st.markdown(f"""
<style>
.stApp {{
    --ds-accent: var(--primary-color, {PRIMARY});
    --ds-card-bg: rgba(128, 128, 128, 0.10);
    --ds-border: rgba(128, 128, 128, 0.35);
}}
.block-container {{ padding-top: 2rem; max-width: 1300px; }}
div[data-testid="stMetric"] {{
    background: var(--ds-card-bg); color: inherit;
    border: 1px solid var(--ds-border); border-left: 5px solid var(--ds-accent);
    border-radius: 10px; padding: 14px 16px;
}}
div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] > div {{
    font-size: 1.7rem; white-space: normal; overflow: visible;
    text-overflow: clip;
}}
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] label p {{ color: inherit; opacity: .8; }}
.ds-hero {{
    background: linear-gradient(120deg, #4F46E5, #7C3AED);
    padding: 22px 26px; border-radius: 14px; margin-bottom: 18px;
}}
.ds-hero h1 {{ margin: 0; font-size: 1.9rem; color: #FFFFFF !important; }}
.ds-hero p {{ margin: 4px 0 0 0; color: #F3F4F6 !important; }}
@media (max-width: 768px) {{
    .ds-hero h1 {{ font-size: 1.4rem; }}
    .block-container {{ padding: 1rem .8rem; }}
}}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Small UI helpers
# --------------------------------------------------------------------------
def hero(title: str, subtitle: str) -> None:
    """Page banner."""
    st.markdown(f'<div class="ds-hero"><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def show_table(df: pd.DataFrame, severity_col: str | None = None) -> None:
    """Render a table full-width, decorating the severity column if present."""
    view = df.copy()
    if severity_col and severity_col in view.columns:
        view[severity_col] = view[severity_col].map(
            lambda s: SEVERITY_ICON.get(s, s))
    st.dataframe(view, width="stretch", hide_index=True)


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply a consistent layout to every Plotly chart.

    No template or colours are forced here: the chart is rendered with
    theme="streamlit" (see show_chart), so backgrounds, fonts, axes and
    gridlines follow the active light/dark theme.
    """
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10),
                      title_font_size=16)
    return fig


def show_chart(fig: go.Figure, height: int = 380) -> None:
    st.plotly_chart(style_fig(fig, height), width="stretch", theme="streamlit")


def need_data() -> pd.DataFrame | None:
    """Return the original dataset, or show a prompt and return None."""
    df = st.session_state.get("raw_df")
    if df is None:
        st.info("Upload a CSV file in the sidebar to begin. "
                "You can try the included `sample_data.csv`.")
    return df


# --------------------------------------------------------------------------
# Sidebar: navigation + upload
# --------------------------------------------------------------------------
def sidebar() -> str:
    """Draw the sidebar and return the selected page name."""
    with st.sidebar:
        st.markdown("## DataSleuth")
        st.caption("Intelligent Dataset Auditor & ML Readiness Assistant")
        page = st.radio("Navigation", PAGES, label_visibility="collapsed")
        st.divider()

        uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
        if uploaded is not None:
            handle_upload(uploaded)

        df = st.session_state.get("raw_df")
        if df is not None:
            st.success(f"**{st.session_state['file_name']}**\n\n"
                       f"{df.shape[0]:,} rows x {df.shape[1]} columns")
        st.divider()
        st.caption("Your data stays in this session. No external services "
                   "are used.")
    return page


def handle_upload(uploaded) -> None:
    """Load a new upload once; reset derived state when the file changes."""
    file_id = f"{uploaded.name}:{uploaded.size}"
    if st.session_state.get("file_id") == file_id:
        return  # same file as before - keep existing state
    df, error = az.load_csv(uploaded)
    if error:
        st.session_state["raw_df"] = None
        st.session_state["file_id"] = None
        st.error(error)
        return
    st.session_state["raw_df"] = df          # original, never modified
    st.session_state["file_id"] = file_id
    st.session_state["file_name"] = uploaded.name
    for key in ("cleaned_df", "repair_log", "repair_target", "before_metrics",
                "after_metrics", "score_before", "score_after"):
        st.session_state.pop(key, None)       # clear any previous repair


# --------------------------------------------------------------------------
# Module 1: Dataset Explorer
# --------------------------------------------------------------------------
def page_explorer() -> None:
    hero("Dataset Explorer",
         "Preview your data, check its shape and column types, and read the "
         "descriptive statistics.")
    df = need_data()
    if df is None:
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Numeric columns", len(az.numeric_columns(df)))
    c4.metric("Categorical columns", len(az.categorical_columns(df)))

    tab_prev, tab_types, tab_stats = st.tabs(
        ["Preview", "Column types", "Statistics"])

    with tab_prev:
        max_rows = min(len(df), 500)
        n = st.slider("Rows to preview", 1, max_rows, min(10, max_rows)) \
            if max_rows > 1 else 1
        st.dataframe(df.head(n), width="stretch")

    with tab_types:
        overview = az.column_overview(df)
        left, right = st.columns([3, 2])
        with left:
            st.dataframe(overview, width="stretch", hide_index=True)
        with right:
            kinds = overview["Kind"].value_counts().reset_index()
            kinds.columns = ["Kind", "Columns"]
            show_chart(px.pie(kinds, names="Kind", values="Columns", hole=0.5,
                              title="Column kinds"), 320)

    with tab_stats:
        num_stats = az.numeric_statistics(df)
        if num_stats.empty:
            st.info("No numeric columns found.")
        else:
            st.subheader("Numeric columns")
            st.dataframe(num_stats, width="stretch")
        cat_stats = az.categorical_statistics(df)
        if not cat_stats.empty:
            st.subheader("Categorical columns")
            st.dataframe(cat_stats, width="stretch")


# --------------------------------------------------------------------------
# Module 2: Dataset Health Score
# --------------------------------------------------------------------------
def gauge(score: float, title: str = "Health score") -> go.Figure:
    """Gauge chart for the 0-100 health score."""
    return go.Figure(go.Indicator(
        mode="gauge+number", value=score, title={"text": title},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": PRIMARY},
               # translucent bands stay visible on light and dark backgrounds
               "steps": [{"range": [0, 50], "color": "rgba(239,68,68,0.35)"},
                         {"range": [50, 75], "color": "rgba(245,158,11,0.35)"},
                         {"range": [75, 90], "color": "rgba(34,197,94,0.30)"},
                         {"range": [90, 100], "color": "rgba(22,163,74,0.50)"}]}))


def page_health() -> None:
    hero("Dataset Health Score",
         "A transparent score out of 100: every penalty point is explained.")
    df = need_data()
    if df is None:
        return

    findings = az.run_detective(df)
    health = az.health_score(df, findings)

    left, right = st.columns([2, 3])
    with left:
        show_chart(gauge(health["score"]), 300)
        st.markdown(f"### Rating: **{health['label']}**")
    with right:
        b = health["breakdown"]
        fig = px.bar(b, x="Penalty", y="Component", orientation="h",
                     text="Penalty", title="Points lost per component",
                     color_discrete_sequence=[PRIMARY])
        fig.update_xaxes(range=[0, 40])
        show_chart(fig, 300)

    st.subheader("How the score is calculated")
    st.markdown(
        f"The score starts at **100** and loses points for three things:\n"
        f"- **Missing values** - 2 points for every 1% of empty cells "
        f"(max {az.W_MISSING}).\n"
        f"- **Duplicate rows** - 2 points for every 1% of duplicate rows "
        f"(max {az.W_DUPLICATES}).\n"
        f"- **Quality issues** - 5 points per constant column, 3 per column "
        f"with inconsistent categories and 2 per column with IQR outliers "
        f"(max {az.W_ISSUES}).\n\n"
        "Ratings: 90+ Excellent, 75+ Good, 50+ Fair, below 50 Poor.")
    st.dataframe(health["breakdown"], width="stretch",
                 hide_index=True)

    issues = az.issues_table(findings)
    st.subheader("Recommendations")
    if issues.empty:
        st.success("No quality issues detected. Nice and clean!")
    else:
        top = issues.sort_values(
            "Severity", key=lambda s: s.map({"High": 0, "Medium": 1, "Low": 2}))
        for _, r in top.head(5).iterrows():
            st.markdown(f"- **{r['Issue']}** ({r['Column']}): "
                        f"{r['Recommendation']}")
        st.caption("See the Data Detective page for the full list.")


# --------------------------------------------------------------------------
# Module 3: Data Detective
# --------------------------------------------------------------------------
def page_detective() -> None:
    hero("Data Detective",
         "Missing values, duplicates, IQR outliers, constant columns and "
         "inconsistent category formatting.")
    df = need_data()
    if df is None:
        return

    f = az.run_detective(df)
    n_out_cols = len(f["outliers"])

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Missing cells", f"{f['total_missing_cells']:,}")
    c2.metric("Duplicate rows", f["duplicates"]["count"])
    c3.metric("Columns with outliers", n_out_cols)
    c4.metric("Constant columns", len(f["constant"]))
    c5.metric("Inconsistent columns", len(f["inconsistent"]))

    issues = az.issues_table(f)
    st.subheader("Issue summary")
    if issues.empty:
        st.success("No issues detected.")
    else:
        show_table(issues, "Severity")

    tabs = st.tabs(["Missing values", "Duplicates", "Outliers (IQR)",
                    "Constant columns", "Inconsistent categories"])

    with tabs[0]:
        miss = f["missing"]
        if miss.empty:
            st.success("No missing values.")
        else:
            fig = px.bar(miss, x="Column", y="Missing %", text="Missing",
                         title="Missing values by column (% of rows)",
                         color_discrete_sequence=[PRIMARY])
            show_chart(fig)
            show_table(miss)

    with tabs[1]:
        d = f["duplicates"]
        if d["count"] == 0:
            st.success("No duplicate rows.")
        else:
            st.warning(f"{d['count']} duplicate row(s) ({d['percent']}% of "
                       "the dataset). All rows belonging to a duplicate "
                       "group are shown below.")
            st.dataframe(d["rows"], width="stretch")

    with tabs[2]:
        out = f["outliers"]
        if out.empty:
            st.success("No IQR outliers found in numeric columns.")
        else:
            st.caption("Outliers are only reported - DataSleuth never removes "
                       "them, because they may be valid observations.")
            show_table(out)
            col = st.selectbox("Inspect column", list(out["Column"]))
            mask = az.outlier_mask(df[col])
            plot_df = pd.DataFrame({
                "Row": df.index, col: df[col],
                "Status": mask.map({True: "Outlier", False: "Normal"})})
            fig = px.box(plot_df, y=col, points="all",
                         title=f"Distribution of {col}",
                         color_discrete_sequence=[PRIMARY])
            show_chart(fig, 420)

    with tabs[3]:
        if f["constant"].empty:
            st.success("No constant columns.")
        else:
            show_table(f["constant"])

    with tabs[4]:
        if f["inconsistent"].empty:
            st.success("No inconsistent categorical formatting detected.")
        else:
            st.caption("Values that differ only by letter case, surrounding "
                       "spaces or separators (space, _ , -).")
            show_table(f["inconsistent"])


# --------------------------------------------------------------------------
# Module 4: Auto-Repair
# --------------------------------------------------------------------------
def page_repair() -> None:
    hero("Auto-Repair",
         "Clean a copy of your dataset. The original upload is never "
         "modified.")
    df = need_data()
    if df is None:
        return

    st.markdown("#### 1. Choose repairs")
    c1, c2, c3 = st.columns(3)
    do_dups = c1.checkbox("Remove duplicate rows", value=True)
    do_num = c2.checkbox("Fill numeric missing values (median)", value=True)
    do_cat = c3.checkbox("Fill categorical missing values (mode)", value=True)
    drop_cols = st.multiselect(
        "Optionally remove columns", list(df.columns),
        help="Selected columns are dropped from the cleaned copy only.")
    no_target = "(none)"
    target_choice = st.selectbox(
        "Protect ML target column (optional)", [no_target] + list(df.columns),
        help="Missing labels in this column are never filled in, because "
             "imputed labels would look like real training data.")
    target = None if target_choice == no_target else target_choice
    st.caption("Outliers and possible leakage columns are never removed "
               "automatically.")

    if st.button("Run Auto-Repair", type="primary"):
        cleaned, log = cl.auto_repair(df, do_dups, do_num, do_cat, drop_cols,
                                      target_column=target)
        before_f, after_f = az.run_detective(df), az.run_detective(cleaned)
        st.session_state["cleaned_df"] = cleaned
        st.session_state["repair_log"] = log
        st.session_state["repair_target"] = target
        st.session_state["before_metrics"] = cl.dataset_metrics(df)
        st.session_state["after_metrics"] = cl.dataset_metrics(cleaned)
        st.session_state["score_before"] = az.health_score(df, before_f)["score"]
        st.session_state["score_after"] = az.health_score(cleaned, after_f)["score"]

    cleaned = st.session_state.get("cleaned_df")
    if cleaned is None:
        st.info("Select the repairs you want and click **Run Auto-Repair**.")
        return

    st.markdown("#### 2. Results")
    for line in st.session_state["repair_log"]:
        st.markdown(f"- {line}")
    if st.session_state.get("repair_target") is None:
        st.warning("No ML target column was protected. If you plan to train "
                   "a model, any missing values that were filled in your "
                   "target column are guessed labels, not real ground truth. "
                   "Re-run with the target selected above to keep missing "
                   "labels untouched.")

    before = st.session_state["before_metrics"]
    after = st.session_state["after_metrics"]
    s_before = st.session_state["score_before"]
    s_after = st.session_state["score_after"]

    cols = st.columns(5)
    for col, key in zip(cols, ["Rows", "Columns", "Missing cells",
                               "Duplicate rows"]):
        col.metric(key, after[key], delta=after[key] - before[key],
                   delta_color="off" if key in ("Rows", "Columns") else "inverse")
    cols[4].metric("Health score", s_after, delta=round(s_after - s_before, 1))

    table = cl.compare_metrics(before, after, s_before, s_after)
    left, right = st.columns([2, 3])
    with left:
        st.dataframe(table, width="stretch", hide_index=True)
    with right:
        chart = pd.DataFrame({
            "Metric": ["Missing cells", "Duplicate rows"] * 2,
            "Stage": ["Before"] * 2 + ["After"] * 2,
            "Count": [before["Missing cells"], before["Duplicate rows"],
                      after["Missing cells"], after["Duplicate rows"]]})
        show_chart(px.bar(chart, x="Metric", y="Count", color="Stage",
                          barmode="group", title="Before vs after",
                          color_discrete_map={"Before": "#9CA3AF",
                                              "After": PRIMARY}), 320)

    # Same az.health_score() as the Health Score page; shown so the
    # post-repair number is fully explained.
    with st.expander("Why is the score not higher? (score breakdown after repair)"):
        st.dataframe(az.health_score(cleaned)["breakdown"], width="stretch",
                     hide_index=True)
        st.caption("Before and after scores both come from the same formula "
                   "(see the Health Score page). Repairs that you do not "
                   "select, such as dropping a constant column, outliers and "
                   "inconsistent category labels, keep their penalties.")

    st.markdown("#### 3. Cleaned data")
    st.dataframe(cleaned.head(100), width="stretch")
    st.download_button("Download cleaned CSV", cl.to_csv_bytes(cleaned),
                       file_name="cleaned_data.csv", mime="text/csv",
                       type="primary")


# --------------------------------------------------------------------------
# Module 5: ML Readiness (heuristic)
# --------------------------------------------------------------------------
def page_ml() -> None:
    hero("ML Readiness",
         "A heuristic check of how suitable your data looks for supervised "
         "machine learning.")
    df = need_data()
    if df is None:
        return

    st.warning("**Heuristic assessment only.** These checks use simple rules "
               "of thumb and thresholds. They can miss real problems or flag "
               "harmless columns, and they do not guarantee that a model "
               "will perform well. Always apply domain knowledge.")

    target = st.selectbox("Select the target column", list(df.columns),
                          index=len(df.columns) - 1)
    res = az.ml_readiness(df, target)
    issues = res["issues"]

    n_missing_target = int(df[target].isna().sum())
    if n_missing_target:
        st.error(f"**{n_missing_target} row(s) have no value in the target "
                 f"column '{target}'.** These are unlabeled rows. Auto-Repair "
                 "never fills in target labels, because imputed labels would "
                 "look like real ground truth. Drop or label these rows "
                 "before training.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Verdict", res["verdict"])
    c2.metric("Task type (guess)", res["task_type"])
    c3.metric("Features", df.shape[1] - 1)
    c4.metric("Findings", len(issues))

    dist = res["class_distribution"]
    if dist is not None:
        d = dist.reset_index()
        d.columns = ["Class", "Count"]
        show_chart(px.bar(d, x="Class", y="Count", text="Count",
                          title=f"Class distribution of '{target}'",
                          color_discrete_sequence=[PRIMARY]), 320)
    elif res["task_type"] == "Regression":
        show_chart(px.histogram(df, x=target, nbins=30,
                                title=f"Distribution of '{target}'",
                                color_discrete_sequence=[PRIMARY]), 320)

    st.subheader("Findings")
    if issues.empty:
        st.success("No ML readiness problems detected by these heuristics.")
    else:
        show_table(issues, "Severity")
        if issues["Check"].str.startswith("Possible leakage").any():
            st.info("Leakage warnings are guesses based on name overlap, very "
                    "high correlation or near-deterministic categories. "
                    "Review them manually - they are not removed.")


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def main() -> None:
    page = sidebar()
    {"Dataset Explorer": page_explorer,
     "Health Score": page_health,
     "Data Detective": page_detective,
     "Auto-Repair": page_repair,
     "ML Readiness": page_ml}[page]()


main()
