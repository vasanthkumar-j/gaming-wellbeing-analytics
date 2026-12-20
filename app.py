
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import numpy as np
from pathlib import Path
from datetime import datetime
from io import BytesIO

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Gaming & Wellbeing Analytics",
    page_icon="🎮",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "RESULT_GRAPHS"

st.title("🎮 Gaming & Wellbeing Analytics")
st.caption(
    "Machine Learning Research Platform | "
    "Gaming Behaviour and PROMIS Wellbeing"
)

# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_dataset():
    # Prefer the final audited dataset; fall back to the existing filename
    # so the application remains compatible with earlier project folders.
    dataset_paths = [
        RESULT_DIR / "FINAL_VALIDATED_MODELLING_DATASET.csv",
        RESULT_DIR / "Corrected_Prediction_Dataset.csv",
    ]

    for path in dataset_paths:
        if path.exists():
            return pd.read_csv(path)

    expected = " or ".join(str(path) for path in dataset_paths)
    raise FileNotFoundError(f"Dataset not found. Expected one of: {expected}")


@st.cache_data
def load_metrics():
    path = RESULT_DIR / "Selected_Final_Model_Metrics.csv"

    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")

    return pd.read_csv(path)


@st.cache_data
def load_comparison():
    path = RESULT_DIR / "Corrected_Dataset_Model_Comparison.csv"

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


@st.cache_resource
def load_model():
    model_paths = [
        BASE_DIR / "Selected_Final_Model.pkl",
        RESULT_DIR / "Selected_Final_Model.pkl",
        RESULT_DIR / "Final_Linear_Regression_Model.pkl"
    ]

    for model_path in model_paths:
        if model_path.exists():
            return joblib.load(model_path)

    return None


try:
    df = load_dataset()
    metrics = load_metrics()
    comparison = load_comparison()

except Exception as error:
    st.error(f"Data loading failed: {error}")
    st.stop()


# ==========================================
# MODEL METRICS
# ==========================================


def get_metric(metric_name, default_value):

    # Format 1: Metrics stored as separate columns
    if metric_name in metrics.columns:

        values = pd.to_numeric(
            metrics[metric_name],
            errors="coerce"
        ).dropna()

        if not values.empty:
            return float(values.iloc[0])

    # Format 2: Metrics stored as Metric and Value rows
    if {"Metric", "Value"}.issubset(metrics.columns):

        matching = metrics[
            metrics["Metric"].astype(str).str.upper()
            == metric_name.upper()
        ]

        if not matching.empty:
            return float(matching.iloc[0]["Value"])

    return default_value

# ==========================================
# LOAD VERIFIED MODEL METRICS
# ==========================================

holdout_mae = get_metric("MAE", 4.19569)
holdout_rmse = get_metric("RMSE", 5.612677)
holdout_r2 = get_metric("R2", 0.674402)


# ==========================================
# PDF RESEARCH REPORT GENERATOR
# ==========================================

def build_research_report(dataset, model_metrics, comparison_data, results_dir):
    """Build a PDF summary from the validated dataset and available result files."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        Image as ReportImage, PageBreak, KeepTogether
    )
    from xml.sax.saxutils import escape
    import matplotlib.pyplot as plt

    output = BytesIO()
    doc = SimpleDocTemplate(
        output, pagesize=A4,
        rightMargin=1.6 * cm, leftMargin=1.6 * cm,
        topMargin=1.6 * cm, bottomMargin=1.6 * cm
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitleCenter", parent=styles["Title"],
        alignment=TA_CENTER, fontSize=19, leading=23, spaceAfter=10
    ))
    styles.add(ParagraphStyle(
        name="SmallNote", parent=styles["BodyText"],
        fontSize=8, leading=11, textColor=colors.HexColor("#555555")
    ))
    story = []

    def para(value, style="BodyText"):
        return Paragraph(escape(str(value)), styles[style])

    def add_section(title):
        story.append(Spacer(1, 8))
        story.append(Paragraph(escape(title), styles["Heading2"]))
        story.append(Spacer(1, 4))

    def add_table(rows, widths=None, font_size=8):
        safe_rows = []
        for row in rows:
            safe_rows.append([
                Paragraph(escape(str(value)), ParagraphStyle(
                    name=f"Cell{len(safe_rows)}{len(safe_rows)}",
                    parent=styles["BodyText"], fontSize=font_size, leading=font_size + 2
                )) for value in row
            ])
        table = Table(safe_rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EDF3")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#172B4D")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B8C1CC")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        # Keep each table intact instead of allowing ReportLab to split its
        # rows across pages. If there is not enough room, the complete table
        # moves to the next page.
        story.append(KeepTogether([table]))

    def add_chart(fig):
        image_buffer = BytesIO()
        fig.tight_layout()
        fig.savefig(image_buffer, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        image_buffer.seek(0)
        story.append(ReportImage(image_buffer, width=16.5 * cm, height=8.2 * cm))
        story.append(Spacer(1, 6))

    # Title and scope
    story.append(Paragraph("Gaming Behaviour and PROMIS Wellbeing", styles["ReportTitleCenter"]))
    story.append(Paragraph("Research Analytics Report", styles["Heading1"]))
    story.append(para(f"Generated: {datetime.now().strftime('%d %B %Y, %H:%M')}"))
    story.append(Spacer(1, 8))
    story.append(para(
        "This report summarises the validated modelling dataset, descriptive analyses, "
        "held-out predictive performance, model comparison, and available SHAP feature "
        "importance results from the application."
    ))
    story.append(Spacer(1, 6))

    # Dataset summary
    add_section("1. Dataset Overview")
    summary_rows = [["Measure", "Value"],
                    ["Records", f"{len(dataset):,}"],
                    ["Participants", f"{dataset['pid'].nunique():,}" if "pid" in dataset else "Not available"],
                    ["Columns", str(len(dataset.columns))],
                    ["Missing cells", f"{int(dataset.isna().sum().sum()):,}"]]
    add_table(summary_rows, widths=[7 * cm, 8 * cm])

    # Descriptive summaries
    add_section("2. Gaming Behaviour Summary")
    gaming_cols = [
        ("gaming_minutes", "Gaming minutes"),
        ("gaming_sessions", "Gaming sessions"),
        ("active_days", "Active days"),
        ("unique_games", "Unique games"),
        ("avg_session_minutes", "Average session minutes")
    ]
    gaming_rows = [["Feature", "Mean", "Median", "Minimum", "Maximum"]]
    for col, label in gaming_cols:
        if col in dataset.columns:
            values = pd.to_numeric(dataset[col], errors="coerce").dropna()
            if not values.empty:
                gaming_rows.append([label, f"{values.mean():.2f}", f"{values.median():.2f}",
                                    f"{values.min():.2f}", f"{values.max():.2f}"])
    if len(gaming_rows) > 1:
        add_table(gaming_rows, widths=[5.5 * cm, 2.3 * cm, 2.3 * cm, 2.3 * cm, 2.3 * cm])
    else:
        story.append(para("Gaming summary columns were not available in the loaded dataset."))

    # Gaming minutes chart
    if "gaming_minutes" in dataset.columns:
        vals = pd.to_numeric(dataset["gaming_minutes"], errors="coerce").dropna()
        if not vals.empty:
            fig, ax = plt.subplots(figsize=(8, 3.5))
            ax.hist(vals, bins=35)
            ax.set_title("Distribution of Interval Gaming Minutes")
            ax.set_xlabel("Gaming minutes")
            ax.set_ylabel("Number of intervals")
            add_chart(fig)

    # PROMIS analysis
    add_section("3. PROMIS Wellbeing Summary")
    if "promis_t_score" in dataset.columns:
        promis = pd.to_numeric(dataset["promis_t_score"], errors="coerce").dropna()
        if not promis.empty:
            promis_rows = [["Measure", "Value"],
                           ["Mean PROMIS T-score", f"{promis.mean():.2f}"],
                           ["Standard deviation", f"{promis.std():.2f}"],
                           ["Median", f"{promis.median():.2f}"],
                           ["Minimum", f"{promis.min():.2f}"],
                           ["Maximum", f"{promis.max():.2f}"]]
            add_table(promis_rows, widths=[7 * cm, 8 * cm])
            fig, ax = plt.subplots(figsize=(8, 3.5))
            ax.hist(promis, bins=30)
            ax.set_title("PROMIS T-score Distribution")
            ax.set_xlabel("PROMIS T-score")
            ax.set_ylabel("Number of interval records")
            add_chart(fig)

    if {"target_wave", "promis_t_score"}.issubset(dataset.columns):
        wave = dataset.groupby("target_wave", as_index=False)["promis_t_score"].mean()
        wave = wave.sort_values("target_wave")
        if not wave.empty:
            fig, ax = plt.subplots(figsize=(8, 3.5))
            ax.plot(wave["target_wave"], wave["promis_t_score"], marker="o")
            ax.set_title("Average PROMIS T-score by Target Survey Wave")
            ax.set_xlabel("Target survey wave")
            ax.set_ylabel("Mean PROMIS T-score")
            ax.set_xticks(wave["target_wave"].dropna().unique())
            add_chart(fig)

    # Model performance
    add_section("4. Selected Model Performance")
    model_rows = [["Metric", "Held-out test value"],
                  ["Selected model", "Linear Regression – Previous PROMIS Only"],
                  ["MAE", f"{holdout_mae:.4f}"],
                  ["RMSE", f"{holdout_rmse:.4f}"],
                  ["R-squared", f"{holdout_r2:.4f}"]]
    add_table(model_rows, widths=[7 * cm, 8 * cm])
    story.append(Spacer(1, 5))
    story.append(para(
        "The selected model uses the previous PROMIS T-score to estimate the subsequent "
        "PROMIS T-score. These metrics describe predictive performance on the held-out "
        "participant-level test set used in the project."
    ))

    # Comparison table and chart
    add_section("5. Model Comparison")
    comp = comparison_data.copy() if comparison_data is not None else pd.DataFrame()
    if not comp.empty:
        comp.columns = [str(c).strip() for c in comp.columns]
        comp_display = comp.copy()
        for col in comp_display.columns:
            if pd.api.types.is_numeric_dtype(comp_display[col]):
                comp_display[col] = comp_display[col].map(lambda x: "" if pd.isna(x) else f"{x:.4f}")
        add_table([list(comp_display.columns)] + comp_display.astype(str).values.tolist(), font_size=6.5)

        norm = {str(c).strip().lower().replace(" ", "_"): c for c in comp.columns}
        mae_col = next((norm[k] for k in ["mae", "mean_absolute_error", "test_mae"] if k in norm), None)
        model_col = next((norm[k] for k in ["model", "algorithm", "regressor", "estimator"] if k in norm), None)
        feat_col = next((norm[k] for k in ["feature_set", "features", "feature_configuration", "dataset"] if k in norm), None)
        if mae_col:
            plot_df = comp.copy()
            plot_df[mae_col] = pd.to_numeric(plot_df[mae_col], errors="coerce")
            plot_df = plot_df.dropna(subset=[mae_col]).sort_values(mae_col)
            if not plot_df.empty:
                labels = []
                for _, row in plot_df.iterrows():
                    labels.append(" | ".join(str(row[c]) for c in [feat_col, model_col] if c))
                fig, ax = plt.subplots(figsize=(9, 4))
                ax.bar(range(len(plot_df)), plot_df[mae_col])
                ax.set_title("Held-out MAE Across Model Configurations")
                ax.set_ylabel("MAE (lower is better)")
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
                add_chart(fig)
    else:
        story.append(para("A model comparison results file was not available when this report was generated."))

    story.append(para(
        "Research interpretation: in this dataset and validation setup, the Previous "
        "PROMIS Only models provided the strongest overall predictive performance. "
        "Adding interval-based gaming activity features did not produce a consistent "
        "improvement over the previous-PROMIS baseline. This result does not establish "
        "that gaming has no relationship with mental wellbeing."
    ))

    # SHAP summary
    add_section("6. Explainability Summary (SHAP)")
    shap_path = results_dir / "SHAP_Feature_Importance.csv"
    if shap_path.exists():
        shap_data = pd.read_csv(shap_path)
        norm = {str(c).strip().lower().replace(" ", "_").replace("-", "_"): c for c in shap_data.columns}
        feature_col = next((norm[k] for k in ["feature", "feature_name", "features"] if k in norm), None)
        value_col = next((norm[k] for k in ["mean_abs_shap", "mean_absolute_shap", "mean_abs_shap_value", "mean_absolute_shap_value", "importance"] if k in norm), None)
        if feature_col and value_col:
            shap_display = shap_data[[feature_col, value_col]].copy()
            shap_display.columns = ["Feature", "Mean absolute SHAP value"]
            shap_display["Mean absolute SHAP value"] = pd.to_numeric(shap_display["Mean absolute SHAP value"], errors="coerce")
            shap_display = shap_display.dropna().sort_values("Mean absolute SHAP value", ascending=False)
            if not shap_display.empty:
                rows = [["Feature", "Mean absolute SHAP value"]] + [
                    [r["Feature"], f"{r['Mean absolute SHAP value']:.4f}"]
                    for _, r in shap_display.iterrows()
                ]
                add_table(rows, widths=[8 * cm, 7 * cm])
                fig, ax = plt.subplots(figsize=(8, 4))
                plot_shap = shap_display.sort_values("Mean absolute SHAP value")
                ax.barh(plot_shap["Feature"], plot_shap["Mean absolute SHAP value"])
                ax.set_title("Global SHAP Feature Importance")
                ax.set_xlabel("Mean absolute SHAP value")
                add_chart(fig)
            else:
                story.append(para("The SHAP file contained no valid numeric importance values."))
        else:
            story.append(para("The SHAP file columns could not be identified; SHAP results were omitted."))
    else:
        story.append(para("SHAP_Feature_Importance.csv was not available; SHAP results were omitted."))

    story.append(para(
        "Methodology note: the available SHAP analysis belongs to a separate combined-feature "
        "Gradient Boosting explanatory model. It does not explain the selected final Linear "
        "Regression model (Previous PROMIS Only). Mean absolute SHAP values show contribution "
        "magnitude, not direction or causation.", "SmallNote"
    ))

    # Limitations and responsible interpretation
    add_section("7. Limitations and Responsible Interpretation")
    limitations = [
        "The analysis is observational and predictive; it does not establish causal effects.",
        "PROMIS scores are self-reported symptom measures and are not clinical diagnoses.",
        "Predictions are experimental model estimates, not observed future outcomes or clinical assessments.",
        "Results apply to the available dataset and validation setup and should not be generalised beyond the evidence."
    ]
    for item in limitations:
        story.append(Paragraph("&#8226; " + escape(item), styles["BodyText"]))
        story.append(Spacer(1, 3))

    story.append(Spacer(1, 10))
    story.append(para(
        "End of report. Values and findings are generated from the data and result files "
        "available to the application at report-generation time.", "SmallNote"
    ))

    doc.build(story)
    output.seek(0)
    return output.getvalue()


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🎮 Navigation")

page = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Dataset Explorer",
        "Gaming Analysis",
        "PROMIS Analysis",
        "Longitudinal Analysis",
        "Model Comparison",
        "What-if Analysis",
        "Explainable AI",
        "Model Performance",
        "Prediction",
        "Research Report",
        "Participant PDF Report",
        "Research Insights & Recommendations",
        "IEEE Benchmark & Patterns"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Academic Research Project")


# ==========================================
# DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("Research Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Participants", f"{df['pid'].nunique():,}")
    col3.metric("Holdout MAE", f"{holdout_mae:.4f}")
    col4.metric("Holdout R²", f"{holdout_r2:.4f}")

    st.divider()

    st.subheader("Research Objective")

    st.write(
        "This research investigates whether objective gaming "
        "activity features provide additional predictive value "
        "beyond previous PROMIS Depression-related wellbeing scores."
    )

    st.subheader("Selected Machine Learning Model")

    st.success("Linear Regression – Previous PROMIS Only")

    col1, col2 = st.columns(2)

    with col1:
        cv_mae = get_metric("CV MAE Mean", 4.164401)
        st.metric("Cross-validation MAE", f"{cv_mae:.4f}")

    with col2:
        st.metric("Holdout RMSE", f"{holdout_rmse:.4f}")
        st.metric("Holdout R²", f"{holdout_r2:.4f}")

    st.divider()

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)


# ==========================================
# DATASET EXPLORER
# ==========================================

elif page == "Dataset Explorer":

    st.header("Dataset Explorer")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", f"{len(df):,}")
    col2.metric("Columns", len(df.columns))
    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    st.subheader("Dataset Information")

    st.write("Dataset shape:", df.shape)

    st.dataframe(df, use_container_width=True)

    st.download_button(
        "⬇ Download Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="Gaming_Wellbeing_Dataset.csv",
        mime="text/csv"
    )


# ==========================================
# GAMING ANALYSIS
# ==========================================

elif page == "Gaming Analysis":

    st.header("Gaming Behaviour Analysis")

    gaming_features = [
        ("gaming_minutes", "Gaming Minutes", 40),
        ("gaming_sessions", "Gaming Sessions", 40),
        ("active_days", "Active Days", 25),
        ("unique_games", "Unique Games", 30),
        ("avg_session_minutes", "Average Session Duration", 30)
    ]

    for feature, label, bins in gaming_features:

        if feature in df.columns:

            st.subheader(f"{label} Distribution")

            fig = px.histogram(
                df,
                x=feature,
                nbins=bins,
                title=f"Distribution of {label}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:
            st.warning(f"{label} data is unavailable.")

    if {"gaming_minutes", "promis_t_score"}.issubset(df.columns):

        st.subheader("Gaming Minutes vs PROMIS")

        fig = px.scatter(
            df,
            x="gaming_minutes",
            y="promis_t_score",
            opacity=0.5,
            title="Gaming Minutes vs PROMIS T-score"
        )

        st.plotly_chart(fig, use_container_width=True)


# ==========================================
# PROMIS ANALYSIS
# ==========================================

elif page == "PROMIS Analysis":

    st.header("PROMIS Wellbeing Analysis")

    if "promis_t_score" in df.columns:

        average_score = df["promis_t_score"].mean()

        st.metric(
            "Average PROMIS T-score",
            round(float(average_score), 2)
        )

        fig = px.histogram(
            df,
            x="promis_t_score",
            nbins=30,
            title="PROMIS T-score Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    if {"target_wave", "promis_t_score"}.issubset(df.columns):

        wave_data = (
            df.groupby("target_wave")["promis_t_score"]
            .mean()
            .reset_index()
        )

        fig = px.line(
            wave_data,
            x="target_wave",
            y="promis_t_score",
            markers=True,
            title="Average PROMIS Score by Survey Wave"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.info(
        "PROMIS scores represent self-reported symptoms. "
        "They are not clinical diagnoses."
    )


# ==========================================
# LONGITUDINAL ANALYSIS
# ==========================================

elif page == "Longitudinal Analysis":

    st.header("Participant-Level Longitudinal Analysis")
    st.write(
        "Explore how an individual participant's PROMIS T-score and "
        "gaming activity vary across the available survey waves."
    )

    required_columns = {"pid", "target_wave", "promis_t_score", "gaming_minutes"}

    if not required_columns.issubset(df.columns):
        missing_columns = sorted(required_columns - set(df.columns))
        st.error(
            "Longitudinal analysis cannot be displayed because these "
            f"dataset columns are missing: {', '.join(missing_columns)}"
        )
    else:
        longitudinal_df = df.copy()
        longitudinal_df["target_wave"] = pd.to_numeric(
            longitudinal_df["target_wave"], errors="coerce"
        )
        longitudinal_df["promis_t_score"] = pd.to_numeric(
            longitudinal_df["promis_t_score"], errors="coerce"
        )
        longitudinal_df["gaming_minutes"] = pd.to_numeric(
            longitudinal_df["gaming_minutes"], errors="coerce"
        )
        longitudinal_df = longitudinal_df.dropna(
            subset=["pid", "target_wave", "promis_t_score"]
        )
        longitudinal_df = longitudinal_df.sort_values(
            ["pid", "target_wave"]
        )

        participant_ids = sorted(
            longitudinal_df["pid"].astype(str).unique().tolist()
        )

        if not participant_ids:
            st.warning("No participant records are available for this analysis.")
        else:
            selected_pid = st.selectbox(
                "Select Participant ID",
                options=participant_ids,
                help="Choose one participant to view their available survey history."
            )

            participant_df = longitudinal_df[
                longitudinal_df["pid"].astype(str) == selected_pid
            ].copy()
            participant_df = participant_df.sort_values("target_wave")

            participant_df["promis_change"] = participant_df[
                "promis_t_score"
            ].diff()

            first_score = float(participant_df["promis_t_score"].iloc[0])
            latest_score = float(participant_df["promis_t_score"].iloc[-1])
            score_change = latest_score - first_score

            metric1, metric2, metric3 = st.columns(3)
            metric1.metric("Available Survey Records", len(participant_df))
            metric2.metric("First Available PROMIS", f"{first_score:.2f}")
            metric3.metric(
                "Latest vs First PROMIS",
                f"{score_change:+.2f}",
                help="Difference between the latest and first available PROMIS T-scores."
            )

            st.subheader("PROMIS Score Across Survey Waves")
            promis_chart = px.line(
                participant_df,
                x="target_wave",
                y="promis_t_score",
                markers=True,
                hover_data={"target_wave": True, "promis_t_score": ":.2f"},
                labels={
                    "target_wave": "Target Survey Wave",
                    "promis_t_score": "PROMIS T-score"
                },
                title=f"PROMIS Trend — Participant {selected_pid}"
            )
            promis_chart.update_xaxes(dtick=1)
            st.plotly_chart(promis_chart, use_container_width=True)

            st.subheader("Gaming Activity by Survey Interval")
            st.caption(
                "Gaming minutes are associated with the interval leading up to "
                "each target survey wave; they are not the duration of the survey itself."
            )

            gaming_chart_df = participant_df.dropna(subset=["gaming_minutes"])
            if not gaming_chart_df.empty:
                gaming_chart = px.bar(
                    gaming_chart_df,
                    x="target_wave",
                    y="gaming_minutes",
                    labels={
                        "target_wave": "Target Survey Wave (interval endpoint)",
                        "gaming_minutes": "Gaming Minutes in Interval"
                    },
                    title=f"Interval Gaming Activity — Participant {selected_pid}"
                )
                gaming_chart.update_xaxes(dtick=1)
                st.plotly_chart(gaming_chart, use_container_width=True)
            else:
                st.info("Gaming activity values are unavailable for this participant.")

            st.subheader("Available Participant History")
            display_columns = [
                column for column in [
                    "previous_wave", "target_wave", "interval_days",
                    "gaming_minutes", "gaming_sessions", "active_days",
                    "unique_games", "avg_session_minutes",
                    "previous_promis_t_score", "promis_t_score", "promis_change"
                ] if column in participant_df.columns
            ]
            st.dataframe(
                participant_df[display_columns].round(2),
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "⬇ Download Participant History",
                data=participant_df[display_columns].to_csv(index=False).encode("utf-8"),
                file_name=f"participant_{selected_pid}_longitudinal_history.csv",
                mime="text/csv"
            )

            st.info(
                "Only records available in the validated dataset are shown. "
                "Missing survey waves are not filled or estimated. PROMIS scores "
                "are self-reported measures and are not clinical diagnoses."
            )


# ==========================================
# MODEL COMPARISON DASHBOARD
# ==========================================

elif page == "Model Comparison":

    st.header("Model Comparison Dashboard")
    st.write(
        "Compare the predictive performance of Previous PROMIS Only, "
        "Gaming Only, and Combined feature sets using the held-out test results."
    )

    if comparison.empty:
        st.error(
            "Model comparison file was not found. Expected: "
            "RESULT_GRAPHS/Corrected_Dataset_Model_Comparison.csv"
        )
    else:
        comp = comparison.copy()
        comp.columns = [str(c).strip() for c in comp.columns]
        lower_map = {str(c).strip().lower().replace(" ", "_"): c for c in comp.columns}

        def find_column(candidates):
            for candidate in candidates:
                key = candidate.lower().replace(" ", "_")
                if key in lower_map:
                    return lower_map[key]
            return None

        model_col = find_column(["Model", "Algorithm", "Regressor", "Estimator"])
        feature_col = find_column([
            "Feature_Set", "Features", "Feature Configuration",
            "Dataset", "Input_Features", "Experiment"
        ])
        mae_col = find_column(["MAE", "Mean_Absolute_Error", "Test_MAE"])
        rmse_col = find_column(["RMSE", "Root_Mean_Squared_Error", "Test_RMSE"])
        r2_col = find_column(["R2", "R²", "R_Squared", "Test_R2", "Test_R²"])

        if feature_col is None and model_col is not None:
            comp["Feature_Set"] = comp[model_col].astype(str)
            feature_col = "Feature_Set"

        metric_columns = [c for c in [mae_col, rmse_col, r2_col] if c is not None]

        if not metric_columns:
            st.warning(
                "The comparison file was loaded, but its metric columns could not "
                "be identified automatically. The original comparison data is shown below."
            )
            st.dataframe(comp, use_container_width=True, hide_index=True)
        else:
            for metric_col in metric_columns:
                comp[metric_col] = pd.to_numeric(comp[metric_col], errors="coerce")

            if model_col is None:
                comp["Model"] = "Model result"
                model_col = "Model"
            if feature_col is None:
                comp["Feature_Set"] = comp[model_col].astype(str)
                feature_col = "Feature_Set"

            comp["Comparison Label"] = (
                comp[feature_col].astype(str) + " | " + comp[model_col].astype(str)
            )

            st.subheader("Held-out Test Performance")
            st.caption(
                "Lower MAE and RMSE indicate smaller prediction errors. "
                "Higher R² indicates that more variation in the target scores is explained."
            )

            metric_tabs = st.tabs(["MAE", "RMSE", "R²"])
            for tab, metric_col, metric_label in [
                (metric_tabs[0], mae_col, "Mean Absolute Error (MAE)"),
                (metric_tabs[1], rmse_col, "Root Mean Squared Error (RMSE)"),
                (metric_tabs[2], r2_col, "Coefficient of Determination (R²)")
            ]:
                with tab:
                    if metric_col is None:
                        st.info(f"{metric_label} is not available in the comparison file.")
                    else:
                        chart_df = comp.dropna(subset=[metric_col]).sort_values(metric_col)
                        if not chart_df.empty:
                            fig = px.bar(
                                chart_df,
                                x="Comparison Label",
                                y=metric_col,
                                color=feature_col,
                                text=metric_col,
                                title=f"{metric_label} Across Model Configurations",
                                labels={
                                    "Comparison Label": "Feature Set | Algorithm",
                                    metric_col: metric_label
                                }
                            )
                            fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
                            fig.update_layout(xaxis_tickangle=-25)
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.info(f"No valid numeric values found for {metric_label}.")

            st.subheader("Full Model Comparison Results")
            st.dataframe(comp, use_container_width=True, hide_index=True)

            st.download_button(
                "⬇ Download Model Comparison Results",
                data=comp.to_csv(index=False).encode("utf-8"),
                file_name="Model_Comparison_Results.csv",
                mime="text/csv"
            )

            st.subheader("Research Interpretation")
            st.write(
                "In the current experiment, the Previous PROMIS Only models provide "
                "the strongest overall predictive performance. Adding interval-based "
                "gaming activity features did not produce a consistent improvement "
                "over the previous-PROMIS baseline. This is a finding for this dataset "
                "and validation setup; it does not establish that gaming has no "
                "relationship with mental wellbeing."
            )

            st.info(
                "Model comparison is predictive, not causal. The results should not "
                "be interpreted as evidence that gaming causes or prevents changes "
                "in PROMIS scores."
            )


# ==========================================
# WHAT-IF PREDICTION ANALYSIS
# ==========================================

elif page == "What-if Analysis":

    st.header("What-if PROMIS Prediction Analysis")
    st.write(
        "Explore how the selected Previous PROMIS Only model estimates a "
        "subsequent PROMIS score when the previous score is changed."
    )

    model = load_model()

    if model is None:
        st.error(
            "Selected model file was not found. Please check the model file location."
        )
    else:
        st.info(
            "The input range 38.2–81.3 reflects the observed PROMIS T-scores "
            "in this dataset. It is not a universal clinical or instrument range."
        )

        selected_score = st.slider(
            "Choose a previous PROMIS T-score",
            min_value=38.2,
            max_value=81.3,
            value=55.0,
            step=0.1,
            help="Move the slider to explore the model's estimated subsequent score."
        )

        try:
            selected_input = pd.DataFrame({
                "previous_promis_t_score": [selected_score]
            })
            selected_prediction = float(model.predict(selected_input)[0])

            metric_col1, metric_col2 = st.columns(2)
            metric_col1.metric("Previous PROMIS T-score", f"{selected_score:.2f}")
            metric_col2.metric(
                "Estimated Subsequent PROMIS T-score",
                f"{selected_prediction:.2f}",
                delta=f"{selected_prediction - selected_score:+.2f} vs input"
            )

            # Generate a model response curve only within the observed input range.
            score_grid = np.round(np.linspace(38.2, 81.3, 100), 2)
            grid_input = pd.DataFrame({
                "previous_promis_t_score": score_grid
            })
            curve_df = pd.DataFrame({
                "Previous PROMIS T-score": score_grid,
                "Estimated Subsequent PROMIS T-score": model.predict(grid_input)
            })
            selected_point = pd.DataFrame({
                "Previous PROMIS T-score": [selected_score],
                "Estimated Subsequent PROMIS T-score": [selected_prediction]
            })

            fig = px.line(
                curve_df,
                x="Previous PROMIS T-score",
                y="Estimated Subsequent PROMIS T-score",
                title="Model Prediction Across the Observed PROMIS Input Range"
            )
            fig.add_scatter(
                x=selected_point["Previous PROMIS T-score"],
                y=selected_point["Estimated Subsequent PROMIS T-score"],
                mode="markers",
                marker={"size": 13},
                name="Selected scenario"
            )
            fig.update_layout(hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Scenario Comparison")
            offsets = [-10, -5, 0, 5, 10]
            scenario_scores = sorted({
                round(min(81.3, max(38.2, selected_score + offset)), 2)
                for offset in offsets
            })
            scenario_input = pd.DataFrame({
                "previous_promis_t_score": scenario_scores
            })
            scenario_predictions = model.predict(scenario_input)
            scenario_df = pd.DataFrame({
                "Previous PROMIS T-score": scenario_scores,
                "Estimated Subsequent PROMIS T-score": np.round(scenario_predictions, 2)
            })
            st.dataframe(scenario_df, use_container_width=True, hide_index=True)

            st.download_button(
                "⬇ Download What-if Scenarios",
                data=scenario_df.to_csv(index=False).encode("utf-8"),
                file_name="What_if_PROMIS_Scenarios.csv",
                mime="text/csv"
            )

            st.warning(
                "These are model-based estimates, not observed future outcomes. "
                "The analysis does not show that changing a PROMIS score causes "
                "a change in wellbeing. PROMIS scores are self-reported measures, "
                "not clinical diagnoses."
            )

        except Exception as error:
            st.error(f"What-if analysis failed: {error}")


# ==========================================
# EXPLAINABLE AI (SHAP)
# ==========================================

elif page == "Explainable AI":

    st.header("Explainable AI – SHAP Feature Importance")
    st.write(
        "Explore which input features contributed most to predictions "
        "in the separate combined-feature Gradient Boosting explanatory model."
    )

    shap_path = RESULT_DIR / "SHAP_Feature_Importance.csv"

    if not shap_path.exists():
        st.warning(
            "SHAP_Feature_Importance.csv was not found in the RESULT_GRAPHS folder. "
            "Place the SHAP results CSV in that folder to display the analysis."
        )
    else:
        try:
            shap_df = pd.read_csv(shap_path)

            # Accept common column-name variations from the saved SHAP output.
            normalized = {
                str(column).strip().lower().replace(" ", "_").replace("-", "_"): column
                for column in shap_df.columns
            }
            feature_col = next(
                (normalized[key] for key in ["feature", "feature_name", "features"]
                 if key in normalized), None
            )
            importance_col = next(
                (normalized[key] for key in [
                    "mean_abs_shap", "mean_absolute_shap", "mean_abs_shap_value",
                    "mean_absolute_shap_value", "mean_abs_value", "importance", "mean_shap"
                ] if key in normalized), None
            )

            if feature_col is None or importance_col is None:
                st.error(
                    "The SHAP CSV columns were not recognised. Expected a feature column "
                    "and a mean absolute SHAP importance column."
                )
                st.dataframe(shap_df, use_container_width=True)
            else:
                display_df = shap_df[[feature_col, importance_col]].copy()
                display_df.columns = ["Feature", "Mean Absolute SHAP Value"]
                display_df["Mean Absolute SHAP Value"] = pd.to_numeric(
                    display_df["Mean Absolute SHAP Value"], errors="coerce"
                )
                display_df = display_df.dropna().sort_values(
                    "Mean Absolute SHAP Value", ascending=False
                )

                if display_df.empty:
                    st.warning("No valid numeric SHAP importance values were found.")
                else:
                    top_feature = display_df.iloc[0]
                    col1, col2 = st.columns(2)
                    col1.metric("Features Explained", len(display_df))
                    col2.metric(
                        "Highest Importance Feature",
                        str(top_feature["Feature"]),
                        f"{top_feature['Mean Absolute SHAP Value']:.4f} mean |SHAP|"
                    )

                    fig = px.bar(
                        display_df.sort_values("Mean Absolute SHAP Value"),
                        x="Mean Absolute SHAP Value",
                        y="Feature",
                        orientation="h",
                        title="Global SHAP Feature Importance",
                        text="Mean Absolute SHAP Value"
                    )
                    fig.update_layout(yaxis_title="Feature", xaxis_title="Mean |SHAP value|")
                    st.plotly_chart(fig, use_container_width=True)

                    st.subheader("Feature Importance Results")
                    st.dataframe(
                        display_df.reset_index(drop=True),
                        use_container_width=True,
                        hide_index=True
                    )
                    st.download_button(
                        "⬇ Download SHAP Feature Importance",
                        data=display_df.to_csv(index=False).encode("utf-8"),
                        file_name="SHAP_Feature_Importance.csv",
                        mime="text/csv"
                    )

                    st.info(
                        "Mean absolute SHAP values show the average magnitude of each "
                        "feature's contribution to model output; they do not show whether "
                        "a feature increases or decreases a prediction."
                    )

            st.warning(
                "Important methodology note: this SHAP analysis belongs to a separate "
                "combined-feature Gradient Boosting explanatory model. It does not explain "
                "the selected final Linear Regression model (Previous PROMIS Only). "
                "SHAP importance is not evidence of causation."
            )

        except Exception as error:
            st.error(f"Unable to load SHAP analysis: {error}")


# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.header("Machine Learning Model Performance")

    st.subheader("Final Holdout Results")

    result_data = pd.DataFrame({
        "Metric": ["MAE", "RMSE", "R²"],
        "Value": [
            holdout_mae,
            holdout_rmse,
            holdout_r2
        ]
    })

    st.dataframe(
        result_data,
        use_container_width=True
    )

    fig = px.bar(
        result_data,
        x="Metric",
        y="Value",
        text="Value",
        title="Final Model Evaluation"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Research Finding")

    st.write(
        "In this dataset and experimental setup, gaming activity "
        "features did not improve predictive performance beyond "
        "the previous PROMIS-only model."
    )

    st.subheader("Model Comparison")

    if not comparison.empty:

        st.dataframe(
            comparison,
            use_container_width=True
        )

    else:
        st.warning("Model comparison file is unavailable.")


# ==========================================
# PREDICTION
# ==========================================

elif page == "Prediction":

    st.header("PROMIS Score Prediction")

    st.write(
        "Enter a previous PROMIS T-score to estimate the "
        "subsequent PROMIS T-score using the selected model."
    )

    model = load_model()

    if model is None:

        st.error(
            "Selected model file was not found. "
            "Please check the model file location."
        )

    else:

        st.info(
            "Valid input range based on the observed "
            "PROMIS T-scores in this dataset: 38.2–81.3."
        )

        previous_score = st.number_input(
            "Previous PROMIS T-score",
            min_value=38.2,
            max_value=81.3,
            value=55.0,
            step=0.1,
            format="%.2f"
        )

        if st.button(
            "Generate Prediction",
            use_container_width=True
        ):

            try:

                input_data = pd.DataFrame({
                    "previous_promis_t_score": [previous_score]
                })

                prediction = model.predict(input_data)[0]

                st.success(
                    "Prediction generated successfully!"
                )

                st.metric(
                    "Estimated Subsequent PROMIS T-score",
                    round(float(prediction), 2)
                )

                st.caption(
                    "This is an experimental model estimate, "
                    "not a clinical assessment or diagnosis."
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )


# ==========================================
# DOWNLOADABLE RESEARCH REPORT
# ==========================================

elif page == "Research Report":

    st.header("Downloadable Research Report")
    st.write(
        "Generate a PDF summary containing dataset statistics, gaming and PROMIS "
        "descriptive charts, selected model metrics, model comparison results, "
        "and available SHAP findings."
    )

    st.info(
        "The report is generated from the validated dataset and result files currently "
        "available in the RESULT_GRAPHS folder. Missing optional result files are identified "
        "in the report rather than being replaced with invented values."
    )

    report_col1, report_col2, report_col3 = st.columns(3)
    report_col1.metric("Dataset Records", f"{len(df):,}")
    report_col2.metric("Participants", f"{df['pid'].nunique():,}" if "pid" in df.columns else "N/A")
    report_col3.metric("Holdout MAE", f"{holdout_mae:.4f}")

    st.subheader("Report contents")
    st.markdown(
        "1. Dataset overview and data completeness\n"
        "2. Gaming behaviour summary and distribution chart\n"
        "3. PROMIS score summary and survey-wave trend\n"
        "4. Selected model and held-out test metrics\n"
        "5. Model comparison table and MAE chart\n"
        "6. SHAP feature importance summary, when available\n"
        "7. Limitations and responsible interpretation"
    )

    try:
        pdf_bytes = build_research_report(df, metrics, comparison, RESULT_DIR)
        st.success("Your research report is ready.")
        st.download_button(
            label="⬇ Download Research Report (PDF)",
            data=pdf_bytes,
            file_name="Gaming_Wellbeing_Research_Analytics_Report.pdf",
            mime="application/pdf",
            use_container_width=True
        )
    except Exception as error:
        st.error(f"Unable to generate the PDF report: {error}")
        st.info(
            "If the error mentions a missing package, install it in the project's "
            "virtual environment and restart Streamlit. Required packages: reportlab and matplotlib."
        )


# ==========================================
# PARTICIPANT-WISE PDF REPORT
# ==========================================

elif page == "Participant PDF Report":

    st.header("Participant-wise PDF Report")
    st.write(
        "Generate an individual report using the selected participant's "
        "available PROMIS survey records and interval-based gaming activity."
    )

    required_columns = {"pid", "target_wave", "promis_t_score"}
    if not required_columns.issubset(df.columns):
        missing = sorted(required_columns - set(df.columns))
        st.error(f"Required participant report columns are missing: {', '.join(missing)}")
    else:
        participant_source = df.copy()
        participant_source["pid"] = participant_source["pid"].astype(str)
        participant_source["target_wave"] = pd.to_numeric(
            participant_source["target_wave"], errors="coerce"
        )
        participant_source["promis_t_score"] = pd.to_numeric(
            participant_source["promis_t_score"], errors="coerce"
        )
        participant_source = participant_source.dropna(
            subset=["pid", "target_wave", "promis_t_score"]
        )
        participant_ids = sorted(participant_source["pid"].unique().tolist())

        if not participant_ids:
            st.warning("No participant records are available for PDF generation.")
        else:
            selected_pid = st.selectbox(
                "Select Participant ID", participant_ids,
                key="participant_pdf_id"
            )
            selected_history = participant_source[
                participant_source["pid"] == selected_pid
            ].sort_values("target_wave").copy()

            first_score = float(selected_history["promis_t_score"].iloc[0])
            latest_score = float(selected_history["promis_t_score"].iloc[-1])
            score_change = latest_score - first_score
            col1, col2, col3 = st.columns(3)
            col1.metric("Available Records", len(selected_history))
            col2.metric("First PROMIS T-score", f"{first_score:.2f}")
            col3.metric("Latest vs First", f"{score_change:+.2f}")

            st.subheader("Participant Survey History")
            report_columns = [
                c for c in [
                    "previous_wave", "target_wave", "interval_days",
                    "previous_promis_t_score", "promis_t_score",
                    "gaming_minutes", "gaming_sessions", "active_days",
                    "unique_games", "avg_session_minutes"
                ] if c in selected_history.columns
            ]
            st.dataframe(
                selected_history[report_columns].round(2),
                use_container_width=True, hide_index=True
            )

            def build_participant_pdf(participant_id, history, columns):
                from reportlab.lib import colors
                from reportlab.lib.pagesizes import A4
                from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
                from reportlab.lib.units import cm
                from reportlab.platypus import (
                    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                    Image as ReportImage, KeepTogether
                )
                from xml.sax.saxutils import escape
                import matplotlib.pyplot as plt

                buffer = BytesIO()
                doc = SimpleDocTemplate(
                    buffer, pagesize=A4,
                    rightMargin=1.5 * cm, leftMargin=1.5 * cm,
                    topMargin=1.5 * cm, bottomMargin=1.5 * cm
                )
                styles = getSampleStyleSheet()
                styles.add(ParagraphStyle(
                    name="ParticipantTitle", parent=styles["Title"],
                    fontSize=18, leading=22, textColor=colors.HexColor("#17365D")
                ))
                story = [
                    Paragraph("Participant Gaming & Wellbeing Report", styles["ParticipantTitle"]),
                    Spacer(1, 8),
                    Paragraph(f"Participant ID: {escape(str(participant_id))}", styles["Heading2"]),
                    Paragraph(
                        f"Generated: {datetime.now().strftime('%d %B %Y, %H:%M')}",
                        styles["BodyText"]
                    ),
                    Spacer(1, 10)
                ]

                summary_rows = [
                    ["Measure", "Value"],
                    ["Available survey records", str(len(history))],
                    ["First available PROMIS T-score", f"{first_score:.2f}"],
                    ["Latest available PROMIS T-score", f"{latest_score:.2f}"],
                    ["Latest minus first PROMIS", f"{score_change:+.2f}"]
                ]
                summary_table = Table(summary_rows, colWidths=[8 * cm, 7 * cm], repeatRows=1)
                summary_table.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EDF3")),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                    ("PADDING", (0, 0), (-1, -1), 6),
                    ("VALIGN", (0, 0), (-1, -1), "TOP")
                ]))
                story += [Paragraph("Participant Summary", styles["Heading2"]), summary_table, Spacer(1, 12)]

                if len(history) > 0:
                    fig, ax = plt.subplots(figsize=(7.2, 3.0))
                    ax.plot(history["target_wave"], history["promis_t_score"], marker="o")
                    ax.set_title("PROMIS T-score Across Available Survey Waves")
                    ax.set_xlabel("Target survey wave")
                    ax.set_ylabel("PROMIS T-score")
                    ax.set_xticks(sorted(history["target_wave"].dropna().unique()))
                    fig.tight_layout()
                    chart_buffer = BytesIO()
                    fig.savefig(chart_buffer, format="png", dpi=140, bbox_inches="tight")
                    plt.close(fig)
                    chart_buffer.seek(0)
                    story += [Paragraph("PROMIS Trend", styles["Heading2"]),
                              ReportImage(chart_buffer, width=16 * cm, height=7 * cm), Spacer(1, 8)]

                if "gaming_minutes" in history.columns:
                    gaming = pd.to_numeric(history["gaming_minutes"], errors="coerce")
                    chart_data = history.loc[gaming.notna()].copy()
                    if not chart_data.empty:
                        fig, ax = plt.subplots(figsize=(7.2, 3.0))
                        ax.bar(chart_data["target_wave"].astype(str),
                               pd.to_numeric(chart_data["gaming_minutes"], errors="coerce"))
                        ax.set_title("Gaming Minutes by Survey Interval")
                        ax.set_xlabel("Target survey wave (interval endpoint)")
                        ax.set_ylabel("Gaming minutes")
                        fig.tight_layout()
                        chart_buffer = BytesIO()
                        fig.savefig(chart_buffer, format="png", dpi=140, bbox_inches="tight")
                        plt.close(fig)
                        chart_buffer.seek(0)
                        story += [Paragraph("Gaming Activity", styles["Heading2"]),
                                  ReportImage(chart_buffer, width=16 * cm, height=7 * cm), Spacer(1, 8)]

                # Split the wide history into two readable tables so no columns
                # are clipped on the right edge of portrait A4 pages.
                survey_columns = [c for c in [
                    "previous_wave", "target_wave", "interval_days",
                    "previous_promis_t_score", "promis_t_score"
                ] if c in columns]
                gaming_columns = [c for c in [
                    "target_wave", "gaming_minutes", "gaming_sessions",
                    "active_days", "unique_games", "avg_session_minutes"
                ] if c in columns]

                def make_history_table(selected_columns, widths):
                    rows = [[str(c).replace("_", " ").title() for c in selected_columns]]
                    for _, data_row in history[selected_columns].iterrows():
                        rows.append([
                            "" if pd.isna(value) else (
                                f"{value:.2f}" if isinstance(value, (int, float, np.number)) else str(value)
                            )
                            for value in data_row.tolist()
                        ])
                    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
                    table.setStyle(TableStyle([
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EDF3")),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 7),
                        ("LEADING", (0, 0), (-1, -1), 8),
                        ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 4),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5)
                    ]))
                    return table

                story.append(Paragraph("Available Survey and Gaming History", styles["Heading2"]))
                if survey_columns:
                    story.append(Paragraph("Survey and PROMIS Measures", styles["Heading3"]))
                    story.append(make_history_table(
                        survey_columns, [2.4 * cm, 2.4 * cm, 2.6 * cm, 4.7 * cm, 3.0 * cm]
                    ))
                    story.append(Spacer(1, 8))
                if gaming_columns:
                    story.append(Paragraph("Gaming Activity Measures", styles["Heading3"]))
                    story.append(make_history_table(
                        gaming_columns, [2.4 * cm, 3.2 * cm, 2.8 * cm, 2.3 * cm, 2.3 * cm, 3.1 * cm]
                    ))
                story.append(Spacer(1, 10))
                story.append(Paragraph(
                    "Interpretation note: this report includes only records available for the selected participant "
                    "in the validated modelling dataset. Missing survey waves are not filled or estimated. "
                    "Gaming activity is measured over the interval leading up to the target survey wave. "
                    "PROMIS scores are self-reported symptom measures, not clinical diagnoses. "
                    "This descriptive report does not establish causal effects.",
                    styles["BodyText"]
                ))
                doc.build(story)
                buffer.seek(0)
                return buffer.getvalue()

            if st.button("Generate Participant PDF", use_container_width=True):
                try:
                    pdf_data = build_participant_pdf(selected_pid, selected_history, report_columns)
                    st.session_state["participant_pdf_bytes"] = pdf_data
                    st.session_state["participant_pdf_name"] = f"Participant_{selected_pid}_Gaming_Wellbeing_Report.pdf"
                    st.success("Participant PDF generated successfully.")
                except Exception as error:
                    st.error(f"Unable to generate participant PDF: {error}")

            if st.session_state.get("participant_pdf_bytes"):
                st.download_button(
                    "⬇ Download Participant PDF",
                    data=st.session_state["participant_pdf_bytes"],
                    file_name=st.session_state.get("participant_pdf_name", "Participant_Report.pdf"),
                    mime="application/pdf",
                    use_container_width=True
                )

            st.info(
                "The report contains descriptive participant history only. It does not provide "
                "a diagnosis or predict an individual's clinical outcome."
            )



# ==========================================
# RESEARCH INSIGHTS & RECOMMENDATIONS
# ==========================================

elif page == "Research Insights & Recommendations":

    st.header("Research Insights & Recommendations")
    st.write(
        "Explore descriptive findings calculated from the validated modelling dataset. "
        "These insights describe this dataset and do not establish causation."
    )

    insight_df = df.copy()
    numeric_features = [
        "gaming_minutes", "gaming_sessions", "active_days",
        "unique_games", "avg_session_minutes", "promis_t_score",
        "previous_promis_t_score", "interval_days"
    ]
    for feature in numeric_features:
        if feature in insight_df.columns:
            insight_df[feature] = pd.to_numeric(insight_df[feature], errors="coerce")

    total_records = len(insight_df)
    participant_count = (
        insight_df["pid"].nunique() if "pid" in insight_df.columns else 0
    )

    metric_cols = st.columns(4)
    metric_cols[0].metric("Interval Records", f"{total_records:,}")
    metric_cols[1].metric("Participants", f"{participant_count:,}")

    if "promis_t_score" in insight_df.columns:
        valid_promis = insight_df["promis_t_score"].dropna()
        metric_cols[2].metric(
            "Mean PROMIS T-score",
            f"{valid_promis.mean():.2f}" if not valid_promis.empty else "N/A"
        )
    else:
        valid_promis = pd.Series(dtype=float)
        metric_cols[2].metric("Mean PROMIS T-score", "N/A")

    if "gaming_minutes" in insight_df.columns:
        valid_gaming = insight_df["gaming_minutes"].dropna()
        metric_cols[3].metric(
            "Mean Interval Gaming Minutes",
            f"{valid_gaming.mean():.1f}" if not valid_gaming.empty else "N/A"
        )
    else:
        valid_gaming = pd.Series(dtype=float)
        metric_cols[3].metric("Mean Interval Gaming Minutes", "N/A")

    st.divider()
    st.subheader("1. Dataset-Based Observations")

    observation_rows = []
    for feature, label in [
        ("gaming_minutes", "Gaming minutes per interval"),
        ("gaming_sessions", "Gaming sessions per interval"),
        ("active_days", "Active days per interval"),
        ("unique_games", "Unique games per interval"),
        ("avg_session_minutes", "Average session duration"),
        ("promis_t_score", "PROMIS T-score"),
    ]:
        if feature in insight_df.columns:
            values = insight_df[feature].dropna()
            if not values.empty:
                observation_rows.append({
                    "Measure": label,
                    "Mean": round(float(values.mean()), 2),
                    "Median": round(float(values.median()), 2),
                    "Minimum": round(float(values.min()), 2),
                    "Maximum": round(float(values.max()), 2),
                    "Available records": int(values.count())
                })

    if observation_rows:
        observations_df = pd.DataFrame(observation_rows)
        st.dataframe(observations_df, use_container_width=True, hide_index=True)
    else:
        observations_df = pd.DataFrame()
        st.info("The required numeric analysis columns are not available.")

    st.divider()
    st.subheader("2. PROMIS Trend Across Survey Waves")

    if {"target_wave", "promis_t_score"}.issubset(insight_df.columns):
        wave_summary = (
            insight_df.dropna(subset=["target_wave", "promis_t_score"])
            .groupby("target_wave", as_index=False)
            .agg(
                Mean_PROMIS=("promis_t_score", "mean"),
                Records=("promis_t_score", "count")
            )
            .sort_values("target_wave")
        )
        if not wave_summary.empty:
            wave_summary["Mean_PROMIS"] = wave_summary["Mean_PROMIS"].round(2)
            fig = px.line(
                wave_summary,
                x="target_wave",
                y="Mean_PROMIS",
                markers=True,
                title="Mean PROMIS T-score by Target Survey Wave",
                labels={
                    "target_wave": "Target Survey Wave",
                    "Mean_PROMIS": "Mean PROMIS T-score"
                }
            )
            fig.update_xaxes(dtick=1)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(wave_summary, use_container_width=True, hide_index=True)
        else:
            st.info("No valid PROMIS wave records are available.")
    else:
        st.info("Target wave or PROMIS score column is unavailable.")

    st.divider()
    st.subheader("3. Gaming Activity and PROMIS Association")

    if {"gaming_minutes", "promis_t_score"}.issubset(insight_df.columns):
        association_data = insight_df[
            ["gaming_minutes", "promis_t_score"]
        ].dropna()

        if len(association_data) >= 3:
            pearson_value = association_data["gaming_minutes"].corr(
                association_data["promis_t_score"], method="pearson"
            )
            spearman_value = association_data["gaming_minutes"].corr(
                association_data["promis_t_score"], method="spearman"
            )

            corr_col1, corr_col2, corr_col3 = st.columns(3)
            corr_col1.metric("Paired Interval Records", f"{len(association_data):,}")
            corr_col2.metric(
                "Pearson Correlation",
                f"{pearson_value:.3f}" if pd.notna(pearson_value) else "N/A"
            )
            corr_col3.metric(
                "Spearman Correlation",
                f"{spearman_value:.3f}" if pd.notna(spearman_value) else "N/A"
            )

            fig = px.scatter(
                association_data,
                x="gaming_minutes",
                y="promis_t_score",
                opacity=0.45,
                title="Interval Gaming Minutes vs PROMIS T-score",
                labels={
                    "gaming_minutes": "Gaming Minutes per Interval",
                    "promis_t_score": "PROMIS T-score"
                }
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption(
                "Correlation describes the strength and direction of an observed "
                "association in the available interval records. It is not a causal "
                "effect, a significance test, or evidence of individual-level change."
            )
        else:
            st.info("At least three paired gaming and PROMIS records are needed.")
    else:
        st.info("Gaming minutes or PROMIS score column is unavailable.")

    st.divider()
    st.subheader("4. Predictive Model Finding")

    if not comparison.empty:
        comparison_view = comparison.copy()
        normalized_columns = {
            str(column).strip().lower().replace(" ", "_"): column
            for column in comparison_view.columns
        }
        mae_column = next(
            (normalized_columns[key] for key in
             ["mae", "mean_absolute_error", "test_mae"]
             if key in normalized_columns),
            None
        )
        if mae_column:
            comparison_view[mae_column] = pd.to_numeric(
                comparison_view[mae_column], errors="coerce"
            )
            valid_comparisons = comparison_view.dropna(subset=[mae_column])
            if not valid_comparisons.empty:
                st.dataframe(
                    valid_comparisons.sort_values(mae_column),
                    use_container_width=True,
                    hide_index=True
                )
                st.write(
                    "The saved model comparison results should be interpreted using "
                    "the same participant-level validation setup used in the experiment. "
                    "The project finding is that adding interval-based gaming features "
                    "did not consistently improve prediction over the previous-PROMIS-only "
                    "baseline in this dataset and model setup."
                )
            else:
                st.info("No valid MAE values were found in the comparison file.")
        else:
            st.info("The model comparison file does not contain a recognised MAE column.")
    else:
        st.info("The model comparison results file is unavailable.")

    st.divider()
    st.subheader("5. Recommendations for Future Research")

    recommendations = [
        (
            "Use longer observation periods",
            "Collect more survey waves to examine whether patterns remain stable over time."
        ),
        (
            "Validate with independent data",
            "Evaluate the findings on a separate participant sample or an external dataset."
        ),
        (
            "Study participant-level variation",
            "Examine whether associations differ across participants instead of relying only on pooled summaries."
        ),
        (
            "Test additional pre-specified features",
            "Assess other theoretically justified gaming activity measures while keeping validation participant-independent."
        ),
        (
            "Report uncertainty and limitations",
            "Include confidence intervals and suitable statistical tests in future analyses where assumptions and study design support them."
        )
    ]

    for title, description in recommendations:
        st.markdown(f"**{title}**")
        st.write(description)

    st.info(
        "These are recommendations for future research and analysis. They are not "
        "personal, behavioural, or clinical recommendations for individual participants."
    )

    # Export every major result shown in this module, not only descriptive
    # statistics and the PROMIS wave summary.
    download_parts = []

    if not observations_df.empty:
        download_parts.append(
            observations_df.assign(Section="Descriptive observations")
        )

    if "wave_summary" in locals() and not wave_summary.empty:
        download_parts.append(
            wave_summary.rename(columns={
                "target_wave": "Target survey wave",
                "Mean_PROMIS": "Mean PROMIS T-score"
            }).assign(Section="PROMIS wave summary")
        )

    if "association_data" in locals() and len(association_data) >= 3:
        association_export = pd.DataFrame([
            {
                "Measure": "Pearson correlation: gaming minutes vs PROMIS",
                "Value": pearson_value,
                "Available records": len(association_data),
                "Section": "Gaming-PROMIS association"
            },
            {
                "Measure": "Spearman correlation: gaming minutes vs PROMIS",
                "Value": spearman_value,
                "Available records": len(association_data),
                "Section": "Gaming-PROMIS association"
            }
        ])
        download_parts.append(association_export)

    if not comparison.empty:
        comparison_export = comparison.copy()
        comparison_export["Section"] = "Predictive model comparison"
        download_parts.append(comparison_export)

    recommendations_export = pd.DataFrame([
        {"Recommendation": title, "Details": description,
         "Section": "Future research recommendations"}
        for title, description in recommendations
    ])
    download_parts.append(recommendations_export)

    if download_parts:
        insights_download = pd.concat(
            download_parts, ignore_index=True, sort=False
        )
        st.download_button(
            "⬇ Download Research Insights (CSV)",
            data=insights_download.to_csv(index=False).encode("utf-8"),
            file_name="Research_Insights_Summary.csv",
            mime="text/csv",
            use_container_width=True
        )

elif page == "IEEE Benchmark & Patterns":
    from pathlib import Path
    import plotly.express as px

    st.header("IEEE Benchmark & Behavioural Pattern Analysis")
    st.caption(
        "Extended longitudinal experiments: temporal gaming patterns, participant-level data leakage ablation, "
        "and classical vs. neural network (MLP) benchmarking."
    )

    ieee_dir = Path(__file__).resolve().parent / "RESULT_GRAPHS"
    ext_file = ieee_dir / "IEEE_Extended_Dataset.csv"
    ablation_file = ieee_dir / "IEEE_Leakage_Ablation.csv"
    holdout_file = ieee_dir / "IEEE_Model_Benchmark_Holdout.csv"
    cv_file = ieee_dir / "IEEE_Model_Benchmark_CV.csv"
    ablation_img = ieee_dir / "IEEE_Leakage_Ablation_Chart.png"
    benchmark_img = ieee_dir / "IEEE_Model_Benchmark_Chart.png"

    if not ext_file.exists():
        st.warning("IEEE experiment files not found in RESULT_GRAPHS. Run `python ieee_experiments.py` first.")
    else:
        ext_df = pd.read_csv(ext_file)

        # --- 1. BEHAVIOURAL PATTERN FEATURES ---
        st.subheader("1. Behavioural Gaming Pattern Features (Steam Timestamps)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Avg Late-Night Play", f"{ext_df['late_night_minutes'].mean():.1f} min")
        c2.metric("Avg Late-Night Share", f"{ext_df['late_night_ratio'].mean() * 100:.1f}%")
        c3.metric("Avg Weekend Share", f"{ext_df['weekend_ratio'].mean() * 100:.1f}%")
        c4.metric("Max Binge Sessions (≥3h)", int(ext_df["binge_sessions"].max()))

        pattern_choice = st.selectbox(
            "Select Behavioural Pattern Feature to Explore:",
            ["late_night_minutes", "late_night_ratio", "binge_sessions", "weekend_ratio"],
            format_func=lambda x: {
                "late_night_minutes": "Late-Night Gaming Minutes (11 PM – 5 AM UTC)",
                "late_night_ratio": "Late-Night Gaming Ratio (0–1)",
                "binge_sessions": "Binge Sessions Count (≥ 3 Hours)",
                "weekend_ratio": "Weekend Gaming Ratio (Sat/Sun)",
            }[x],
        )

        col_left, col_right = st.columns(2)
        with col_left:
            fig_hist = px.histogram(
                ext_df,
                x=pattern_choice,
                nbins=30,
                title=f"Distribution of {pattern_choice}",
            )
            st.plotly_chart(fig_hist, width="stretch")
        with col_right:
            fig_scat = px.scatter(
                ext_df,
                x=pattern_choice,
                y="promis_t_score",
                opacity=0.45,
                title=f"{pattern_choice} vs. Subsequent PROMIS T-Score",
            )
            st.plotly_chart(fig_scat, width="stretch")

        st.divider()

        # --- 2. DATA LEAKAGE ABLATION STUDY ---
        st.subheader("2. Data Leakage Ablation (Random KFold vs. GroupKFold)")
        if ablation_file.exists():
            ab_df = pd.read_csv(ablation_file)
            f_opt = st.selectbox(
                "Filter Feature Set (Ablation):",
                ab_df["Feature Set"].unique().tolist(),
            )
            st.dataframe(
                ab_df[ab_df["Feature Set"] == f_opt].reset_index(drop=True),
                width="stretch",
            )
        if ablation_img.exists():
            st.image(str(ablation_img), caption="Participant Data Leakage Impact (5-Fold CV R²)", width="stretch")

        st.divider()

        # --- 3. EXTENDED MODEL BENCHMARK ---
        st.subheader("3. Extended ML & Neural Network (MLP) Benchmark")
        tab_holdout, tab_cv = st.tabs(["Held-Out Test Set (210 Participants)", "5-Fold GroupKFold CV (Training Only)"])
        with tab_holdout:
            if holdout_file.exists():
                st.dataframe(pd.read_csv(holdout_file), width="stretch")
        with tab_cv:
            if cv_file.exists():
                st.dataframe(pd.read_csv(cv_file), width="stretch")

        if benchmark_img.exists():
            st.image(str(benchmark_img), caption="Holdout MAE Across Models & Feature Sets", width="stretch")

        st.info(
            "**Key IEEE Finding:** Under strict participant-level evaluation, **Linear Regression (Previous PROMIS Only)** "
            "achieves the lowest Holdout MAE (4.1957), while **Neural Network (MLP)** achieves the highest R² (0.6825) "
            "and lowest RMSE (5.5421). Adding behavioural pattern features (late-night, binge, weekend) slightly improves "
            "over basic gaming features alone, but neither beats the prior-wellbeing baseline."
        )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Gaming Behaviour and PROMIS Wellbeing | "
    "Machine Learning Research Project"
)
