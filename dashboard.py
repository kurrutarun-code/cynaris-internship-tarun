"""Dark-themed Streamlit MLOps Capstone Dashboard (Week 1).

Connects directly to real project outputs:
- data/sample_dataset.csv
- results/dataset_report.json
- results/model_metrics.json
- results/week1_results.csv
- models/baseline_model.joblib
- Live FastAPI health check (optional)
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.model_utils import load_config, load_model, resolve_path

PROJECT_ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Cynaris MLOps Capstone — Week 1",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom dark navy/charcoal AI/MLOps theme
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #0B1120 0%, #0F172A 55%, #111827 100%);
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] {
        background: #0B1221;
        border-right: 1px solid #1E293B;
    }
    .metric-card {
        background: linear-gradient(145deg, #1E293B, #162033);
        border: 1px solid #334155;
        border-top: 3px solid #38BDF8;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.25);
    }
    .metric-card.purple { border-top-color: #A78BFA; }
    .metric-card.teal { border-top-color: #2DD4BF; }
    .metric-card.amber { border-top-color: #F59E0B; }
    .metric-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94A3B8;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .metric-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 2px;
    }
    .hero-banner {
        background: linear-gradient(120deg, rgba(56,189,248,0.12), rgba(167,139,250,0.12), rgba(45,212,191,0.08));
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 20px 26px;
        margin-bottom: 20px;
    }
    h1, h2, h3 { color: #F1F5F9 !important; }
    .stDataFrame { border: 1px solid #1E293B; border-radius: 8px; }
    </style>
    """,
    unsafe_allow_html=True,
)


def metric_card(label: str, value: str, sub: str = "", accent: str = "") -> str:
    cls = f"metric-card {accent}".strip()
    return (
        f'<div class="{cls}">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-sub">{sub}</div>'
        f'</div>'
    )


@st.cache_data
def load_csv(path_str: str) -> pd.DataFrame | None:
    path = Path(path_str)
    return pd.read_csv(path) if path.exists() else None


def read_json(rel_path: str) -> dict | None:
    path = resolve_path(rel_path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def check_api_health(url: str) -> tuple[bool, dict | str]:
    try:
        resp = httpx.get(url, timeout=2.5)
        if resp.status_code == 200:
            return True, resp.json()
        return False, f"HTTP {resp.status_code}: {resp.text}"
    except Exception as exc:
        return False, f"Offline ({exc.__class__.__name__})"


cfg = load_config()
data_path = resolve_path(cfg["data"]["raw_path"])
df = load_csv(str(data_path))
metrics_data = read_json(cfg["results"]["metrics_json"])
dataset_report = read_json(cfg["results"]["dataset_report_json"])
history_df = load_csv(str(resolve_path(cfg["results"]["week1_csv"])))
api_base_url = f"http://{cfg['api']['host']}:{cfg['api']['port']}"

st.sidebar.markdown("## ⚡ Cynaris MLOps")
st.sidebar.caption("AI/ML Internship · Week 1 Capstone")
st.sidebar.markdown("---")

SECTIONS = [
    "Overview",
    "Dataset Explorer",
    "Data Quality",
    "Model Training",
    "Experiment Tracking",
    "Model Evaluation",
    "Predictions",
    "API Status",
    "Project Architecture",
    "Week 1 Progress",
]
page = st.sidebar.radio("Navigation", SECTIONS)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Model:** `{cfg['model']['name']}`")
st.sidebar.markdown(f"**Target:** `{cfg['data']['target_column']}`")
st.sidebar.markdown(f"**Experiment:** `{cfg['mlflow']['experiment_name']}`")

st.markdown(
    """
    <div class="hero-banner">
        <h2 style="margin:0;">MLOps Capstone: Full Production Pipeline</h2>
        <p style="margin:4px 0 0 0; color:#94A3B8;">
            Cynaris Solutions Private Limited · AI/ML Internship · Week 1 Foundation Deliverable
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Overview":
    st.subheader("System Overview")
    c1, c2, c3, c4 = st.columns(4)
    row_text = f"{len(df):,}" if df is not None else "Missing"
    feat_count = str(len(cfg["data"]["feature_columns"]))
    r2_text = (
        f"{metrics_data['metrics']['r2_score']:.4f}"
        if metrics_data and "metrics" in metrics_data
        else "N/A"
    )
    status_text = (
        metrics_data.get("status", "unknown").upper() if metrics_data else "NOT TRAINED"
    )
    with c1:
        st.markdown(metric_card("Dataset Rows", row_text, "California Housing CSV", ""), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("Input Features", feat_count, f"Target: {cfg['data']['target_column']}", "teal"), unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("Baseline R² Score", r2_text, cfg["model"]["name"], "purple"), unsafe_allow_html=True)
    with c4:
        st.markdown(metric_card("Training Status", status_text, f"Week {cfg['project']['week']}", "amber"), unsafe_allow_html=True)

    col_left, col_right = st.columns(2)
    with col_left:
        if df is not None:
            fig = px.histogram(
                df,
                x=cfg["data"]["target_column"],
                nbins=40,
                title="Target Distribution (MedHouseVal)",
                color_discrete_sequence=["#2DD4BF"],
                template="plotly_dark",
            )
            fig.update_layout(paper_bgcolor="#0F172A", plot_bgcolor="#1E293B")
            st.plotly_chart(fig, use_container_width=True)
    with col_right:
        if metrics_data and "feature_importances" in metrics_data:
            fi_df = (
                pd.DataFrame(
                    metrics_data["feature_importances"].items(),
                    columns=["Feature", "Importance"],
                )
                .sort_values("Importance", ascending=True)
            )
            fig = px.bar(
                fi_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title="RandomForest Feature Importance",
                color="Importance",
                color_continuous_scale=["#38BDF8", "#A78BFA"],
                template="plotly_dark",
            )
            fig.update_layout(paper_bgcolor="#0F172A", plot_bgcolor="#1E293B", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

elif page == "Dataset Explorer":
    st.subheader("Dataset Explorer — California Housing")
    if df is None:
        st.error("Dataset not found. Run `python scripts/load_data.py` first.")
    else:
        st.write(f"Loaded `{cfg['data']['raw_path']}` with **{len(df):,} rows** and **{df.shape[1]} columns**.")
        st.dataframe(df.head(50), use_container_width=True)
        selected_feat = st.selectbox("Inspect feature distribution", cfg["data"]["feature_columns"])
        fig = px.histogram(
            df, x=selected_feat, nbins=45, color_discrete_sequence=["#38BDF8"],
            title=f"Distribution of {selected_feat}", template="plotly_dark"
        )
        fig.update_layout(paper_bgcolor="#0F172A", plot_bgcolor="#1E293B")
        st.plotly_chart(fig, use_container_width=True)

elif page == "Data Quality":
    st.subheader("Data Quality & Validation Report")
    if dataset_report is None:
        st.warning("Run `python scripts/load_data.py` to generate dataset_report.json.")
    else:
        val = dataset_report["validation"]
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(metric_card("Validation", "PASSED" if val["is_valid"] else "FAILED", "Schema & types", "teal"), unsafe_allow_html=True)
        c2.markdown(metric_card("Missing Values", str(val["total_missing_values"]), "Across all columns", ""), unsafe_allow_html=True)
        c3.markdown(metric_card("Duplicate Rows", str(val["duplicate_rows"]), "Exact duplicates", "purple"), unsafe_allow_html=True)
        c4.markdown(metric_card("Infinite Values", str(len(val["infinite_values"])), "Numeric checks", "amber"), unsafe_allow_html=True)

        if df is not None:
            corr = df.corr(numeric_only=True)
            fig = px.imshow(
                corr, text_auto=".2f", color_continuous_scale="Tealgrn",
                title="Correlation Heatmap", template="plotly_dark"
            )
            fig.update_layout(paper_bgcolor="#0F172A", plot_bgcolor="#1E293B", height=540)
            st.plotly_chart(fig, use_container_width=True)

elif page == "Model Training":
    st.subheader("Model Training Configuration & Run Details")
    if metrics_data is None:
        st.warning("No training metrics found. Run `python -m src.train`.")
    else:
        st.json({
            "model_name": metrics_data["model_name"],
            "model_artifact_path": metrics_data["model_artifact_path"],
            "train_rows": metrics_data["train_rows"],
            "test_rows": metrics_data["test_rows"],
            "parameters": metrics_data["parameters"],
            "timestamp": metrics_data["timestamp"],
        })
        st.info("To retrain from the terminal: `python -m src.train`")

elif page == "Experiment Tracking":
    st.subheader("MLflow Experiment Tracking")
    if metrics_data:
        st.markdown(f"**Experiment Name:** `{metrics_data['mlflow_experiment']}`")
        st.markdown(f"**Latest Run ID:** `{metrics_data['mlflow_run_id']}`")
        st.markdown(f"**Tracking URI:** `{metrics_data['mlflow_tracking_uri']}`")
    if history_df is not None and not history_df.empty:
        st.dataframe(history_df, use_container_width=True)
    else:
        st.warning("No runs recorded in results/week1_results.csv yet.")
    st.caption("Launch the full MLflow UI with: `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000`")

elif page == "Model Evaluation":
    st.subheader("Model Evaluation Metrics")
    if metrics_data is None:
        st.warning("Run `python -m src.train` to evaluate the baseline model.")
    else:
        m = metrics_data["metrics"]
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(metric_card("MSE", f"{m['mse']:.4f}", "Mean Squared Error", ""), unsafe_allow_html=True)
        c2.markdown(metric_card("RMSE", f"{m['rmse']:.4f}", f"~${m['rmse']*100_000:,.0f} error", "teal"), unsafe_allow_html=True)
        c3.markdown(metric_card("MAE", f"{m['mae']:.4f}", f"~${m['mae']*100_000:,.0f} avg abs", "purple"), unsafe_allow_html=True)
        c4.markdown(metric_card("R² Score", f"{m['r2_score']:.4f}", f"{m['r2_score']*100:.2f}% variance", "amber"), unsafe_allow_html=True)

        fig = go.Figure(
            data=[
                go.Bar(
                    x=["MSE", "RMSE", "MAE", "R² Score"],
                    y=[m["mse"], m["rmse"], m["mae"], m["r2_score"]],
                    marker_color=["#38BDF8", "#2DD4BF", "#A78BFA", "#F59E0B"],
                )
            ]
        )
        fig.update_layout(
            title="Week 1 Baseline Evaluation Metrics",
            template="plotly_dark",
            paper_bgcolor="#0F172A",
            plot_bgcolor="#1E293B",
        )
        st.plotly_chart(fig, use_container_width=True)

elif page == "Predictions":
    st.subheader("Live House Value Prediction")
    with st.form("prediction_form"):
        c1, c2, c3, c4 = st.columns(4)
        med_inc = c1.number_input("MedInc ($10k)", value=8.3252, min_value=0.1)
        house_age = c2.number_input("HouseAge (yrs)", value=41.0, min_value=0.0, max_value=120.0)
        ave_rooms = c3.number_input("AveRooms", value=6.9841, min_value=0.5)
        ave_bedrms = c4.number_input("AveBedrms", value=1.0238, min_value=0.1)
        population = c1.number_input("Population", value=322.0, min_value=0.0)
        ave_occup = c2.number_input("AveOccup", value=2.5556, min_value=0.1)
        latitude = c3.number_input("Latitude", value=37.88, min_value=32.0, max_value=42.5)
        longitude = c4.number_input("Longitude", value=-122.23, min_value=-125.0, max_value=-113.5)
        submitted = st.form_submit_button("Predict Median House Value")

    if submitted:
        input_df = pd.DataFrame([{
            "MedInc": med_inc, "HouseAge": house_age, "AveRooms": ave_rooms,
            "AveBedrms": ave_bedrms, "Population": population, "AveOccup": ave_occup,
            "Latitude": latitude, "Longitude": longitude,
        }])
        try:
            model = load_model()
            pred = float(model.predict(input_df)[0])
            st.success(f"Predicted MedHouseVal: **{pred:.4f}** (≈ **${pred * 100_000:,.2f} USD**)")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

elif page == "API Status":
    st.subheader("FastAPI Model Serving Status")
    healthy, detail = check_api_health(f"{api_base_url}/health")
    if healthy:
        st.success(f"FastAPI is ONLINE at `{api_base_url}` (HTTP 200)")
        st.json(detail)
    else:
        st.warning(f"FastAPI appears offline at `{api_base_url}`: {detail}")
        st.code("uvicorn app.main:app --host 127.0.0.1 --port 8000", language="powershell")

elif page == "Project Architecture":
    st.subheader("MLOps Pipeline Architecture")
    data_flow_path = resolve_path("docs/data_flow.md")
    if data_flow_path.exists():
        st.markdown(data_flow_path.read_text(encoding="utf-8"))
    else:
        st.info("docs/data_flow.md not found.")

elif page == "Week 1 Progress":
    st.subheader("Week 1 Deliverables Checklist (Days 1–5)")
    checklist = [
        ("Day 1", "Environment setup, venv, environment_check.py, python_fundamentals.py, numpy_fundamentals.py"),
        ("Day 2", "Modular folder structure, project_structure.py, pandas_fundamentals.py"),
        ("Day 3", "docs/data_flow.md, docs/architecture.md with end-to-end MLOps explanation"),
        ("Day 4", "src/data_loader.py, California Housing CSV (20,640 rows), EDA report & charts"),
        ("Day 5", "RandomForestRegressor baseline, MLflow tracking, FastAPI /health & /predict, tests, Git commit"),
    ]
    for day, desc in checklist:
        st.markdown(f"✅ **{day}:** {desc}")
