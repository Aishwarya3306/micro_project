from __future__ import annotations

import json
import io
import os
import time
import warnings

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris

from automl_fe import FeatureEngineering, SelectionComparator

st.set_page_config(page_title="AutoML Feature Selection", page_icon="🧪", layout="wide")
st.title("AutoML – Feature Selection")
st.caption("Upload a dataset, select the target column, and identify useful features with leakage-aware cross-validation.")


def demo_frame(name: str) -> pd.DataFrame:
    if name == "Iris (classification)":
        d = load_iris(as_frame=True)
    elif name == "Breast Cancer (classification)":
        d = load_breast_cancer(as_frame=True)
    else:
        d = load_diabetes(as_frame=True)
    frame = d.frame.copy()
    frame.columns = [str(c) for c in frame.columns]
    return frame


with st.sidebar:
    st.header("1. Dataset")
    source = st.radio("Choose data source", ["Upload CSV", "Use CSV file path (large files)", "Try a sample dataset"])
    uploaded = None
    local_path = None
    if source == "Upload CSV":
        uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
        st.caption("For very large files, use 'CSV file path' below to avoid browser upload limits.")
        sample_name = None
    elif source == "Use CSV file path (large files)":
        local_path = st.text_input(
            "Full path to CSV on this computer",
            placeholder=r"C:\Users\YourName\Downloads\dataset.csv",
            help="Because Streamlit is running on your own laptop, you can read the CSV directly without uploading it through the browser.",
        )
        st.caption("The file must be accessible to the Python process running this app. The path is not uploaded to a server.")
        sample_name = None
    else:
        sample_name = st.selectbox("Sample dataset", ["Iris (classification)", "Breast Cancer (classification)", "Diabetes (regression)"])

    st.header("2. Run settings")
    mode = st.selectbox("Selection mode", ["Auto-select best method", "Compare methods", "Use one method"])
    method = st.selectbox("Method", ["filter", "embedded", "mrmr", "wrapper"], disabled=(mode != "Use one method"))
    n_features_choice = st.selectbox("Number of features", ["Automatic (all eligible up to selector default)", "5", "10", "15", "20"])
    cv_folds = st.slider("Cross-validation folds (method comparison)", min_value=2, max_value=5, value=5,
                         disabled=(mode != "Compare methods"))
    random_state = st.number_input("Random seed", min_value=0, max_value=99999, value=42, step=1)
    run = st.button("Run feature selection", type="primary", use_container_width=True)

if source == "Upload CSV":
    if uploaded is None:
        st.info("Upload a CSV, use a local file path for a large dataset, or choose a sample dataset.")
        st.stop()
    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read this CSV: {exc}")
        st.stop()
elif source == "Use CSV file path (large files)":
    if not local_path or not local_path.strip():
        st.info("Enter the full path to a CSV file on your computer.")
        st.stop()
    path = os.path.expanduser(local_path.strip().strip('"'))
    if not os.path.isfile(path):
        st.error("File not found. Check the path and try again. On Windows, you can copy the file path using Shift + right-click → Copy as path.")
        st.stop()
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as exc:
        st.error(f"Could not read this CSV: {exc}")
        st.stop()
else:
    df = demo_frame(sample_name)

if df.empty or df.shape[1] < 2:
    st.error("Dataset must have at least one feature column and one target column.")
    st.stop()

# Make duplicate/blank headers usable and prevent target/feature naming collisions.
cols = [str(c).strip() or f"column_{i+1}" for i, c in enumerate(df.columns)]
seen = {}
unique_cols = []
for col in cols:
    seen[col] = seen.get(col, 0) + 1
    unique_cols.append(col if seen[col] == 1 else f"{col}_{seen[col]}")
df.columns = unique_cols

left, right = st.columns([1, 1])
with left:
    st.subheader("Dataset preview")
    st.dataframe(df.head(10), use_container_width=True)
with right:
    st.subheader("Dataset profile")
    st.metric("Rows", f"{len(df):,}")
    st.metric("Columns", f"{df.shape[1]:,}")
    st.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    st.caption("Select the column you want to predict. It will not be used as an input feature.")

target = st.selectbox("3. Target column", list(df.columns), index=len(df.columns)-1)

if run:
    with st.spinner("Running feature selection and evaluation. Wrapper selection can take longer on wide datasets..."):
        started = time.time()
        work = df.dropna(subset=[target]).copy()
        y = work[target]
        X = work.drop(columns=[target])
        if X.shape[1] == 0:
            st.error("No feature columns remain after removing the target.")
            st.stop()
        if y.nunique(dropna=True) < 2:
            st.error("The target needs at least two distinct values.")
            st.stop()
        n_features = None if n_features_choice.startswith("Automatic") else int(n_features_choice)
        try:
            if mode == "Auto-select best method":
                fe = FeatureEngineering(
                    selection_method="auto", n_features=n_features, task="auto",
                    preprocessing=True, handle_missing=True, scaling="standard",
                    random_state=int(random_state), verbose=0,
                )
                fe.fit(X, y)
                transformed = fe.transform(X)
                report = fe.feature_engineering_report()
                st.session_state["run_result"] = {
                    "mode": mode, "target": target, "method": report["selection_details"].get("method", "auto"),
                    "selected": list(fe.selected_features_), "transformed": transformed,
                    "importances": fe.get_feature_importances() if fe.feature_importances_ else pd.DataFrame(),
                    "report": report, "elapsed": time.time()-started,
                }
            elif mode == "Use one method":
                fe = FeatureEngineering(
                    selection_method=method, n_features=n_features, task="auto",
                    preprocessing=True, handle_missing=True, scaling="standard",
                    random_state=int(random_state), verbose=0,
                )
                fe.fit(X, y)
                transformed = fe.transform(X)
                report = fe.feature_engineering_report()
                st.session_state["run_result"] = {
                    "mode": mode, "target": target, "method": method,
                    "selected": list(fe.selected_features_), "transformed": transformed,
                    "importances": fe.get_feature_importances() if fe.feature_importances_ else pd.DataFrame(),
                    "report": report, "elapsed": time.time()-started,
                }
            else:
                methods = [
                    {"name": "Filter – mutual information", "method": "filter", "params": {"method": "mutual_info"}},
                    {"name": "Embedded – random forest", "method": "embedded", "params": {"method": "random_forest"}},
                    {"name": "Embedded – Lasso", "method": "embedded", "params": {"method": "lasso"}},
                    {"name": "mRMR", "method": "mrmr", "params": {}},
                    {"name": "Wrapper – RFE", "method": "wrapper", "params": {"method": "rfe"}},
                ]
                comparator = SelectionComparator(
                    methods=methods, n_features=n_features, task="auto", cv=int(cv_folds),
                    random_state=int(random_state), n_jobs=1, verbose=0,
                )
                results = comparator.compare(X, y)
                summary = comparator.get_comparison_summary()
                st.session_state["run_result"] = {
                    "mode": mode, "target": target, "method": comparator.best_method_,
                    "selected": comparator.get_best_features() if comparator.best_method_ else [],
                    "results": results, "summary": summary,
                    "overlap": comparator.feature_overlap_, "elapsed": time.time()-started,
                }
        except Exception as exc:
            st.error(f"Feature selection failed: {exc}")
            st.exception(exc)
            st.stop()

result = st.session_state.get("run_result")
if result:
    st.divider()
    st.subheader("Results")
    c1, c2, c3 = st.columns(3)
    c1.metric("Selected features", len(result.get("selected", [])))
    c2.metric("Chosen method", str(result.get("method") or "Not determined"))
    c3.metric("Runtime", f"{result.get('elapsed', 0):.2f} s")
    selected = result.get("selected", [])
    if selected:
        st.markdown("**Selected feature names**")
        st.write(", ".join(map(str, selected)))
        st.download_button(
            "Download selected feature names (CSV)",
            pd.DataFrame({"selected_feature": selected}).to_csv(index=False).encode("utf-8"),
            file_name="selected_features.csv", mime="text/csv",
        )
    if "summary" in result:
        st.markdown("### Method comparison")
        st.dataframe(result["summary"], use_container_width=True)
        st.download_button("Download comparison results (CSV)", result["summary"].to_csv(index=False).encode("utf-8"),
                           file_name="feature_selection_comparison.csv", mime="text/csv")
        if isinstance(result.get("overlap"), pd.DataFrame):
            with st.expander("Feature overlap between methods"):
                st.dataframe(result["overlap"], use_container_width=True)
    else:
        if isinstance(result.get("importances"), pd.DataFrame) and not result["importances"].empty:
            st.markdown("### Feature scores / importance")
            st.dataframe(result["importances"], use_container_width=True)
            st.download_button("Download feature scores (CSV)", result["importances"].to_csv(index=False).encode("utf-8"),
                               file_name="feature_scores.csv", mime="text/csv")
        st.markdown("### Run report")
        st.json(result.get("report", {}))

st.divider()
st.caption("Evaluation scores are estimates, not guarantees. Compare methods on the same dataset and target; do not treat selected features as proof of causation.")
