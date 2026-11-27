import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from src.pipeline import run_experiment, build_features, detect_columns

st.set_page_config(page_title="Energy Theft Analytics", page_icon="⚡", layout="wide")
st.title("⚡ Electricity Theft Detection & Abnormal Consumption Analytics")
st.caption("Decision-support prototype. An alert is an investigation lead, not proof of electricity theft.")

with st.sidebar:
    st.header("Project controls")
    st.write("Upload a labelled smart-meter CSV to run the experiment.")
    st.info("Expected: one row per consumer with a label and reading columns, OR long-format readings with consumer ID, timestamp (optional), consumption and label.")

uploaded = st.file_uploader("Upload smart-meter dataset (.csv)", type=["csv"])
if uploaded is None:
    st.markdown("### Getting started")
    st.markdown("""
1. Prepare your dataset as a CSV.
2. Use a label column containing normal/suspicious or 0/1 values.
3. Upload it here and inspect the detected columns.
4. Run the experiment. The app will create model metrics and a ranked review list.
5. Save screenshots of the actual running dashboard for your submission.
""")
    st.warning("No dataset is included. Do not report sample or invented metrics as real experimental results.")
    st.stop()

try:
    raw = pd.read_csv(uploaded)
except Exception as exc:
    st.error(f"Could not read CSV: {exc}")
    st.stop()

st.subheader("1. Dataset preview")
st.write(f"Rows: **{len(raw):,}** | Columns: **{len(raw.columns)}**")
st.dataframe(raw.head(10), use_container_width=True)

detected = detect_columns(raw)
st.subheader("2. Confirm dataset columns")
all_cols = list(raw.columns)
id_default = all_cols.index(detected["id"]) if detected["id"] in all_cols else 0
label_default = all_cols.index(detected["label"]) if detected["label"] in all_cols else 0
id_col = st.selectbox("Consumer ID column (optional)", ["(none)"] + all_cols,
                      index=(id_default + 1 if detected["id"] in all_cols else 0))
label_col = st.selectbox("Target / theft-label column", all_cols, index=label_default)
timestamp_col = st.selectbox("Timestamp column (optional)", ["(none)"] + all_cols,
                             index=(all_cols.index(detected["timestamp"]) + 1 if detected["timestamp"] in all_cols else 0))
consumption_col = st.selectbox("Consumption column for long-format data (optional)", ["(auto)"] + all_cols,
                               index=(all_cols.index(detected["consumption"]) + 1 if detected["consumption"] in all_cols else 0))
test_size = st.slider("Test-set fraction", 0.10, 0.40, 0.20, 0.05)
run = st.button("Run training and evaluation", type="primary")

if run:
    with st.spinner("Preparing features and evaluating models..."):
        try:
            result = run_experiment(
                raw,
                label_col=label_col,
                id_col=None if id_col == "(none)" else id_col,
                timestamp_col=None if timestamp_col == "(none)" else timestamp_col,
                consumption_col=None if consumption_col == "(auto)" else consumption_col,
                test_size=test_size
            )
        except Exception as exc:
            st.error(f"Experiment could not run: {exc}")
            st.stop()

    st.session_state["experiment_result"] = result

if "experiment_result" in st.session_state:
    result = st.session_state["experiment_result"]
    metrics = result["metrics"]
    st.subheader("3. Model performance on held-out test data")
    st.dataframe(metrics.round(4), use_container_width=True)
    st.caption("Metrics are computed from this uploaded dataset and this run's held-out split. They are not guaranteed to generalize to another utility or dataset.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Consumers evaluated", f'{result["n_test"]:,}')
    c2.metric("Positive cases in test set", f'{result["positive_test"]:,}')
    c3.metric("Best PR-AUC", f'{metrics["PR-AUC"].max():.4f}' if metrics["PR-AUC"].notna().any() else "N/A")

    st.subheader("4. Ranked investigation list")
    st.dataframe(result["review"].head(100), use_container_width=True)
    st.download_button("Download ranked review list (CSV)",
                       result["review"].to_csv(index=False).encode("utf-8"),
                       file_name="ranked_review_list.csv", mime="text/csv")

    st.subheader("5. Visualizations")
    fig, ax = plt.subplots()
    metrics.set_index("Model")[["Precision", "Recall", "F1", "PR-AUC"]].plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison")
    plt.xticks(rotation=20, ha="right")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("6. Interpretation and limitations")
    st.write("- A high score indicates unusual or suspicious patterns for review; it does not establish theft.")
    st.write("- Check false positives, missing readings, meter faults, communication gaps and legitimate demand changes.")
    st.write("- The test split, dataset version and class balance must be recorded in the final report.")
    st.success("Experiment completed for the uploaded dataset.")
