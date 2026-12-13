"""EvalForge dashboard.

An all-Python UI over the FastAPI read layer. Start the API first:

    uvicorn evalforge.api.server:app --reload
    streamlit run dashboard/app.py

The dashboard never touches the database directly -- it goes through the API,
same as any other client would. If the API isn't up, it says so instead of
crashing.
"""

import pandas as pd
import requests
import streamlit as st

API = "http://localhost:8000"

st.set_page_config(page_title="EvalForge", layout="wide")
st.title("EvalForge — RAG Evaluation Dashboard")


def api_get(path, **params):
    try:
        r = requests.get(f"{API}{path}", params=params, timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("Can't reach the API. Start it with: "
                 "`uvicorn evalforge.api.server:app --reload`")
        st.stop()
    except requests.exceptions.HTTPError as e:
        try:
            detail = e.response.json()["detail"]
        except (ValueError, KeyError):
            detail = e
        st.warning(f"API error: {detail}")
        return None


runs = api_get("/runs", limit=100) or []
if not runs:
    st.info("No runs yet. Run `evalforge evaluate golden_datasets/v1_basic.json` "
            "and refresh.")
    st.stop()

run_ids = [r["run_id"] for r in runs]
selected = st.sidebar.selectbox("Run", run_ids)
selected_run = next(r for r in runs if r["run_id"] == selected)
st.sidebar.caption(f"config: {selected_run['config_name']}")
st.sidebar.caption(f"cases: {selected_run['result_count']}")

tab_overview, tab_trends, tab_compare, tab_failures = st.tabs(
    ["Overview", "Trends", "Compare", "Failures"]
)

with tab_overview:
    st.subheader(f"Run {selected}")
    summary = selected_run.get("summary", {})
    if summary:
        df = pd.DataFrame(summary).T
        cols = st.columns(len(summary))
        for col, (metric, stats) in zip(cols, summary.items(), strict=False):
            col.metric(metric, f"{stats['mean']:.3f}", f"{stats['pass_rate']:.0%} pass")
        st.bar_chart(df["mean"])
        st.dataframe(df)

    diag = api_get(f"/runs/{selected}/diagnosis")
    if diag and diag.get("findings"):
        st.subheader("Diagnosis")
        for f in diag["findings"]:
            st.write(f"**{f['cause']}**")
            st.caption(f"fix: {f['suggested_fix']}")

with tab_trends:
    st.subheader("Score over time")
    all_metrics = sorted({m for r in runs for m in r.get("summary", {})})
    if all_metrics:
        metric = st.selectbox("Metric", all_metrics)
        trend = api_get("/scores/trend", metric=metric) or []
        if trend:
            tdf = pd.DataFrame(trend)
            tdf["timestamp"] = pd.to_datetime(tdf["timestamp"])
            chart = tdf.groupby("timestamp")["score"].mean()
            st.line_chart(chart)
        else:
            st.caption("No data for this metric yet.")

with tab_compare:
    st.subheader("Compare two runs")
    c1, c2 = st.columns(2)
    a = c1.selectbox("Run A", run_ids, key="cmp_a")
    b = c2.selectbox("Run B", run_ids, index=min(1, len(run_ids) - 1), key="cmp_b")
    if st.button("Compare"):
        cmp = api_get(f"/compare/{a}/{b}")
        if cmp:
            rows = []
            for metric, c in cmp["metrics"].items():
                rows.append({
                    "metric": metric,
                    "A": c["mean_a"],
                    "B": c["mean_b"],
                    "delta": c["delta"],
                    "95% CI": f"[{c['ci_95'][0]:+.3f}, {c['ci_95'][1]:+.3f}]",
                    "p-value": c["p_value"],
                    "significant": c["significant"],
                })
            st.dataframe(pd.DataFrame(rows))

with tab_failures:
    st.subheader("Worst-performing cases")
    worst = api_get(f"/runs/{selected}/worst", limit=25) or []
    if worst:
        st.dataframe(pd.DataFrame(worst))
    else:
        st.success("No failing cases in this run.")
