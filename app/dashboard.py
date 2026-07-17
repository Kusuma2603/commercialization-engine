"""
Streamlit dashboard for the AI/ML Commercialization Decision Engine.
Run with: streamlit run app/dashboard.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd

DATA_DIR = Path(__file__).parent.parent / "data"

st.set_page_config(page_title="Commercialization Decision Engine", layout="wide")

OUTCOME_COLORS = {
    "Archive": "#B0B0B0", "Incubate": "#F4B942", "Customer Pilot": "#4C9AFF",
    "MVP Build": "#36B37E", "Reusable Asset": "#6554C0",
}

@st.cache_data
def load_data():
    return pd.read_csv(DATA_DIR / "concept_scores_explained.csv")

df = load_data()

st.title("AI/ML Commercialization Decision Engine")
st.caption("Customer signals → ML pattern detection & scoring → AI explanation → Commercial decision")

# ---- top-level metrics ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("Concepts evaluated", len(df))
c2.metric("Avg readiness score", f"{df['readiness_score'].mean():.0f}/100")
c3.metric("Avg confidence", f"{df['final_confidence'].mean():.0%}")
c4.metric("Recommended for advancement",
          int((df["recommended_outcome"].isin(["MVP Build", "Customer Pilot", "Reusable Asset"])).sum()))

st.divider()

# ---- filters ----
with st.sidebar:
    st.header("Filters")
    outcomes = st.multiselect("Outcome", sorted(df["recommended_outcome"].unique()),
                               default=sorted(df["recommended_outcome"].unique()))
    min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05)
    industries = st.multiselect("Industry", sorted(df["industry"].unique()),
                                 default=sorted(df["industry"].unique()))

filtered = df[df["recommended_outcome"].isin(outcomes) &
              (df["final_confidence"] >= min_conf) &
              df["industry"].isin(industries)].sort_values("readiness_score", ascending=False)

# ---- ranked table ----
st.subheader("Ranked Concepts")
display_cols = ["concept_name", "industry", "readiness_score", "final_confidence",
                 "recommended_outcome", "cluster_label"]
st.dataframe(
    filtered[display_cols].rename(columns={
        "concept_name": "Concept", "industry": "Industry", "readiness_score": "Readiness",
        "final_confidence": "Confidence", "recommended_outcome": "Recommended Outcome",
        "cluster_label": "Behavior Pattern"
    }),
    use_container_width=True, hide_index=True,
    column_config={"Confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.0f%%")}
)

st.divider()

# ---- visuals ----
st.subheader("Portfolio Visuals")
v1, v2 = st.columns(2)
with v1:
    st.image(str(Path(__file__).parent.parent / "outputs" / "01_readiness_ranking.png"), use_container_width=True)
    st.image(str(Path(__file__).parent.parent / "outputs" / "03_cluster_scatter.png"), use_container_width=True)
with v2:
    st.image(str(Path(__file__).parent.parent / "outputs" / "02_feature_importance.png"), use_container_width=True)
    st.image(str(Path(__file__).parent.parent / "outputs" / "04_outcome_distribution.png"), use_container_width=True)
st.image(str(Path(__file__).parent.parent / "outputs" / "05_decision_funnel.png"), use_container_width=True)

st.divider()

# ---- concept deep-dive ----
st.subheader("Concept Deep-Dive")
selected = st.selectbox("Select a concept", filtered["concept_name"].tolist())
row = df[df["concept_name"] == selected].iloc[0]

d1, d2 = st.columns([2, 1])
with d1:
    st.markdown(f"### {row['concept_name']}")
    badge_color = OUTCOME_COLORS.get(row["recommended_outcome"], "#888")
    st.markdown(
        f"<span style='background-color:{badge_color};color:white;padding:4px 10px;"
        f"border-radius:12px;font-weight:600'>{row['recommended_outcome']}</span>",
        unsafe_allow_html=True,
    )
    st.write("")
    st.write(row["narrative"])
    st.markdown("**Key evidence:**")
    for e in row["key_evidence"].split(" | "):
        st.markdown(f"- {e}")
with d2:
    st.metric("Readiness Score", f"{row['readiness_score']:.0f}/100")
    st.metric("Confidence", f"{row['final_confidence']:.0%}")
    st.metric("Behavior Pattern", row["cluster_label"])

st.divider()
st.caption("Prototype built for AI/ML Commercialization Decision Engine case study.")
