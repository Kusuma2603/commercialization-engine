"""
feature_engineering.py
-----------------------
Collapses the 4 per-customer/per-interaction tables into ONE row per
concept_id, with engineered features covering every dimension the brief
asks for: demand intensity, repeatability, engagement depth, segment
similarity, revenue potential, feasibility, strategic fit, and confidence.

Design notes (read this to understand the "why", not just the "what"):

- demand_intensity: how strongly customers reacted (feedback + urgency +
  pilot interest), averaged across all touchpoints.
- repeatability: does the positive signal show up again and again, across
  DIFFERENT customers and DIFFERENT segments -- not just one loud fan.
  We measure both evidence volume (how many customers) and segment spread
  (how many distinct segments showed interest).
- segment_similarity: low variance in feedback across segments = the signal
  is consistent (a real pattern), not one segment skewing the average.
- engagement_depth: actual usage behavior in the sandbox -- talk is cheap,
  usage is evidence.
- revenue_potential: willingness to pay + expected value + how "real" the
  budget signal is (we ordinal-encode budget_signal: none < informal <
  budgeted < approved).
- feasibility: inverse of delivery_complexity and implementation_risk --
  a concept can have huge demand but be too costly/risky to build now.
- confidence: grows with evidence volume and shrinks with inconsistency
  (variance) across customers -- this mirrors how a real analyst would
  reason about how much to trust a small, noisy sample.
"""

import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

BUDGET_MAP = {"none": 0, "informal": 1, "budgeted": 2, "approved": 3}


def load_raw():
    pc = pd.read_csv(DATA_DIR / "product_concepts.csv")
    demo = pd.read_csv(DATA_DIR / "customer_demo_signals.csv")
    usage = pd.read_csv(DATA_DIR / "sandbox_usage.csv")
    comm = pd.read_csv(DATA_DIR / "commercial_signals.csv")
    text = pd.read_csv(DATA_DIR / "text_feedback.csv")
    return pc, demo, usage, comm, text


def build_features() -> pd.DataFrame:
    pc, demo, usage, comm, text = load_raw()

    # --- clean / handle missing & noisy values -------------------------
    demo["feedback_score"] = demo["feedback_score"].fillna(demo.groupby("concept_id")["feedback_score"].transform("median"))
    demo["objections_count"] = demo["objections_count"].clip(lower=0)
    comm["implementation_risk"] = comm["implementation_risk"].clip(1, 5)

    # --- demand intensity + segment similarity from demo signals -------
    demo_agg = demo.groupby("concept_id").agg(
        avg_feedback_score=("feedback_score", "mean"),
        feedback_std=("feedback_score", "std"),
        follow_up_rate=("follow_up_requested", "mean"),
        decision_maker_rate=("decision_maker_present", "mean"),
        avg_objections=("objections_count", "mean"),
        n_customers=("customer_id", "count"),
        n_segments=("segment", "nunique"),
    ).reset_index()
    demo_agg["feedback_std"] = demo_agg["feedback_std"].fillna(0)

    # segment-level average feedback, to measure consistency ACROSS segments
    seg_feedback = demo.groupby(["concept_id", "segment"])["feedback_score"].mean().reset_index()
    seg_consistency = seg_feedback.groupby("concept_id")["feedback_score"].std().reset_index()
    seg_consistency.columns = ["concept_id", "cross_segment_std"]
    seg_consistency["cross_segment_std"] = seg_consistency["cross_segment_std"].fillna(0)
    demo_agg = demo_agg.merge(seg_consistency, on="concept_id", how="left")

    # --- engagement depth from sandbox usage ----------------------------
    usage_agg = usage.groupby("concept_id").agg(
        avg_trial_sessions=("trial_sessions", "mean"),
        avg_feature_clicks=("feature_clicks", "mean"),
        avg_repeat_usage_days=("repeat_usage_days", "mean"),
        avg_active_users=("active_users", "mean"),
        avg_time_spent=("time_spent_minutes", "mean"),
    ).reset_index()

    # --- revenue potential + feasibility risk from commercial signals ---
    comm2 = comm.copy()
    comm2["budget_score"] = comm2["budget_signal"].map(BUDGET_MAP)
    comm_agg = comm2.groupby("concept_id").agg(
        pilot_interest_rate=("pilot_interest", "mean"),
        avg_urgency=("urgency_score", "mean"),
        avg_budget_score=("budget_score", "mean"),
        avg_willingness_to_pay=("willingness_to_pay", "mean"),
        avg_expected_value=("expected_value", "mean"),
        avg_implementation_risk=("implementation_risk", "mean"),
    ).reset_index()

    # --- sentiment signal from text feedback ----------------------------
    positive_kw = {"value/ROI", "readiness"}
    text_agg = text.groupby("concept_id").apply(
        lambda g: pd.Series({
            "positive_theme_rate": g["objection_theme"].isin(positive_kw).mean(),
            "n_distinct_objection_themes": g["objection_theme"].nunique(),
        }),
        include_groups=False,
    ).reset_index()

    # --- merge everything on concept_id ---------------------------------
    feats = pc.merge(demo_agg, on="concept_id") \
              .merge(usage_agg, on="concept_id") \
              .merge(comm_agg, on="concept_id") \
              .merge(text_agg, on="concept_id")

    # --- derived composite features (0-1 normalized where sensible) -----
    def norm(s):
        return (s - s.min()) / (s.max() - s.min() + 1e-9)

    feats["demand_intensity"] = (
        norm(feats["avg_feedback_score"]) * 0.4 +
        norm(feats["avg_urgency"]) * 0.3 +
        feats["pilot_interest_rate"] * 0.3
    )

    feats["repeatability"] = (
        norm(feats["n_customers"]) * 0.4 +
        norm(feats["n_segments"]) * 0.3 +
        (1 - norm(feats["cross_segment_std"])) * 0.3
    )

    feats["engagement_depth"] = (
        norm(feats["avg_trial_sessions"]) * 0.25 +
        norm(feats["avg_feature_clicks"]) * 0.25 +
        norm(feats["avg_repeat_usage_days"]) * 0.25 +
        norm(feats["avg_time_spent"]) * 0.25
    )

    feats["revenue_potential"] = (
        norm(feats["avg_expected_value"]) * 0.4 +
        norm(feats["avg_willingness_to_pay"]) * 0.3 +
        norm(feats["avg_budget_score"]) * 0.3
    )

    feats["feasibility"] = (
        (1 - norm(feats["delivery_complexity"])) * 0.5 +
        (1 - norm(feats["avg_implementation_risk"])) * 0.5
    )

    feats["strategic_fit_norm"] = norm(feats["strategic_fit"])

    # confidence: more evidence + more consistency = higher confidence
    feats["confidence_score"] = (
        norm(feats["n_customers"]) * 0.5 +
        (1 - norm(feats["feedback_std"])) * 0.25 +
        (1 - norm(feats["cross_segment_std"])) * 0.25
    ).clip(0, 1)

    return feats


if __name__ == "__main__":
    feats = build_features()
    out_path = DATA_DIR / "concept_features.csv"
    feats.to_csv(out_path, index=False)
    print(f"Built feature table: {feats.shape[0]} concepts x {feats.shape[1]} columns")
    cols = ["concept_id", "concept_name", "demand_intensity", "repeatability",
            "engagement_depth", "revenue_potential", "feasibility",
            "strategic_fit_norm", "confidence_score"]
    print(feats[cols].round(2).to_string(index=False))
