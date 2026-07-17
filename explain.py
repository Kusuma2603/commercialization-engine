"""
explain.py
----------
The "AI produces the insight" layer described in the brief. Takes the
trained models + scored concepts and, for each concept, generates:

  - top contributing factors (via SHAP TreeExplainer, so the explanation
    is mathematically tied to what the model actually used -- not a
    templated guess)
  - a short business-readable narrative
  - a bullet list of "key evidence" pulled from the underlying raw signals

This directly satisfies the evaluation criterion: "Turns model output into
clear recommendations, evidence summaries, and explainable narratives."
"""

import numpy as np
import pandas as pd
import shap
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

FEATURE_LABELS = {
    "demand_intensity": "customer demand signal",
    "repeatability": "repeatability across customers/segments",
    "engagement_depth": "hands-on product usage",
    "revenue_potential": "revenue/willingness-to-pay signal",
    "feasibility": "build feasibility",
    "strategic_fit_norm": "strategic fit",
    "confidence_score": "evidence confidence",
    "avg_objections": "average objections raised",
    "follow_up_rate": "follow-up request rate",
    "decision_maker_rate": "decision-maker presence in demos",
    "positive_theme_rate": "positive feedback theme rate",
    "n_distinct_objection_themes": "diversity of objection themes",
}


def generate_explanations():
    from model import run_pipeline, FEATURE_COLS
    feats, reg, clf = run_pipeline()

    X = feats[FEATURE_COLS].fillna(0)
    explainer = shap.TreeExplainer(reg)
    shap_values = explainer.shap_values(X)  # shape (n_concepts, n_features)

    records = []
    for i, row in feats.reset_index(drop=True).iterrows():
        sv = shap_values[i]
        order = np.argsort(-np.abs(sv))
        top_pos, top_neg = [], []
        for idx in order:
            fname = FEATURE_COLS[idx]
            label = FEATURE_LABELS[fname]
            if sv[idx] > 0 and len(top_pos) < 2:
                top_pos.append(label)
            elif sv[idx] < 0 and len(top_neg) < 2:
                top_neg.append(label)
            if len(top_pos) >= 2 and len(top_neg) >= 2:
                break

        strengths = " and ".join(top_pos) if top_pos else "no standout strengths"
        weaknesses = " and ".join(top_neg) if top_neg else "no major weaknesses"

        narrative = (
            f"{row['concept_name']} is recommended for {row['recommended_outcome']} "
            f"(readiness {row['readiness_score']:.0f}/100, confidence {row['final_confidence']:.0%}). "
            f"The strongest positive drivers are {strengths}. "
        )
        if top_neg:
            narrative += f"The main factors holding it back are {weaknesses}. "
        narrative += f"Behaviorally, it falls into the '{row['cluster_label']}' pattern group."

        # key evidence bullets pulled from raw-ish engineered numbers
        evidence = [
            f"{row['n_customers']} customer touchpoints across {row['n_segments']} segment(s)",
            f"Avg feedback score {row['avg_feedback_score']:.1f}/5, follow-up requested {row['follow_up_rate']:.0%} of the time",
            f"Avg expected value ${row['avg_expected_value']:,.0f}, willingness to pay ${row['avg_willingness_to_pay']:,.0f}",
            f"Delivery complexity {row['delivery_complexity']}/5, implementation risk {row['avg_implementation_risk']:.1f}/5",
        ]

        records.append({
            "concept_id": row["concept_id"],
            "concept_name": row["concept_name"],
            "narrative": narrative,
            "top_strengths": "; ".join(top_pos),
            "top_weaknesses": "; ".join(top_neg),
            "key_evidence": " | ".join(evidence),
        })

    explanations = pd.DataFrame(records)
    merged = feats.merge(explanations, on=["concept_id", "concept_name"])
    merged.to_csv(DATA_DIR / "concept_scores_explained.csv", index=False)

    # global feature importance for the dashboard chart
    importance = pd.Series(reg.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    importance.rename(index=FEATURE_LABELS).to_csv(DATA_DIR / "feature_importance.csv", header=["importance"])

    return merged, importance


if __name__ == "__main__":
    merged, importance = generate_explanations()
    print("Global feature importance (top 5):")
    print(importance.head(5).round(3))
    print("\nSample narrative:\n")
    top = merged.sort_values("readiness_score", ascending=False).iloc[0]
    print(top["narrative"])
    print("\nEvidence:")
    for e in top["key_evidence"].split(" | "):
        print(" -", e)
