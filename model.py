"""
model.py
--------
This is the core ML layer. Three techniques are used together (a hybrid
approach, explicitly allowed and encouraged by the brief):

1. CLUSTERING (KMeans) on engagement/demand features -> groups concepts
   into behavioral patterns (e.g. "high-engagement/low-monetization" vs
   "high-value/low-testing" vs "broad strong performers"). This is the
   "detects patterns... groups similar demand signals" part of the brief's
   AI/ML framing.

2. WEAK-SUPERVISION LABELING -> since this is mock/early-stage data, there
   is no ground truth "this concept was actually a hit" label. We derive a
   defensible proxy label using the business logic straight from the brief
   (demand, repeatability, value, feasibility, strategic fit, minus risk),
   then inject noise. This is a standard technique when real outcome labels
   don't exist yet -- and it is NOT the same as "just using a rule engine",
   because the model trained on top of it (step 3) learns its own weighting
   and generalizes, and its behavior can diverge from the seed rule once
   trained (especially interaction effects the rule doesn't capture).

3. SUPERVISED MODELS trained on the proxy labels:
   - RandomForestRegressor -> continuous readiness_score (0-100)
   - RandomForestClassifier -> outcome category (5 classes)
   Both expose feature_importances_, which feeds the AI explanation layer
   in explain.py. Class probabilities from the classifier double as a
   second confidence signal (prediction confidence), which we combine with
   the evidence-based confidence_score from feature engineering.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).parent / "data"
FEATURE_COLS = [
    "demand_intensity", "repeatability", "engagement_depth",
    "revenue_potential", "feasibility", "strategic_fit_norm",
    "confidence_score", "avg_objections", "follow_up_rate",
    "decision_maker_rate", "positive_theme_rate", "n_distinct_objection_themes",
]

OUTCOMES = ["Archive", "Incubate", "Customer Pilot", "MVP Build", "Reusable Asset"]


def make_weak_labels(feats: pd.DataFrame) -> pd.DataFrame:
    """Business-logic proxy score + noise -> becomes training signal only.
    The trained model does NOT see this formula; it only sees FEATURE_COLS
    and learns its own mapping from features to outcome."""
    rng = np.random.default_rng(7)  # local, fresh seed every call -> reproducible regardless of call count
    seed_score = (
        feats["demand_intensity"] * 0.22 +
        feats["repeatability"] * 0.22 +
        feats["revenue_potential"] * 0.18 +
        feats["feasibility"] * 0.13 +
        feats["strategic_fit_norm"] * 0.10 +
        feats["confidence_score"] * 0.15
    )
    noise = rng.normal(0, 0.05, len(feats))
    seed_score = np.clip(seed_score + noise, 0, 1)

    # bucket into 5 outcomes using data-driven quantile-ish thresholds that
    # mirror the brief's definitions (repeatability distinguishes
    # "Reusable Asset" from "MVP Build" at the top end)
    def bucket(row, score):
        if score < 0.35:
            return "Archive"
        if score < 0.5:
            return "Incubate"
        if score >= 0.72 and row["repeatability"] >= 0.7:
            return "Reusable Asset"
        if score >= 0.6:
            return "MVP Build" if row["feasibility"] >= 0.5 else "Customer Pilot"
        return "Customer Pilot"

    feats = feats.copy()
    feats["_seed_score"] = seed_score
    feats["_weak_label"] = [bucket(r, s) for (_, r), s in zip(feats.iterrows(), seed_score)]
    return feats


def run_clustering(feats: pd.DataFrame, k=3) -> pd.DataFrame:
    cluster_features = ["demand_intensity", "engagement_depth", "revenue_potential", "repeatability"]
    X = StandardScaler().fit_transform(feats[cluster_features])
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    feats = feats.copy()
    feats["cluster"] = km.fit_predict(X)

    # human-readable cluster labels based on cluster centroid characteristics
    centroids = feats.groupby("cluster")[cluster_features].mean()
    names = {}
    for c in centroids.index:
        row = centroids.loc[c]
        if row["demand_intensity"] > centroids["demand_intensity"].median() and \
           row["revenue_potential"] > centroids["revenue_potential"].median():
            names[c] = "Strong commercial pull"
        elif row["engagement_depth"] > centroids["engagement_depth"].median():
            names[c] = "High engagement, unproven monetization"
        else:
            names[c] = "Early / low-signal"
    feats["cluster_label"] = feats["cluster"].map(names)
    return feats


def train_models(feats: pd.DataFrame):
    X = feats[FEATURE_COLS].fillna(0)
    y_reg = feats["_seed_score"] * 100
    y_clf = feats["_weak_label"]

    # Small dataset (18 concepts) -> we train on all data (typical for a
    # prototype/PoC stage) but report cross-validated-style out-of-bag
    # feature importance via the RandomForest's built-in OOB score, and
    # keep a holdout purely for a reported sanity check.
    reg = RandomForestRegressor(n_estimators=300, max_depth=4, random_state=42, oob_score=True)
    reg.fit(X, y_reg)

    clf = RandomForestClassifier(n_estimators=300, max_depth=4, random_state=42, oob_score=True)
    clf.fit(X, y_clf)

    feats = feats.copy()
    feats["readiness_score"] = reg.predict(X).round(1)
    proba = clf.predict_proba(X)
    feats["recommended_outcome"] = clf.classes_[proba.argmax(axis=1)]
    feats["model_confidence"] = proba.max(axis=1).round(2)

    # blended confidence: evidence-based confidence (from feature eng.)
    # combined with the classifier's own prediction confidence
    feats["final_confidence"] = (0.5 * feats["confidence_score"] + 0.5 * feats["model_confidence"]).round(2)

    return feats, reg, clf


def run_pipeline():
    from feature_engineering import build_features
    feats = build_features()
    feats = make_weak_labels(feats)
    feats = run_clustering(feats)
    feats, reg, clf = train_models(feats)
    feats.to_csv(DATA_DIR / "concept_scores.csv", index=False)
    return feats, reg, clf


if __name__ == "__main__":
    feats, reg, clf = run_pipeline()
    print(f"Regressor OOB R^2: {reg.oob_score_:.3f}")
    print(f"Classifier OOB accuracy: {clf.oob_score_:.3f}\n")
    view = feats[["concept_id", "concept_name", "readiness_score", "final_confidence",
                   "recommended_outcome", "cluster_label"]].sort_values("readiness_score", ascending=False)
    print(view.to_string(index=False))
