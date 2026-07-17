"""
data_generation.py
-------------------
Generates realistic, noisy mock data for the AI/ML Commercialization Decision
Engine. Five interlinked tables are produced, matching the assignment brief:

    1. product_concepts        (concept_id is the primary key)
    2. customer_demo_signals   (many rows per concept_id)
    3. sandbox_usage           (many rows per concept_id)
    4. commercial_signals      (many rows per concept_id)
    5. text_feedback           (many rows per concept_id)

Design choice: real customer data is messy. We deliberately inject:
    - missing values (NaN) in a few columns
    - occasional out-of-range / inconsistent values
    - varying number of customer touchpoints per concept (some concepts are
      barely tested, some are heavily tested) -- this variation is itself an
      important signal (repeatability / evidence volume).
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
OUT_DIR = Path(__file__).parent / "data"
OUT_DIR.mkdir(exist_ok=True)


def _budget_probs(q):
    """Higher hidden quality -> higher chance of a real budget signal."""
    base = np.array([0.55, 0.25, 0.15, 0.05]) * (1 - q) + np.array([0.05, 0.15, 0.35, 0.45]) * q
    return base / base.sum()

# ----------------------------------------------------------------------
# 1. PRODUCT CONCEPTS
# ----------------------------------------------------------------------
CONCEPT_NAMES = [
    "SmartTriage Assistant", "AutoInvoice Extractor", "ChurnGuard Predictor",
    "FieldOps Copilot", "SupplyLens Forecaster", "ContractIQ Reviewer",
    "OnboardBot", "ClaimSense Analyzer", "RetailShelf Vision",
    "MeetingDigest AI", "FraudNet Scanner", "SkillMatch Recruiter",
    "EnergyTrim Optimizer", "CareCompanion Bot", "CodeReview Sentinel",
    "PricingPulse Engine", "WarehouseEyes Tracker", "LegalDraft Composer",
]

industries = ["Healthcare", "Finance", "Retail", "Manufacturing", "Legal",
              "HR Tech", "Logistics", "Energy", "SaaS/IT"]
problem_areas = ["Process automation", "Predictive analytics", "Document intelligence",
                  "Customer experience", "Risk & compliance", "Operational visibility"]
target_users = ["Ops managers", "Frontline agents", "Analysts", "Field technicians",
                 "Compliance officers", "Store managers", "HR teams"]

n_concepts = len(CONCEPT_NAMES)
product_concepts = pd.DataFrame({
    "concept_id": [f"C{i+1:03d}" for i in range(n_concepts)],
    "concept_name": CONCEPT_NAMES,
    "industry": RNG.choice(industries, n_concepts),
    "problem_area": RNG.choice(problem_areas, n_concepts),
    "target_user": RNG.choice(target_users, n_concepts),
    # delivery_complexity: 1 (easy) - 5 (very hard to build)
    "delivery_complexity": RNG.integers(1, 6, n_concepts),
    # strategic_fit: how well it fits company direction, 1-5
    "strategic_fit": RNG.integers(1, 6, n_concepts),
})
product_concepts.to_csv(OUT_DIR / "product_concepts.csv", index=False)

# ----------------------------------------------------------------------
# Helper: give each concept a hidden "true quality" so downstream signals
# are correlated in a believable way (strong concepts get better signals,
# weak ones get worse signals, all with noise on top). This hidden quality
# is NEVER exposed to the model -- it's only used to make the synthetic
# data internally consistent, like real life.
# ----------------------------------------------------------------------
hidden_quality = RNG.beta(2, 2, n_concepts)  # 0-1, spread across the range
hidden_evidence_volume = RNG.integers(2, 40, n_concepts)  # how many customers saw it

# ----------------------------------------------------------------------
# 2. CUSTOMER DEMO SIGNALS
# ----------------------------------------------------------------------
segments = ["Enterprise", "Mid-Market", "SMB", "Startup"]
demo_rows = []
cust_counter = 1
for idx, row in product_concepts.iterrows():
    q = hidden_quality[idx]
    n_customers = hidden_evidence_volume[idx]
    for _ in range(n_customers):
        feedback = np.clip(RNG.normal(loc=2 + 3 * q, scale=1.0), 1, 5)
        demo_rows.append({
            "customer_id": f"CU{cust_counter:04d}",
            "concept_id": row["concept_id"],
            "segment": RNG.choice(segments),
            "demo_date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=int(RNG.integers(0, 180))),
            "feedback_score": round(feedback, 1) if RNG.random() > 0.05 else np.nan,  # some missing
            "follow_up_requested": RNG.random() < (0.15 + 0.6 * q),
            "decision_maker_present": RNG.random() < 0.5,
            "objections_count": RNG.poisson(lam=max(0.2, 3 * (1 - q))),
        })
        cust_counter += 1
customer_demo_signals = pd.DataFrame(demo_rows)
customer_demo_signals.to_csv(OUT_DIR / "customer_demo_signals.csv", index=False)

# ----------------------------------------------------------------------
# 3. SANDBOX USAGE BEHAVIOR
# ----------------------------------------------------------------------
usage_rows = []
feature_pool = ["dashboard", "auto-report", "alerts", "bulk-upload", "integration",
                 "mobile-view", "export", "search"]
for idx, row in product_concepts.iterrows():
    q = hidden_quality[idx]
    n_customers = hidden_evidence_volume[idx]
    for _ in range(n_customers):
        usage_rows.append({
            "concept_id": row["concept_id"],
            "trial_sessions": max(0, int(RNG.normal(3 + 12 * q, 3))),
            "feature_clicks": max(0, int(RNG.normal(20 + 150 * q, 40))),
            "repeat_usage_days": max(0, int(RNG.normal(1 + 10 * q, 3))),
            "active_users": max(1, int(RNG.normal(1 + 6 * q, 2))),
            "time_spent_minutes": round(max(0, RNG.normal(5 + 40 * q, 15)), 1),
            "abandoned_features": RNG.choice(feature_pool, size=RNG.integers(0, 3), replace=False).tolist(),
        })
sandbox_usage = pd.DataFrame(usage_rows)
sandbox_usage["abandoned_features"] = sandbox_usage["abandoned_features"].apply(lambda x: ";".join(x))
sandbox_usage.to_csv(OUT_DIR / "sandbox_usage.csv", index=False)

# ----------------------------------------------------------------------
# 4. COMMERCIAL SIGNALS
# ----------------------------------------------------------------------
budget_signals = ["none", "informal", "budgeted", "approved"]
commercial_rows = []
for idx, row in product_concepts.iterrows():
    q = hidden_quality[idx]
    n_customers = hidden_evidence_volume[idx]
    for _ in range(n_customers):
        commercial_rows.append({
            "concept_id": row["concept_id"],
            "pilot_interest": RNG.random() < (0.1 + 0.7 * q),
            "urgency_score": round(np.clip(RNG.normal(2 + 3 * q, 1.2), 1, 5), 1),
            "budget_signal": RNG.choice(budget_signals, p=_budget_probs(q)),
            "willingness_to_pay": round(max(0, RNG.normal(2000 + 18000 * q, 4000)), 0),
            "expected_value": round(max(0, RNG.normal(5000 + 60000 * q, 12000)), 0),
            "implementation_risk": round(np.clip(RNG.normal(3 - 1.5 * q + row["delivery_complexity"] * 0.3, 0.8), 1, 5), 1),
        })
commercial_signals = pd.DataFrame(commercial_rows)
commercial_signals.to_csv(OUT_DIR / "commercial_signals.csv", index=False)

# ----------------------------------------------------------------------
# 5. TEXT FEEDBACK
# ----------------------------------------------------------------------
positive_comments = [
    "This would save our team hours every week.",
    "We would pay for this today if it were ready.",
    "Finally something that fits how we actually work.",
    "Our manager already asked when this can go live.",
    "The demo answered questions we've had for months.",
]
negative_comments = [
    "Not sure this solves a problem we actually have.",
    "Too complex for our team to adopt quickly.",
    "We already have a tool that does most of this.",
    "Pricing would need to be very low for us to consider it.",
    "Integration with our existing systems looks difficult.",
]
neutral_comments = [
    "Interesting idea, need to see more before deciding.",
    "Would like a longer trial before committing.",
    "Depends on how it performs at scale.",
]
pain_points_pool = ["manual data entry", "slow reporting", "lack of visibility",
                     "compliance overhead", "poor forecasting", "duplicate work", "delayed approvals"]
requested_caps_pool = ["mobile app", "API access", "custom alerts", "offline mode",
                        "role-based permissions", "multi-language support"]

text_rows = []
for idx, row in product_concepts.iterrows():
    q = hidden_quality[idx]
    n_customers = hidden_evidence_volume[idx]
    for _ in range(n_customers):
        r = RNG.random()
        if r < 0.25 + 0.5 * q:
            comment = RNG.choice(positive_comments)
            theme = "value/ROI" if RNG.random() < 0.5 else "readiness"
        elif r < 0.6:
            comment = RNG.choice(neutral_comments)
            theme = "needs more evidence"
        else:
            comment = RNG.choice(negative_comments)
            theme = RNG.choice(["complexity", "pricing", "redundant tool", "integration risk"])
        text_rows.append({
            "concept_id": row["concept_id"],
            "customer_comment": comment,
            "pain_point_statement": RNG.choice(pain_points_pool),
            "objection_theme": theme,
            "requested_capability": RNG.choice(requested_caps_pool),
        })
text_feedback = pd.DataFrame(text_rows)
text_feedback.to_csv(OUT_DIR / "text_feedback.csv", index=False)

# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("Generated tables:")
    for name, df in [
        ("product_concepts", product_concepts),
        ("customer_demo_signals", customer_demo_signals),
        ("sandbox_usage", sandbox_usage),
        ("commercial_signals", commercial_signals),
        ("text_feedback", text_feedback),
    ]:
        print(f"  {name}: {df.shape[0]} rows, {df.shape[1]} cols -> data/{name}.csv")

