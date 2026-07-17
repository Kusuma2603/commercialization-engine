"""
visuals.py
----------
Generates the visuals required by the brief:
  1. Readiness/signal strength ranking (bar chart)
  2. Feature importance (what drives the model)
  3. Cluster behavior (scatter, demand vs revenue, colored by cluster)
  4. Outcome distribution (how many concepts land in each bucket)
  5. Decision funnel (how concepts narrow from "possibility" to outcome)
All saved as PNGs to outputs/ for use in the PPT and the dashboard.
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
OUT_DIR = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)

OUTCOME_COLORS = {
    "Archive": "#B0B0B0",
    "Incubate": "#F4B942",
    "Customer Pilot": "#4C9AFF",
    "MVP Build": "#36B37E",
    "Reusable Asset": "#6554C0",
}
OUTCOME_ORDER = ["Archive", "Incubate", "Customer Pilot", "MVP Build", "Reusable Asset"]


def load():
    return pd.read_csv(DATA_DIR / "concept_scores_explained.csv")


def chart_readiness_ranking(df):
    df = df.sort_values("readiness_score")
    colors = [OUTCOME_COLORS[o] for o in df["recommended_outcome"]]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(df["concept_name"], df["readiness_score"], color=colors)
    for i, (score, conf) in enumerate(zip(df["readiness_score"], df["final_confidence"])):
        ax.text(score + 1, i, f"{score:.0f} (conf {conf:.0%})", va="center", fontsize=8)
    ax.set_xlabel("Readiness Score (0-100)")
    ax.set_title("Commercialization Readiness Ranking")
    ax.set_xlim(0, 110)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in OUTCOME_COLORS.values()]
    ax.legend(handles, OUTCOME_COLORS.keys(), loc="lower right", fontsize=8, title="Recommended Outcome")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_readiness_ranking.png", dpi=150)
    plt.close(fig)


def chart_feature_importance():
    imp = pd.read_csv(DATA_DIR / "feature_importance.csv", index_col=0).squeeze("columns")
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp.index, imp.values, color="#4C9AFF")
    ax.set_xlabel("Relative importance (model-derived)")
    ax.set_title("What Drives the Readiness Score (Feature Importance)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_feature_importance.png", dpi=150)
    plt.close(fig)


def chart_cluster_scatter(df):
    fig, ax = plt.subplots(figsize=(8, 6))
    for label, group in df.groupby("cluster_label"):
        ax.scatter(group["demand_intensity"], group["revenue_potential"],
                   s=120, label=label, alpha=0.8, edgecolor="white")
    for _, row in df.iterrows():
        ax.annotate(row["concept_id"], (row["demand_intensity"], row["revenue_potential"]),
                    fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("Demand Intensity")
    ax.set_ylabel("Revenue Potential")
    ax.set_title("Behavioral Clusters: Demand vs Revenue Potential")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_cluster_scatter.png", dpi=150)
    plt.close(fig)


def chart_outcome_distribution(df):
    counts = df["recommended_outcome"].value_counts().reindex(OUTCOME_ORDER, fill_value=0)
    fig, ax = plt.subplots(figsize=(7, 7))
    colors = [OUTCOME_COLORS[o] for o in counts.index]
    wedges, texts, autotexts = ax.pie(
        counts.values, labels=counts.index, autopct=lambda p: f"{p:.0f}%\n({int(round(p*sum(counts)/100))})",
        colors=colors, startangle=90, wedgeprops={"edgecolor": "white", "linewidth": 1.5}
    )
    ax.set_title("Portfolio Outcome Distribution")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "04_outcome_distribution.png", dpi=150)
    plt.close(fig)


def chart_decision_funnel(df):
    stages = [
        ("All concepts (possibility)", len(df)),
        ("Archived", (df["recommended_outcome"] == "Archive").sum()),
        ("Incubate (needs more evidence)", (df["recommended_outcome"] == "Incubate").sum()),
        ("Customer Pilot", (df["recommended_outcome"] == "Customer Pilot").sum()),
        ("MVP Build", (df["recommended_outcome"] == "MVP Build").sum()),
        ("Reusable Asset", (df["recommended_outcome"] == "Reusable Asset").sum()),
    ]
    labels = [s[0] for s in stages]
    values = [s[1] for s in stages]
    fig, ax = plt.subplots(figsize=(9, 5))
    bar_colors = ["#333333"] + [OUTCOME_COLORS[l.split(" (")[0]] if l.split(" (")[0] in OUTCOME_COLORS else "#888"
                                  for l in labels[1:]]
    ax.bar(labels, values, color=bar_colors)
    for i, v in enumerate(values):
        ax.text(i, v + 0.2, str(v), ha="center", fontsize=9)
    ax.set_ylabel("Number of concepts")
    ax.set_title("Portfolio Narrowing: From Possibility to Decision")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "05_decision_funnel.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df = load()
    chart_readiness_ranking(df)
    chart_feature_importance()
    chart_cluster_scatter(df)
    chart_outcome_distribution(df)
    chart_decision_funnel(df)
    print("Saved 5 charts to outputs/:")
    for f in sorted(OUT_DIR.glob("*.png")):
        print(" -", f.name)
