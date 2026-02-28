import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

def save(fig, name, dpi=200):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"  {name} saved")


# ═══════════════════════════════════════════════════════════════
# 1. PIPELINE OVERVIEW — wider boxes, larger font
# ═══════════════════════════════════════════════════════════════
def make_pipeline():
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis('off')

    steps = [
        (7, 6.2, "Raw CSV  (671,736 rows)", '#e3f2fd', 5, 0.6),
        (7, 5.0, "Stage 1 — Data Cleaning  →  650,002 rows", '#c8e6c9', 7, 0.6),
        (7, 3.8, "Stage 2 — Feature Engineering  →  154,388 users × 59 features", '#fff9c4', 10, 0.6),
        (7, 2.6, "Stage 3 — User Clustering  →  Two-tier segmentation (7 segments: 1 casual + 6 preference-based)", '#f3e5f5', 12, 0.6),
    ]

    for x, y, label, color, w, h in steps:
        rect = FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.1",
                              facecolor=color, edgecolor='#555', linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x, y, label, fontsize=9.5, fontweight='bold', color='#222',
                ha='center', va='center')

    for i in range(3):
        ax.annotate('', xy=(7, steps[i+1][1] + 0.3), xytext=(7, steps[i][1] - 0.3),
                    arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

    branches = [
        (4.5, 1.0, "Task 1.1 — Recommendation Engine\n(four-tier blended architecture)\nHR@10 = 8.60% overall, 18.60% returning", '#e3f2fd'),
        (10, 1.0, "Task 1.2 — Content Forecasting\n(monthly + weekly + genre combo analysis)\nBest MAPE = 4.1% overall (XGBoost weekly)", '#fff3e0'),
    ]
    for x, y, label, color in branches:
        rect = FancyBboxPatch((x - 3, y - 0.5), 6, 1.0, boxstyle="round,pad=0.1",
                              facecolor=color, edgecolor='#555', linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x, y, label, fontsize=8, color='#222', ha='center', va='center', linespacing=1.3)

    ax.annotate('', xy=(4.5, 1.5), xytext=(5.5, 2.0),
                arrowprops=dict(arrowstyle='->', color='#1565c0', lw=1.5))
    ax.annotate('', xy=(10, 1.5), xytext=(9, 2.0),
                arrowprops=dict(arrowstyle='->', color='#e65100', lw=1.5))

    fig.suptitle("Analysis Pipeline Overview", fontsize=14, fontweight='bold',
                 color='#1a1a2e', y=0.98)
    return fig


# ═══════════════════════════════════════════════════════════════
# 2. CLUSTERING TREE — more vertical space
# ═══════════════════════════════════════════════════════════════
def make_clustering_tree():
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis('off')

    def rbox(x, y, w, h, label, color, fontsize=8):
        rect = FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.08",
                              facecolor=color, edgecolor='#555', linewidth=1)
        ax.add_patch(rect)
        ax.text(x, y, label, fontsize=fontsize, color='#222', ha='center', va='center',
                fontweight='bold', linespacing=1.3)

    rbox(6, 5.3, 5, 0.6, "All Users (154,388)", '#e3f2fd', 10)

    rbox(6, 4.2, 7, 0.5, "Tier 1: Deterministic Engagement Split (watch_ratio threshold 0.30)",
         '#f5f5f5', 8)
    ax.annotate('', xy=(6, 4.45), xytext=(6, 5.0),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

    rbox(3, 3.0, 3.8, 0.7, "Casual / Bouncers\n(watch_ratio < 0.30)\n→ Cluster -1", '#ffcdd2', 8)
    rbox(9, 3.0, 3.5, 0.6, "Engaged Users\n(watch_ratio ≥ 0.30)", '#c8e6c9', 8)

    ax.annotate('', xy=(3, 3.35), xytext=(4.5, 3.95),
                arrowprops=dict(arrowstyle='->', color='#c62828', lw=1.5))
    ax.annotate('', xy=(9, 3.3), xytext=(7.5, 3.95),
                arrowprops=dict(arrowstyle='->', color='#2e7d32', lw=1.5))

    rbox(9, 1.9, 5, 0.5, "Tier 2: K-Means on Preference Features", '#fff9c4', 8)
    ax.annotate('', xy=(9, 2.15), xytext=(9, 2.7),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

    colors_cl = ['#bbdefb', '#c8e6c9', '#fff9c4', '#ffccbc', '#e1bee7', '#b2dfdb']
    cluster_x_start = 6.5
    for i in range(6):
        x = cluster_x_start + i * 1.0
        rbox(x, 0.9, 0.8, 0.5, f"C{i}", colors_cl[i], 9)
        ax.annotate('', xy=(x, 1.15), xytext=(x, 1.65),
                    arrowprops=dict(arrowstyle='->', color='#555', lw=1))

    fig.suptitle("Two-Tier User Segmentation", fontsize=13, fontweight='bold',
                 color='#1a1a2e', y=0.98)
    return fig


# ═══════════════════════════════════════════════════════════════
# 3. RECOMMENDATION ARCHITECTURE — bigger boxes, larger fonts
# ═══════════════════════════════════════════════════════════════
def make_rec_flow():
    fig, ax = plt.subplots(figsize=(15, 10))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 10)
    ax.axis('off')

    def rbox(x, y, w, h, label, color, fontsize=8):
        rect = FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.1",
                              facecolor=color, edgecolor='#555', linewidth=1)
        ax.add_patch(rect)
        ax.text(x, y, label, fontsize=fontsize, color='#222', ha='center', va='center',
                linespacing=1.35)

    rbox(7.5, 9.3, 4, 0.6, "User Arrives", '#e3f2fd', 11)

    rbox(7.5, 8.0, 12, 0.8,
         "Collect candidates from all applicable tiers:\n"
         "Tier 1a (ImplicitMF)  |  Tier 1b (User CF)  |  Tier 2 (Content)  |  Tier 3 (Popularity)",
         '#f5f5f5', 8.5)
    ax.annotate('', xy=(7.5, 8.4), xytext=(7.5, 9.0),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

    rbox(7.5, 6.8, 6, 0.55, "Route: CF signal available?", '#fff9c4', 10)
    ax.annotate('', xy=(7.5, 7.07), xytext=(7.5, 7.6),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

    rbox(3, 5.5, 5, 0.8,
         "YES (~5% of test) — CF Path\n"
         "Depth-adaptive weighted blend\n"
         "of T1a + T1b + T2 + T3",
         '#c8e6c9', 8)
    ax.annotate('', xy=(3, 5.9), xytext=(5.5, 6.53),
                arrowprops=dict(arrowstyle='->', color='#2e7d32', lw=1.5))
    ax.text(4.5, 6.6, "YES", fontsize=9, color='#2e7d32', fontweight='bold')

    rbox(11, 5.5, 6, 0.8,
         "NO (~95% of test) — Meta-Ranking Path\n"
         "Two-stage process below",
         '#ffccbc', 8)
    ax.annotate('', xy=(11, 5.9), xytext=(9.5, 6.53),
                arrowprops=dict(arrowstyle='->', color='#e65100', lw=1.5))
    ax.text(10, 6.6, "NO", fontsize=9, color='#e65100', fontweight='bold')

    rbox(11, 3.8, 6.5, 1.1,
         "STAGE 1 — Genre Nomination\n"
         "For each of ~20 genres: collect top-10 from T2+T3\n"
         "Normalised & weighted (T2: 0.6, T3: 0.4)\n"
         "Result: ~200 diverse nominees",
         '#fff3e0', 7.5)
    ax.annotate('', xy=(11, 4.35), xytext=(11, 5.1),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

    rbox(11, 2.0, 6.5, 1.5,
         "STAGE 2 — Meta-Ranking\n"
         "Score each nominee by four signals:\n"
         "  Genre affinity (30%)  |  Within-genre rank (20%)\n"
         "  Tier score (40%)  |  Freshness (10%)\n"
         "Greedy MMR selection (λ=0.08)\n"
         "Cold-start: 88% tier-score + NR slot guarantee",
         '#fce4ec', 7.5)
    ax.annotate('', xy=(11, 2.75), xytext=(11, 3.25),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

    rbox(7.5, 0.5, 5, 0.6, "Output: Top-10 Recommendations", '#e8f5e9', 10)
    ax.annotate('', xy=(6, 0.8), xytext=(3, 5.1),
                arrowprops=dict(arrowstyle='->', color='#2e7d32', lw=1.2, linestyle='--'))
    ax.annotate('', xy=(9, 0.8), xytext=(11, 1.25),
                arrowprops=dict(arrowstyle='->', color='#e65100', lw=1.2, linestyle='--'))

    fig.suptitle("Recommendation Engine — Blended Architecture Flow",
                 fontsize=13, fontweight='bold', color='#1a1a2e', y=0.99)
    return fig


print("Generating analysis diagrams...")
save(make_pipeline(), "pipeline_overview_diagram.png")
save(make_clustering_tree(), "clustering_tree_diagram.png")
save(make_rec_flow(), "rec_architecture_diagram.png")
print("All analysis diagrams generated.\n")
