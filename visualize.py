"""
Generate visualizations:
1. Weighted directed graph of the Markov chain (NetworkX)
2. Heatmap of the transition probability matrix
3. Fraud score distribution (normal vs fraud)
4. Bar chart of top-N highest fraud scores
"""

import json
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns

with open("states.json") as f:
    STATES = json.load(f)

P_learned = np.load("P_learned.npy")

with open("audited_results.json") as f:
    audited = json.load(f)


# ---------------------------------------------------------------------------
# 1. Markov chain graph
# ---------------------------------------------------------------------------
def plot_graph(P, threshold=0.05, out_path="graph_markov_chain.png"):
    G = nx.DiGraph()
    for s in STATES:
        G.add_node(s)
    for i, src in enumerate(STATES):
        for j, dst in enumerate(STATES):
            w = P[i, j]
            if w >= threshold:
                G.add_edge(src, dst, weight=w)

    # Fixed circular layout in a sensible order: normal flow states first,
    # risky states pulled toward the bottom-right near Fraud.
    order = ["Grocery", "Fuel", "Restaurant", "OnlineShopping",
             "LuxuryPurchase", "ForeignMerchant", "Suspicious", "Fraud"]
    pos = nx.circular_layout(order)

    fig, ax = plt.subplots(figsize=(10, 10))

    node_colors = []
    for n in order:
        if n == "Fraud":
            node_colors.append("#d62728")
        elif n == "Suspicious":
            node_colors.append("#ff9896")
        elif n == "ForeignMerchant":
            node_colors.append("#ffbb78")
        else:
            node_colors.append("#aec7e8")

    nx.draw_networkx_nodes(G, pos, nodelist=order, node_color=node_colors,
                            node_size=2800, edgecolors="black", linewidths=1.5, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight="bold", ax=ax)

    # Separate self-loops from regular edges
    self_loops = [(u, v) for u, v in G.edges() if u == v]
    regular_edges = [(u, v) for u, v in G.edges() if u != v]

    # Draw regular edges, width scaled by probability
    for u, v in regular_edges:
        w = G[u][v]["weight"]
        nx.draw_networkx_edges(
            G, pos, edgelist=[(u, v)], width=w * 10, alpha=0.45,
            edge_color="gray", arrowstyle="-|>", arrowsize=18,
            connectionstyle="arc3,rad=0.15", ax=ax
        )

    # Edge labels only for strong (>= 0.12) regular transitions to reduce clutter
    edge_labels = {(u, v): f"{G[u][v]['weight']:.2f}" for u, v in regular_edges
                    if G[u][v]["weight"] >= 0.12}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8,
                                  label_pos=0.25, ax=ax,
                                  bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))

    # Self-loop probabilities shown as small text near each node instead of loop arrows
    label_offsets = {
        "Restaurant": (0, 1.35),
        "Fuel": (1.3, 1.15),
        "Grocery": (1.35, 0),
        "Suspicious": (0, -1.35),
        "ForeignMerchant": (-1.3, -1.15),
        "LuxuryPurchase": (-1.4, 0),
        "OnlineShopping": (-1.3, 1.15),
        "Fraud": (1.35, -1.0),
    }
    for u, v in self_loops:
        w = G[u][v]["weight"]
        ox, oy = label_offsets.get(u, (pos[u][0] * 1.25, pos[u][1] * 1.25))
        ax.text(ox, oy, f"self: {w:.2f}", fontsize=8,
                ha="center", va="center", style="italic", color="dimgray")

    ax.set_title("Markov Behavioral State Graph\n"
                  "(edge width = transition probability, threshold=0.05, "
                  "labels shown for p>=0.12)", fontsize=12)
    ax.axis("off")
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.6, 1.6)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# 2. Transition probability heatmap
# ---------------------------------------------------------------------------
def plot_heatmap(P, out_path="heatmap_transition_matrix.png"):
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(P, annot=True, fmt=".2f", cmap="viridis",
                xticklabels=STATES, yticklabels=STATES, ax=ax,
                cbar_kws={"label": "Transition Probability"})
    ax.set_title("Learned Transition Probability Matrix\n(trained on NORMAL user sequences only)")
    ax.set_xlabel("To State")
    ax.set_ylabel("From State")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# 3. Fraud score distribution
# ---------------------------------------------------------------------------
def plot_score_distribution(audited, out_path="fraud_score_distribution.png"):
    normal_scores = [r["fraud_score"] for r in audited if r["label"] == "normal"]
    fraud_scores = [r["fraud_score"] for r in audited if r["label"] == "fraud"]

    fig, ax = plt.subplots(figsize=(9, 6))
    bins = np.linspace(0, max(max(normal_scores), max(fraud_scores)) + 0.5, 25)
    ax.hist(normal_scores, bins=bins, alpha=0.6, label="Normal users", color="#2ca02c")
    ax.hist(fraud_scores, bins=bins, alpha=0.6, label="Fraud-drift users", color="#d62728")
    ax.axvline(np.mean(normal_scores), color="#2ca02c", linestyle="--",
               label=f"Normal mean = {np.mean(normal_scores):.2f}")
    ax.axvline(np.mean(fraud_scores), color="#d62728", linestyle="--",
               label=f"Fraud mean = {np.mean(fraud_scores):.2f}")
    ax.set_xlabel("Fraud Score (avg negative log-likelihood per transition)")
    ax.set_ylabel("Number of users")
    ax.set_title("Fraud Score Distribution: Normal vs Fraud-Drift Users")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# 4. Top-N fraud score bar chart
# ---------------------------------------------------------------------------
def plot_top_scores(audited, n=15, out_path="top_fraud_scores.png"):
    sorted_results = sorted(audited, key=lambda r: r["fraud_score"], reverse=True)[:n]
    labels = [r["user_id"] for r in sorted_results]
    scores = [r["fraud_score"] for r in sorted_results]
    colors = ["#d62728" if r["label"] == "fraud" else "#2ca02c" for r in sorted_results]

    fig, ax = plt.subplots(figsize=(10, 7))
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, scores, color=colors, edgecolor="black")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Fraud Score")
    ax.set_title(f"Top {n} Highest Fraud Scores\n(green = actually normal, red = actually fraud-drift)")

    from matplotlib.patches import Patch
    legend_elems = [Patch(facecolor="#2ca02c", label="Normal"),
                    Patch(facecolor="#d62728", label="Fraud-drift")]
    ax.legend(handles=legend_elems)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    plot_graph(P_learned)
    plot_heatmap(P_learned)
    plot_score_distribution(audited)
    plot_top_scores(audited)
