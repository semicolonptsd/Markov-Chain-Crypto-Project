"""
Build an empirical Markov transition matrix from transaction sequences,
and construct a weighted directed graph using NetworkX.
"""

import json
import numpy as np
import networkx as nx

with open("states.json") as f:
    STATES = json.load(f)
STATE_IDX = {s: i for i, s in enumerate(STATES)}
N = len(STATES)


def build_transition_matrix(dataset, only_label=None, laplace_smoothing=1e-3):
    """
    Estimate transition matrix from observed sequences via counting.
    Laplace smoothing avoids zero-probability transitions (so log-prob
    never hits -inf for unseen-but-possible transitions), except for
    the Fraud absorbing row which we force manually.
    """
    counts = np.zeros((N, N))

    for entry in dataset:
        if only_label is not None and entry["label"] != only_label:
            continue
        seq = entry["sequence"]
        for a, b in zip(seq[:-1], seq[1:]):
            counts[STATE_IDX[a], STATE_IDX[b]] += 1

    # Laplace smoothing
    counts += laplace_smoothing

    # Force Fraud to be absorbing regardless of data noise
    fraud_idx = STATE_IDX["Fraud"]
    counts[fraud_idx, :] = 0
    counts[fraud_idx, fraud_idx] = 1.0

    P = counts / counts.sum(axis=1, keepdims=True)
    return P


def build_graph(P, threshold=0.01):
    """Construct a directed weighted graph; edges below threshold are omitted."""
    G = nx.DiGraph()
    for s in STATES:
        G.add_node(s)
    for i, src in enumerate(STATES):
        for j, dst in enumerate(STATES):
            w = P[i, j]
            if w >= threshold:
                G.add_edge(src, dst, weight=w)
    return G


if __name__ == "__main__":
    with open("transactions.json") as f:
        dataset = json.load(f)

    # Build the "production" transition matrix from NORMAL historical data only.
    # This represents the bank's baseline model of legitimate customer behavior.
    # Fraudulent sequences are held out -- they're the "new" sequences we'll
    # score against this baseline (realistic anomaly-detection setup).
    P_learned = build_transition_matrix(dataset, only_label="normal")
    np.save("P_learned.npy", P_learned)

    print("Learned transition matrix (rows sum to 1):")
    for i, s in enumerate(STATES):
        print(f"{s:>16}: " + " ".join(f"{p:.3f}" for p in P_learned[i]))

    G = build_graph(P_learned)
    print(f"\nGraph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
