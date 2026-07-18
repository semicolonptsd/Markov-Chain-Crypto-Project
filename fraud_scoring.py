"""
Fraud scoring engine: evaluates how "likely" a transaction path is under
the learned Markov transition matrix.

Score = average negative log-likelihood per transition.
Higher score = less probable path = more anomalous.

This is the stochastic-process core of the project: we treat a user's
transaction history as a single sample path of a Markov chain, and ask
"how surprising is this path under our model of normal behavior?"
"""

import json
import numpy as np

with open("states.json") as f:
    STATES = json.load(f)
STATE_IDX = {s: i for i, s in enumerate(STATES)}

P_learned = np.load("P_learned.npy")


def transition_prob(P, src, dst):
    return P[STATE_IDX[src], STATE_IDX[dst]]


def path_log_likelihood(P, sequence):
    """Sum of log probabilities of each transition in the sequence."""
    total_log_prob = 0.0
    transitions = []
    for a, b in zip(sequence[:-1], sequence[1:]):
        p = transition_prob(P, a, b)
        log_p = np.log(p) if p > 0 else -np.inf
        total_log_prob += log_p
        transitions.append({"from": a, "to": b, "prob": float(p), "log_prob": float(log_p)})
    return total_log_prob, transitions


def fraud_score(P, sequence):
    """
    Length-normalized negative log-likelihood (average surprise per step).
    This avoids penalizing longer sequences just for being longer.
    """
    total_log_prob, transitions = path_log_likelihood(P, sequence)
    n_transitions = len(sequence) - 1
    if n_transitions == 0:
        return 0.0, transitions
    avg_neg_log_prob = -total_log_prob / n_transitions
    return float(avg_neg_log_prob), transitions


def score_dataset(dataset, P):
    results = []
    for entry in dataset:
        score, transitions = fraud_score(P, entry["sequence"])
        results.append({
            "user_id": entry["user_id"],
            "label": entry["label"],
            "sequence": entry["sequence"],
            "fraud_score": score,
            "transitions": transitions,
        })
    return results


if __name__ == "__main__":
    with open("transactions.json") as f:
        dataset = json.load(f)

    results = score_dataset(dataset, P_learned)

    # Sort by fraud score descending
    results_sorted = sorted(results, key=lambda r: r["fraud_score"], reverse=True)

    print(f"{'user_id':>10} {'label':>8} {'fraud_score':>12}  path")
    for r in results_sorted[:10]:
        path_str = " -> ".join(r["sequence"])
        print(f"{r['user_id']:>10} {r['label']:>8} {r['fraud_score']:12.4f}  {path_str}")

    print("\n...lowest scores (most 'normal')...")
    for r in results_sorted[-5:]:
        path_str = " -> ".join(r["sequence"])
        print(f"{r['user_id']:>10} {r['label']:>8} {r['fraud_score']:12.4f}  {path_str}")

    # Quick separability check
    normal_scores = [r["fraud_score"] for r in results if r["label"] == "normal"]
    fraud_scores = [r["fraud_score"] for r in results if r["label"] == "fraud"]
    print(f"\nNormal mean score: {np.mean(normal_scores):.4f} (std {np.std(normal_scores):.4f})")
    print(f"Fraud  mean score: {np.mean(fraud_scores):.4f} (std {np.std(fraud_scores):.4f})")

    with open("scored_results.json", "w") as f:
        json.dump(results, f, indent=2)
