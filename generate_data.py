"""
Generate synthetic transaction sequences for Markov-based fraud detection.

States represent behavioral categories. We define a "ground truth" transition
matrix for NORMAL behavior, and a separate drift pattern for FRAUDULENT
behavior that pushes users toward Suspicious -> Fraud (absorbing).
"""

import numpy as np
import pandas as pd
import json
from datetime import datetime, timedelta

np.random.seed(42)

STATES = [
    "Grocery",
    "Fuel",
    "Restaurant",
    "OnlineShopping",
    "ForeignMerchant",
    "LuxuryPurchase",
    "Suspicious",
    "Fraud",
]
STATE_IDX = {s: i for i, s in enumerate(STATES)}
N = len(STATES)

# ---------------------------------------------------------------------------
# 1. Ground-truth NORMAL transition matrix
#    Rows = from-state, Cols = to-state. Rows sum to 1.
#    "Fraud" is absorbing (self-loop probability 1).
# ---------------------------------------------------------------------------
P_normal = np.array([
    # Groc  Fuel  Rest  Online Foreign Lux  Susp  Fraud
    [0.45, 0.25, 0.15, 0.10,  0.02,   0.02, 0.01, 0.00],  # Grocery
    [0.30, 0.35, 0.15, 0.10,  0.05,   0.03, 0.02, 0.00],  # Fuel
    [0.25, 0.20, 0.35, 0.10,  0.05,   0.03, 0.02, 0.00],  # Restaurant
    [0.20, 0.10, 0.10, 0.45,  0.05,   0.08, 0.02, 0.00],  # OnlineShopping
    [0.10, 0.05, 0.05, 0.15,  0.45,   0.10, 0.10, 0.00],  # ForeignMerchant
    [0.10, 0.05, 0.10, 0.20,  0.10,   0.40, 0.05, 0.00],  # LuxuryPurchase
    [0.10, 0.05, 0.05, 0.10,  0.15,   0.10, 0.35, 0.10],  # Suspicious
    [0.00, 0.00, 0.00, 0.00,  0.00,   0.00, 0.00, 1.00],  # Fraud (absorbing)
])

# sanity check rows sum to 1
assert np.allclose(P_normal.sum(axis=1), 1.0), "Normal matrix rows must sum to 1"

# ---------------------------------------------------------------------------
# 2. FRAUD-DRIFT transition matrix
#    Same states, but heavily biased toward ForeignMerchant -> Suspicious -> Fraud
# ---------------------------------------------------------------------------
P_fraud_drift = np.array([
    # Groc  Fuel  Rest  Online Foreign Lux  Susp  Fraud
    [0.20, 0.10, 0.10, 0.15,  0.20,   0.10, 0.10, 0.05],  # Grocery
    [0.15, 0.15, 0.10, 0.10,  0.25,   0.10, 0.10, 0.05],  # Fuel
    [0.10, 0.10, 0.15, 0.10,  0.25,   0.10, 0.15, 0.05],  # Restaurant
    [0.05, 0.05, 0.05, 0.20,  0.30,   0.15, 0.15, 0.05],  # OnlineShopping
    [0.02, 0.02, 0.02, 0.06,  0.30,   0.18, 0.30, 0.10],  # ForeignMerchant
    [0.02, 0.02, 0.02, 0.10,  0.24,   0.20, 0.30, 0.10],  # LuxuryPurchase
    [0.01, 0.01, 0.01, 0.02,  0.15,   0.10, 0.30, 0.40],  # Suspicious
    [0.00, 0.00, 0.00, 0.00,  0.00,   0.00, 0.00, 1.00],  # Fraud (absorbing)
])

assert np.allclose(P_fraud_drift.sum(axis=1), 1.0), "Fraud matrix rows must sum to 1"


def generate_sequence(P, start_state="Grocery", max_len=15, stop_at_fraud=True):
    """Generate a single transaction sequence by walking the Markov chain."""
    seq = [start_state]
    current = STATE_IDX[start_state]
    for _ in range(max_len - 1):
        probs = P[current]
        next_idx = np.random.choice(N, p=probs)
        seq.append(STATES[next_idx])
        current = next_idx
        if stop_at_fraud and STATES[current] == "Fraud":
            break
    return seq


def build_dataset(n_normal_users=40, n_fraud_users=8, out_path="transactions.json"):
    dataset = []
    base_time = datetime(2025, 1, 1, 9, 0, 0)

    user_id = 0

    # Normal users: walk under P_normal, length 8-15
    for _ in range(n_normal_users):
        user_id += 1
        length = np.random.randint(8, 16)
        start = np.random.choice(["Grocery", "Fuel", "Restaurant", "OnlineShopping"])
        seq = generate_sequence(P_normal, start_state=start, max_len=length, stop_at_fraud=True)
        ts = base_time + timedelta(days=user_id)
        dataset.append({
            "user_id": f"user_{user_id:03d}",
            "label": "normal",
            "sequence": seq,
            "timestamps": [(ts + timedelta(hours=2 * i)).isoformat() for i in range(len(seq))],
        })

    # Fraudulent users: walk under P_fraud_drift, designed to drift to Fraud
    for _ in range(n_fraud_users):
        user_id += 1
        length = np.random.randint(6, 14)
        start = np.random.choice(["OnlineShopping", "ForeignMerchant", "LuxuryPurchase"])
        seq = generate_sequence(P_fraud_drift, start_state=start, max_len=length, stop_at_fraud=True)
        ts = base_time + timedelta(days=user_id)
        dataset.append({
            "user_id": f"user_{user_id:03d}",
            "label": "fraud",
            "sequence": seq,
            "timestamps": [(ts + timedelta(hours=2 * i)).isoformat() for i in range(len(seq))],
        })

    with open(out_path, "w") as f:
        json.dump(dataset, f, indent=2)

    return dataset


if __name__ == "__main__":
    data = build_dataset()
    print(f"Generated {len(data)} user sequences -> transactions.json")
    for d in data[:3]:
        print(d["user_id"], d["label"], "->", " -> ".join(d["sequence"]))
    print("...")
    for d in data[-3:]:
        print(d["user_id"], d["label"], "->", " -> ".join(d["sequence"]))

    # Save ground truth matrices too (used for visualization comparisons)
    np.save("P_normal.npy", P_normal)
    np.save("P_fraud_drift.npy", P_fraud_drift)
    with open("states.json", "w") as f:
        json.dump(STATES, f)
