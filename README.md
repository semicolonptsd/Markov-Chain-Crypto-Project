# Markov Graph Based Fraud Detection with Cryptographic Audit Trails

A fraud detection system that models user transaction behavior as a **stochastic
path through a Markov chain**, scores how "surprising" each path is relative to
learned normal behavior, and produces a **SHA-256 cryptographic audit trail**
that makes every fraud decision tamper-evident.

## Core Idea

Instead of classifying individual transactions, this project treats a user's
entire transaction history as a **sample path** through a graph of behavioral
states (Grocery, Fuel, Restaurant, OnlineShopping, ForeignMerchant,
LuxuryPurchase, Suspicious, Fraud). Fraud detection becomes a question of
path probability: how likely is this *sequence* of behaviors under a model of
normal customers?

- **Stochastic process**: Markov chain over behavioral states, with `Fraud` as
  an absorbing state.
- **Anomaly score**: average negative log-likelihood per transition
  (length-normalized so longer histories aren't penalized just for being longer).
- **Cryptography**: every transition (source, destination, timestamp,
  transition probability) is hashed with SHA-256; all transition hashes are
  chained into a single path fingerprint. Any later modification to the
  sequence, ordering, timestamps, or probabilities changes the fingerprint.

## Pipeline

```
run_pipeline.py
  ├── generate_data.py     -> synthetic transaction sequences (40 normal, 8 fraud-drift users)
  ├── build_graph.py        -> learns transition matrix from NORMAL users only; builds NetworkX graph
  ├── fraud_scoring.py       -> computes path log-likelihoods and fraud scores for ALL users
  ├── crypto_audit.py         -> SHA-256 transition hashes + path fingerprints, tamper verification
  └── visualize.py             -> graph, heatmap, score distribution, top-N bar chart

tamper_demo.py  -> standalone demo: 3 tamper scenarios, all detected via fingerprint mismatch
```

Run everything:
```bash
python3 run_pipeline.py
python3 tamper_demo.py
```

## Methodology Notes

**Why train on normal users only?** This mirrors a realistic deployment: a
bank trains its baseline behavioral model on known-legitimate historical data,
then scores *new* sequences (which may or may not be fraudulent) against that
baseline. Training on a mix of normal + fraud data dilutes the fraud signal
into the "normal" model.

**Why length-normalize the fraud score?** Raw path log-likelihood
(`sum of log P(transition)`) naturally decreases (more negative) for longer
paths, since you're multiplying more probabilities together. Dividing by the
number of transitions gives an "average surprise per step," which is
comparable across users with different history lengths.

**Why SHA-256 chaining?** Hashing each transition individually provides
per-step tamper detection. Chaining all transition hashes into a single path
fingerprint provides whole-path integrity — reordering, truncating, or
modifying any single transition cascades into a different final fingerprint.

## Results

On the synthetic dataset (40 normal users, 8 fraud-drift users):

| Metric | Normal users | Fraud-drift users |
|---|---|---|
| Mean fraud score | 1.48 | 3.69 |
| Std dev | 0.25 | 2.99 |

5 of the top 6 highest-scoring users (by fraud score) are genuinely
fraud-drift users — including a user whose path makes a direct
`OnlineShopping -> Fraud` jump, which has zero probability under the learned
normal-behavior matrix and produces a fraud score of 11.28 (vs. ~1.5 baseline).

## Tamper Detection Demo

`tamper_demo.py` takes a real audited record and demonstrates that the stored
path fingerprint:
- breaks if two transitions in the path are **reordered**
- breaks if a **timestamp** is altered
- breaks if the path is **truncated** (e.g. to hide a transition into `Fraud`)

In all three cases, the recomputed SHA-256 fingerprint no longer matches the
stored fingerprint, proving the original record cannot be silently altered.

## Files

| File | Description |
|---|---|
| `transactions.json` | Synthetic user transaction sequences with labels and timestamps |
| `states.json` | List of behavioral states |
| `P_normal.npy`, `P_fraud_drift.npy` | Ground-truth generative matrices used to simulate data |
| `P_learned.npy` | Transition matrix learned from normal users (used for scoring) |
| `scored_results.json` | Fraud scores per user |
| `audited_results.json` | Scores + SHA-256 hashes + path fingerprints |
| `*.png` | Visualizations |

## Limitations / Honest Caveats

- The cryptographic layer provides **tamper-evidence for the audit record**,
  not fraud detection itself — it's a complementary integrity guarantee, not
  part of the anomaly-scoring math.
- The transition matrix is first-order Markov (next state depends only on
  current state). Real fraud patterns may have longer-range dependencies.
- Dataset is synthetic; real transaction data would require careful mapping
  of merchant categories to behavioral states.
