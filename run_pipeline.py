"""
End-to-end pipeline runner.

Run this single script to regenerate everything from scratch:
  1. Generate synthetic transaction data
  2. Build Markov transition matrix (from normal users only)
  3. Score all sequences for fraud likelihood
  4. Generate cryptographic audit trail (SHA-256 hashes + path fingerprints)
  5. Verify integrity + demonstrate tamper detection
  6. Generate all visualizations

Usage:
    python3 run_pipeline.py
"""

import subprocess
import sys


STEPS = [
    ("Generating synthetic transaction data", "generate_data.py"),
    ("Building Markov transition matrix + graph", "build_graph.py"),
    ("Scoring sequences for fraud likelihood", "fraud_scoring.py"),
    ("Building cryptographic audit trail", "crypto_audit.py"),
    ("Generating visualizations", "visualize.py"),
]


def run_step(description, script):
    print(f"\n{'=' * 70}")
    print(f"STEP: {description}")
    print('=' * 70)
    result = subprocess.run([sys.executable, script], capture_output=False)
    if result.returncode != 0:
        print(f"FAILED at step: {description}")
        sys.exit(1)


if __name__ == "__main__":
    for description, script in STEPS:
        run_step(description, script)

    print(f"\n{'=' * 70}")
    print("PIPELINE COMPLETE")
    print('=' * 70)
    print("""
Outputs generated:
  - transactions.json           : synthetic user transaction sequences
  - P_learned.npy                : learned transition matrix (normal users)
  - scored_results.json          : fraud scores per user
  - audited_results.json         : scores + SHA-256 hashes + path fingerprints
  - graph_markov_chain.png        : Markov chain graph
  - heatmap_transition_matrix.png : transition probability heatmap
  - fraud_score_distribution.png  : score distributions (normal vs fraud)
  - top_fraud_scores.png           : top-N highest scoring users

Run 'python3 tamper_demo.py' to see the cryptographic tamper-detection demo.
""")
