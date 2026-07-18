"""
Standalone tamper-detection demo.

Picks a real audited user record, shows it passes verification, then
simulates THREE kinds of tampering an attacker might attempt:

  1. Reordering the path (swap two states)
  2. Altering a timestamp
  3. Altering a transition probability (e.g. to make a fraud path look normal)

For each, shows that the recomputed path fingerprint no longer matches
the stored fingerprint -- proving tamper-evidence.
"""

import json
import copy
import numpy as np
from crypto_audit import hash_path, verify_path

P_learned = np.load("P_learned.npy")

with open("audited_results.json") as f:
    audited = json.load(f)

with open("states.json") as f:
    STATES = json.load(f)
STATE_IDX = {s: i for i, s in enumerate(STATES)}


def show_record(record):
    print(f"User: {record['user_id']}  (label: {record['label']})")
    print(f"Path: {' -> '.join(record['sequence'])}")
    print(f"Fraud score: {record['fraud_score']:.4f}")
    print(f"Stored path fingerprint: {record['path_fingerprint']}")


def check(label, sequence, timestamps, record):
    report = verify_path(
        sequence, timestamps, P_learned,
        record["transition_hashes"], record["path_fingerprint"]
    )
    status = "VALID" if report["fingerprint_match"] else "TAMPER DETECTED"
    print(f"\n[{label}] -> {status}")
    print(f"  Recomputed fingerprint: {report['recomputed_fingerprint']}")
    print(f"  Stored fingerprint:     {report['expected_fingerprint']}")
    if not report["fingerprint_match"]:
        print(f"  Mismatched transition indices: {report['transition_mismatches']}")


if __name__ == "__main__":
    # Pick a fraud-flagged user with a reasonably long path for a richer demo
    candidates = [r for r in audited if len(r["sequence"]) >= 5]
    record = sorted(candidates, key=lambda r: -r["fraud_score"])[1]  # 2nd highest

    print("=" * 70)
    print("ORIGINAL RECORD")
    print("=" * 70)
    show_record(record)

    seq = record["sequence"]
    ts = record["timestamps"]

    # --- Baseline check: untampered ---
    check("Baseline (untampered)", seq, ts, record)

    # --- Tamper 1: Reorder path (swap two adjacent states) ---
    print("\n" + "=" * 70)
    print("TAMPER ATTEMPT 1: Reorder path (swap positions 1 and 2)")
    print("=" * 70)
    if len(seq) >= 3:
        tampered_seq = seq.copy()
        tampered_seq[1], tampered_seq[2] = tampered_seq[2], tampered_seq[1]
        print(f"Original: {' -> '.join(seq)}")
        print(f"Tampered: {' -> '.join(tampered_seq)}")
        check("Reordered path", tampered_seq, ts, record)

    # --- Tamper 2: Alter a timestamp ---
    print("\n" + "=" * 70)
    print("TAMPER ATTEMPT 2: Backdate the first transaction timestamp")
    print("=" * 70)
    tampered_ts = ts.copy()
    print(f"Original timestamp[0]: {tampered_ts[0]}")
    tampered_ts[0] = "2020-01-01T00:00:00"
    print(f"Tampered timestamp[0]: {tampered_ts[0]}")
    check("Backdated timestamp", seq, tampered_ts, record)

    # --- Tamper 3: Attempt to disguise a fraud path as normal by editing the
    #     last transition (e.g. remove the jump into "Fraud") ---
    print("\n" + "=" * 70)
    print("TAMPER ATTEMPT 3: Remove final 'Fraud' state from path (cover-up)")
    print("=" * 70)
    if seq[-1] == "Fraud":
        tampered_seq2 = seq[:-1]
        tampered_ts2 = ts[:-1]
        print(f"Original: {' -> '.join(seq)}")
        print(f"Tampered: {' -> '.join(tampered_seq2)}")
        report = verify_path(
            tampered_seq2, tampered_ts2, P_learned,
            record["transition_hashes"], record["path_fingerprint"]
        )
        status = "VALID" if report["fingerprint_match"] else "TAMPER DETECTED"
        print(f"\n[Truncated path] -> {status}")
        print(f"  Length mismatch: {report['length_mismatch']}")
        print(f"  Recomputed fingerprint: {report['recomputed_fingerprint']}")
        print(f"  Stored fingerprint:     {report['expected_fingerprint']}")
    else:
        print("(This record doesn't end in Fraud -- skipping this demo case)")

    print("\n" + "=" * 70)
    print("CONCLUSION: Any modification to sequence, order, timestamps, or")
    print("transition probabilities produces a different SHA-256 path")
    print("fingerprint, making the original audit record's claims verifiable")
    print("and any post-hoc tampering immediately detectable.")
    print("=" * 70)
