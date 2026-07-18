"""
Cryptographic audit trail for fraud-scored transaction paths.

For each transition (source state, destination state, timestamp, transition
probability), we compute a SHA-256 hash. All transition hashes for a path are
concatenated (in order) and hashed again to produce a single "path fingerprint".

Any change to the sequence, timestamps, probabilities, or order will change
the path fingerprint -- this is the tamper-evidence mechanism.
"""

import hashlib
import json
import numpy as np

with open("states.json") as f:
    STATES = json.load(f)
STATE_IDX = {s: i for i, s in enumerate(STATES)}

P_learned = np.load("P_learned.npy")


def hash_transition(src, dst, timestamp, prob):
    """
    Hash a single transition. We round the probability to a fixed precision
    so that floating point noise doesn't cause spurious hash mismatches,
    while still being sensitive to genuinely different probabilities.
    """
    payload = {
        "src": src,
        "dst": dst,
        "timestamp": timestamp,
        "prob": round(float(prob), 8),
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def hash_path(sequence, timestamps, P):
    """
    Compute per-transition hashes and a final path fingerprint.

    Returns:
        transition_hashes: list of hex digests, one per transition
        path_fingerprint: hex digest of the concatenation of all transition hashes
    """
    transition_hashes = []
    for i, (a, b) in enumerate(zip(sequence[:-1], sequence[1:])):
        prob = P[STATE_IDX[a], STATE_IDX[b]]
        ts = timestamps[i]  # timestamp associated with the transition's source step
        h = hash_transition(a, b, ts, prob)
        transition_hashes.append(h)

    concatenated = "".join(transition_hashes).encode("utf-8")
    path_fingerprint = hashlib.sha256(concatenated).hexdigest()

    return transition_hashes, path_fingerprint


def verify_path(sequence, timestamps, P, expected_transition_hashes, expected_fingerprint):
    """
    Recompute hashes from (possibly tampered) data and compare against
    a previously stored audit record. Returns a report dict.
    """
    transition_hashes, path_fingerprint = hash_path(sequence, timestamps, P)

    mismatches = []
    for i, (computed, expected) in enumerate(zip(transition_hashes, expected_transition_hashes)):
        if computed != expected:
            mismatches.append(i)

    length_mismatch = len(transition_hashes) != len(expected_transition_hashes)
    fingerprint_match = path_fingerprint == expected_fingerprint

    return {
        "fingerprint_match": fingerprint_match,
        "length_mismatch": length_mismatch,
        "transition_mismatches": mismatches,
        "recomputed_fingerprint": path_fingerprint,
        "expected_fingerprint": expected_fingerprint,
    }


def build_audit_records(scored_results, dataset_lookup, P):
    """Attach cryptographic audit info to each scored result."""
    audited = []
    for r in scored_results:
        entry = dataset_lookup[r["user_id"]]
        seq = entry["sequence"]
        ts = entry["timestamps"]
        transition_hashes, path_fingerprint = hash_path(seq, ts, P)

        audited.append({
            **r,
            "timestamps": ts,
            "transition_hashes": transition_hashes,
            "path_fingerprint": path_fingerprint,
        })
    return audited


if __name__ == "__main__":
    with open("transactions.json") as f:
        dataset = json.load(f)
    with open("scored_results.json") as f:
        scored_results = json.load(f)

    dataset_lookup = {d["user_id"]: d for d in dataset}

    audited = build_audit_records(scored_results, dataset_lookup, P_learned)

    with open("audited_results.json", "w") as f:
        json.dump(audited, f, indent=2)

    # --- Demo: integrity check on a clean record ---
    sample = audited[0]
    print(f"Sample user: {sample['user_id']} ({sample['label']})")
    print(f"Path: {' -> '.join(sample['sequence'])}")
    print(f"Path fingerprint: {sample['path_fingerprint']}")
    print(f"Number of transition hashes: {len(sample['transition_hashes'])}")

    report = verify_path(
        sample["sequence"], sample["timestamps"], P_learned,
        sample["transition_hashes"], sample["path_fingerprint"]
    )
    print(f"\nVerification (untampered): fingerprint_match = {report['fingerprint_match']}")

    # --- Demo: tamper detection ---
    print("\n--- TAMPER DEMO ---")
    tampered_sequence = sample["sequence"].copy()
    print(f"Original transition 0: {tampered_sequence[0]} -> {tampered_sequence[1]}")
    # Swap one transition's destination to something else (alter the path)
    original_dst = tampered_sequence[1]
    for alt in STATES:
        if alt != tampered_sequence[0] and alt != original_dst:
            tampered_sequence[1] = alt
            break
    print(f"Tampered transition 0: {tampered_sequence[0]} -> {tampered_sequence[1]}")

    tampered_report = verify_path(
        tampered_sequence, sample["timestamps"], P_learned,
        sample["transition_hashes"], sample["path_fingerprint"]
    )
    print(f"\nVerification (tampered): fingerprint_match = {tampered_report['fingerprint_match']}")
    print(f"Mismatched transition indices: {tampered_report['transition_mismatches']}")
    print(f"Recomputed fingerprint: {tampered_report['recomputed_fingerprint']}")
    print(f"Expected fingerprint:   {tampered_report['expected_fingerprint']}")
