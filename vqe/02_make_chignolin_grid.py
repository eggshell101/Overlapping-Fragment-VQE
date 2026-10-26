#!/usr/bin/env python3
"""
02_make_chignolin_grid.py

Create the fragmentation-topology manifest for the Chignolin convergence study.

This script ONLY defines the mathematical residue windows. It deliberately
does not fabricate capped/optimized PDBs. The supplied VQE ZIP contains the
VQE engine and the already-prepared F1/F2/F3/I12/I23 structures, but it does
not contain the original fragment-generation/capping workflow needed to
construct new quantum-ready fragment PDBs.

Protein:
    Chignolin, 10 residues

Candidate maximum fragment lengths:
    3, 4, 5, 6, 7, 8 residues

Candidate overlaps:
    0, 1, 2 residues, subject to O < L

For each (L,O):
    stride = L - O
    windows are generated until residue 10 is covered.

The resulting CSV is the authoritative list of topologies to be generated.
"""

from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis_output"
OUT.mkdir(exist_ok=True)

N_RES = 10
L_VALUES = [3, 4, 5, 6, 7, 8]
O_VALUES = [0, 1, 2]

rows = []
sid = 0

def make_windows(L, O, n=N_RES):
    stride = L - O
    starts = list(range(1, n - L + 2, stride))
    # Ensure the C terminus is covered. If the regular stride leaves a gap,
    # add a final window ending at n.
    final_start = n - L + 1
    if starts[-1] != final_start:
        starts.append(final_start)
    starts = sorted(set(starts))

    windows = [(s, s + L - 1) for s in starts]

    # Remove any redundant window that is identical to the previous one.
    cleaned = []
    for w in windows:
        if not cleaned or w != cleaned[-1]:
            cleaned.append(w)
    return cleaned

for L in L_VALUES:
    for O in O_VALUES:
        if O >= L:
            continue

        windows = make_windows(L, O)

        # Intersections are pairwise intersections of adjacent primary
        # windows. Empty intersections are omitted.
        intersections = []
        for i in range(len(windows) - 1):
            a1, a2 = windows[i]
            b1, b2 = windows[i + 1]
            lo, hi = max(a1, b1), min(a2, b2)
            if lo <= hi:
                intersections.append((lo, hi))

        sid += 1
        rows.append({
            "strategy_id": f"S{sid:02d}",
            "fragment_length": L,
            "overlap": O,
            "stride": L - O,
            "n_fragments": len(windows),
            "n_intersections": len(intersections),
            "fragment_ranges": ";".join(f"{a}-{b}" for a, b in windows),
            "intersection_ranges": ";".join(f"{a}-{b}" for a, b in intersections),
        })

path = OUT / "chignolin_fragmentation_grid.csv"
with path.open("w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote {len(rows)} candidate strategies to:")
print(path)
print()
for r in rows:
    print(
        f"{r['strategy_id']}: "
        f"L={r['fragment_length']}, O={r['overlap']}, "
        f"F={r['n_fragments']}, I={r['n_intersections']} | "
        f"F: {r['fragment_ranges']} | "
        f"I: {r['intersection_ranges']}"
    )
