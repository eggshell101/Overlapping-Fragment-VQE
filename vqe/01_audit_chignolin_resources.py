#!/usr/bin/env python3
"""
01_audit_chignolin_resources.py

Audit the EXISTING Chignolin VQE results in:
    vqe/chignolin/<F1|F2|F3|I12|I23>/*_vqe.json

This script does NOT rerun VQE. It establishes the exact baseline resource
numbers already present in the supplied VQE archive.

Outputs:
    chignolin_existing_resource_audit.csv
    chignolin_existing_resource_audit.json
"""

from pathlib import Path
import csv
import json

HARTREE_TO_KCAL = 627.5094740631

ROOT = Path(__file__).resolve().parent
CHIG = ROOT / "chignolin"
OUT = ROOT / "analysis_output"
OUT.mkdir(exist_ok=True)

ORDER = ["F1", "F2", "F3", "I12", "I23"]
SIGN = {"F1": 1, "F2": 1, "F3": 1, "I12": -1, "I23": -1}

rows = []
for region in ORDER:
    files = sorted((CHIG / region).glob("*_vqe.json"))
    if not files:
        raise FileNotFoundError(f"No VQE JSON found for {region}")
    # Use the first matching result. The supplied archive contains one JSON
    # per region for the def2-SVP production calculation.
    f = files[0]
    with f.open() as fh:
        d = json.load(fh)

    rows.append({
        "region": region,
        "sign": SIGN[region],
        "pdb": d["pdb"],
        "basis": d["basis"],
        "n_atoms": d["n_atoms"],
        "active_electrons": d["active_electrons"],
        "active_orbitals": d["active_orbitals"],
        "n_qubits": d["n_qubits"],
        "n_parameters": d["n_parameters"],
        "layers": d["layers"],
        "vqe_energy_hartree": d["vqe_energy_hartree"],
        "casci_energy_hartree": d["casci_energy_hartree"],
        "vqe_error_kcal_vs_casci": d["vqe_error_kcal_vs_casci"],
        "best_nfev": d["best_nfev"],
        "runtime_seconds": d["runtime_seconds"],
        "optimizer_success": d["best_optimizer_success"],
    })

def signed_sum(key):
    return sum(r["sign"] * r[key] for r in rows)

vqe_rec = signed_sum("vqe_energy_hartree")
casci_rec = signed_sum("casci_energy_hartree")
solver_delta = vqe_rec - casci_rec

summary = {
    "protein": "Chignolin",
    "strategy": "Existing production topology F1+F2+F3-I12-I23",
    "n_primary_fragments": 3,
    "n_intersections": 2,
    "max_fragment_atoms": max(r["n_atoms"] for r in rows),
    "max_qubits": max(r["n_qubits"] for r in rows),
    "sum_qubit_instances": sum(r["n_qubits"] for r in rows),
    "total_vqe_evaluations": sum(r["best_nfev"] for r in rows),
    "total_runtime_seconds": sum(r["runtime_seconds"] for r in rows),
    "vqe_reconstructed_energy_hartree": vqe_rec,
    "casci_reconstructed_energy_hartree": casci_rec,
    "vqe_minus_casci_hartree": solver_delta,
    "vqe_minus_casci_kcal_mol": solver_delta * HARTREE_TO_KCAL,
}

# Save detailed table
csv_path = OUT / "chignolin_existing_resource_audit.csv"
with csv_path.open("w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

json_path = OUT / "chignolin_existing_resource_audit.json"
with json_path.open("w") as fh:
    json.dump({"regions": rows, "summary": summary}, fh, indent=2)

print("\nEXISTING CHIGNOLIN RESOURCE AUDIT")
print("-" * 60)
for k, v in summary.items():
    print(f"{k:35s}: {v}")
print(f"\nWrote:\n  {csv_path}\n  {json_path}")
