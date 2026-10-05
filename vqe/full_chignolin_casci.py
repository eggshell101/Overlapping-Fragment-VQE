#!/usr/bin/env python3
"""
Full-protein 6e/6o CASCI reference for Chignolin.

Protocol:
  xTB-optimized Chignolin PDB
      -> B3LYP/def2-SVP orbitals
      -> same 6e/6o active-space selection used for fragments
      -> CASCI reference

This is NOT a B3LYP-D3BJ energy. The CASCI Hamiltonian is the
ordinary ab-initio electronic Hamiltonian constructed from B3LYP
orbitals. D3BJ is not included in the CASCI Hamiltonian.

Active-space convention:
  closed-shell system with nocc occupied spatial orbitals
  active orbitals = [nocc-3, ..., nocc+2]
  i.e. 3 occupied + 3 virtual = 6 orbitals.
"""

import argparse
import json
import os
import time

import numpy as np
from pyscf import gto, dft, mcscf


def build_mol_from_pdb(pdb_path, basis, charge, multiplicity):
    atoms = []
    with open(pdb_path, "r") as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            # Ignore water/other solvent if present.
            resname = line[17:20].strip().upper()
            if resname in {"HOH", "WAT", "SOL"}:
                continue

            elem = line[76:78].strip()
            if not elem:
                elem = line[12:16].strip()[0]
            elem = elem[0].upper() + elem[1:].lower()

            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue

            atoms.append((elem, (x, y, z)))

    if not atoms:
        raise ValueError(f"No atoms found in PDB: {pdb_path}")

    spin = multiplicity - 1

    mol = gto.M(
        atom=atoms,
        basis=basis,
        charge=charge,
        spin=spin,
        unit="Angstrom",
        verbose=4,
        max_memory=8000,
    )
    return mol, atoms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdb", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--basis", default="def2-svp")
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--multiplicity", type=int, default=1)
    parser.add_argument("--conv-tol", type=float, default=1e-9)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()

    print("=" * 78)
    print("FULL-PROTEIN CASCI REFERENCE — B3LYP/def2-SVP ORBITALS")
    print("=" * 78)
    print(f"PDB:                 {args.pdb}")
    print(f"Basis:               {args.basis}")
    print(f"Charge:              {args.charge}")
    print(f"Multiplicity:        {args.multiplicity}")
    print("Active electrons:    6")
    print("Active orbitals:     6")
    print("Active-space rule:   3 occupied + 3 virtual")
    print("=" * 78)

    print("\n[1/5] Reading PDB...")
    mol, atoms = build_mol_from_pdb(
        args.pdb, args.basis, args.charge, args.multiplicity
    )
    print(f"  atoms = {mol.natm}")

    print("\n[2/5] Building molecular system...")
    print(f"  electrons = {mol.nelectron}")
    print(f"  AO basis functions = {mol.nao_nr()}")

    if args.multiplicity != 1:
        raise ValueError("This reference script currently expects a singlet.")

    print("\n[3/5] Running B3LYP...")
    mf = dft.RKS(mol)
    mf.xc = "B3LYP"
    mf.grids.level = 3
    mf.conv_tol = args.conv_tol
    mf.max_cycle = 200
    mf.kernel()

    if not mf.converged:
        raise RuntimeError("B3LYP did not converge.")

    print(f"  converged = {mf.converged}")
    print(f"  B3LYP energy = {mf.e_tot:.12f} Ha")

    # Closed-shell occupied count.
    nocc = mol.nelectron // 2
    if nocc < 3:
        raise ValueError("Not enough occupied orbitals for the 6e/6o convention.")

    active_start = nocc - 3
    active_stop = nocc + 3
    active_indices = list(range(active_start, active_stop))

    print("\n[4/5] Building full-protein 6e/6o CASCI reference...")
    print(f"  occupied spatial orbitals = {nocc}")
    print(f"  active MO indices = {active_indices}")
    print("  active orbitals = 6")
    print("  active electrons = 6")
    print("  CASCI determinant dimension = C(12,6) = 924")

    # CASCI uses the converged B3LYP orbitals but evaluates the explicit
    # electronic Hamiltonian. This is the same conceptual reference used
    # to validate the fragment VQE calculations.
    mc = mcscf.CASCI(mf, 6, 6)
    mc.ncore = nocc - 3
    mc.max_cycle_macro = 1
    mc.conv_tol = 1e-9
    mc.verbose = 4

    # Fixed-orbital CASCI: do not optimize the orbitals.
    mc.fcisolver.nroots = 1
    mc.fcisolver.conv_tol = 1e-10

    # PySCF 2.14 CASCI.kernel() returns more than three values.
    # We only need the total CASCI energy for the reference.
    casci_result = mc.kernel(mf.mo_coeff)
    e_casci = float(casci_result[0])

    if not mc.converged:
        print("  WARNING: CASCI reported not converged.")

    print("\n[5/5] Diagnostics...")
    print(f"  CASCI energy = {e_casci:.12f} Ha")
    print(f"  B3LYP -> CASCI shift = {(e_casci - mf.e_tot):+.12f} Ha")

    result = {
        "system": "Chignolin full protein",
        "pdb": args.pdb,
        "basis": args.basis,
        "functional_for_orbitals": "B3LYP",
        "dispersion_correction": "none in CASCI Hamiltonian",
        "charge": args.charge,
        "multiplicity": args.multiplicity,
        "atoms": int(mol.natm),
        "electrons": int(mol.nelectron),
        "ao_basis_functions": int(mol.nao_nr()),
        "b3lyp_energy_hartree": float(mf.e_tot),
        "active_electrons": 6,
        "active_orbitals": 6,
        "active_mo_indices_zero_based": active_indices,
        "ncore": int(mc.ncore),
        "casci_energy_hartree": float(e_casci),
        "casci_minus_b3lyp_hartree": float(e_casci - mf.e_tot),
        "casci_converged": bool(mc.converged),
        "runtime_seconds": float(time.time() - t0),
    }

    json_path = os.path.join(args.output_dir, "full_chignolin_casci.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)

    print("\n" + "=" * 78)
    print("RESULT")
    print("=" * 78)
    print(f"B3LYP energy:        {mf.e_tot:.12f} Ha")
    print(f"Full CASCI energy:   {e_casci:.12f} Ha")
    print(f"Active space:        6e/6o")
    print(f"CASCI converged:     {mc.converged}")
    print(f"runtime:             {time.time() - t0:.2f} s")
    print("=" * 78)
    print("\nSaved:")
    print(f"  {json_path}")


if __name__ == "__main__":
    main()
