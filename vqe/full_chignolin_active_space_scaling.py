#!/usr/bin/env python3

"""
FULL-PROTEIN CHIGNOLIN ACTIVE-SPACE SCALING STUDY

Existing 6e/6o result is NOT recomputed.

Runs:
    8e/8o
    10e/10o
    12e/12o
    14e/14o
    16e/16o

Input:
    chignolin/Full_protein/full_chignolin_opt.pdb

Method:
    B3LYP/def2-SVP orbitals
    Full-protein CASCI

Output:
    chignolin/Full_protein/full_chignolin_active_space_scaling.csv
    chignolin/Full_protein/full_chignolin_active_space_scaling.json

IMPORTANT:
This is a full-protein CASCI scaling experiment.
It is NOT a full-protein VQE calculation.

The purpose is to quantify the growth of the electronic
Hilbert/determinant space as the active space increases.
"""

import csv
import gc
import json
import time
import traceback
from pathlib import Path
from math import comb

import numpy as np
from pyscf import gto, dft, mcscf, fci


# ============================================================
# PATHS
# ============================================================

PDB = Path(
    "/mnt/c/Users/Admin/Desktop/vqe/chignolin/"
    "Full_protein/full_chignolin_opt.pdb"
)

OUT_DIR = PDB.parent

CSV_PATH = OUT_DIR / "full_chignolin_active_space_scaling.csv"
JSON_PATH = OUT_DIR / "full_chignolin_active_space_scaling.json"


# ============================================================
# ACTIVE SPACES
# ============================================================

# 6e/6o is already completed and is intentionally not rerun.

ACTIVE_SPACES = [
    (8, 8),
    (10, 10),
    (12, 12),
    (14, 14),
    (16, 16),
]


# ============================================================
# MEMORY
# ============================================================

MEMORY_GB = 64

# Conservative guard.
# This does NOT mean the calculation will necessarily need this much.
# It only prevents obviously unreasonable jobs from being launched.
MEMORY_GUARD_FRACTION = 0.80


# ============================================================
# PDB READER
# ============================================================

def read_pdb_geometry(path):

    atoms = []

    with open(path, "r") as fh:

        for line in fh:

            if line.startswith(("ATOM  ", "HETATM")):

                element = line[76:78].strip()

                if not element:
                    element = line[12:16].strip()[0]

                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])

                atoms.append(
                    (element, (x, y, z))
                )

    if not atoms:
        raise RuntimeError(
            f"No atoms found in {path}"
        )

    return atoms


# ============================================================
# DETERMINANT COUNT
# ============================================================

def determinant_count(nelec, norb):

    # All active spaces in this corrected study are even-electron
    # singlets.

    nalpha = nelec // 2
    nbeta = nelec // 2

    ndet = (
        comb(norb, nalpha)
        *
        comb(norb, nbeta)
    )

    return ndet, nalpha, nbeta


# ============================================================
# ACTIVE ORBITAL SELECTION
# ============================================================

def get_active_space(nocc, nelec, norb_total):

    """
    Select an active space centered around the B3LYP HOMO.

    For an even-electron singlet:

        nelec/2 occupied orbitals
        nelec/2 virtual orbitals

    Example:

        8e/8o:
            4 occupied + 4 virtual

        10e/10o:
            5 occupied + 5 virtual

        16e/16o:
            8 occupied + 8 virtual
    """

    if nelec % 2 != 0:
        raise ValueError(
            "This study uses even-electron singlet active spaces."
        )

    nocc_active = nelec // 2
    nvirt_active = nelec // 2

    start = nocc - nocc_active

    end = nocc + nvirt_active

    if start < 0:
        raise RuntimeError(
            f"Active-space start {start} is negative."
        )

    if end > norb_total:
        raise RuntimeError(
            f"Active-space end {end} exceeds total MOs "
            f"{norb_total}."
        )

    active_indices = np.arange(
        start,
        end,
        dtype=int
    )

    return active_indices


# ============================================================
# CSV WRITER
# ============================================================

CSV_FIELDS = [

    "nelec",
    "norb",

    "multiplicity",

    "nalpha",
    "nbeta",

    "determinants",

    "ci_vector_gb_estimate",

    "ncore",

    "active_mo_start_1based",
    "active_mo_end_1based",

    "active_orbitals_1based",

    "E_B3LYP_Ha",
    "E_CASCI_Ha",

    "CASCI_minus_B3LYP_Ha",
    "CASCI_minus_B3LYP_kcalmol",

    "runtime_s",

    "status",

    "error",
]


def write_csv_row(row):

    file_exists = CSV_PATH.exists()

    with open(
        CSV_PATH,
        "a",
        newline=""
    ) as fh:

        writer = csv.DictWriter(
            fh,
            fieldnames=CSV_FIELDS
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(
            {
                field: row.get(field, "")
                for field in CSV_FIELDS
            }
        )


# ============================================================
# CHECK EXISTING SUCCESSFUL RESULTS
# ============================================================

def get_completed_cases():

    completed = set()

    if not CSV_PATH.exists():
        return completed

    try:

        with open(
            CSV_PATH,
            newline=""
        ) as fh:

            reader = csv.DictReader(fh)

            for row in reader:

                if row.get("status") == "SUCCESS":

                    completed.add(
                        (
                            int(row["nelec"]),
                            int(row["norb"])
                        )
                    )

    except Exception:

        pass

    return completed


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 90)
    print("FULL CHIGNOLIN ACTIVE-SPACE SCALING STUDY")
    print("=" * 90)
    print()

    print("Input PDB:")
    print(PDB)

    print()
    print("CSV output:")
    print(CSV_PATH)

    print()
    print("JSON output:")
    print(JSON_PATH)

    print()
    print(f"Memory allocation: {MEMORY_GB} GB")

    print()

    if not PDB.exists():

        raise FileNotFoundError(
            f"Input PDB does not exist:\n{PDB}"
        )


    # ========================================================
    # READ GEOMETRY
    # ========================================================

    atoms = read_pdb_geometry(PDB)


    # ========================================================
    # BUILD MOLECULE
    # ========================================================

    mol = gto.M(

        atom=atoms,

        basis="def2-svp",

        charge=0,

        spin=0,

        unit="Angstrom",

        verbose=4,

        max_memory=MEMORY_GB * 1024,
    )


    print(
        f"Atoms:        {mol.natm}"
    )

    print(
        f"Electrons:    {mol.nelectron}"
    )

    print(
        f"AO functions: {mol.nao_nr()}"
    )

    print()


    # ========================================================
    # B3LYP
    # ========================================================

    print("=" * 90)
    print("STEP 1: FULL-PROTEIN B3LYP/def2-SVP")
    print("=" * 90)
    print()

    t_b3lyp = time.time()

    mf = dft.RKS(mol)

    mf.xc = "B3LYP"

    mf.grids.level = 3

    mf.conv_tol = 1e-9

    mf.max_cycle = 200

    mf.max_memory = MEMORY_GB * 1024


    e_b3lyp = mf.kernel()


    if not mf.converged:

        raise RuntimeError(
            "B3LYP calculation did not converge."
        )


    b3lyp_runtime = (
        time.time()
        -
        t_b3lyp
    )


    print()
    print(
        f"B3LYP energy = {e_b3lyp:.15f} Ha"
    )

    print(
        f"B3LYP runtime = {b3lyp_runtime:.2f} s"
    )

    print()


    # ========================================================
    # MO INFORMATION
    # ========================================================

    nocc = mol.nelectron // 2

    nmo = mf.mo_coeff.shape[1]


    print(
        f"Occupied orbitals = {nocc}"
    )

    print(
        f"Total MOs          = {nmo}"
    )

    print()


    # ========================================================
    # SAVE METADATA
    # ========================================================

    metadata = {

        "input_pdb": str(PDB),

        "method": "B3LYP/def2-SVP + CASCI",

        "functional": "B3LYP",

        "basis": "def2-SVP",

        "D3BJ_included": False,

        "charge": int(mol.charge),

        "spin": int(mol.spin),

        "multiplicity": 1,

        "natm": int(mol.natm),

        "nelectron": int(mol.nelectron),

        "nao": int(mol.nao_nr()),

        "nmo": int(nmo),

        "nocc": int(nocc),

        "B3LYP_energy_Ha": float(e_b3lyp),

        "memory_GB": MEMORY_GB,

        "active_spaces": [

            {
                "nelec": ne,
                "norb": no
            }

            for ne, no in ACTIVE_SPACES
        ],

        "note":
            "6e/6o was previously completed and is not rerun.",
    }


    with open(
        JSON_PATH,
        "w"
    ) as fh:

        json.dump(
            metadata,
            fh,
            indent=2
        )


    completed = get_completed_cases()


    # ========================================================
    # CASCI SCALING
    # ========================================================

    for nelec, norb in ACTIVE_SPACES:

        print()
        print("=" * 90)

        print(
            f"CASCI CASE: {nelec}e/{norb}o"
        )

        print("=" * 90)


        # ----------------------------------------------------
        # SKIP IF ALREADY SUCCESSFUL
        # ----------------------------------------------------

        if (nelec, norb) in completed:

            print(
                "Already successfully completed."
            )

            print(
                "Skipping this case."
            )

            continue


        # ----------------------------------------------------
        # DETERMINANT COUNT
        # ----------------------------------------------------

        ndet, nalpha, nbeta = determinant_count(
            nelec,
            norb
        )


        ci_vector_gb = (
            ndet
            *
            8
            /
            (1024 ** 3)
        )


        print(
            f"Spin:             singlet"
        )

        print(
            f"nalpha, nbeta:    {nalpha}, {nbeta}"
        )

        print(
            f"Determinants:     {ndet:,}"
        )

        print(
            f"CI vector floor:  {ci_vector_gb:.3f} GB"
        )


        # ----------------------------------------------------
        # ACTIVE ORBITALS
        # ----------------------------------------------------

        active_indices = get_active_space(
            nocc,
            nelec,
            nmo
        )


        active_start = (
            active_indices[0]
            +
            1
        )

        active_end = (
            active_indices[-1]
            +
            1
        )


        print(
            f"Active MOs:       "
            f"{active_start} ... {active_end} (1-based)"
        )


        # ----------------------------------------------------
        # CORE ORBITALS
        # ----------------------------------------------------

        ncore = (
            nocc
            -
            nalpha
        )


        print(
            f"Inactive core:    {ncore} spatial orbitals"
        )


        # ----------------------------------------------------
        # MEMORY GUARD
        # ----------------------------------------------------

        if (
            ci_vector_gb
            >
            MEMORY_GUARD_FRACTION
            *
            MEMORY_GB
        ):

            message = (

                "Skipped by memory guard. "

                f"Estimated CI vector = "
                f"{ci_vector_gb:.2f} GB."
            )


            print()
            print(message)


            write_csv_row({

                "nelec": nelec,

                "norb": norb,

                "multiplicity": 1,

                "nalpha": nalpha,

                "nbeta": nbeta,

                "determinants": ndet,

                "ci_vector_gb_estimate":
                    ci_vector_gb,

                "ncore": ncore,

                "active_mo_start_1based":
                    active_start,

                "active_mo_end_1based":
                    active_end,

                "active_orbitals_1based":
                    " ".join(
                        str(i + 1)
                        for i in active_indices
                    ),

                "E_B3LYP_Ha":
                    float(e_b3lyp),

                "status":
                    "SKIPPED_MEMORY_GUARD",

                "error":
                    message,
            })


            continue


        # ====================================================
        # ACTUAL CASCI
        # ====================================================

        t_case = time.time()


        try:

            print()
            print(
                "Starting CASCI..."
            )

            print(
                "Passing the FULL MO coefficient matrix "
                "to PySCF."
            )

            print(
                f"ncore = {ncore}"
            )

            print(
                f"ncas  = {norb}"
            )

            print(
                f"nelecas = {nelec}"
            )

            print()


            # ------------------------------------------------
            # IMPORTANT FIX
            #
            # Do NOT pass mo_active here.
            #
            # CASCI requires the full MO coefficient matrix.
            # ncore and ncas define which orbitals are active.
            # ------------------------------------------------

            mc = mcscf.CASCI(

                mf,

                norb,

                nelec
            )


            mc.ncore = ncore


            # CASCI is NOT orbital optimized.
            # Therefore do not use:
            #     max_cycle_macro
            #     conv_tol
            #
            # Those are CASSCF-style attributes.


            # ------------------------------------------------
            # FCI SOLVER
            # ------------------------------------------------

            mc.fcisolver = (
                fci.direct_spin1.FCI(mol)
            )


            mc.fcisolver.nroots = 1

            mc.fcisolver.conv_tol = 1e-8

            mc.fcisolver.max_cycle = 200

            mc.fcisolver.max_space = 80

            mc.fcisolver.max_memory = (
                MEMORY_GB * 1024
            )


            # ------------------------------------------------
            # RUN CASCI
            # ------------------------------------------------

            result = mc.kernel(
                mf.mo_coeff
            )


            e_casci = float(
                result[0]
            )


            runtime = (
                time.time()
                -
                t_case
            )


            # ------------------------------------------------
            # ENERGY DIFFERENCE
            # ------------------------------------------------

            delta_hartree = (
                e_casci
                -
                e_b3lyp
            )


            delta_kcal = (
                delta_hartree
                *
                627.5094740631
            )


            print()
            print(
                f"CASCI energy:"
            )

            print(
                f"{e_casci:.15f} Ha"
            )


            print()
            print(
                "CASCI - B3LYP:"
            )

            print(
                f"{delta_hartree:+.15f} Ha"
            )


            print(
                f"{delta_kcal:+.6f} kcal/mol"
            )


            print()
            print(
                f"Runtime: {runtime:.2f} s"
            )


            print()
            print(
                "STATUS: SUCCESS"
            )


            # ------------------------------------------------
            # WRITE CSV IMMEDIATELY
            # ------------------------------------------------

            row = {

                "nelec": nelec,

                "norb": norb,

                "multiplicity": 1,

                "nalpha": nalpha,

                "nbeta": nbeta,

                "determinants": ndet,

                "ci_vector_gb_estimate":
                    ci_vector_gb,

                "ncore": ncore,

                "active_mo_start_1based":
                    active_start,

                "active_mo_end_1based":
                    active_end,

                "active_orbitals_1based":
                    " ".join(
                        str(i + 1)
                        for i in active_indices
                    ),

                "E_B3LYP_Ha":
                    float(e_b3lyp),

                "E_CASCI_Ha":
                    e_casci,

                "CASCI_minus_B3LYP_Ha":
                    delta_hartree,

                "CASCI_minus_B3LYP_kcalmol":
                    delta_kcal,

                "runtime_s":
                    runtime,

                "status":
                    "SUCCESS",

                "error":
                    "",
            }


            write_csv_row(row)


            # ------------------------------------------------
            # UPDATE JSON
            # ------------------------------------------------

            try:

                with open(
                    JSON_PATH
                ) as fh:

                    json_data = json.load(fh)

            except Exception:

                json_data = metadata


            json_data.setdefault(
                "cases",
                []
            )


            json_data["cases"].append(
                row
            )


            with open(
                JSON_PATH,
                "w"
            ) as fh:

                json.dump(
                    json_data,
                    fh,
                    indent=2
                )


        except Exception as exc:

            runtime = (
                time.time()
                -
                t_case
            )


            error_message = (
                f"{type(exc).__name__}: {exc}"
            )


            print()
            print(
                "STATUS: FAILED"
            )

            print(
                error_message
            )

            traceback.print_exc()


            # ----------------------------------------------
            # IMPORTANT:
            # A genuine memory/time failure will now be
            # distinguishable from a coding error.
            # ----------------------------------------------

            write_csv_row({

                "nelec": nelec,

                "norb": norb,

                "multiplicity": 1,

                "nalpha": nalpha,

                "nbeta": nbeta,

                "determinants": ndet,

                "ci_vector_gb_estimate":
                    ci_vector_gb,

                "ncore": ncore,

                "active_mo_start_1based":
                    active_start,

                "active_mo_end_1based":
                    active_end,

                "active_orbitals_1based":
                    " ".join(
                        str(i + 1)
                        for i in active_indices
                    ),

                "E_B3LYP_Ha":
                    float(e_b3lyp),

                "runtime_s":
                    runtime,

                "status":
                    "FAILED",

                "error":
                    error_message,
            })


        finally:

            # ------------------------------------------------
            # FREE MEMORY BEFORE NEXT ACTIVE SPACE
            # ------------------------------------------------

            try:
                del mc
            except Exception:
                pass

            try:
                del result
            except Exception:
                pass

            gc.collect()


    # ========================================================
    # FINISHED
    # ========================================================

    print()
    print("=" * 90)
    print("ACTIVE-SPACE SCALING STUDY FINISHED")
    print("=" * 90)

    print()
    print("CSV:")
    print(CSV_PATH)

    print()
    print("JSON:")
    print(JSON_PATH)

    print()
    print(
        "Requested calculations:"
    )

    for nelec, norb in ACTIVE_SPACES:

        print(
            f"  {nelec}e/{norb}o"
        )

    print()
    print(
        "6e/6o was intentionally not rerun."
    )

    print()
    print(
        "IMPORTANT: A FAILED row is not automatically "
        "evidence of Hilbert-space intractability."
    )

    print(
        "Only a genuine resource-related failure "
        "(memory/time/system termination) should "
        "be interpreted as a computational limit."
    )

    print()


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()