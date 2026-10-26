#!/usr/bin/env python3

"""
CHIGNOLIN — IBM QUANTUM HARDWARE VALIDATION
============================================

This script executes the ALREADY OPTIMIZED PairVQE circuits produced by
02_ideal_vqe.py on IBM Quantum hardware.

IMPORTANT:
    - No UCCSD.
    - No hardware-side variational optimization.
    - No new ansatz.
    - No new parameters.

The optimized PairVQE circuits from 02_ideal_vqe.py are treated as fixed
quantum states and evaluated on IBM hardware.

For each fragment:

    CASCI reference
          |
          +---- Ideal PairVQE
          |
          +---- IBM hardware PairVQE

Fragments:
    F1
    F2
    F3
    I12
    I23

The five hardware results are later combined as:

    E_Chignolin =
        E_F1 + E_F2 + E_F3 - E_I12 - E_I23
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from qiskit import qpy
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import (
    generate_preset_pass_manager,
)

from qiskit_ibm_runtime import QiskitRuntimeService

# ---------------------------------------------------------------------------
# Estimator import
# ---------------------------------------------------------------------------

try:
    # Current IBM Runtime interface
    from qiskit_ibm_runtime import EstimatorV2

    ESTIMATOR_CLASS = EstimatorV2
    ESTIMATOR_NAME = "EstimatorV2"

except ImportError:

    # Compatibility fallback
    try:
        from qiskit_ibm_runtime import Estimator

        ESTIMATOR_CLASS = Estimator
        ESTIMATOR_NAME = "Estimator"

    except ImportError:

        raise ImportError(
            "Could not import IBM Runtime Estimator. "
            "Please check qiskit-ibm-runtime installation."
        )


# ============================================================================
# SETTINGS
# ============================================================================

HERE = Path(__file__).resolve().parent

HAM_DIR = HERE / "hamiltonians"

IDEAL_DIR = HERE / "ideal_results"

CIRCUIT_DIR = IDEAL_DIR / "circuits"

OUTPUT_DIR = HERE / "hardware_results"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FRAGMENTS = [
    "F1",
    "F2",
    "F3",
    "I12",
    "I23",
]

HARTREE_TO_KCAL = 627.5094740631

# ---------------------------------------------------------------------------
# IMPORTANT
#
# Replace this ONLY after your professor gives you IBM Quantum access and
# 00_test_ibm_connection.py shows the available hardware backends.
#
# Example:
#
# IBM_BACKEND = "ibm_torino"
#
# DO NOT guess the backend name.
# ---------------------------------------------------------------------------

IBM_BACKEND = "REPLACE_WITH_REAL_BACKEND"


# ---------------------------------------------------------------------------
# Hardware precision
#
# 0.0025 Ha corresponds to about 1.57 kcal/mol target statistical precision.
#
# This is deliberately much tighter than the old 0.03 Ha setting.
#
# The actual achieved uncertainty is hardware-dependent.
# ---------------------------------------------------------------------------

PRECISION = 0.0025


# ---------------------------------------------------------------------------
# Transpilation optimization
# ---------------------------------------------------------------------------

OPTIMIZATION_LEVEL = 3


# ============================================================================
# LOAD HAMILTONIAN
# ============================================================================

def load_hamiltonian(fragment: str):

    path = (
        HAM_DIR
        / f"{fragment}_hamiltonian.json"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"\nHamiltonian not found:\n{path}"
        )

    data = json.loads(
        path.read_text(
            encoding="utf-8",
        )
    )

    labels = [
        item[0]
        for item in data["pauli_terms"]
    ]

    coefficients = [
        item[1]
        for item in data["pauli_terms"]
    ]

    hamiltonian = (
        SparsePauliOp.from_list(
            list(
                zip(
                    labels,
                    coefficients,
                )
            )
        ).simplify()
    )

    return data, hamiltonian


# ============================================================================
# LOAD IDEAL RESULT
# ============================================================================

def load_ideal_result(fragment: str):

    path = (
        IDEAL_DIR
        / f"{fragment}_PairVQE_ideal.json"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"""
Ideal PairVQE result not found:

{path}

Run 02_ideal_vqe.py first.
"""
        )

    data = json.loads(
        path.read_text(
            encoding="utf-8",
        )
    )

    return data


# ============================================================================
# LOAD QISKIT PAIRVQE CIRCUIT
# ============================================================================

def load_pairvqe_circuit(fragment: str):

    path = (
        CIRCUIT_DIR
        / f"{fragment}_PairVQE.qpy"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"""
PairVQE QPY circuit not found:

{path}

Run 02_ideal_vqe.py first.
"""
        )

    with open(
        path,
        "rb",
    ) as f:

        circuits = qpy.load(f)

    if not circuits:

        raise RuntimeError(
            f"No circuit found in {path}"
        )

    return circuits[0]


# ============================================================================
# TRANSPILE ONE CIRCUIT
# ============================================================================

def transpile_fragment(
    fragment,
    backend,
):

    print()
    print(
        "-" * 78
    )

    print(
        f"TRANSPILING {fragment}"
    )

    print(
        "-" * 78
    )

    circuit = load_pairvqe_circuit(
        fragment
    )

    print(
        f"Original qubits: "
        f"{circuit.num_qubits}"
    )

    print(
        f"Original depth:  "
        f"{circuit.depth()}"
    )

    print(
        f"Original size:   "
        f"{circuit.size()}"
    )

    print(
        "\nRunning preset pass manager..."
    )

    pm = generate_preset_pass_manager(
        backend=backend,
        optimization_level=OPTIMIZATION_LEVEL,
    )

    isa_circuit = pm.run(
        circuit
    )

    print(
        f"ISA qubits:      "
        f"{isa_circuit.num_qubits}"
    )

    print(
        f"ISA depth:       "
        f"{isa_circuit.depth()}"
    )

    print(
        f"ISA size:        "
        f"{isa_circuit.size()}"
    )

    return (
        circuit,
        isa_circuit,
    )


# ============================================================================
# MAIN
# ============================================================================

def main():

    print()
    print(
        "=" * 78
    )

    print(
        "CHIGNOLIN — IBM QUANTUM HARDWARE PAIRVQE"
    )

    print(
        "=" * 78
    )

    print()
    print(
        "Fragments:"
    )

    for fragment in FRAGMENTS:

        print(
            f"  {fragment}"
        )

    print()
    print(
        f"Estimator:          {ESTIMATOR_NAME}"
    )

    print(
        f"Precision:          {PRECISION} Ha"
    )

    print(
        f"Precision kcal/mol: "
        f"{PRECISION * HARTREE_TO_KCAL:.4f}"
    )

    print(
        f"Optimization level: "
        f"{OPTIMIZATION_LEVEL}"
    )

    # -----------------------------------------------------------------------
    # Backend check
    # -----------------------------------------------------------------------

    if IBM_BACKEND.startswith(
        "REPLACE"
    ):

        raise SystemExit(
            """
IBM_BACKEND is not set.

First run:

    python 00_test_ibm_connection.py

Use an actual hardware backend returned by your IBM Quantum account,
then put its exact name into IBM_BACKEND in this file.
"""
        )

    # -----------------------------------------------------------------------
    # IBM service
    # -----------------------------------------------------------------------

    print()
    print(
        "Connecting to IBM Quantum..."
    )

    service = QiskitRuntimeService()

    print(
        f"Requested backend: "
        f"{IBM_BACKEND}"
    )

    backend = service.backend(
        IBM_BACKEND
    )

    print(
        f"Connected backend: "
        f"{backend.name}"
    )

    print(
        f"Backend qubits:     "
        f"{backend.num_qubits}"
    )

    # -----------------------------------------------------------------------
    # Verify five circuits before submitting anything
    # -----------------------------------------------------------------------

    print()
    print(
        "=" * 78
    )

    print(
        "PREPARING FIVE PAIRVQE CIRCUITS"
    )

    print(
        "=" * 78
    )

    prepared = {}

    for fragment in FRAGMENTS:

        ham_data, hamiltonian = (
            load_hamiltonian(
                fragment
            )
        )

        ideal_data = (
            load_ideal_result(
                fragment
            )
        )

        circuit, isa_circuit = (
            transpile_fragment(
                fragment,
                backend,
            )
        )

        if circuit.num_qubits != (
            ham_data["n_qubits"]
        ):

            raise RuntimeError(
                f"{fragment}: circuit has "
                f"{circuit.num_qubits} qubits but "
                f"Hamiltonian requires "
                f"{ham_data['n_qubits']}."
            )

        if isa_circuit.num_qubits < (
            ham_data["n_qubits"]
        ):

            raise RuntimeError(
                f"{fragment}: transpiled circuit "
                f"does not contain enough qubits."
            )

        # ------------------------------------------------------------
        # Map observable to the physical layout.
        # ------------------------------------------------------------

        isa_observable = (
            hamiltonian.apply_layout(
                isa_circuit.layout
            )
        )

        prepared[
            fragment
        ] = {
            "ham_data":
                ham_data,

            "ideal_data":
                ideal_data,

            "hamiltonian":
                hamiltonian,

            "circuit":
                circuit,

            "isa_circuit":
                isa_circuit,

            "isa_observable":
                isa_observable,
        }

    # -----------------------------------------------------------------------
    # Summary before submission
    # -----------------------------------------------------------------------

    print()
    print(
        "=" * 78
    )

    print(
        "HARDWARE CIRCUITS READY"
    )

    print(
        "=" * 78
    )

    print()

    print(
        f"{'Fragment':<10}"
        f"{'Qubits':>10}"
        f"{'Ideal depth':>15}"
        f"{'ISA depth':>15}"
        f"{'ISA size':>15}"
    )

    print(
        "-" * 65
    )

    for fragment in FRAGMENTS:

        item = prepared[
            fragment
        ]

        print(
            f"{fragment:<10}"
            f"{item['circuit'].num_qubits:>10}"
            f"{item['circuit'].depth():>15}"
            f"{item['isa_circuit'].depth():>15}"
            f"{item['isa_circuit'].size():>15}"
        )

    # -----------------------------------------------------------------------
    # Build one PUB for each fragment.
    #
    # Because the QPY circuits already contain the optimized PairVQE
    # parameters, we DO NOT provide a parameter vector here.
    # -----------------------------------------------------------------------

    pubs = []

    for fragment in FRAGMENTS:

        item = prepared[
            fragment
        ]

        pubs.append(
            (
                item["isa_circuit"],
                item["isa_observable"],
            )
        )

    # -----------------------------------------------------------------------
    # Create Estimator
    # -----------------------------------------------------------------------

    print()
    print(
        "=" * 78
    )

    print(
        "SUBMITTING HARDWARE JOB"
    )

    print(
        "=" * 78
    )

    print()
    print(
        f"Backend: "
        f"{backend.name}"
    )

    print(
        f"Number of PUBs: "
        f"{len(pubs)}"
    )

    print(
        "The five fragments will be submitted "
        "as one Estimator job."
    )

    print()
    print(
        "Starting Estimator..."
    )

    estimator = ESTIMATOR_CLASS(
        mode=backend
    )

    # For V2 Estimator this is supported.
    # For compatibility with older versions, fall back to run precision.
    try:

        estimator.options.default_precision = (
            PRECISION
        )

    except Exception:

        pass

    start_time = time.time()

    # -----------------------------------------------------------------------
    # Submit
    # -----------------------------------------------------------------------

    try:

        job = estimator.run(
            pubs,
            precision=PRECISION,
        )

    except TypeError:

        # Older Runtime interface may not accept precision in exactly
        # the same way. Try the configured default.
        job = estimator.run(
            pubs
        )

    print()
    print(
        f"IBM Job ID: "
        f"{job.job_id()}"
    )

    print()
    print(
        "Hardware job submitted."
    )

    print(
        "Waiting for IBM Quantum result..."
    )

    # -----------------------------------------------------------------------
    # Wait
    # -----------------------------------------------------------------------

    result = job.result()

    elapsed = (
        time.time()
        - start_time
    )

    print()
    print(
        "Hardware calculation finished."
    )

    print(
        f"Elapsed wall time: "
        f"{elapsed:.2f} s"
    )

    # -----------------------------------------------------------------------
    # Extract results
    # -----------------------------------------------------------------------

    hardware_results = {}

    for index, fragment in enumerate(
        FRAGMENTS
    ):

        item = prepared[
            fragment
        ]

        ham_data = item[
            "ham_data"
        ]

        ideal_data = item[
            "ideal_data"
        ]

        pub_result = result[
            index
        ]

        # Estimator V2 result:
        #
        # pub_result.data.evs
        #
        # should contain one expectation value for the submitted
        # observable.

        evs = np.asarray(
            pub_result.data.evs
        )

        hardware_energy = float(
            np.real(
                evs.reshape(-1)[0]
            )
        )

        casci_energy = float(
            ham_data[
                "casci_energy_hartree"
            ]
        )

        ideal_energy = float(
            ideal_data[
                "original_pairvqe_energy_hartree"
            ]
        )

        hardware_minus_casci = (
            hardware_energy
            - casci_energy
        )

        hardware_minus_ideal = (
            hardware_energy
            - ideal_energy
        )

        hardware_minus_casci_kcal = (
            hardware_minus_casci
            * HARTREE_TO_KCAL
        )

        hardware_minus_ideal_kcal = (
            hardware_minus_ideal
            * HARTREE_TO_KCAL
        )

        hardware_results[
            fragment
        ] = {

            "protein":
                ham_data["protein"],

            "fragment":
                fragment,

            "backend":
                backend.name,

            "job_id":
                job.job_id(),

            "n_qubits":
                int(
                    ham_data["n_qubits"]
                ),

            "active_electrons":
                int(
                    ham_data[
                        "active_electrons"
                    ]
                ),

            "active_orbitals":
                int(
                    ham_data[
                        "active_orbitals"
                    ]
                ),

            "ansatz":
                "Original PairVQE",

            "layers":
                int(
                    ideal_data["layers"]
                ),

            "casci_energy_hartree":
                casci_energy,

            "ideal_pairvqe_energy_hartree":
                ideal_energy,

            "ibm_hardware_energy_hartree":
                hardware_energy,

            "hardware_minus_casci_hartree":
                hardware_minus_casci,

            "hardware_minus_casci_kcal_mol":
                hardware_minus_casci_kcal,

            "hardware_minus_ideal_hartree":
                hardware_minus_ideal,

            "hardware_minus_ideal_kcal_mol":
                hardware_minus_ideal_kcal,

            "original_circuit_depth":
                int(
                    item[
                        "circuit"
                    ].depth()
                ),

            "original_circuit_size":
                int(
                    item[
                        "circuit"
                    ].size()
                ),

            "isa_circuit_depth":
                int(
                    item[
                        "isa_circuit"
                    ].depth()
                ),

            "isa_circuit_size":
                int(
                    item[
                        "isa_circuit"
                    ].size()
                ),

            "target_precision_hartree":
                PRECISION,

            "target_precision_kcal_mol":
                PRECISION
                * HARTREE_TO_KCAL,
        }

    # -----------------------------------------------------------------------
    # Print final results
    # -----------------------------------------------------------------------

    print()
    print(
        "=" * 100
    )

    print(
        "IBM QUANTUM HARDWARE RESULTS"
    )

    print(
        "=" * 100
    )

    print()

    print(
        f"{'Fragment':<10}"
        f"{'CASCI':>18}"
        f"{'Ideal':>18}"
        f"{'IBM':>18}"
        f"{'IBM-CASCI kcal':>18}"
        f"{'IBM-Ideal kcal':>18}"
    )

    print(
        "-" * 100
    )

    for fragment in FRAGMENTS:

        r = hardware_results[
            fragment
        ]

        print(
            f"{fragment:<10}"
            f"{r['casci_energy_hartree']:>18.9f}"
            f"{r['ideal_pairvqe_energy_hartree']:>18.9f}"
            f"{r['ibm_hardware_energy_hartree']:>18.9f}"
            f"{r['hardware_minus_casci_kcal_mol']:>18.6f}"
            f"{r['hardware_minus_ideal_kcal_mol']:>18.6f}"
        )

    # -----------------------------------------------------------------------
    # Save each fragment
    # -----------------------------------------------------------------------

    for fragment in FRAGMENTS:

        output_path = (
            OUTPUT_DIR
            / f"{fragment}_ibm_hardware.json"
        )

        output_path.write_text(
            json.dumps(
                hardware_results[
                    fragment
                ],
                indent=2,
            ),
            encoding="utf-8",
        )

    # -----------------------------------------------------------------------
    # Save combined file
    # -----------------------------------------------------------------------

    combined = {

        "protein":
            "Chignolin",

        "backend":
            backend.name,

        "job_id":
            job.job_id(),

        "estimator":
            ESTIMATOR_NAME,

        "precision_hartree":
            PRECISION,

        "precision_kcal_mol":
            PRECISION
            * HARTREE_TO_KCAL,

        "transpilation_optimization_level":
            OPTIMIZATION_LEVEL,

        "elapsed_seconds":
            elapsed,

        "fragments":
            hardware_results,
    }

    combined_path = (
        OUTPUT_DIR
        / "chignolin_ibm_hardware_all.json"
    )

    combined_path.write_text(
        json.dumps(
            combined,
            indent=2,
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------------------------
    # Chignolin hardware reconstruction
    # -----------------------------------------------------------------------

    E_F1 = hardware_results[
        "F1"
    ]["ibm_hardware_energy_hartree"]

    E_F2 = hardware_results[
        "F2"
    ]["ibm_hardware_energy_hartree"]

    E_F3 = hardware_results[
        "F3"
    ]["ibm_hardware_energy_hartree"]

    E_I12 = hardware_results[
        "I12"
    ]["ibm_hardware_energy_hartree"]

    E_I23 = hardware_results[
        "I23"
    ]["ibm_hardware_energy_hartree"]

    reconstructed_hardware = (
        E_F1
        + E_F2
        + E_F3
        - E_I12
        - E_I23
    )

    # Ideal reconstruction using the actual ideal PairVQE values.
    ideal_reconstruction = (

        hardware_results[
            "F1"
        ]["ideal_pairvqe_energy_hartree"]

        + hardware_results[
            "F2"
        ]["ideal_pairvqe_energy_hartree"]

        + hardware_results[
            "F3"
        ]["ideal_pairvqe_energy_hartree"]

        - hardware_results[
            "I12"
        ]["ideal_pairvqe_energy_hartree"]

        - hardware_results[
            "I23"
        ]["ideal_pairvqe_energy_hartree"]
    )

    casci_reconstruction = (

        hardware_results[
            "F1"
        ]["casci_energy_hartree"]

        + hardware_results[
            "F2"
        ]["casci_energy_hartree"]

        + hardware_results[
            "F3"
        ]["casci_energy_hartree"]

        - hardware_results[
            "I12"
        ]["casci_energy_hartree"]

        - hardware_results[
            "I23"
        ]["casci_energy_hartree"]
    )

    reconstruction_difference = (
        reconstructed_hardware
        - casci_reconstruction
    )

    ideal_reconstruction_difference = (
        ideal_reconstruction
        - casci_reconstruction
    )

    reconstruction_hardware_vs_ideal = (
        reconstructed_hardware
        - ideal_reconstruction
    )

    print()
    print(
        "=" * 100
    )

    print(
        "CHIGNOLIN HARDWARE RECONSTRUCTION"
    )

    print(
        "=" * 100
    )

    print()

    print(
        "E_HARDWARE_RECONSTRUCTED:"
    )

    print(
        f"  {reconstructed_hardware:.12f} Ha"
    )

    print()

    print(
        "E_IDEAL_PAIRVQE_RECONSTRUCTED:"
    )

    print(
        f"  {ideal_reconstruction:.12f} Ha"
    )

    print()

    print(
        "E_CASCI_FRAGMENT_RECONSTRUCTED:"
    )

    print(
        f"  {casci_reconstruction:.12f} Ha"
    )

    print()

    print(
        "Hardware reconstruction - CASCI:"
    )

    print(
        f"  {reconstruction_difference:+.12f} Ha"
    )

    print(
        f"  {reconstruction_difference * HARTREE_TO_KCAL:+.6f} kcal/mol"
    )

    print()

    print(
        "Ideal reconstruction - CASCI:"
    )

    print(
        f"  {ideal_reconstruction_difference:+.12f} Ha"
    )

    print(
        f"  {ideal_reconstruction_difference * HARTREE_TO_KCAL:+.6f} kcal/mol"
    )

    print()

    print(
        "Hardware reconstruction - ideal:"
    )

    print(
        f"  {reconstruction_hardware_vs_ideal:+.12f} Ha"
    )

    print(
        f"  {reconstruction_hardware_vs_ideal * HARTREE_TO_KCAL:+.6f} kcal/mol"
    )

    print()

    # -----------------------------------------------------------------------
    # Add reconstruction to combined JSON
    # -----------------------------------------------------------------------

    combined[
        "reconstruction"
    ] = {

        "formula":
            "F1 + F2 + F3 - I12 - I23",

        "hardware_hartree":
            reconstructed_hardware,

        "ideal_pairvqe_hartree":
            ideal_reconstruction,

        "fragment_casci_hartree":
            casci_reconstruction,

        "hardware_minus_casci_hartree":
            reconstruction_difference,

        "hardware_minus_casci_kcal_mol":
            reconstruction_difference
            * HARTREE_TO_KCAL,

        "ideal_minus_casci_hartree":
            ideal_reconstruction_difference,

        "ideal_minus_casci_kcal_mol":
            ideal_reconstruction_difference
            * HARTREE_TO_KCAL,

        "hardware_minus_ideal_hartree":
            reconstruction_hardware_vs_ideal,

        "hardware_minus_ideal_kcal_mol":
            reconstruction_hardware_vs_ideal
            * HARTREE_TO_KCAL,
    }

    combined_path.write_text(
        json.dumps(
            combined,
            indent=2,
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------------------------
    # Final
    # -----------------------------------------------------------------------

    print()
    print(
        "=" * 100
    )

    print(
        "HARDWARE VALIDATION COMPLETE"
    )

    print(
        "=" * 100
    )

    print()

    print(
        "Saved individual results to:"
    )

    print(
        OUTPUT_DIR
    )

    print()

    print(
        "Saved combined result:"
    )

    print(
        combined_path
    )

    print()
    print(
        f"IBM Job ID: {job.job_id()}"
    )

    print()
    print(
        "This job evaluated the SAME PairVQE circuits "
        "validated by the ideal Qiskit calculation."
    )

    print(
        "No UCCSD circuit was used."
    )

    print(
        "No hardware-side variational optimization was performed."
    )


if __name__ == "__main__":
    main()