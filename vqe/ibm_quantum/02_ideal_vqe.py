#!/usr/bin/env python3
"""
Chignolin — PairVQE ideal/Qiskit validation

This script reproduces the EXISTING PairVQEAnsatz from
vqe_machine_b3lyp_memory_safe.py and then constructs the corresponding
Qiskit fermionic-rotation circuit.

Workflow:

    Existing PairVQE optimization
            |
            v
    Fixed 6e / 6o active space
            |
            v
    Best PairVQE parameters
            |
            +--------------------+
            |                    |
            v                    v
    Original determinant     Qiskit circuit
       representation             |
            |                    v
            |              Statevector
            |                    |
            +---------> Hamiltonian energy

The optimization itself intentionally uses the exact original
PairVQE implementation. This gives us a clean validation against
the VQE results already used in the manuscript.

After the ideal calculation succeeds, the generated Qiskit circuits
can be used as the basis for IBM Quantum hardware execution.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

# ---------------------------------------------------------------------------
# Qiskit imports
# ---------------------------------------------------------------------------

from qiskit import QuantumCircuit
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.quantum_info import Statevector, SparsePauliOp

from qiskit_nature.second_q.operators import FermionicOp
from qiskit_nature.second_q.mappers import JordanWignerMapper


# ============================================================================
# PATHS
# ============================================================================

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Existing VQE machine.
VQE_MACHINE = ROOT / "vqe_machine_b3lyp_memory_safe.py"

if not VQE_MACHINE.exists():

    # Useful fallback if the uploaded/local file has the numbered suffix.
    fallback = ROOT / "vqe_machine_b3lyp_memory_safe(3).py"

    if fallback.exists():
        VQE_MACHINE = fallback
    else:
        raise FileNotFoundError(
            "\nCould not find the existing VQE machine.\n"
            f"Expected:\n{ROOT / 'vqe_machine_b3lyp_memory_safe.py'}\n"
        )

sys.path.insert(0, str(ROOT))

# Import YOUR original PairVQE implementation.
module_name = VQE_MACHINE.stem

vqe = __import__(module_name)


# ============================================================================
# SETTINGS
# ============================================================================

FRAGMENTS = [
    "F1",
    "F2",
    "F3",
    "I12",
    "I23",
]

HAM_DIR = HERE / "hamiltonians"

OUTPUT_DIR = HERE / "ideal_results"

CIRCUIT_DIR = OUTPUT_DIR / "circuits"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CIRCUIT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# Same settings as your original PairVQE.
LAYERS = 2
RESTARTS = 10
MAXITER = 2000
SEED = 151
INITIAL_SCALE = 0.05

HARTREE_TO_KCAL = 627.5094740631


# ============================================================================
# LOAD HAMILTONIAN
# ============================================================================

def load_hamiltonian(fragment):

    path = HAM_DIR / f"{fragment}_hamiltonian.json"

    if not path.exists():
        raise FileNotFoundError(
            f"\nHamiltonian not found:\n{path}"
        )

    data = json.loads(
        path.read_text(
            encoding="utf-8"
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

    hamiltonian = SparsePauliOp.from_list(
        list(
            zip(
                labels,
                coefficients,
            )
        )
    ).simplify()

    return data, hamiltonian


# ============================================================================
# BUILD ORIGINAL ACTIVE HAMILTONIAN
# ============================================================================

def build_original_hamiltonian(fragment):

    """
    Rebuild the exact ActiveHamiltonian used by the original PairVQE code.

    We do this from the same PDB + B3LYP pipeline rather than trying to
    reconstruct the determinant-space matrix from the Qiskit JSON.
    """

    pdb_path = (
        ROOT
        / "chignolin"
        / fragment
        / f"{fragment}_opt.pdb"
    )

    if not pdb_path.exists():

        raise FileNotFoundError(
            f"\nPDB not found:\n{pdb_path}"
        )

    atoms = vqe.read_pdb(
        pdb_path
    )

    mol = vqe.build_molecule(
        atoms,
        basis="def2-svp",
        charge=0,
        multiplicity=1,
    )

    mf = vqe.run_b3lyp(
        mol
    )

    (
        mo_active,
        mo_energy,
        active_indices,
    ) = vqe.make_active_space(
        mf,
        6,
        6,
    )

    (
        e_core,
        h1,
        eri,
    ) = vqe.build_active_space_hamiltonian(
        mf,
        mo_active,
        6,
    )

    ham = vqe.ActiveHamiltonian(
        h1,
        eri,
        e_core,
        6,
    )

    return (
        ham,
        mf,
        active_indices,
    )


# ============================================================================
# EXACT ORIGINAL PAIRVQE OPTIMIZATION
# ============================================================================

def optimize_pairvqe(
    ham,
    casci_energy,
    fragment,
):

    """
    This is deliberately equivalent to the optimization in the original
    vqe_machine_b3lyp_memory_safe.py.

    We use PairVQEAnsatz directly.

    No RY/RZ approximation.
    No UCCSD substitution.
    No particle-number violation.
    """

    ansatz = vqe.PairVQEAnsatz(
        ham,
        layers=LAYERS,
    )

    print()
    print(
        f"Pair excitations: "
        f"{len(ansatz.pair_excitations)}"
    )

    print(
        f"Orbital rotations: "
        f"{len(ansatz.orbital_rotations)}"
    )

    print(
        f"Parameters/layer: "
        f"{ansatz.params_per_layer}"
    )

    print(
        f"Total parameters: "
        f"{ansatz.n_parameters}"
    )

    rng = np.random.default_rng(
        SEED
    )

    best_energy = math.inf
    best_params = None
    best_result = None

    restart_energies = []
    restart_success = []

    hf_state = ham.hf_state()

    hf_energy = ham.energy(
        hf_state
    )

    print(
        f"HF energy: "
        f"{hf_energy:.12f} Ha"
    )

    def objective(params):

        state = ansatz.state(
            params
        )

        return ham.energy(
            state
        )

    # ------------------------------------------------------------
    # Exactly as in the original implementation:
    # first restart = HF point
    # ------------------------------------------------------------

    starts = [
        np.zeros(
            ansatz.n_parameters
        )
    ]

    for _ in range(
        max(
            0,
            RESTARTS - 1,
        )
    ):

        starts.append(
            ansatz.random_parameters(
                rng,
                scale=INITIAL_SCALE,
            )
        )

    total_evaluations = 0

    for restart_id, x0 in enumerate(
        starts,
        start=1,
    ):

        print()
        print(
            "-" * 72
        )

        print(
            f"Restart "
            f"{restart_id}/{RESTARTS}"
        )

        result = minimize(
            objective,
            x0,
            method="COBYLA",
            options={
                "maxiter": MAXITER,
                "rhobeg": 0.1,
                "tol": 1e-8,
                "disp": False,
            },
        )

        energy = float(
            result.fun
        )

        nfev = int(
            getattr(
                result,
                "nfev",
                -1,
            )
        )

        total_evaluations += max(
            0,
            nfev,
        )

        restart_energies.append(
            energy
        )

        restart_success.append(
            bool(result.success)
        )

        print(
            f"Energy: "
            f"{energy:.12f} Ha"
        )

        print(
            f"Error vs CASCI: "
            f"{(energy - casci_energy) * HARTREE_TO_KCAL:+.6f} "
            f"kcal/mol"
        )

        print(
            f"Evaluations: "
            f"{nfev}"
        )

        print(
            f"Success: "
            f"{result.success}"
        )

        if energy < best_energy:

            best_energy = energy

            best_params = np.asarray(
                result.x,
                dtype=float,
            )

            best_result = result

    if (
        best_params is None
        or best_result is None
    ):
        raise RuntimeError(
            "PairVQE optimization produced no valid result."
        )

    best_state = ansatz.state(
        best_params
    )

    particle_number = (
        vqe.particle_number_expectation(
            best_state,
            ham.basis,
        )
    )

    s2_matrix = (
        vqe.spin_square_matrix(
            ham
        )
    )

    s2 = vqe.compute_s2(
        best_state,
        s2_matrix,
    )

    error_hartree = (
        best_energy
        - casci_energy
    )

    error_kcal = (
        error_hartree
        * HARTREE_TO_KCAL
    )

    print()
    print(
        "=" * 72
    )

    print(
        f"BEST PairVQE RESULT — {fragment}"
    )

    print(
        "=" * 72
    )

    print(
        f"CASCI:             "
        f"{casci_energy:.12f} Ha"
    )

    print(
        f"PairVQE:           "
        f"{best_energy:.12f} Ha"
    )

    print(
        f"Difference:        "
        f"{error_hartree:+.12f} Ha"
    )

    print(
        f"Error:             "
        f"{error_kcal:+.6f} kcal/mol"
    )

    print(
        f"Particle number:   "
        f"{particle_number:.12f}"
    )

    print(
        f"S^2:               "
        f"{s2:.12f}"
    )

    print(
        f"Total evaluations: "
        f"{total_evaluations}"
    )

    return {
        "ansatz": ansatz,
        "best_energy": best_energy,
        "best_params": best_params,
        "best_state": best_state,
        "best_result": best_result,
        "hf_energy": hf_energy,
        "restart_energies": restart_energies,
        "restart_success": restart_success,
        "particle_number": particle_number,
        "s2": s2,
        "error_hartree": error_hartree,
        "error_kcal": error_kcal,
        "total_evaluations": total_evaluations,
    }


# ============================================================================
# FERMIONIC GENERATORS
# ============================================================================

def pair_generator(
    n_spin_orbitals,
    i,
    a,
):
    """
    Build the Hermitian operator

        H_pair = i (T - T†)

    where

        T = a†_{aα} a†_{aβ} a_{iβ} a_{iα}.

    Then

        exp(-i theta H_pair)
        =
        exp(theta (T - T†)).

    This is exactly the rotation used by the original PairVQEAnsatz.
    """

    ia = 2 * i
    ib = 2 * i + 1

    aa = 2 * a
    ab = 2 * a + 1

    excitation = (
        f"+_{aa} +_{ab} "
        f"-_{ib} -_{ia}"
    )

    deexcitation = (
        f"+_{ia} +_{ib} "
        f"-_{ab} -_{aa}"
    )

    antihermitian = FermionicOp(
        {
            excitation: 1.0,
            deexcitation: -1.0,
        },
        num_spin_orbitals=n_spin_orbitals,
    )

    return antihermitian


def orbital_generator(
    n_spin_orbitals,
    p,
    q,
    spin,
):
    """
    Build

        H_orb = i(a†_q a_p - a†_p a_q)

    so that

        exp(-i theta H_orb)
        =
        exp(theta(a†_q a_p - a†_p a_q)).

    """

    pso = 2 * p + spin
    qso = 2 * q + spin

    forward = (
        f"+_{qso} -_{pso}"
    )

    backward = (
        f"+_{pso} -_{qso}"
    )

    return FermionicOp(
        {
            forward: 1.0,
            backward: -1.0,
        },
        num_spin_orbitals=n_spin_orbitals,
    )


# ============================================================================
# MAP GENERATOR TO QUBITS
# ============================================================================

def map_hermitian_generator(
    antihermitian_fermionic,
):
    """
    Given K = A - A†, construct

        H = iK

    which is Hermitian.

    Jordan-Wigner maps it into a qubit SparsePauliOp.
    """

    mapper = JordanWignerMapper()

    mapped = mapper.map(
        antihermitian_fermionic
    )

    hermitian = (
        1j * mapped
    ).simplify()

    return hermitian


# ============================================================================
# BUILD QISKIT PAIRVQE CIRCUIT
# ============================================================================

def build_qiskit_pairvqe_circuit(
    ham,
    params,
):
    """
    Construct the Qiskit representation of the SAME PairVQE sequence.

    Initial state:
        closed-shell HF determinant

    Each layer:
        pair excitation rotations
        adjacent orbital rotations
    """

    n_spatial = ham.n_spatial
    n_spin = ham.n_spin
    n_electrons = ham.n_electrons

    ansatz = vqe.PairVQEAnsatz(
        ham,
        layers=LAYERS,
    )

    params = np.asarray(
        params,
        dtype=float,
    )

    if len(params) != ansatz.n_parameters:
        raise ValueError(
            f"Expected "
            f"{ansatz.n_parameters} parameters, "
            f"received {len(params)}."
        )

    qc = QuantumCircuit(
        n_spin,
        name="PairVQE",
    )

    # ------------------------------------------------------------
    # Hartree-Fock state
    # ------------------------------------------------------------

    n_occ_spatial = (
        n_electrons // 2
    )

    for p in range(
        n_occ_spatial
    ):

        qc.x(
            2 * p
        )

        qc.x(
            2 * p + 1
        )

    mapper = JordanWignerMapper()

    k = 0

    # ------------------------------------------------------------
    # PairVQE layers
    # ------------------------------------------------------------

    for layer in range(
        LAYERS
    ):

        # --------------------------------------------------------
        # Pair excitations
        # --------------------------------------------------------

        for i, a in (
            ansatz.pair_excitations
        ):

            antihermitian = (
                pair_generator(
                    n_spin,
                    i,
                    a,
                )
            )

            mapped = mapper.map(
                antihermitian
            )

            hermitian = (
                1j * mapped
            ).simplify()

            gate = PauliEvolutionGate(
                hermitian,
                time=float(
                    params[k]
                ),
            )

            qc.append(
                gate,
                range(n_spin),
            )

            qc.barrier()

            k += 1

        # --------------------------------------------------------
        # Adjacent orbital rotations
        # --------------------------------------------------------

        for p, q in (
            ansatz.orbital_rotations
        ):

            for spin in (
                0,
                1,
            ):

                antihermitian = (
                    orbital_generator(
                        n_spin,
                        p,
                        q,
                        spin,
                    )
                )

                mapped = mapper.map(
                    antihermitian
                )

                hermitian = (
                    1j * mapped
                ).simplify()

                gate = PauliEvolutionGate(
                    hermitian,
                    time=float(
                        params[k]
                    ),
                )

                qc.append(
                    gate,
                    range(n_spin),
                )

                qc.barrier()

            k += 1

    return qc


# ============================================================================
# QISKIT IDEAL CIRCUIT CHECK
# ============================================================================

def qiskit_energy_check(
    qc,
    hamiltonian,
):
    """
    Evaluate the generated Qiskit circuit with Statevector.

    This is a circuit-level check after the PairVQE optimization.
    """

    print()
    print(
        "Running Qiskit Statevector "
        "circuit check..."
    )

    state = Statevector.from_instruction(
        qc
    )

    energy = state.expectation_value(
        hamiltonian
    )

    energy = float(
        np.real(energy)
    )

    return (
        energy,
        state,
    )


# ============================================================================
# SAVE QPY CIRCUIT
# ============================================================================

def save_qpy(
    qc,
    path,
):

    try:

        from qiskit import qpy

        with open(
            path,
            "wb",
        ) as f:

            qpy.dump(
                qc,
                f,
            )

        return True

    except Exception as exc:

        print()
        print(
            "WARNING: QPY save failed:"
        )

        print(
            repr(exc)
        )

        return False


# ============================================================================
# PROCESS ONE FRAGMENT
# ============================================================================

def process_fragment(
    fragment,
):

    print()
    print(
        "#" * 78
    )

    print(
        f"# PAIRVQE IDEAL VALIDATION — {fragment}"
    )

    print(
        "#" * 78
    )

    start_time = time.time()

    # ------------------------------------------------------------
    # Load Qiskit Hamiltonian
    # ------------------------------------------------------------

    data, qiskit_hamiltonian = (
        load_hamiltonian(
            fragment
        )
    )

    casci_energy = float(
        data[
            "casci_energy_hartree"
        ]
    )

    print()
    print(
        f"Qubits:       "
        f"{data['n_qubits']}"
    )

    print(
        f"Electrons:    "
        f"{data['active_electrons']}"
    )

    print(
        f"Orbitals:     "
        f"{data['active_orbitals']}"
    )

    print(
        f"Pauli terms:  "
        f"{len(qiskit_hamiltonian)}"
    )

    print(
        f"CASCI:        "
        f"{casci_energy:.12f} Ha"
    )

    # ------------------------------------------------------------
    # Rebuild exact original active-space Hamiltonian
    # ------------------------------------------------------------

    print()
    print(
        "Rebuilding original "
        "ActiveHamiltonian..."
    )

    (
        ham,
        mf,
        active_indices,
    ) = build_original_hamiltonian(
        fragment
    )

    print(
        f"Original determinant dimension: "
        f"{len(ham.basis)}"
    )

    # ------------------------------------------------------------
    # Optimize PairVQE
    # ------------------------------------------------------------

    result = optimize_pairvqe(
        ham,
        casci_energy,
        fragment,
    )

    best_params = result[
        "best_params"
    ]

    # ------------------------------------------------------------
    # Build Qiskit circuit
    # ------------------------------------------------------------

    print()
    print(
        "Building equivalent Qiskit "
        "PairVQE circuit..."
    )

    qc = build_qiskit_pairvqe_circuit(
        ham,
        best_params,
    )

    print(
        f"Qiskit qubits: "
        f"{qc.num_qubits}"
    )

    print(
        f"Qiskit depth:  "
        f"{qc.depth()}"
    )

    print(
        f"Qiskit size:   "
        f"{qc.size()}"
    )

    # ------------------------------------------------------------
    # Qiskit statevector check
    # ------------------------------------------------------------

    qiskit_energy = None
    qiskit_error_hartree = None
    qiskit_error_kcal = None

    try:

        (
            qiskit_energy,
            qiskit_state,
        ) = qiskit_energy_check(
            qc,
            qiskit_hamiltonian,
        )

        qiskit_error_hartree = (
            qiskit_energy
            - casci_energy
        )

        qiskit_error_kcal = (
            qiskit_error_hartree
            * HARTREE_TO_KCAL
        )

        print()
        print(
            "-" * 72
        )

        print(
            "QISKIT CIRCUIT CHECK"
        )

        print(
            "-" * 72
        )

        print(
            f"Original PairVQE: "
            f"{result['best_energy']:.12f} Ha"
        )

        print(
            f"Qiskit circuit:   "
            f"{qiskit_energy:.12f} Ha"
        )

        print(
            f"CASCI:            "
            f"{casci_energy:.12f} Ha"
        )

        print(
            f"Qiskit - PairVQE: "
            f"{qiskit_energy - result['best_energy']:+.12e} Ha"
        )

        print(
            f"Qiskit error:     "
            f"{qiskit_error_kcal:+.6f} kcal/mol"
        )

    except Exception as exc:

        print()
        print(
            "WARNING: Qiskit Statevector "
            "check failed."
        )

        print(
            repr(exc)
        )

    # ------------------------------------------------------------
    # Save circuit
    # ------------------------------------------------------------

    qpy_path = (
        CIRCUIT_DIR
        / f"{fragment}_PairVQE.qpy"
    )

    qpy_saved = save_qpy(
        qc,
        qpy_path,
    )

    # ------------------------------------------------------------
    # Save optimized parameters
    # ------------------------------------------------------------

    parameter_path = (
        CIRCUIT_DIR
        / f"{fragment}_PairVQE_parameters.npy"
    )

    np.save(
        parameter_path,
        best_params,
    )

    # ------------------------------------------------------------
    # Save JSON
    # ------------------------------------------------------------

    elapsed = (
        time.time()
        - start_time
    )

    output = {

        "protein":
            "Chignolin",

        "fragment":
            fragment,

        "method":
            "PairVQE",

        "ansatz":
            "Original symmetry-preserving "
            "singlet-pair PairVQEAnsatz",

        "layers":
            LAYERS,

        "active_electrons":
            ham.n_electrons,

        "active_orbitals":
            ham.n_spatial,

        "n_qubits":
            ham.n_spin,

        "pair_excitations":
            [
                list(x)
                for x in (
                    result[
                        "ansatz"
                    ].pair_excitations
                )
            ],

        "orbital_rotations":
            [
                list(x)
                for x in (
                    result[
                        "ansatz"
                    ].orbital_rotations
                )
            ],

        "parameters_per_layer":
            result[
                "ansatz"
            ].params_per_layer,

        "total_parameters":
            result[
                "ansatz"
            ].n_parameters,

        "casci_energy_hartree":
            casci_energy,

        "original_pairvqe_energy_hartree":
            result[
                "best_energy"
            ],

        "original_pairvqe_error_hartree":
            result[
                "error_hartree"
            ],

        "original_pairvqe_error_kcal_mol":
            result[
                "error_kcal"
            ],

        "qiskit_statevector_energy_hartree":
            qiskit_energy,

        "qiskit_statevector_error_hartree":
            qiskit_error_hartree,

        "qiskit_statevector_error_kcal_mol":
            qiskit_error_kcal,

        "hf_energy_hartree":
            result[
                "hf_energy"
            ],

        "particle_number":
            result[
                "particle_number"
            ],

        "s2":
            result[
                "s2"
            ],

        "total_evaluations":
            result[
                "total_evaluations"
            ],

        "restart_energies_hartree":
            result[
                "restart_energies"
            ],

        "restart_success":
            result[
                "restart_success"
            ],

        "optimizer":
            "COBYLA",

        "maxiter_per_restart":
            MAXITER,

        "restarts":
            RESTARTS,

        "seed":
            SEED,

        "initial_scale":
            INITIAL_SCALE,

        "qiskit_circuit_depth":
            qc.depth(),

        "qiskit_circuit_size":
            qc.size(),

        "qpy_file":
            str(qpy_path.resolve())
            if qpy_saved
            else None,

        "parameter_file":
            str(
                parameter_path.resolve()
            ),

        "elapsed_seconds":
            elapsed,
    }

    json_path = (
        OUTPUT_DIR
        / f"{fragment}_PairVQE_ideal.json"
    )

    json_path.write_text(
        json.dumps(
            output,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------
    # Final report
    # ------------------------------------------------------------

    print()
    print(
        "=" * 78
    )

    print(
        f"FINAL — {fragment}"
    )

    print(
        "=" * 78
    )

    print(
        f"CASCI:          "
        f"{casci_energy:.12f} Ha"
    )

    print(
        f"PairVQE:        "
        f"{result['best_energy']:.12f} Ha"
    )

    print(
        f"PairVQE error:  "
        f"{result['error_kcal']:+.6f} kcal/mol"
    )

    if qiskit_energy is not None:

        print(
            f"Qiskit ideal:   "
            f"{qiskit_energy:.12f} Ha"
        )

        print(
            f"Qiskit error:   "
            f"{qiskit_error_kcal:+.6f} kcal/mol"
        )

        print(
            f"Qiskit-Pair:    "
            f"{qiskit_energy - result['best_energy']:+.12e} Ha"
        )

    print(
        f"Particle N:     "
        f"{result['particle_number']:.8f}"
    )

    print(
        f"S^2:            "
        f"{result['s2']:.8f}"
    )

    print(
        f"Circuit depth:  "
        f"{qc.depth()}"
    )

    print(
        f"Circuit size:   "
        f"{qc.size()}"
    )

    print(
        f"Runtime:        "
        f"{elapsed:.2f} s"
    )

    print()
    print(
        f"Saved JSON:\n{json_path}"
    )

    print(
        f"Saved parameters:\n{parameter_path}"
    )

    if qpy_saved:

        print(
            f"Saved QPY:\n{qpy_path}"
        )

    return output


# ============================================================================
# MAIN
# ============================================================================

def main():

    print()
    print(
        "=" * 78
    )

    print(
        "CHIGNOLIN — ORIGINAL PAIRVQE "
        "→ QISKIT IDEAL VALIDATION"
    )

    print(
        "=" * 78
    )

    print()
    print(
        "Active space:       6e / 6o"
    )

    print(
        "Spin orbitals:      12"
    )

    print(
        "PairVQE layers:     2"
    )

    print(
        "COBYLA restarts:    "
        f"{RESTARTS}"
    )

    print(
        "COBYLA maxiter:     "
        f"{MAXITER}"
    )

    print()
    print(
        "Fragments:"
    )

    for fragment in FRAGMENTS:

        print(
            f"  {fragment}"
        )

    results = {}

    for fragment in FRAGMENTS:

        try:

            results[
                fragment
            ] = process_fragment(
                fragment
            )

        except Exception as exc:

            print()
            print(
                "!" * 78
            )

            print(
                f"FAILED: {fragment}"
            )

            print(
                "!" * 78
            )

            print(
                repr(exc)
            )

            # Continue with the other fragments.
            continue

    # ------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------

    print()
    print(
        "=" * 78
    )

    print(
        "PAIRVQE / QISKIT SUMMARY"
    )

    print(
        "=" * 78
    )

    print()

    print(
        f"{'Fragment':<10}"
        f"{'CASCI':>18}"
        f"{'PairVQE':>18}"
        f"{'Pair Err kcal':>18}"
        f"{'Qiskit':>18}"
        f"{'Q Err kcal':>18}"
    )

    print(
        "-" * 100
    )

    for fragment in FRAGMENTS:

        if fragment not in results:
            continue

        r = results[
            fragment
        ]

        print(
            f"{fragment:<10}"
            f"{r['casci_energy_hartree']:>18.9f}"
            f"{r['original_pairvqe_energy_hartree']:>18.9f}"
            f"{r['original_pairvqe_error_kcal_mol']:>18.6f}"
            f"{str(r['qiskit_statevector_energy_hartree']):>18}"
            f"{str(r['qiskit_statevector_error_kcal_mol']):>18}"
        )

    print()
    print(
        "=" * 78
    )

    print(
        "ALL AVAILABLE CHIGNOLIN PAIRVQE "
        "CALCULATIONS COMPLETE"
    )

    print(
        "=" * 78
    )


if __name__ == "__main__":
    main()