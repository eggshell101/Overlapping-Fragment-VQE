from pathlib import Path
import json
import sys

import numpy as np

from qiskit_nature.second_q.operators import FermionicOp
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit.quantum_info import SparsePauliOp


# ============================================================
# LOAD YOUR EXISTING VQE MACHINE
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

VQE_MACHINE = ROOT / "vqe_machine_b3lyp_memory_safe.py"

if not VQE_MACHINE.exists():
    raise FileNotFoundError(
        f"Could not find:\n{VQE_MACHINE}"
    )

sys.path.insert(0, str(ROOT))

import vqe_machine_b3lyp_memory_safe as vqe


# ============================================================
# SETTINGS
# ============================================================

FRAGMENTS = {
    "F1": {
        "pdb": ROOT / "chignolin" / "F1" / "F1_opt.pdb",
        "charge": 0,
        "multiplicity": 1,
    },

    "F2": {
        "pdb": ROOT / "chignolin" / "F2" / "F2_opt.pdb",
        "charge": 0,
        "multiplicity": 1,
    },

    "F3": {
        "pdb": ROOT / "chignolin" / "F3" / "F3_opt.pdb",
        "charge": 0,
        "multiplicity": 1,
    },

    "I12": {
        "pdb": ROOT / "chignolin" / "I12" / "I12_opt.pdb",
        "charge": 0,
        "multiplicity": 1,
    },

    "I23": {
        "pdb": ROOT / "chignolin" / "I23" / "I23_opt.pdb",
        "charge": 0,
        "multiplicity": 1,
    },
}


BASIS = "def2-svp"
ACTIVE_ELECTRONS = 6
ACTIVE_ORBITALS = 6

OUTPUT_DIR = Path(__file__).resolve().parent / "hamiltonians"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# BUILD QISKIT FERMI HAMILTONIAN
# ============================================================

def build_fermionic_hamiltonian(
    h1,
    eri,
    e_core,
):

    n_spatial = h1.shape[0]
    n_spin = 2 * n_spatial

    terms = {}

    def add_term(label, coefficient):

        coefficient = float(
            np.real(coefficient)
        )

        if abs(coefficient) < 1e-12:
            return

        terms[label] = (
            terms.get(label, 0.0)
            + coefficient
        )

    # --------------------------------------------------------
    # One-electron part
    # --------------------------------------------------------

    for p in range(n_spatial):

        for q in range(n_spatial):

            coefficient = h1[p, q]

            if abs(coefficient) < 1e-12:
                continue

            for spin in range(2):

                P = 2 * p + spin
                Q = 2 * q + spin

                add_term(
                    f"+_{P} -_{Q}",
                    coefficient,
                )

    # --------------------------------------------------------
    # Two-electron part
    #
    # This follows the exact convention used in your
    # ActiveHamiltonian class:
    #
    # 1/2 sum (pq|rs)
    # a†_p a†_r a_s a_q
    # --------------------------------------------------------

    for p in range(n_spatial):

        for q in range(n_spatial):

            for r in range(n_spatial):

                for s in range(n_spatial):

                    eri_value = eri[
                        p, q, r, s
                    ]

                    if abs(eri_value) < 1e-12:
                        continue

                    coefficient = (
                        0.5 * eri_value
                    )

                    for spin1 in range(2):

                        for spin2 in range(2):

                            P = 2 * p + spin1
                            Q = 2 * q + spin1

                            R = 2 * r + spin2
                            S = 2 * s + spin2

                            add_term(
                                f"+_{P} +_{R} "
                                f"-_{S} -_{Q}",
                                coefficient,
                            )

    fermionic = FermionicOp(
        terms,
        num_spin_orbitals=n_spin,
    )

    # --------------------------------------------------------
    # Jordan-Wigner
    # --------------------------------------------------------

    mapper = JordanWignerMapper()

    qubit_hamiltonian = mapper.map(
        fermionic
    )

    # --------------------------------------------------------
    # Add nuclear + inactive-core constant
    # --------------------------------------------------------

    identity = "I" * n_spin

    constant = SparsePauliOp.from_list(
        [
            (
                identity,
                float(e_core),
            )
        ]
    )

    qubit_hamiltonian = (
        qubit_hamiltonian
        + constant
    ).simplify()

    return (
        fermionic,
        qubit_hamiltonian,
    )


# ============================================================
# PROCESS ONE FRAGMENT
# ============================================================

def process_fragment(
    name,
    settings,
):

    pdb_path = settings["pdb"]
    charge = settings["charge"]
    multiplicity = settings["multiplicity"]

    print()
    print("=" * 78)
    print(f"PROCESSING {name}")
    print("=" * 78)

    print(
        f"PDB:          {pdb_path}"
    )

    print(
        f"Charge:       {charge}"
    )

    print(
        f"Multiplicity:  {multiplicity}"
    )

    if not pdb_path.exists():

        raise FileNotFoundError(
            f"PDB not found:\n{pdb_path}"
        )

    # --------------------------------------------------------
    # PDB
    # --------------------------------------------------------

    atoms = vqe.read_pdb(
        pdb_path
    )

    # --------------------------------------------------------
    # PySCF molecule
    # --------------------------------------------------------

    mol = vqe.build_molecule(
        atoms,
        basis=BASIS,
        charge=charge,
        multiplicity=multiplicity,
    )

    print(
        f"Atoms:        {len(atoms)}"
    )

    print(
        f"Electrons:    {mol.nelectron}"
    )

    # --------------------------------------------------------
    # B3LYP
    # --------------------------------------------------------

    print(
        "\nRunning B3LYP/def2-SVP..."
    )

    mf = vqe.run_b3lyp(
        mol
    )

    print(
        f"B3LYP energy: "
        f"{mf.e_tot:.12f} Ha"
    )

    # --------------------------------------------------------
    # Active space
    # --------------------------------------------------------

    (
        mo_active,
        mo_energy,
        active_indices,
    ) = vqe.make_active_space(
        mf,
        ACTIVE_ELECTRONS,
        ACTIVE_ORBITALS,
    )

    (
        e_core,
        h1,
        eri,
    ) = vqe.build_active_space_hamiltonian(
        mf,
        mo_active,
        ACTIVE_ELECTRONS,
    )

    # --------------------------------------------------------
    # Your original Hamiltonian
    # --------------------------------------------------------

    original_ham = vqe.ActiveHamiltonian(
        h1,
        eri,
        e_core,
        ACTIVE_ELECTRONS,
    )

    print(
        f"Active orbitals: "
        f"{original_ham.n_spatial}"
    )

    print(
        f"Spin orbitals:   "
        f"{original_ham.n_spin}"
    )

    print(
        f"Active electrons:"
        f" {original_ham.n_electrons}"
    )

    print(
        f"Hilbert dimension:"
        f" {len(original_ham.basis)}"
    )

    print(
        f"Active MO indices:"
        f" {active_indices}"
    )

    # --------------------------------------------------------
    # Qiskit Hamiltonian
    # --------------------------------------------------------

    print(
        "\nMapping Hamiltonian with "
        "Jordan-Wigner..."
    )

    (
        fermionic,
        qubit_hamiltonian,
    ) = build_fermionic_hamiltonian(
        h1,
        eri,
        e_core,
    )

    print(
        f"Qubits: "
        f"{qubit_hamiltonian.num_qubits}"
    )

    print(
        f"Pauli terms: "
        f"{len(qubit_hamiltonian)}"
    )

    # --------------------------------------------------------
    # CASCI
    # --------------------------------------------------------

    print(
        "\nRunning CASCI reference..."
    )

    casci_energy = vqe.run_casci(
        mf,
        ACTIVE_ELECTRONS,
        ACTIVE_ORBITALS,
    )

    print(
        f"CASCI energy: "
        f"{casci_energy:.12f} Ha"
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    pauli_terms = []

    for label, coeff in zip(
        qubit_hamiltonian.paulis.to_labels(),
        qubit_hamiltonian.coeffs,
    ):

        pauli_terms.append(
            [
                label,
                float(np.real(coeff)),
            ]
        )

    data = {

        "protein":
            "Chignolin",

        "fragment":
            name,

        "pdb":
            str(pdb_path.resolve()),

        "basis":
            BASIS,

        "method":
            "B3LYP",

        "charge":
            charge,

        "multiplicity":
            multiplicity,

        "active_electrons":
            ACTIVE_ELECTRONS,

        "active_orbitals":
            ACTIVE_ORBITALS,

        "n_qubits":
            2 * ACTIVE_ORBITALS,

        "b3lyp_energy_hartree":
            float(mf.e_tot),

        "casci_energy_hartree":
            float(casci_energy),

        "e_core_hartree":
            float(e_core),

        "active_mo_indices":
            active_indices,

        "n_pauli_terms":
            len(pauli_terms),

        "pauli_terms":
            pauli_terms,
    }

    output = (
        OUTPUT_DIR
        / f"{name}_hamiltonian.json"
    )

    output.write_text(
        json.dumps(
            data,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\nSaved:"
    )

    print(output)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 78)
    print("CHIGNOLIN — QISKIT HAMILTONIAN GENERATION")
    print("=" * 78)

    print(
        "\nActive space:"
        f" {ACTIVE_ELECTRONS}e / "
        f"{ACTIVE_ORBITALS}o"
    )

    print(
        "Expected qubits: 12"
    )

    for name, settings in FRAGMENTS.items():

        process_fragment(
            name,
            settings,
        )

    print()
    print("=" * 78)
    print("ALL FIVE CHIGNOLIN HAMILTONIANS GENERATED")
    print("=" * 78)


if __name__ == "__main__":
    main()