import json
from pathlib import Path


HERE = Path(__file__).resolve().parent

HAM_JSON = (
    HERE / "F1_hamiltonian.json"
)

IDEAL_JSON = (
    HERE / "F1_ideal_vqe.json"
)

IBM_JSON = (
    HERE / "F1_ibm_hardware.json"
)


HARTREE_TO_KCAL = 627.5094740631


def load(path):

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def main():

    ham = load(HAM_JSON)
    ideal = load(IDEAL_JSON)
    ibm = load(IBM_JSON)

    casci = ham[
        "casci_energy_hartree"
    ]

    ideal_energy = ideal[
        "ideal_vqe_energy_hartree"
    ]

    hardware_energy = ibm[
        "ibm_hardware_energy_hartree"
    ]

    ideal_error = (
        ideal_energy - casci
    )

    hardware_error = (
        hardware_energy - casci
    )

    print()
    print("=" * 80)
    print("CHIGNOLIN F1 — QUANTUM HARDWARE VALIDATION")
    print("=" * 80)

    print()

    print(
        f"{'Method':<25}"
        f"{'Energy (Ha)':>20}"
        f"{'Error (kcal/mol)':>25}"
    )

    print("-" * 80)

    print(
        f"{'CASCI':<25}"
        f"{casci:>20.12f}"
        f"{'reference':>25}"
    )

    print(
        f"{'Ideal Qiskit VQE':<25}"
        f"{ideal_energy:>20.12f}"
        f"{ideal_error * HARTREE_TO_KCAL:>25.6f}"
    )

    print(
        f"{'IBM hardware VQE':<25}"
        f"{hardware_energy:>20.12f}"
        f"{hardware_error * HARTREE_TO_KCAL:>25.6f}"
    )

    print("-" * 80)

    print(
        f"\nBackend: "
        f"{ibm['backend']}"
    )

    print(
        f"Job ID: "
        f"{ibm['job_id']}"
    )

    print(
        f"Qubits: "
        f"{ibm['n_qubits']}"
    )

    print(
        f"Circuit depth: "
        f"{ibm['circuit_depth']}"
    )

    print(
        f"Circuit size: "
        f"{ibm['circuit_size']}"
    )

    print()
    print("=" * 80)


if __name__ == "__main__":
    main()