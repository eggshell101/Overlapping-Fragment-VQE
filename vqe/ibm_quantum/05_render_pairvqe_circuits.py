#!/usr/bin/env python3
"""
Render publication-quality Qiskit circuit diagrams from the actual PairVQE
QPY circuits produced by 02_ideal_vqe.py.

Run this script from the same folder as 02_ideal_vqe.py, after that script has
finished successfully and created ideal_results/circuits/*_PairVQE.qpy.

Examples:
    python 05_render_pairvqe_circuits.py
    python 05_render_pairvqe_circuits.py --fragment F1
    python 05_render_pairvqe_circuits.py --fragment F1 --detail full

Outputs:
    figures/F1_PairVQE_circuit.png
    figures/F1_PairVQE_circuit.pdf
    figures/F1_PairVQE_circuit.svg
    figures/F1_PairVQE_circuit_metrics.txt

The script does not invent a circuit: it loads the exact saved QPY circuit.
The QPY circuit is the untranspiled logical circuit produced by 02_ideal_vqe.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from qiskit import qpy


def load_qpy(path: Path):
    with path.open("rb") as handle:
        circuits = qpy.load(handle)
    if not circuits:
        raise RuntimeError(f"No circuit was found in {path}")
    return circuits[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fragment",
        choices=["F1", "F2", "F3", "I12", "I23", "all"],
        default="F1",
        help="Fragment to render (default: F1).",
    )
    parser.add_argument(
        "--detail",
        choices=["compact", "full"],
        default="compact",
        help=(
            "'compact' groups repeated operations for readability; "
            "'full' draws the full logical circuit and may be extremely wide."
        ),
    )
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    circuit_dir = here / "ideal_results" / "circuits"
    output_dir = here / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    fragments = ["F1", "F2", "F3", "I12", "I23"] if args.fragment == "all" else [args.fragment]

    for fragment in fragments:
        qpy_path = circuit_dir / f"{fragment}_PairVQE.qpy"
        if not qpy_path.exists():
            raise FileNotFoundError(
                f"Missing {qpy_path}\n"
                "First run 02_ideal_vqe.py successfully. It performs the "
                "PairVQE optimization and saves the actual optimized circuit."
            )

        qc = load_qpy(qpy_path)
        stem = output_dir / f"{fragment}_PairVQE_circuit"

        # 'fold' keeps a long circuit readable in a page-width figure.
        # The full circuit is preserved in QPY; folding only changes the drawing.
        fold = 120 if args.detail == "compact" else -1
        fig = qc.draw(
            output="mpl",
            style="bw",
            fold=fold,
            idle_wires=False,
            plot_barriers=False,
            cregbundle=False,
            scale=0.55 if args.detail == "compact" else 0.38,
        )

        # Increase canvas dimensions for dense circuits without changing gates.
        fig.set_size_inches(max(fig.get_figwidth(), 12), max(fig.get_figheight(), 4))
        fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
        plt.close(fig)

        metrics = (
            f"Fragment: {fragment}\n"
            f"Circuit name: {qc.name}\n"
            f"Qubits: {qc.num_qubits}\n"
            f"Classical bits: {qc.num_clbits}\n"
            f"Depth (Qiskit circuit depth): {qc.depth()}\n"
            f"Size (number of circuit instructions): {qc.size()}\n"
            f"Operations: {qc.count_ops()}\n"
            f"Source: {qpy_path.name}\n"
            f"Representation: logical/untranspiled PairVQE circuit\n"
        )
        stem.with_name(stem.name + "_metrics.txt").write_text(
            metrics, encoding="utf-8"
        )
        print(f"Saved: {stem}.png")
        print(f"Saved: {stem}.pdf")
        print(f"Saved: {stem}.svg")
        print(f"Saved: {stem}_metrics.txt")
        print(metrics)


if __name__ == "__main__":
    main()
