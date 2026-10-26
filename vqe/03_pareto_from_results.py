#!/usr/bin/env python3
"""
03_pareto_from_results.py

Three-protein accuracy/resource analysis:

    (a) Chignolin
    (b) Trp-cage
    (c) 1UBQ

For each protein:

    Bars = VQE runtime (s)
    Line = |VQE-CASCI| deviation (kcal mol^-1)

The figure is strictly black-and-white and is intended
for manuscript use.

Outputs:

    analysis_output/three_protein_resource_accuracy.csv
    analysis_output/three_protein_resource_accuracy.png
    analysis_output/three_protein_resource_accuracy.pdf
"""

from pathlib import Path
import csv
import json

import matplotlib.pyplot as plt
import numpy as np


# ================================================================
# PATHS
# ================================================================

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "analysis_output"
OUT.mkdir(exist_ok=True)


# ================================================================
# JSON READER
# ================================================================

def read_json(path):

    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


# ================================================================
# CHIGNOLIN
# ================================================================

def load_chignolin():

    regions = [
        "F1",
        "F2",
        "F3",
        "I12",
        "I23",
    ]

    rows = []

    for region in regions:

        folder = ROOT / "chignolin" / region

        files = sorted(
            folder.glob("*_vqe.json")
        )

        if not files:
            raise FileNotFoundError(
                f"No VQE JSON found for Chignolin {region}"
            )

        d = read_json(files[0])

        rows.append({
            "protein": "Chignolin",
            "region": region,
            "runtime_seconds": float(
                d["runtime_seconds"]
            ),
            "error_kcal": abs(
                float(
                    d["vqe_error_kcal_vs_casci"]
                )
            ),
            "qubits": int(
                d["n_qubits"]
            ),
            "n_atoms": int(
                d["n_atoms"]
            ),
            "n_parameters": int(
                d["n_parameters"]
            ),
            "nfev": int(
                d["best_nfev"]
            ),
            "type": (
                "Primary"
                if region.startswith("F")
                else "Intersection"
            ),
        })

    return rows


# ================================================================
# TRP-CAGE
# ================================================================

def load_trp_cage():

    regions = [
        "F1",
        "F2",
        "F3",
        "F4",
        "I12",
        "I23",
        "I34",
    ]

    rows = []

    for region in regions:

        candidates = [
            ROOT
            / "vqe_results"
            / f"{region}_trp_opt_vqe.json",

            ROOT
            / "trp-cage"
            / region
            / f"{region}_trp_opt_vqe.json",

            ROOT
            / "trp-cage"
            / region
            / f"{region}_opt_vqe.json",
        ]

        path = None

        for candidate in candidates:

            if candidate.exists():

                path = candidate
                break

        if path is None:

            matches = list(
                ROOT.rglob(
                    f"{region}*trp*vqe.json"
                )
            )

            if not matches:

                matches = list(
                    ROOT.rglob(
                        f"{region}*vqe.json"
                    )
                )

            if matches:

                path = matches[0]

        if path is None:

            raise FileNotFoundError(
                f"No VQE JSON found for Trp-cage {region}"
            )

        d = read_json(path)

        rows.append({
            "protein": "Trp-cage",
            "region": region,
            "runtime_seconds": float(
                d["runtime_seconds"]
            ),
            "error_kcal": abs(
                float(
                    d["vqe_error_kcal_vs_casci"]
                )
            ),
            "qubits": int(
                d["n_qubits"]
            ),
            "n_atoms": int(
                d["n_atoms"]
            ),
            "n_parameters": int(
                d["n_parameters"]
            ),
            "nfev": int(
                d["best_nfev"]
            ),
            "type": (
                "Primary"
                if region.startswith("F")
                else "Intersection"
            ),
        })

    return rows


# ================================================================
# 1UBQ
# ================================================================

def load_1ubq():

    base = ROOT / "1ubq"

    if not base.exists():

        raise FileNotFoundError(
            "The 1ubq directory was not found."
        )

    files = sorted(
        base.rglob("*_vqe.json")
    )

    if not files:

        raise FileNotFoundError(
            "No *_vqe.json files found under 1ubq."
        )

    rows = []

    for path in files:

        name = path.stem

        if name.startswith("F"):

            region = name.split("_")[0]

        elif name.startswith("I"):

            region = name.split("_")[0]

        else:

            continue

        d = read_json(path)

        rows.append({
            "protein": "1UBQ",
            "region": region,
            "runtime_seconds": float(
                d["runtime_seconds"]
            ),
            "error_kcal": abs(
                float(
                    d["vqe_error_kcal_vs_casci"]
                )
            ),
            "qubits": int(
                d["n_qubits"]
            ),
            "n_atoms": int(
                d["n_atoms"]
            ),
            "n_parameters": int(
                d["n_parameters"]
            ),
            "nfev": int(
                d["best_nfev"]
            ),
            "type": (
                "Primary"
                if region.startswith("F")
                else "Intersection"
            ),
        })

    def sort_key(row):

        region = row["region"]

        if region.startswith("F"):

            return (
                0,
                int(region[1:])
            )

        return (
            1,
            region
        )

    rows.sort(
        key=sort_key
    )

    return rows


# ================================================================
# PARETO IDENTIFICATION
# ================================================================

def mark_pareto(rows):

    for i, a in enumerate(rows):

        dominated = False

        for j, b in enumerate(rows):

            if i == j:
                continue

            runtime_a = a["runtime_seconds"]
            error_a = a["error_kcal"]

            runtime_b = b["runtime_seconds"]
            error_b = b["error_kcal"]

            no_worse = (
                runtime_b <= runtime_a
                and
                error_b <= error_a
            )

            strictly_better = (
                runtime_b < runtime_a
                or
                error_b < error_a
            )

            if (
                no_worse
                and
                strictly_better
            ):

                dominated = True
                break

        a["pareto_optimal"] = not dominated


# ================================================================
# LOAD DATA
# ================================================================

print()
print("=" * 75)
print("LOADING THREE-PROTEIN VQE DATA")
print("=" * 75)

chignolin = load_chignolin()

print(
    f"Chignolin: {len(chignolin)} "
    "fragment/intersection calculations"
)

trp_cage = load_trp_cage()

print(
    f"Trp-cage: {len(trp_cage)} "
    "fragment/intersection calculations"
)

ubq = load_1ubq()

print(
    f"1UBQ: {len(ubq)} "
    "fragment/intersection calculations"
)


datasets = {
    "Chignolin": chignolin,
    "Trp-cage": trp_cage,
    "1UBQ": ubq,
}


# ================================================================
# PARETO FLAGS
# ================================================================

for dataset in datasets.values():

    mark_pareto(dataset)


# ================================================================
# SAVE COMBINED CSV
# ================================================================

csv_path = (
    OUT /
    "three_protein_resource_accuracy.csv"
)

with csv_path.open(
    "w",
    newline="",
    encoding="utf-8"
) as fh:

    fieldnames = [
        "protein",
        "region",
        "runtime_seconds",
        "error_kcal",
        "qubits",
        "n_atoms",
        "n_parameters",
        "nfev",
        "type",
        "pareto_optimal",
    ]

    writer = csv.DictWriter(
        fh,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for dataset in datasets.values():

        for row in dataset:

            writer.writerow(row)


# ================================================================
# PRINT DATA
# ================================================================

print()
print("=" * 75)
print("RESOURCE / ACCURACY SUMMARY")
print("=" * 75)

for protein, dataset in datasets.items():

    print()
    print(protein)
    print("-" * 75)

    for r in dataset:

        print(
            f"{r['region']:>5s}   "
            f"runtime = "
            f"{r['runtime_seconds']:9.2f} s   "
            f"error = "
            f"{r['error_kcal']:9.5f} kcal/mol   "
            f"qubits = "
            f"{r['qubits']:2d}   "
            f"Pareto = "
            f"{r['pareto_optimal']}"
        )


# ================================================================
# BLACK-AND-WHITE STYLE
# ================================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.linewidth": 1.6,

    "xtick.direction": "in",
    "ytick.direction": "in",

    "xtick.top": True,
    "ytick.right": True,

    "xtick.major.width": 1.3,
    "ytick.major.width": 1.3,

    "xtick.minor.width": 0.9,
    "ytick.minor.width": 0.9,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ================================================================
# FIGURE
# ================================================================

fig, axes = plt.subplots(
    nrows=1,
    ncols=3,
    figsize=(17, 6.8),
    squeeze=False,
)

axes = axes[0]


# ================================================================
# PANEL LOOP
# ================================================================

for panel_index, (
    ax,
    (protein, dataset)
) in enumerate(
    zip(
        axes,
        datasets.items()
    )
):

    x = np.arange(
        len(dataset)
    )

    runtime = np.array([
        r["runtime_seconds"]
        for r in dataset
    ])

    error = np.array([
        r["error_kcal"]
        for r in dataset
    ])


    # ------------------------------------------------------------
    # Runtime bars
    # ------------------------------------------------------------

    bars = ax.bar(
        x,
        runtime,
        width=0.68,
        facecolor="white",
        edgecolor="black",
        linewidth=1.5,
        zorder=2,
    )


    # Intersections receive hatching.
    for bar, row in zip(
        bars,
        dataset
    ):

        if row["type"] == "Intersection":

            bar.set_hatch("///")


    # ------------------------------------------------------------
    # Runtime axis
    # ------------------------------------------------------------

    ax.set_ylabel(
        "VQE runtime (s)",
        fontsize=14,
    )

    ax.set_xlabel(
        "Fragment / intersection",
        fontsize=13,
    )


    # ------------------------------------------------------------
    # X labels
    # ------------------------------------------------------------

    ax.set_xticks(x)

    ax.set_xticklabels(
        [
            r["region"]
            for r in dataset
        ],
        rotation=45,
        ha="right",
        fontsize=10,
    )


    # ------------------------------------------------------------
    # Error axis
    # ------------------------------------------------------------

    ax2 = ax.twinx()

    ax2.plot(
        x,
        error,
        color="black",
        linewidth=2.0,
        marker="o",
        markersize=6.5,
        markerfacecolor="white",
        markeredgecolor="black",
        markeredgewidth=1.5,
        zorder=5,
    )


    ax2.set_ylabel(
        r"|VQE--CASCI| "
        r"(kcal mol$^{-1}$)",
        fontsize=13,
    )


    # ------------------------------------------------------------
    # Error labels
    # ------------------------------------------------------------

    for xi, yi in zip(
        x,
        error
    ):

        ax2.annotate(
            f"{yi:.3f}",
            (
                xi,
                yi
            ),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )


    # ------------------------------------------------------------
    # Highlight Pareto points
    # ------------------------------------------------------------

    for xi, row in zip(
        x,
        dataset
    ):

        if row["pareto_optimal"]:

            ax2.scatter(
                xi,
                row["error_kcal"],
                marker="o",
                s=95,
                facecolors="none",
                edgecolors="black",
                linewidths=1.8,
                zorder=6,
            )


    # ------------------------------------------------------------
    # Panel title
    # ------------------------------------------------------------

    letters = [
        "(a)",
        "(b)",
        "(c)",
    ]

    ax.set_title(
        f"{letters[panel_index]} {protein}",
        fontsize=16,
        fontweight="bold",
        pad=10,
    )


    # ------------------------------------------------------------
    # Grid
    # ------------------------------------------------------------

    ax.grid(
        axis="y",
        linestyle=":",
        linewidth=0.7,
        color="0.78",
        zorder=1,
    )


    ax.set_axisbelow(True)


# ================================================================
# COMMON LEGEND
# ================================================================

# We create legend artists directly rather than using
# axes[0].bar([], []) which caused the previous failure.

from matplotlib.patches import Patch
from matplotlib.lines import Line2D


legend_primary = Patch(
    facecolor="white",
    edgecolor="black",
    linewidth=1.5,
    label="Primary fragment",
)

legend_intersection = Patch(
    facecolor="white",
    edgecolor="black",
    linewidth=1.5,
    hatch="///",
    label="Intersection",
)

legend_error = Line2D(
    [0],
    [0],
    color="black",
    linewidth=2.0,
    marker="o",
    markersize=6,
    markerfacecolor="white",
    markeredgecolor="black",
    label=r"|VQE--CASCI|",
)

legend_pareto = Line2D(
    [0],
    [0],
    color="black",
    linewidth=0,
    marker="o",
    markersize=8,
    markerfacecolor="none",
    markeredgecolor="black",
    label="Pareto-efficient point",
)


fig.legend(
    handles=[
        legend_primary,
        legend_intersection,
        legend_error,
        legend_pareto,
    ],
    loc="upper center",
    bbox_to_anchor=(
        0.5,
        1.015
    ),
    ncol=4,
    frameon=False,
    fontsize=11,
)


# ================================================================
# LAYOUT
# ================================================================

plt.tight_layout(
    rect=[
        0,
        0,
        1,
        0.92
    ]
)


# ================================================================
# SAVE
# ================================================================

png_path = (
    OUT /
    "three_protein_resource_accuracy.png"
)

pdf_path = (
    OUT /
    "three_protein_resource_accuracy.pdf"
)


plt.savefig(
    png_path,
    dpi=600,
    bbox_inches="tight",
)

plt.savefig(
    pdf_path,
    bbox_inches="tight",
)

plt.close()


# ================================================================
# FINAL
# ================================================================

print()
print("=" * 75)
print("FILES WRITTEN")
print("=" * 75)

print(
    csv_path
)

print(
    png_path
)

print(
    pdf_path
)

print()
print("Figure structure:")
print("  (a) Chignolin")
print("  (b) Trp-cage")
print("  (c) 1UBQ")
print()
print("Bars = VQE runtime")
print("Line = |VQE-CASCI| deviation")
print("Open circles = Pareto-efficient points")
print("Hatched bars = intersections")
print("Style = black and white")