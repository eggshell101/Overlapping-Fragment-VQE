from pathlib import Path
import os
from pymol import cmd

# 1L2Y uses chain A. The script selects state 1 of the NMR ensemble.
OBJECT = "trpcage_1l2y"
CHAIN = "A"

# If your Desktop is redirected to OneDrive, change this path.
DESKTOP = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop"

# Inclusive, one-based residue ranges from the proposed topologies.
CANDIDATES = {
    "a": {
        "F1": (1, 9),
        "F2": (6, 14),
        "F3": (11, 18),
        "F4": (15, 20),
        "I12": (6, 9),
        "I23": (11, 14),
        "I34": (15, 18),
    },
    "b": {
        "F1": (1, 8),
        "F2": (6, 13),
        "F3": (11, 18),
        "F4": (16, 20),
        "I12": (6, 8),
        "I23": (11, 13),
        "I34": (16, 18),
    },
    "c": {
        "F1": (1, 8),
        "F2": (7, 12),
        "F3": (11, 18),
        "F4": (13, 20),
        "I12": (7, 8),
        "I23": (11, 12),
        "I34": (13, 18),
    },
}

# Fetch 1L2Y if it is not already loaded in PyMOL.
if OBJECT not in cmd.get_names("objects"):
    print("Fetching PDB 1L2Y into PyMOL...")
    cmd.do(f"fetch 1l2y, {OBJECT}, async=0")

if OBJECT not in cmd.get_names("objects"):
    raise RuntimeError(
        "Could not load 1L2Y. Check PyMOL's internet connection, then try: "
        f"fetch 1l2y, {OBJECT}, async=0"
    )

# Make the selected model explicit.
cmd.frame(1)

# Check that chain A has residues numbered 1–20.
residues = set()
inventory_selection = (
    f"{OBJECT} and polymer.protein and chain {CHAIN} and name CA"
)
cmd.iterate(
    inventory_selection,
    "residues.add((chain, resi, resn))",
    space={"residues": residues},
)

if not residues:
    raise RuntimeError(
        f"No protein alpha-carbons found on chain {CHAIN!r}."
    )

print("Chain A residue inventory:")
for chain, resi, resn in sorted(residues, key=lambda item: item[1]):
    print(f"  {chain}:{resi} {resn}")

bad_ids = [resi for _, resi, _ in residues if not resi.isdigit()]
if bad_ids:
    raise RuntimeError(
        f"Found nonnumeric residue IDs: {bad_ids}. "
        "Check the residue numbering before exporting."
    )

residue_numbers = sorted(int(resi) for _, resi, _ in residues)
if residue_numbers != list(range(1, 21)):
    raise RuntimeError(
        f"Expected chain {CHAIN} residues 1–20; found {residue_numbers}. "
        "Stop and check the numbering before using these ranges."
    )

folders = (
    "00_parent",
    "01_pymol_raw",
    "02_avogadro_capped",
    "03_xtb_optimized",
    "04_orca",
)

# Prepare output paths and refuse to overwrite existing files.
plans = {}
existing_files = []

for label, components in CANDIDATES.items():
    root = DESKTOP / f"trpcage-{label}"
    raw_dir = root / "01_pymol_raw"
    parent_copy = root / "00_parent" / "1L2Y_model1_parent.pdb"
    manifest = root / "manifest.txt"

    outputs = {
        name: raw_dir / f"{name}_res{start}-{end}_raw.pdb"
        for name, (start, end) in components.items()
    }

    for path in [parent_copy, manifest, *outputs.values()]:
        if path.exists():
            existing_files.append(str(path))

    plans[label] = {
        "root": root,
        "raw_dir": raw_dir,
        "parent_copy": parent_copy,
        "manifest": manifest,
        "outputs": outputs,
        "components": components,
    }

if existing_files:
    raise FileExistsError(
        "To avoid overwriting existing work, the script stopped. "
        "Existing files:\n" + "\n".join(existing_files)
    )

# Create the folders.
for plan in plans.values():
    for folder in folders:
        (plan["root"] / folder).mkdir(parents=True, exist_ok=True)

# Save the parent reference and each raw fragment/intersection.
for label, plan in plans.items():
    parent_selection = (
        f"{OBJECT} and polymer.protein and chain {CHAIN}"
    )
    cmd.save(
        str(plan["parent_copy"]),
        parent_selection,
        state=1,
        format="pdb",
    )

    manifest_lines = [
        f"Candidate: trpcage-{label}",
        "Source: RCSB PDB 1L2Y",
        f"PyMOL object: {OBJECT}",
        f"Chain: {CHAIN}",
        "NMR model/state: 1",
        "Residue numbering: 1–20, inclusive",
        "Raw PyMOL exports are uncapped.",
        "",
    ]

    for name, (start, end) in plan["components"].items():
        selection = (
            f"{OBJECT} and polymer.protein and chain {CHAIN} "
            f"and resi {start}-{end}"
        )

        expected_ca = end - start + 1
        observed_ca = cmd.count_atoms(f"({selection}) and name CA")
        if observed_ca != expected_ca:
            raise RuntimeError(
                f"{name} residues {start}-{end}: found {observed_ca} "
                f"alpha-carbons, expected {expected_ca}."
            )

        output = plan["outputs"][name]
        cmd.save(
            str(output),
            selection,
            state=1,
            format="pdb",
        )
        manifest_lines.append(
            f"{name}: residues {start}-{end}; file {output.name}"
        )

    plan["manifest"].write_text(
        "\n".join(manifest_lines) + "\n",
        encoding="utf-8",
    )
    print(f"Exported trpcage-{label} to: {plan['root']}")

print("All three candidate topologies were exported.")