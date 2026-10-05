#!/usr/bin/env python3
"""
General-purpose pure-VQE machine using B3LYP/def2-SVP orbitals for xTB-optimized PDB structures.

Input:
    An xTB-optimized PDB file.

Pipeline:
    PDB -> PySCF molecule -> B3LYP/def2-SVP -> active-space Hamiltonian
        -> symmetry-preserving VQE -> optional CASCI validation
        -> JSON result

Example:
    python vqe_machine.py --pdb trpcage_xtb.pdb

    python vqe_machine.py \
        --pdb F1.pdb \
        --active-electrons 6 \
        --active-orbitals 6 \
        --layers 2 \
        --restarts 10 \
        --maxiter 2000

Notes:
- This is deliberately PURE VQE: there is no ML correction.
- B3LYP/def2-SVP is used to generate the orbitals and molecular
  electronic-structure reference.
- D3BJ is NOT added to the VQE energy. D3BJ is an empirical dispersion
  correction to the DFT total energy and is reported/benchmarked separately
  when an external B3LYP-D3BJ calculation is available.
- CASCI is an independent validation/reference calculation and is
  not used by the VQE optimizer.
- The default ansatz preserves particle number and uses singlet-pair
  excitations. It is therefore not the unconstrained Ry-CNOT ansatz.
- The active-space Hamiltonian is constructed from a closed-shell RHF
  calculation. For a protein fragment, use a chemically sensible
  charge/multiplicity and active space.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

try:
    from pyscf import ao2mo, dft, gto, mcscf, scf
except ImportError as exc:
    raise SystemExit(
        "PySCF is required. Install it with: pip install pyscf"
    ) from exc

try:
    from scipy.optimize import minimize
except ImportError as exc:
    raise SystemExit(
        "SciPy is required. Install it with: pip install scipy"
    ) from exc


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HARTREE_TO_KCAL = 627.5094740631
BOHR_TO_ANGSTROM = 0.529177210903

# Atomic numbers for PDB elements when the element field is absent.
ELEMENT_Z = {
    "H": 1,
    "HE": 2,
    "LI": 3,
    "BE": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "NE": 10,
    "NA": 11,
    "MG": 12,
    "AL": 13,
    "SI": 14,
    "P": 15,
    "S": 16,
    "CL": 17,
    "AR": 18,
    "K": 19,
    "CA": 20,
    "SC": 21,
    "TI": 22,
    "V": 23,
    "CR": 24,
    "MN": 25,
    "FE": 26,
    "CO": 27,
    "NI": 28,
    "CU": 29,
    "ZN": 30,
    "GA": 31,
    "GE": 32,
    "AS": 33,
    "SE": 34,
    "BR": 35,
    "KR": 36,
    "RB": 37,
    "SR": 38,
    "Y": 39,
    "ZR": 40,
    "NB": 41,
    "MO": 42,
    "TC": 43,
    "RU": 44,
    "RH": 45,
    "PD": 46,
    "AG": 47,
    "CD": 48,
    "IN": 49,
    "SN": 50,
    "SB": 51,
    "TE": 52,
    "I": 53,
    "XE": 54,
}

# Minimal set needed for ordinary protein PDBs, but the parser supports
# many more elements through ELEMENT_Z.
COMMON_ELEMENTS = {"H", "C", "N", "O", "S", "P", "F", "CL", "BR", "I"}


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Atom:
    element: str
    x: float
    y: float
    z: float


@dataclass
class VQEResult:
    pdb: str
    basis: str
    charge: int
    multiplicity: int
    n_atoms: int
    n_electrons: int
    rhf_energy_hartree: float
    active_electrons: int
    active_orbitals: int
    n_qubits: int
    n_parameters: int
    layers: int
    vqe_energy_hartree: float
    vqe_error_kcal_vs_casci: float | None
    casci_energy_hartree: float | None
    particle_number: float
    s2: float
    spin_square_target: float
    best_optimizer_success: bool
    best_optimizer_message: str
    best_nfev: int
    restart_energies_hartree: List[float]
    restart_success: List[bool]
    runtime_seconds: float


# ---------------------------------------------------------------------------
# PDB input
# ---------------------------------------------------------------------------

def normalize_element(raw: str) -> str:
    """Normalize a PDB element field to an uppercase chemical symbol."""
    s = raw.strip().upper()
    if not s:
        return ""

    # PDB element symbols are one/two characters.
    if len(s) >= 2 and s[:2] in ELEMENT_Z:
        return s[:2]
    if s[0] in ELEMENT_Z:
        return s[0]

    return s


def infer_element_from_atom_name(atom_name: str) -> str:
    """
    Infer an element from an atom name when the PDB element column is blank.

    Handles common protein atom names:
        CA, CB, CG, N, O, H, HA, etc.
    """
    name = atom_name.strip().upper()
    if not name:
        return ""

    # Strip leading digits used by some hydrogen naming conventions.
    name = name.lstrip("0123456789")

    # Prefer two-letter symbols when clearly present.
    if len(name) >= 2 and name[:2] in ELEMENT_Z:
        return name[:2]

    return name[0] if name[0] in ELEMENT_Z else ""


def read_pdb(pdb_path: str | Path) -> List[Atom]:
    """
    Read ATOM/HETATM coordinates from a PDB file.

    Water molecules and all other HETATM records are retained. This is
    intentional: the VQE machine should operate on the molecular structure
    provided by the user rather than silently deleting chemistry.

    MSE-like residues and other heteroatoms are therefore supported as long
    as the PDB contains valid element information.
    """
    pdb_path = Path(pdb_path)
    if not pdb_path.exists():
        raise FileNotFoundError(f"PDB file not found: {pdb_path}")

    atoms: List[Atom] = []

    with pdb_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line_no, line in enumerate(fh, start=1):
            record = line[0:6].strip().upper()

            if record not in {"ATOM", "HETATM"}:
                continue

            # PDB fixed-width coordinate columns.
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid coordinates in {pdb_path} at line {line_no}: "
                    f"{line.rstrip()}"
                ) from exc

            element = normalize_element(line[76:78])
            if not element:
                element = infer_element_from_atom_name(line[12:16])

            if element not in ELEMENT_Z:
                raise ValueError(
                    f"Could not determine a supported element at "
                    f"{pdb_path}:{line_no}. "
                    f"Atom name={line[12:16].strip()!r}, "
                    f"element={line[76:78].strip()!r}"
                )

            atoms.append(Atom(element, x, y, z))

    if not atoms:
        raise ValueError(f"No ATOM/HETATM records found in {pdb_path}")

    return atoms


def pdb_to_pyscf_geometry(atoms: Sequence[Atom]) -> List[Tuple[str, Tuple[float, float, float]]]:
    return [
        (a.element, (a.x, a.y, a.z))
        for a in atoms
    ]


# ---------------------------------------------------------------------------
# Quantum chemistry
# ---------------------------------------------------------------------------

def build_molecule(
    atoms: Sequence[Atom],
    basis: str,
    charge: int,
    multiplicity: int,
) -> gto.Mole:
    spin = multiplicity - 1

    mol = gto.Mole()
    mol.atom = pdb_to_pyscf_geometry(atoms)
    mol.unit = "Angstrom"
    mol.basis = basis
    mol.charge = charge
    mol.spin = spin
    mol.verbose = 0
    mol.build()

    return mol


def run_b3lyp(
    mol: gto.Mole,
    max_cycle: int = 100,
    conv_tol: float = 1e-9,
):
    """
    Run B3LYP in the requested basis.

    Important:
    B3LYP is used to generate the molecular orbitals from which the
    active-space Hamiltonian is constructed. The subsequent VQE solves
    the explicit electronic Hamiltonian in that active space.

    D3BJ is NOT part of the quantum Hamiltonian here. It is an empirical
    dispersion correction to a DFT total energy and should not be silently
    folded into the VQE energy. If a B3LYP-D3BJ benchmark is available from
    ORCA, it should be compared separately.
    """
    if mol.spin == 0:
        mf = dft.RKS(mol)
    else:
        mf = dft.UKS(mol)

    mf.xc = "B3LYP"
    mf.max_cycle = max_cycle
    mf.conv_tol = conv_tol

    # Tight numerical integration settings for reproducible molecular
    # orbital generation.
    mf.grids.level = 3

    mf.kernel()

    if not mf.converged:
        raise RuntimeError("B3LYP calculation did not converge.")

    return mf


def validate_active_space(
    mf,
    active_electrons: int,
    active_orbitals: int,
) -> None:
    """
    Validate the requested active space.

    The current implementation uses a closed-shell spatial-orbital active
    space, so an even number of active electrons is required.
    """
    if active_electrons <= 0:
        raise ValueError("active-electrons must be > 0.")

    if active_orbitals <= 0:
        raise ValueError("active-orbitals must be > 0.")

    if active_electrons % 2 != 0:
        raise ValueError(
            "The current singlet-pair VQE ansatz requires an even number "
            "of active electrons."
        )

    if active_electrons > 2 * active_orbitals:
        raise ValueError(
            "active-electrons cannot exceed 2 * active-orbitals."
        )

    if active_orbitals > mf.mo_coeff.shape[1]:
        raise ValueError(
            f"Requested {active_orbitals} active orbitals, but only "
            f"{mf.mo_coeff.shape[1]} RHF orbitals are available."
        )

    if mf.mo_coeff.shape[1] < active_orbitals:
        raise ValueError("Not enough molecular orbitals for active space.")


def make_active_space(
    mf,
    active_electrons: int,
    active_orbitals: int,
):
    """
    Construct a simple frontier active space.

    For a closed-shell B3LYP reference, occupied orbitals are:
        nocc = nelec // 2

    The active space is chosen around the HOMO/LUMO boundary:
    - retain the highest occupied active_electrons/2 orbitals
    - retain enough virtual orbitals to reach active_orbitals total

    This is deliberately transparent rather than pretending to be a
    chemically optimal active-space selector.
    """
    validate_active_space(mf, active_electrons, active_orbitals)

    nocc = mf.mol.nelectron // 2
    n_act_occ = active_electrons // 2
    n_act_virt = active_orbitals - n_act_occ

    if n_act_occ > nocc:
        raise ValueError(
            f"Requested {n_act_occ} active occupied orbitals, but the "
            f"system has only {nocc} occupied spatial orbitals."
        )

    nvirt = mf.mo_coeff.shape[1] - nocc
    if n_act_virt > nvirt:
        raise ValueError(
            f"Requested {n_act_virt} active virtual orbitals, but only "
            f"{nvirt} virtual spatial orbitals are available."
        )

    occ_indices = list(range(nocc - n_act_occ, nocc))
    virt_indices = list(range(nocc, nocc + n_act_virt))
    active_indices = occ_indices + virt_indices

    mo = mf.mo_coeff[:, active_indices]
    mo_energy = mf.mo_energy[active_indices]

    return mo, mo_energy, active_indices


def build_active_space_hamiltonian(
    mf,
    mo_active: np.ndarray,
    active_electrons: int,
):
    """
    Build the active-space second-quantized Hamiltonian in a spatial-orbital
    representation.

    H = E_core + sum_pq h_pq E_pq
        + 1/2 sum_pqrs (pq|rs) E_pq E_rs

    where E_pq = sum_sigma a†_{p sigma} a_{q sigma}.

    The returned one- and two-electron integrals are spatial-orbital
    integrals. The VQE evaluator below constructs the corresponding
    spin-orbital Hamiltonian exactly.
    """
    n_act = mo_active.shape[1]

    # AO one-electron Hamiltonian.
    hcore_ao = mf.get_hcore()
    h1 = mo_active.T @ hcore_ao @ mo_active

    # Spatial-orbital ERIs in chemist notation: (pq|rs).
    eri = ao2mo.kernel(mf.mol, mo_active)
    eri = ao2mo.restore(1, eri, n_act)

    # Core energy: nuclear repulsion + doubly occupied inactive orbitals.
    nocc = mf.mol.nelectron // 2
    active_occ = active_electrons // 2
    n_inactive_occ = nocc - active_occ

    if n_inactive_occ > 0:
        inactive_indices = list(range(n_inactive_occ))
        mo_inactive = mf.mo_coeff[:, inactive_indices]

        hcore_ao = mf.get_hcore()
        h_inactive = mo_inactive.T @ hcore_ao @ mo_inactive
        eri_inactive = ao2mo.kernel(mf.mol, mo_inactive)
        eri_inactive = ao2mo.restore(
            1, eri_inactive, n_inactive_occ
        )

        e_core = mf.mol.energy_nuc()

        # Closed-shell inactive core energy:
        # 2 sum_i h_ii + sum_ij [2(ii|jj) - (ij|ji)]
        e_core += 2.0 * np.trace(h_inactive)

        for i in range(n_inactive_occ):
            for j in range(n_inactive_occ):
                e_core += (
                    2.0 * eri_inactive[
                        i, i, j, j
                    ]
                    - eri_inactive[
                        i, j, j, i
                    ]
                )
    else:
        e_core = mf.mol.energy_nuc()

    # Transform the one-electron part to include inactive-core Coulomb and
    # exchange contributions.
    if n_inactive_occ > 0:
        # Build mixed integrals using AO->MO transformation.
        mo_inactive = mf.mo_coeff[:, :n_inactive_occ]
        # Request the full (non-packed) tensor explicitly.  PySCF's
        # default AO->MO integral transformation may return symmetry-packed
        # data when repeated MO coefficient blocks are present, which cannot
        # be reshaped directly to (p,q,i,j).
        eri_mixed = ao2mo.kernel(
            mf.mol,
            (mo_active, mo_active, mo_inactive, mo_inactive),
            compact=False,
        )
        eri_mixed = np.asarray(eri_mixed).reshape(
            n_act, n_act, n_inactive_occ, n_inactive_occ
        )

        for p in range(n_act):
            for q in range(n_act):
                for i in range(n_inactive_occ):
                    h1[p, q] += (
                        2.0 * eri_mixed[p, q, i, i]
                    )

        # Exchange requires (p i | i q).
        eri_exchange = ao2mo.kernel(
            mf.mol,
            (mo_active, mo_inactive, mo_inactive, mo_active),
            compact=False,
        )
        eri_exchange = np.asarray(eri_exchange).reshape(
            n_act,
            n_inactive_occ,
            n_inactive_occ,
            n_act,
        )

        for p in range(n_act):
            for q in range(n_act):
                for i in range(n_inactive_occ):
                    h1[p, q] -= eri_exchange[
                        p, i, i, q
                    ]

    return e_core, h1, eri


# ---------------------------------------------------------------------------
# Fock-space utilities
# ---------------------------------------------------------------------------

def popcount(x: int) -> int:
    return x.bit_count()


def apply_annihilation(state: int, orbital: int):
    bit = 1 << orbital
    if not (state & bit):
        return None

    sign = -1 if (popcount(state & (bit - 1)) % 2) else 1
    return state ^ bit, sign


def apply_creation(state: int, orbital: int):
    bit = 1 << orbital
    if state & bit:
        return None

    sign = -1 if (popcount(state & (bit - 1)) % 2) else 1
    return state | bit, sign


def apply_one_body(
    state: int,
    p: int,
    q: int,
):
    """
    Apply a†_p a_q to a determinant.
    """
    result = apply_annihilation(state, q)
    if result is None:
        return None

    state1, sign1 = result

    result = apply_creation(state1, p)
    if result is None:
        return None

    state2, sign2 = result
    return state2, sign1 * sign2


def apply_two_body(
    state: int,
    p: int,
    q: int,
    r: int,
    s: int,
):
    """
    Apply a†_p a†_q a_s a_r.

    The order follows the operator product acting from right to left.
    """
    result = apply_annihilation(state, r)
    if result is None:
        return None
    state1, sign1 = result

    result = apply_annihilation(state1, s)
    if result is None:
        return None
    state2, sign2 = result

    result = apply_creation(state2, q)
    if result is None:
        return None
    state3, sign3 = result

    result = apply_creation(state3, p)
    if result is None:
        return None
    state4, sign4 = result

    return state4, sign1 * sign2 * sign3 * sign4


def generate_fixed_nelectron_basis(
    n_spin_orbitals: int,
    n_electrons: int,
) -> List[int]:
    if n_electrons < 0 or n_electrons > n_spin_orbitals:
        raise ValueError("Invalid electron count.")

    basis = []
    for state in range(1 << n_spin_orbitals):
        if popcount(state) == n_electrons:
            basis.append(state)
    return basis


def determinant_index_map(basis: Sequence[int]):
    return {det: i for i, det in enumerate(basis)}


# ---------------------------------------------------------------------------
# Exact active-space Hamiltonian
# ---------------------------------------------------------------------------

class ActiveHamiltonian:
    """
    Matrix-based active-space Hamiltonian.

    This is intended for small active spaces such as 6e/6o.
    It makes the VQE experiment transparent and reproducible.
    """

    def __init__(
        self,
        h1_spatial: np.ndarray,
        eri_spatial: np.ndarray,
        e_core: float,
        n_electrons: int,
    ):
        self.h1 = np.asarray(h1_spatial)
        self.eri = np.asarray(eri_spatial)
        self.e_core = float(e_core)
        self.n_spatial = self.h1.shape[0]
        self.n_spin = 2 * self.n_spatial
        self.n_electrons = int(n_electrons)

        self.basis = generate_fixed_nelectron_basis(
            self.n_spin,
            self.n_electrons,
        )
        self.index = determinant_index_map(self.basis)

        self.matrix = self._build_matrix()

    def spin_index(self, spatial: int, spin: int) -> int:
        # spin = 0 alpha, 1 beta
        return 2 * spatial + spin

    def spin_orbital_h1(self, p: int, q: int) -> float:
        sp = p // 2
        sq = q // 2
        return self.h1[sp, sq]

    def spin_orbital_eri(
        self,
        p: int,
        q: int,
        r: int,
        s: int,
    ) -> float:
        """
        Spin-orbital two-electron integral (pq|rs).
        """
        sp, sq = p // 2, q // 2
        sr, ss = r // 2, s // 2

        spin_p = p % 2
        spin_q = q % 2
        spin_r = r % 2
        spin_s = s % 2

        # eri is in chemist notation (pq|rs). In the spin-orbital
        # representation, p and q belong to electron 1 and therefore must
        # have the same spin; r and s belong to electron 2 and must have the
        # same spin.
        if spin_p != spin_q or spin_r != spin_s:
            return 0.0

        return self.eri[sp, sq, sr, ss]

    def _build_matrix(self) -> np.ndarray:
        dim = len(self.basis)
        H = np.zeros((dim, dim), dtype=float)

        # Nuclear + inactive-core contribution.
        H[np.diag_indices(dim)] += self.e_core

        # One-body contribution.
        for j, det in enumerate(self.basis):
            for p in range(self.n_spin):
                for q in range(self.n_spin):
                    coeff = self.spin_orbital_h1(p, q)
                    if abs(coeff) < 1e-14:
                        continue

                    result = apply_one_body(det, p, q)
                    if result is None:
                        continue

                    det2, sign = result
                    i = self.index[det2]
                    H[i, j] += coeff * sign

        # Two-body contribution:
        # 1/2 * sum_pqrs (pq|rs) a†_p a†_r a_s a_q
        for j, det in enumerate(self.basis):
            for p in range(self.n_spin):
                for q in range(self.n_spin):
                    for r in range(self.n_spin):
                        for s in range(self.n_spin):
                            eri = self.spin_orbital_eri(
                                p, q, r, s
                            )
                            if abs(eri) < 1e-14:
                                continue

                            result = apply_two_body(
                                det,
                                p,
                                r,
                                q,
                                s,
                            )
                            if result is None:
                                continue

                            det2, sign = result
                            i = self.index[det2]
                            H[i, j] += 0.5 * eri * sign

        # Numerical Hermitization.
        H = 0.5 * (H + H.T)
        return H

    def hf_state(self) -> np.ndarray:
        """
        Closed-shell HF determinant in the active orbitals:
        first n_active_electrons/2 spatial orbitals, alpha+beta.
        """
        n_occ_spatial = self.n_electrons // 2

        state = 0
        for p in range(n_occ_spatial):
            state |= 1 << self.spin_index(p, 0)
            state |= 1 << self.spin_index(p, 1)

        vec = np.zeros(len(self.basis))
        vec[self.index[state]] = 1.0
        return vec

    def energy(self, state: np.ndarray) -> float:
        return float(np.real(np.vdot(state, self.matrix @ state)))


# ---------------------------------------------------------------------------
# Symmetry-preserving VQE ansatz
# ---------------------------------------------------------------------------

class PairVQEAnsatz:
    """
    Number-preserving singlet-pair ansatz.

    Each layer contains:
        1. pair-excitation rotations
        2. orbital rotations between spatial orbitals

    The state remains in the fixed-N Hilbert space.

    Pair excitation:
        exp(theta * (P_a^† P_i - P_i^† P_a))

    where P_p^† = a†_{pα} a†_{pβ}.

    Orbital rotations are implemented as a real orthogonal transformation
    of the spatial orbital basis followed by determinant action. For
    robustness and transparency, this implementation applies each
    elementary orbital rotation directly in determinant space.
    """

    def __init__(
        self,
        ham: ActiveHamiltonian,
        layers: int = 2,
    ):
        self.ham = ham
        self.n = ham.n_spatial
        self.layers = layers

        # Pair excitations between occupied and virtual spatial orbitals
        # relative to the HF active reference.
        nocc = ham.n_electrons // 2
        self.pair_excitations = [
            (i, a)
            for i in range(nocc)
            for a in range(nocc, self.n)
        ]

        # Adjacent spatial orbital rotations.
        self.orbital_rotations = [
            (p, p + 1)
            for p in range(self.n - 1)
        ]

        self.params_per_layer = (
            len(self.pair_excitations)
            + len(self.orbital_rotations)
        )
        self.n_parameters = self.layers * self.params_per_layer

    def random_parameters(
        self,
        rng: np.random.Generator,
        scale: float = 0.05,
    ):
        return rng.normal(
            0.0,
            scale,
            self.n_parameters,
        )

    def _apply_pair_rotation(
        self,
        vec: np.ndarray,
        i: int,
        a: int,
        theta: float,
    ) -> np.ndarray:
        """
        Apply exp(theta(K-K†)) in the determinant basis.

        For each determinant pair connected by a pair excitation, this is
        exactly a two-dimensional rotation.
        """
        out = vec.copy()

        ia = self.ham.spin_index(i, 0)
        ib = self.ham.spin_index(i, 1)
        aa = self.ham.spin_index(a, 0)
        ab = self.ham.spin_index(a, 1)

        for idx, det in enumerate(self.ham.basis):
            # Source: occupied pair i, empty pair a.
            if (
                (det & (1 << ia))
                and (det & (1 << ib))
                and not (det & (1 << aa))
                and not (det & (1 << ab))
            ):
                det_exc = det
                det_exc &= ~(1 << ia)
                det_exc &= ~(1 << ib)
                det_exc |= (1 << aa)
                det_exc |= (1 << ab)

                j = self.ham.index.get(det_exc)
                if j is None:
                    continue

                c0 = vec[idx]
                c1 = vec[j]

                out[idx] = math.cos(theta) * c0 - math.sin(theta) * c1
                out[j] = math.sin(theta) * c0 + math.cos(theta) * c1

        return out

    def _apply_single_excitation(
        self,
        vec: np.ndarray,
        p: int,
        q: int,
        spin: int,
        theta: float,
    ) -> np.ndarray:
        """
        Apply exp(theta(a†_q a_p - a†_p a_q)).
        """
        out = vec.copy()
        pso = self.ham.spin_index(p, spin)
        qso = self.ham.spin_index(q, spin)

        for idx, det in enumerate(self.ham.basis):
            if (det & (1 << pso)) and not (det & (1 << qso)):
                det2 = det ^ (1 << pso) ^ (1 << qso)
                j = self.ham.index.get(det2)
                if j is None:
                    continue

                # Fermionic phase of a†_q a_p.
                result = apply_one_body(det, qso, pso)
                if result is None:
                    continue

                _, sign = result

                c0 = vec[idx]
                c1 = vec[j]

                s = float(sign)
                out[idx] = math.cos(theta) * c0 - s * math.sin(theta) * c1
                out[j] = s * math.sin(theta) * c0 + math.cos(theta) * c1

        return out

    def _apply_orbital_rotation(
        self,
        vec: np.ndarray,
        p: int,
        q: int,
        theta: float,
    ) -> np.ndarray:
        out = self._apply_single_excitation(
            vec, p, q, 0, theta
        )
        out = self._apply_single_excitation(
            out, p, q, 1, theta
        )
        return out

    def state(self, params: Sequence[float]) -> np.ndarray:
        params = np.asarray(params, dtype=float)

        if len(params) != self.n_parameters:
            raise ValueError(
                f"Expected {self.n_parameters} parameters, "
                f"got {len(params)}."
            )

        state = self.ham.hf_state()
        k = 0

        for _layer in range(self.layers):
            for i, a in self.pair_excitations:
                state = self._apply_pair_rotation(
                    state, i, a, params[k]
                )
                k += 1

            for p, q in self.orbital_rotations:
                state = self._apply_orbital_rotation(
                    state, p, q, params[k]
                )
                k += 1

        norm = np.linalg.norm(state)
        if norm < 1e-14:
            raise RuntimeError("Ansatz produced a zero-norm state.")

        return state / norm


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def particle_number_expectation(
    state: np.ndarray,
    basis: Sequence[int],
) -> float:
    values = np.array([popcount(det) for det in basis], dtype=float)
    return float(np.sum(np.abs(state) ** 2 * values))


def spin_square_matrix(
    ham: ActiveHamiltonian,
) -> np.ndarray:
    """
    Construct S^2 in the fixed-N determinant basis.

    S^2 = Sz^2 + 1/2(S+S- + S-S+)

    For a fixed-N state this provides an independent spin diagnostic.
    """
    dim = len(ham.basis)
    S2 = np.zeros((dim, dim), dtype=float)

    # Sz is diagonal.
    sz_values = []
    for det in ham.basis:
        n_alpha = 0
        n_beta = 0

        for p in range(ham.n_spatial):
            if det & (1 << ham.spin_index(p, 0)):
                n_alpha += 1
            if det & (1 << ham.spin_index(p, 1)):
                n_beta += 1

        sz_values.append(0.5 * (n_alpha - n_beta))

    sz_values = np.asarray(sz_values)
    S2 += np.diag(sz_values ** 2)

    # S+ = sum_p a†_{pα} a_{pβ}
    # S- = sum_p a†_{pβ} a_{pα}
    # Build S+ and S-.
    Sp = np.zeros((dim, dim), dtype=float)
    Sm = np.zeros((dim, dim), dtype=float)

    for j, det in enumerate(ham.basis):
        for p in range(ham.n_spatial):
            alpha = ham.spin_index(p, 0)
            beta = ham.spin_index(p, 1)

            r = apply_one_body(det, alpha, beta)
            if r is not None:
                det2, sign = r
                Sp[ham.index[det2], j] += sign

            r = apply_one_body(det, beta, alpha)
            if r is not None:
                det2, sign = r
                Sm[ham.index[det2], j] += sign

    S2 += 0.5 * (Sp @ Sm + Sm @ Sp)
    return 0.5 * (S2 + S2.T)


def compute_s2(
    state: np.ndarray,
    s2_matrix: np.ndarray,
) -> float:
    return float(np.real(np.vdot(state, s2_matrix @ state)))


# ---------------------------------------------------------------------------
# VQE
# ---------------------------------------------------------------------------

def run_vqe(
    ham: ActiveHamiltonian,
    layers: int,
    restarts: int,
    maxiter: int,
    seed: int,
    initial_scale: float,
):
    ansatz = PairVQEAnsatz(ham, layers=layers)
    rng = np.random.default_rng(seed)

    best_energy = math.inf
    best_params = None
    best_result = None

    restart_energies = []
    restart_success = []

    hf_state = ham.hf_state()
    hf_energy = ham.energy(hf_state)

    def objective(params):
        state = ansatz.state(params)
        return ham.energy(state)

    # First restart starts at the exact HF reference.
    starts = [np.zeros(ansatz.n_parameters)]

    for _ in range(max(0, restarts - 1)):
        starts.append(
            ansatz.random_parameters(
                rng,
                scale=initial_scale,
            )
        )

    for restart_id, x0 in enumerate(starts, start=1):
        result = minimize(
            objective,
            x0,
            method="COBYLA",
            options={
                "maxiter": maxiter,
                "rhobeg": 0.1,
                "tol": 1e-8,
                "disp": False,
            },
        )

        energy = float(result.fun)
        restart_energies.append(energy)
        restart_success.append(bool(result.success))

        if energy < best_energy:
            best_energy = energy
            best_params = np.asarray(result.x, dtype=float)
            best_result = result

        print(
            f"  restart {restart_id:2d}/{restarts}: "
            f"E = {energy:.12f} Ha | "
            f"success={result.success} | "
            f"nfev={getattr(result, 'nfev', -1)}"
        )

    if best_params is None or best_result is None:
        raise RuntimeError("VQE produced no valid optimization result.")

    best_state = ansatz.state(best_params)

    return {
        "ansatz": ansatz,
        "hf_energy": hf_energy,
        "vqe_energy": best_energy,
        "vqe_state": best_state,
        "best_params": best_params,
        "best_result": best_result,
        "restart_energies": restart_energies,
        "restart_success": restart_success,
    }


# ---------------------------------------------------------------------------
# CASCI validation
# ---------------------------------------------------------------------------

def run_casci(
    mf,
    active_electrons: int,
    active_orbitals: int,
) -> float:
    """
    Independent CASCI calculation in the same active space.

    CASCI is NOT used in the VQE optimization. It is only a reference for
    evaluating how accurately the VQE solves the selected active-space
    Hamiltonian.
    """
    mc = mcscf.CASCI(
        mf,
        active_orbitals,
        active_electrons,
    )
    mc.verbose = 0
    mc.max_cycle_macro = 100
    mc.kernel()

    if not mc.converged:
        print(
            "WARNING: CASCI reported non-convergence.",
            file=sys.stderr,
        )

    return float(mc.e_tot)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_json(result: VQEResult, path: Path):
    path.write_text(
        json.dumps(
            asdict(result),
            indent=2,
        ),
        encoding="utf-8",
    )


def append_csv(result: VQEResult, path: Path):
    data = asdict(result)

    # Lists are serialized into compact JSON strings for CSV.
    data["restart_energies_hartree"] = json.dumps(
        data["restart_energies_hartree"]
    )
    data["restart_success"] = json.dumps(
        data["restart_success"]
    )

    exists = path.exists()

    with path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=list(data.keys()),
        )

        if not exists:
            writer.writeheader()

        writer.writerow(data)


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "General-purpose pure-VQE machine for xTB-optimized PDB files."
        )
    )

    parser.add_argument(
        "--pdb",
        required=True,
        help="Input xTB-optimized PDB file.",
    )

    parser.add_argument(
        "--basis",
        default="def2-svp",
        help="PySCF basis set (default: def2-svp).",
    )

    parser.add_argument(
        "--charge",
        type=int,
        default=0,
        help="Molecular charge (default: 0).",
    )

    parser.add_argument(
        "--multiplicity",
        type=int,
        default=1,
        help="Spin multiplicity (default: 1, singlet).",
    )

    parser.add_argument(
        "--active-electrons",
        type=int,
        default=6,
        help="Number of active electrons (default: 6).",
    )

    parser.add_argument(
        "--active-orbitals",
        type=int,
        default=6,
        help="Number of active spatial orbitals (default: 6).",
    )

    parser.add_argument(
        "--layers",
        type=int,
        default=2,
        help="Number of VQE ansatz layers (default: 2).",
    )

    parser.add_argument(
        "--restarts",
        type=int,
        default=10,
        help="Number of COBYLA restarts (default: 10).",
    )

    parser.add_argument(
        "--maxiter",
        type=int,
        default=2000,
        help="Maximum COBYLA evaluations per restart (default: 2000).",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=151,
        help="Random seed (default: 151).",
    )

    parser.add_argument(
        "--initial-scale",
        type=float,
        default=0.05,
        help="Std. dev. of random initial parameters.",
    )

    parser.add_argument(
        "--no-casci",
        action="store_true",
        help="Skip CASCI validation.",
    )

    parser.add_argument(
        "--d3bj-note",
        action="store_true",
        help=(
            "Print a reminder that D3BJ is not included in the VQE "
            "Hamiltonian. The VQE is based on the explicit electronic "
            "Hamiltonian constructed from B3LYP/def2-SVP orbitals."
        ),
    )

    parser.add_argument(
        "--output-dir",
        default="vqe_results",
        help="Directory for JSON/CSV output.",
    )

    args = parser.parse_args()

    if args.d3bj_note:
        print(
            "\nNOTE: This is VQE in the def2-SVP electronic Hamiltonian "
            "using B3LYP orbitals. D3BJ is not included in the VQE "
            "Hamiltonian.\n"
        )

    if args.layers <= 0:
        raise SystemExit("--layers must be > 0.")
    if args.restarts <= 0:
        raise SystemExit("--restarts must be > 0.")
    if args.maxiter <= 0:
        raise SystemExit("--maxiter must be > 0.")
    if args.multiplicity <= 0:
        raise SystemExit("--multiplicity must be > 0.")

    start_time = time.time()

    pdb_path = Path(args.pdb)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("GENERAL-PURPOSE PURE VQE MACHINE — B3LYP/def2-SVP")
    print("=" * 78)
    print(f"PDB:                 {pdb_path}")
    print(f"Basis:               {args.basis}")
    print(f"Charge:              {args.charge}")
    print(f"Multiplicity:        {args.multiplicity}")
    print(f"Active electrons:    {args.active_electrons}")
    print(f"Active orbitals:     {args.active_orbitals}")
    print(f"VQE layers:          {args.layers}")
    print(f"Restarts:            {args.restarts}")
    print(f"Max evaluations:     {args.maxiter}")
    print(f"Seed:                {args.seed}")
    print("=" * 78)

    # 1. PDB
    print("\n[1/6] Reading PDB...")
    atoms = read_pdb(pdb_path)
    print(f"  atoms = {len(atoms)}")

    # 2. PySCF molecule
    print("\n[2/6] Building molecular system...")
    mol = build_molecule(
        atoms,
        basis=args.basis,
        charge=args.charge,
        multiplicity=args.multiplicity,
    )

    print(f"  electrons = {mol.nelectron}")
    print(f"  AO basis functions = {mol.nao_nr()}")

    # 3. RHF
    print("\n[3/6] Running B3LYP...")
    mf = run_b3lyp(mol)

    print(f"  converged = {mf.converged}")
    print(f"  B3LYP energy = {mf.e_tot:.12f} Ha")

    # 4. Active-space Hamiltonian
    print("\n[4/6] Building active-space Hamiltonian...")
    mo_active, mo_energy, active_indices = make_active_space(
        mf,
        args.active_electrons,
        args.active_orbitals,
    )

    e_core, h1, eri = build_active_space_hamiltonian(
        mf,
        mo_active,
        args.active_electrons,
    )

    ham = ActiveHamiltonian(
        h1,
        eri,
        e_core,
        args.active_electrons,
    )

    print(f"  active orbitals = {ham.n_spatial}")
    print(f"  active spin orbitals = {ham.n_spin}")
    print(f"  active electrons = {ham.n_electrons}")
    print(f"  VQE Hilbert dimension = {len(ham.basis)}")
    print(f"  active MO indices = {active_indices}")

    # 5. Pure VQE
    print("\n[5/6] Running PURE VQE...")
    vqe = run_vqe(
        ham,
        layers=args.layers,
        restarts=args.restarts,
        maxiter=args.maxiter,
        seed=args.seed,
        initial_scale=args.initial_scale,
    )

    vqe_state = vqe["vqe_state"]

    s2_matrix = spin_square_matrix(ham)
    n_expect = particle_number_expectation(
        vqe_state,
        ham.basis,
    )
    s2 = compute_s2(vqe_state, s2_matrix)

    target_s2 = (
        (args.multiplicity - 1) / 2
        * ((args.multiplicity - 1) / 2 + 1)
    )

    # 6. CASCI validation
    casci_energy = None
    error_kcal = None

    print("\n[6/6] Independent validation...")
    if not args.no_casci:
        casci_energy = run_casci(
            mf,
            args.active_electrons,
            args.active_orbitals,
        )

        error_kcal = (
            vqe["vqe_energy"] - casci_energy
        ) * HARTREE_TO_KCAL

        print(f"  CASCI energy = {casci_energy:.12f} Ha")
        print(
            f"  VQE-CASCI error = "
            f"{error_kcal:+.6f} kcal/mol"
        )
    else:
        print("  CASCI skipped.")

    runtime = time.time() - start_time

    print("\n" + "=" * 78)
    print("RESULT")
    print("=" * 78)
    print(f"B3LYP energy:        {mf.e_tot:.12f} Ha")
    print(f"VQE energy:          {vqe['vqe_energy']:.12f} Ha")

    if casci_energy is not None:
        print(f"CASCI energy:        {casci_energy:.12f} Ha")
        print(f"VQE-CASCI error:     {error_kcal:+.6f} kcal/mol")

    print(f"<N>:                 {n_expect:.10f}")
    print(f"<S^2>:               {s2:.10f}")
    print(f"target <S^2>:        {target_s2:.10f}")
    print(f"runtime:             {runtime:.2f} s")
    print("=" * 78)

    result = VQEResult(
        pdb=str(pdb_path.resolve()),
        basis=args.basis,
        charge=args.charge,
        multiplicity=args.multiplicity,
        n_atoms=len(atoms),
        n_electrons=mol.nelectron,
        rhf_energy_hartree=float(mf.e_tot),
        active_electrons=args.active_electrons,
        active_orbitals=args.active_orbitals,
        n_qubits=ham.n_spin,
        n_parameters=vqe["ansatz"].n_parameters,
        layers=args.layers,
        vqe_energy_hartree=float(vqe["vqe_energy"]),
        vqe_error_kcal_vs_casci=(
            float(error_kcal)
            if error_kcal is not None
            else None
        ),
        casci_energy_hartree=(
            float(casci_energy)
            if casci_energy is not None
            else None
        ),
        particle_number=float(n_expect),
        s2=float(s2),
        spin_square_target=float(target_s2),
        best_optimizer_success=bool(
            vqe["best_result"].success
        ),
        best_optimizer_message=str(
            vqe["best_result"].message
        ),
        best_nfev=int(
            getattr(vqe["best_result"], "nfev", -1)
        ),
        restart_energies_hartree=[
            float(x) for x in vqe["restart_energies"]
        ],
        restart_success=[
            bool(x) for x in vqe["restart_success"]
        ],
        runtime_seconds=float(runtime),
    )

    stem = pdb_path.stem
    json_path = output_dir / f"{stem}_vqe.json"
    csv_path = output_dir / "vqe_results.csv"

    write_json(result, json_path)
    append_csv(result, csv_path)

    print("\nSaved:")
    print(f"  {json_path}")
    print(f"  {csv_path}")


if __name__ == "__main__":
    main()
