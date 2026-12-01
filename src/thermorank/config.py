"""Pre-registered analysis constants for the ThermoRank study.

SOURCE OF TRUTH: reports/DECISIONS.md entry D-007 (pre-registered 2026-12-01,
before any evaluation ran). These values must NOT be edited after unblinding
on real S669 predictions; any necessary deviation must be logged as a NEW
decision in reports/DECISIONS.md and reported transparently in FINAL_REPORT.md.

Naming follows the thermodynamic convention: ddG is reported in kcal/mol and
NEGATIVE values mean stabilization (D-007; the per-source sign convention is
verified with reference mutations in Stage 1 before unblinding).
"""
from __future__ import annotations

# --- Ground truth: definition of a "stabilizing" mutation ------------------
THETA_STAB_PRIMARY: float = -0.5                     # kcal/mol (primary)
THETA_STAB_SENSITIVITY: tuple[float, float] = (-0.3, -1.0)  # sensitivity

# All thresholds evaluated by the pipeline (primary first).
THETAS: tuple[float, ...] = (-0.5, -0.3, -1.0)

# --- Decision budgets K (D-007) ----------------------------------------------
# Relative budgets: top k% of EACH protein's candidate list (per-protein).
K_RELATIVE: tuple[float, ...] = (0.01, 0.05, 0.10, 0.20)
# Absolute budgets: global top-K across the whole test pool.
K_ABSOLUTE: tuple[int, ...] = (5, 10, 20)

# --- Uncertainty (D-005: honest labelling) ------------------------------------
Z_LCB: float = 1.0             # z multiplier of the strategy-B lower confidence bound
CONFORMAL_ALPHA: float = 0.10  # 1 - target coverage (90% prediction intervals)
N_MC_DROPOUT: int = 20         # MC-dropout forward passes (proxy; D-005)
# Coefficient mapping cross-model disagreement (z-units) onto the kcal/mol
# scale when combining with ensemble std: u = sqrt(std^2 + (c * u_dis)^2).
U_DISAGREEMENT_COEFF: float = 1.0
# Base scale added to every mutation's uncertainty before conformal
# normalisation: half_width = q * (UQ_SCALE_BASE + u). Prevents zero-u items
# from receiving unreasonably tight "guarantees".
UQ_SCALE_BASE: float = 1.0

# --- Statistics (D-007) --------------------------------------------------------
N_BOOTSTRAP: int = 10_000
BOOTSTRAP_LEVEL: float = 0.95
RANDOM_SEED: int = 42

# --- Biology --------------------------------------------------------------------
AA_ALPHABET: frozenset[str] = frozenset("ACDEFGHIKLMNPQRSTVWY")
AA3_TO_AA1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
