"""ThermoMPNN adapter running the OFFICIAL model on our mutation records.

Faithfulness rules (hard):
- The model, its config and the position mapping replicate the official
  ``custom_inference.py`` / ``ddgBenchDataset`` path of Kuhlman-Lab/ThermoMPNN
  (Dieckhaus et al., PNAS 2024). No re-training, no fine-tuning.
- The output convention is the model's own: ddG in kcal/mol where NEGATIVE
  means stabilizing (verified in Stage 1 against the official
  ``ThermoMPNN_inference_2OCJ.csv`` reference output).
- Uncertainty from MC-dropout (N_MC_DROPOUT passes) is a PROXY (D-005) —
  never described as calibrated. Calibrated statements come only from
  conformal prediction on calibration proteins (D-009).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from ..config import N_MC_DROPOUT, RANDOM_SEED
from .vendor import build_official_config, ensure_vendor

log = logging.getLogger("thermorank.models.thermompnn")

# 21-letter alphabet used by the official pipeline (includes X).
OFFICIAL_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"


class _PLShim(torch.nn.Module):
    """Minimal stand-in for the official LightningModule.

    Lets us load the official ``thermoMPNN_default.pt`` state_dict (whose keys
    are prefixed ``model.``) with strict=False without importing
    pytorch_lightning/wandb at inference time.
    """

    def __init__(self, cfg):
        super().__init__()
        from transfer_model import TransferModel

        self.model = TransferModel(cfg)


def load_thermompnn_checkpoint(ckpt_path, vendor_dir=None):
    """Load the official ThermoMPNN weights; returns the model (eval mode)."""
    vendor = ensure_vendor(vendor_dir)
    cfg = build_official_config(vendor)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = dict(ckpt["state_dict"])
    # keep only the wrapped TransferModel weights; drop metric buffers
    state = {k: v for k, v in state.items() if k.startswith("model.")}
    shim = _PLShim(cfg)
    missing, unexpected = shim.load_state_dict(state, strict=False)
    bad_missing = [m for m in missing if not m.startswith("metrics.")]
    if bad_missing:
        raise RuntimeError(f"checkpoint is missing TransferModel weights: {bad_missing[:5]}")
    model = shim.model
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    log.info("loaded ThermoMPNN checkpoint %s (%d parameters, dropped %d non-model keys)",
             ckpt_path, n_params, len(unexpected))
    return model


@dataclass
class MappedMutation:
    """A mutation resolved to a 0-based index into the parsed chain sequence."""

    protein_id: str
    mutation: str          # one-letter style, e.g. S11A (author numbering)
    seq_idx: int            # 0-based index into pdb['seq']
    wildtype: str
    mutant: str
    resn: str               # author residue number string (may carry insertion code)
    map_path: str           # which mapping strategy resolved it


def map_mutations(pdb_dict, muts: list[tuple[str, str, str]]) -> list[tuple[int | None, str]]:
    """Resolve (wt, author_resn, mt) triples against a parsed chain.

    Returns a list of ``(seq_idx_or_None, map_path)`` aligned with ``muts``.
    The PRIMARY path replicates the official ddgBenchDataset logic
    (``resn_list.index(pos)`` + the S669 gap-count contingency); a stricter
    direct mapping is the fallback. Everything unresolved or failing the
    WT-residue check returns ``None`` and is counted by the caller.
    """
    seq = pdb_dict["seq"]
    resn_list = pdb_dict["resn_list"]
    out: list[tuple[int | None, str]] = []
    for wt, pos, _mt in muts:
        # --- direct seq-index input (int) — used to replay official SSM outputs ---
        if isinstance(pos, int):
            if 0 <= pos < len(seq) and seq[pos] == wt:
                out.append((pos, "seq_index"))
            else:
                out.append((None, "unresolved"))
            continue
        # --- primary: official resn_list.index(pos) ---
        idx = None
        path = "unresolved"
        if pos in resn_list:
            i = resn_list.index(pos)
            if 0 <= i < len(seq) and seq[i] == wt:
                idx, path = i, "official_index"
        # --- official gap contingency (S669 variant: count ALL gaps) ---
        if idx is None and pos in resn_list:
            i = resn_list.index(pos)
            gaps = [g for g in seq if g == "-"]
            for i2 in (i + len(gaps), i + 1):
                if 0 <= i2 < len(seq) and seq[i2] == wt:
                    idx, path = i2, "official_gap_hack"
                    break
        # --- fallback: direct walk (assign resn_list entries to non-gap positions) ---
        if idx is None:
            j = 0
            for i, ch in enumerate(seq):
                if ch != "-":
                    if j < len(resn_list) and resn_list[j] == pos and ch == wt:
                        idx, path = i, "direct_walk"
                        break
                    j += 1
        out.append((idx, path))
    return out


class ThermoMPNNPredictor:
    """Runs official ThermoMPNN inference with optional MC-dropout proxy UQ."""

    def __init__(self, ckpt_path, vendor_dir=None, device: str = "cpu",
                 mc_dropout: int = N_MC_DROPOUT, seed: int = RANDOM_SEED):
        self.device = torch.device(device)
        self.model = load_thermompnn_checkpoint(ckpt_path, vendor_dir).to(self.device)
        self.mc_dropout = int(mc_dropout)
        torch.manual_seed(seed)
        self._Mutation = self._import_mutation_class()

    @staticmethod
    def _import_mutation_class():
        from datasets import Mutation  # vendored official module

        return Mutation

    def _enable_dropout(self):
        for m in self.model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.train()

    def _forward(self, pdb_list, mutation_objs):
        with torch.no_grad():
            outs, _ = self.model(pdb_list, mutation_objs)
        return [None if o is None else float(o["ddG"].item()) for o in outs]

    def predict_protein(self, pdb_path, chain: str, muts: list[tuple[str, str, str]],
                        protein_id: str | None = None):
        """Predict one PDB/chain.

        ``muts``: list of (wt_letter, author_resn_string_or_int_seq_idx, mt_letter).
        Returns ``(rows, stats)``; rows carry pred_mean/pred_std (MC-dropout
        proxy, D-005) and the mapping path used for each mutation.
        """
        from protein_mpnn_utils import alt_parse_PDB

        parsed = alt_parse_PDB(str(pdb_path), [chain])
        if not parsed or "seq" not in parsed[0] or isinstance(parsed[0], dict) is False:
            raise RuntimeError(f"alt_parse_PDB failed for {pdb_path} chain {chain}")
        pdb_dict = parsed[0]
        seq = pdb_dict["seq"]
        mapped = map_mutations(pdb_dict, muts)

        rows: list[dict] = []
        stats = {"n_total": len(muts), "mapped": 0, "unmapped": 0,
                 "map_paths": {}, "n_mc": self.mc_dropout}
        mut_objs, keep = [], []
        for (wt, pos, mt), (idx, path) in zip(muts, mapped):
            if idx is None:
                stats["unmapped"] += 1
                continue
            stats["mapped"] += 1
            stats["map_paths"][path] = stats["map_paths"].get(path, 0) + 1
            assert seq[idx] == wt, "mapping verified upstream"
            mut_objs.append(self._Mutation(position=idx, wildtype=wt, mutation=mt,
                                            ddG=None, pdb=pdb_dict.get("name", "")))
            keep.append((wt, pos, mt, idx))
        if not mut_objs:
            return rows, stats

        self.model.eval()
        base = self._forward([pdb_dict], mut_objs)
        mc_samples = []
        if self.mc_dropout > 0:
            self._enable_dropout()
            for _ in range(self.mc_dropout):
                mc_samples.append(self._forward([pdb_dict], mut_objs))
        self.model.eval()

        for n, (wt, pos, mt, idx) in enumerate(keep):
            samples = [base[n]]
            if mc_samples:
                samples += [s[n] for s in mc_samples]
            mean = samples[0]
            var = float(sum((s - mean) ** 2 for s in samples[1:]) / max(len(samples) - 1, 1)) if len(samples) > 1 else 0.0
            rows.append({
                "protein_id": protein_id or pdb_dict.get("name", ""),
                "mutation": f"{wt}{pos}{mt}",
                "seq_idx": idx,
                "pred_mean": float(mean),
                "pred_std": float(var ** 0.5),
                "n_samples": len(samples),
            })
        return rows, stats
