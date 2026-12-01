"""ESM-2 zero-shot ensemble (WT-marginal LLR; rank-only, never a ddG).

HARD RULES (D-003/D-005): ESM scores are UNITLESS log-likelihood ratios.
They are used for RANKING only and are never mixed with kcal/mol values.
Ensemble spread across model sizes is a heterogeneous PROXY ensemble —
labelled "proxy" per D-005, never "calibrated".

Scoring: wild-type marginal (unmasked) LLR = log p(mt_aa) - log p(wt_aa)
at the mutated position, the standard zero-shot protocol (D-015).

Cache/resume: with ``cache_path``, (model_name, protein_id) pairs already
present in the cache CSV are skipped and new rows are appended with a
flush after every protein — safe for chunked execution on small machines.
"""
from __future__ import annotations

import csv
import logging
import time
from pathlib import Path

import torch

log = logging.getLogger("thermorank.models.esm")

# Local CPU MVP ensemble (registered decision D-014): three ESM-2 sizes.
# The GPU/Colab path uses the 5-seed ESM-1v ensemble instead
# (esm1v_t33_650M_UR90S_1..5).
DEFAULT_MODELS = ("esm2_t6_8M_UR50D", "esm2_t12_35M_UR50D", "esm2_t30_150M_UR50D")
ESM1V_SEED_MODELS = tuple(f"esm1v_t33_650M_UR90S_{i}" for i in range(1, 6))


class ESMEnsemble:
    """Loads ESM-2 models one at a time (RAM-friendly) and scores mutations."""

    def __init__(self, model_names=DEFAULT_MODELS, device: str = "cpu",
                 cache_path: str | Path | None = None):
        self.model_names = list(model_names)
        self.device = torch.device(device)
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self._done: set[tuple[str, str]] = set()
        if self.cache_path is not None and self.cache_path.exists():
            with self.cache_path.open() as fh:
                self._done = {(r["model_name"], r["protein_id"])
                              for r in csv.DictReader(fh)}
            log.info("ESM cache: %d (model, protein) pairs already scored", len(self._done))

    # ---------------------------------------------------------------- model
    @staticmethod
    def _load(model_name: str):
        import esm

        fn = getattr(esm.pretrained, model_name, None)
        if fn is not None:  # e.g. esm2_t6_8M_UR50D(), esm1v_t33_650M_UR90S_1()
            return fn()
        # fair-esm registry resolver (older/newer API variants)
        return esm.pretrained.load_model_and_alphabet_core(model_name)

    def _score_job(self, model, alphabet, job: dict, model_name: str) -> None:
        """Fill job['mutations'][i]['llr'][model_name] for one protein."""
        batch_converter = alphabet.get_batch_converter()
        _, _, tokens = batch_converter([("protein", job["seq"])])
        tokens = tokens.to(self.device)
        with torch.no_grad():
            out = model(tokens, repr_layers=[], return_contacts=False)
        logits = out["logits"][0, 1:-1]  # strip BOS/EOS
        logp = torch.log_softmax(logits.float(), dim=-1)
        tok = alphabet.tok_to_idx
        for mut in job["mutations"]:
            i, wt, mt = mut["idx"], mut["wt"], mut["mt"]
            if i is None or i >= len(job["seq"]):
                mut.setdefault("llr", {})[model_name] = None
                continue
            mut.setdefault("llr", {})[model_name] = float(
                logp[i, tok[mt]] - logp[i, tok[wt]])

    # ---------------------------------------------------------------- public
    def predict(self, jobs: list[dict], max_seconds: float | None = None,
                log=None) -> list[dict]:
        """Score all jobs, optionally writing/appending the cache.

        ``jobs``: list of {"protein_id", "seq", "mutations":
        [{"mutation", "idx", "wt", "mt"}]}. With ``max_seconds`` the run
        stops cleanly (resumable) after that many seconds.
        """
        log = log or (lambda *a, **k: None)
        t0 = time.time()
        fh = w = None
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            new_file = not self.cache_path.exists() or self.cache_path.stat().st_size == 0
            fh = self.cache_path.open("a", newline="")
            w = csv.writer(fh)
            if new_file:
                w.writerow(["model_name", "protein_id", "mutation", "idx", "llr"])
        try:
            for model_name in self.model_names:
                need = [j for j in jobs if (model_name, j["protein_id"]) not in self._done]
                if not need:
                    log(f"[esm] {model_name}: all cached")
                    continue
                log(f"[esm] loading {model_name} ({len(need)} proteins to score)")
                model, alphabet = self._load(model_name)
                model = model.to(self.device)
                n = 0
                for job in need:
                    if max_seconds is not None and time.time() - t0 > max_seconds:
                        log(f"[esm] time budget reached; stopping cleanly "
                            f"({n}/{len(need)} scored for {model_name})")
                        break
                    self._score_job(model, alphabet, job, model_name)
                    if w is not None:
                        for m in job["mutations"]:
                            llr = m["llr"][model_name]
                            if llr is not None:
                                w.writerow([model_name, job["protein_id"], m["mutation"],
                                            m["idx"], f"{llr:.6f}"])
                        fh.flush()
                    self._done.add((model_name, job["protein_id"]))
                    n += 1
                    log(f"[esm] {model_name} {n}/{len(need)} {job['protein_id']} "
                        f"({time.time() - t0:.0f}s)")
                del model
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                if max_seconds is not None and time.time() - t0 > max_seconds:
                    break
        finally:
            if fh is not None:
                fh.close()
        return jobs
