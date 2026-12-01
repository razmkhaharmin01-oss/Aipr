"""ESM-2 zero-shot ensemble (WT-marginal LLR; rank-only, never a ddG).

HARD RULES (D-003/D-005): ESM scores are UNITLESS log-likelihood ratios.
They are used for RANKING only and are never mixed with kcal/mol values.
Ensemble spread across model sizes is a heterogeneous PROXY ensemble —
labelled "proxy" per D-005, never "calibrated".

Scoring: wild-type marginal (unmasked) LLR = log p(mt_aa) - log p(wt_aa)
at the mutated position, the standard zero-shot protocol (D-015).
"""
from __future__ import annotations

import logging

import torch

log = logging.getLogger("thermorank.models.esm")

# Local CPU MVP ensemble (registered decision D-014): three ESM-2 sizes.
# The GPU/Colab path uses the 5-seed ESM-1v ensemble instead.
DEFAULT_MODELS = ("esm2_t6_8M_UR50D", "esm2_t12_35M_UR50D", "esm2_t30_150M_UR50D")


class ESMEnsemble:
    """Loads ESM-2 models one at a time (RAM-friendly) and scores mutations."""

    def __init__(self, model_names=DEFAULT_MODELS, device: str = "cpu"):
        self.model_names = list(model_names)
        self.device = torch.device(device)

    def _score_one_model(self, model_name: str, jobs: list[dict]) -> None:
        """Run one model over all jobs in place (appends model_name: llr)."""
        import esm

        model, alphabet = esm.pretrained.get_pretrained(model_name)
        model = model.eval().to(self.device)
        batch_converter = alphabet.get_batch_converter()
        n_done = 0
        with torch.no_grad():
            for job in jobs:
                data = [("protein", job["seq"])]
                _, _, tokens = batch_converter(data)
                tokens = tokens.to(self.device)
                out = model(tokens, repr_layers=[], return_contacts=False)
                logits = out["logits"][0, 1:-1]  # strip BOS/EOS
                logp = torch.log_softmax(logits.float(), dim=-1)
                tok = alphabet.tok_to_idx
                for mut in job["mutations"]:
                    i = mut["idx"]
                    wt, mt = mut["wt"], mut["mt"]
                    if i is None or i >= len(job["seq"]):
                        mut.setdefault("llr", {})[model_name] = None
                        continue
                    llr = float(logp[i, tok[mt]] - logp[i, tok[wt]])
                    mut.setdefault("llr", {})[model_name] = llr
                n_done += 1
        del model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        log.info("ESM model %s scored %d proteins", model_name, n_done)

    def predict(self, jobs: list[dict]) -> list[dict]:
        """Score all jobs.

        ``jobs``: list of {"protein_id", "seq", "mutations":
        [{"mutation", "idx", "wt", "mt"}]}. Returns the same structures with
        ``llr`` dicts {model_name: llr} filled per mutation.
        """
        for model_name in self.model_names:
            self._score_one_model(model_name, jobs)
        return jobs
