"""Predictor adapters: ThermoMPNN (structural, kcal/mol) and ESM zero-shot (rank-only)."""
from .esm_zeroshot import ESMEnsemble
from .thermompnn import ThermoMPNNPredictor, load_thermompnn_checkpoint

__all__ = ["ESMEnsemble", "ThermoMPNNPredictor", "load_thermompnn_checkpoint"]
