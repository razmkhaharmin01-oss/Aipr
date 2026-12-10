"""Uncertainty quantification: conformal (calibrated) + disagreement (proxy).

V1 pieces: :mod:`.conformal` (mutation-level split conformal) and
:mod:`.disagreement` (cross-model proxy).
V2 additions (D-203/D-204): :mod:`.concepts` (four SEPARATED uncertainty
concepts + cal-only calibrated scale model) and :mod:`.group_conformal`
(protein-level group conformal, G-mean / G-max).
"""
from .conformal import (conformal_interval, guaranteed_stabilizing,
                        normalized_conformal_quantile, split_conformal_quantile)
from .disagreement import align_esm_sign, cross_model_disagreement, zscore_per_protein
from .concepts import (CV_FOLDS, CV_MIN_IMPROVEMENT, SCALE_FLOOR, WEIGHT_GRID,
                       ConstantScaleModel, IsotonicScaleModel, UncertaintyBundle,
                       build_uncertainty_bundles, isotonic_predict,
                       model_disagreement, model_uncertainty,
                       pool_adjacent_violators, select_scale_model,
                       uncertainty_error_association)
from .group_conformal import (certify_stabilizing, empirical_coverage,
                              group_conformal_quantile, group_intervals,
                              protein_group_scores)

__all__ = [
    # V1
    "conformal_interval", "guaranteed_stabilizing",
    "normalized_conformal_quantile", "split_conformal_quantile",
    "align_esm_sign", "cross_model_disagreement", "zscore_per_protein",
    # V2 — D-203 (concepts + scale model)
    "CV_FOLDS", "CV_MIN_IMPROVEMENT", "SCALE_FLOOR", "WEIGHT_GRID",
    "ConstantScaleModel", "IsotonicScaleModel", "UncertaintyBundle",
    "build_uncertainty_bundles", "isotonic_predict", "model_disagreement",
    "model_uncertainty", "pool_adjacent_violators", "select_scale_model",
    "uncertainty_error_association",
    # V2 — D-204 (group conformal)
    "certify_stabilizing", "empirical_coverage", "group_conformal_quantile",
    "group_intervals", "protein_group_scores",
]
