"""ThermoRank V2 structural analysis (D-205).

Measured geometric features of the wild-type residue environment, computed
on the SAME residues the models actually mutated (official coordinate-system
replication in :mod:`.mapping`), for use in the stage-6 combined ranking.

Pre-registration: DECISIONS.md D-205 (2026-12-11). Rule: every feature is a
raw geometric or table-lookup value; biological interpretation is narrative
only and never encoded in a feature.
"""
from .features import (BACKBONE_ATOMS, EXPECTED_HEAVY_ATOMS,
                       FEATURE_VERSION, HBOND_CUTOFF_A, HB_ACCEPTORS,
                       HB_DONORS, NEIGHBOR_CUTOFF_A, PACKING_CUTOFF_A,
                       TIEN_MAX_ASA, ZAMYATNIN_VOLUME, ChainContext,
                       ResidueFeatures, clash_risk, hbond_capacity_delta,
                       volume_delta)
from .mapping import (AA3_TO_AA1, ChainGrid, build_chain_grid, map_mutation,
                      parse_ss_records)

__all__ = [
    # mapping (D-205.2)
    "AA3_TO_AA1", "ChainGrid", "build_chain_grid", "map_mutation",
    "parse_ss_records",
    # features (D-205.3)
    "BACKBONE_ATOMS", "EXPECTED_HEAVY_ATOMS", "FEATURE_VERSION",
    "HBOND_CUTOFF_A", "HB_ACCEPTORS", "HB_DONORS", "NEIGHBOR_CUTOFF_A",
    "PACKING_CUTOFF_A", "TIEN_MAX_ASA", "ZAMYATNIN_VOLUME", "ChainContext",
    "ResidueFeatures", "clash_risk", "hbond_capacity_delta", "volume_delta",
]
