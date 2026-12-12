"""thermorank.enzyme_context — D-207 (V2 stage 5).

Contextual enzyme descriptors for mutation sites from deposited WT
structures: HETATM ligand proximity/classification, depositor SITE
annotations, and a deferred per-position conservation interface.

EXPLICIT SCOPE (D-207, pre-registered before implementation):
descriptive context only — this module does NOT predict enzymatic activity
and ligand proximity does NOT imply functional relevance.
"""
from .conservation import DEFERRED, FILE_SOURCE, load_conservation
from .features import EnzymeContext, EnzymeFeatures
from .ligands import (BUFFER_AGENTS, COFACTORS, HALIDES, METAL_ELEMENTS,
                      MODIFIED_RESIDUES, WATERS, HetInventory)
from .sites import parse_site_records

__all__ = [
    "BUFFER_AGENTS", "COFACTORS", "DEFERRED", "FILE_SOURCE", "HALIDES",
    "METAL_ELEMENTS", "MODIFIED_RESIDUES", "WATERS",
    "EnzymeContext", "EnzymeFeatures", "HetInventory",
    "load_conservation", "parse_site_records",
]
