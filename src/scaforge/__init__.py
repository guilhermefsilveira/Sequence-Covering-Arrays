"""SCAForge package."""
from .model import SCAState, SwapDelta, VerificationResult, SearchConfig
from .interaction_index import universe_size, all_subsets
from .coverage import full_recompute, delta_for_swap, apply_swap, rollback_swap, copy_state
from .verifier_reference import covers, verify_sca
from .verifier_fast import verify_sca_fast, verify_sca_fast_full
from .witness import Witness, make_witness
from .bounds import load_bounds, get_bound, update_bound

__version__ = "0.1.0"

__all__ = [
    "SCAState", "SwapDelta", "VerificationResult", "SearchConfig",
    "universe_size", "all_subsets",
    "full_recompute", "delta_for_swap", "apply_swap", "rollback_swap", "copy_state",
    "covers", "verify_sca",
    "verify_sca_fast", "verify_sca_fast_full",
    "Witness", "make_witness",
    "load_bounds", "get_bound", "update_bound",
]
