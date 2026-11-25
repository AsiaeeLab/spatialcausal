"""SpatialCausal 2.1: Counterfactual Sender-State Decomposition, Spatially Buffered Inference,
and Perturbation Calibration for Single-Cell Spatial Omics.
"""
from .spatial_cv import (
    BufferedFold,
    SpatialCVPlan,
    assign_spatial_blocks,
    build_buffered_spatial_cv,
    cluster_robust_covariance,
    shifted_spatial_block_covariance,
)
from .estimands import (
    NeighborhoodDecomposition,
    ShiftPolicyResult,
    TrimmedQuantileAIPWResult,
    JointDecompositionResult,
    build_neighborhood_decomposition,
    fit_sender_state_shift,
    fit_trimmed_quantile_aipw,
    fit_joint_abundance_and_state,
)
from .perturbation import (
    ExperimentalSpilloverResult,
    SurrogateGateResult,
    fit_degree_standardized_spillover,
    fit_and_gate_surrogate,
)

__version__ = "2.1.0"

__all__ = [
    "BufferedFold",
    "SpatialCVPlan",
    "assign_spatial_blocks",
    "build_buffered_spatial_cv",
    "cluster_robust_covariance",
    "shifted_spatial_block_covariance",
    "NeighborhoodDecomposition",
    "ShiftPolicyResult",
    "TrimmedQuantileAIPWResult",
    "JointDecompositionResult",
    "build_neighborhood_decomposition",
    "fit_sender_state_shift",
    "fit_trimmed_quantile_aipw",
    "fit_joint_abundance_and_state",
    "ExperimentalSpilloverResult",
    "SurrogateGateResult",
    "fit_degree_standardized_spillover",
    "fit_and_gate_surrogate",
]
