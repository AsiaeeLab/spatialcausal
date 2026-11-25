# `spatialcausal` (v2.0)

**Estimating and perturbation-calibrating counterfactual sender-state vs. sender-abundance effects on single-cell tissue graphs.**

## Core Design Principles
1. **Separate Sender State from Sender Abundance (`estimands.py`):** Neighborhood exposure on tissue graphs conflates *how many* sender cells occupy a neighborhood ($\bm{\pi}_i \in \Delta^{K-1}$, where shifting $\pi_{i,s}$ must displace an explicit reference lineage $k_0$) with the *functional state* of the sender cells already present ($\bar{Z}_{i\mid s}$). `spatialcausal` estimates both channels jointly on identical eligible receivers with full spatially clustered covariance, while controlling for direct-contact $(0, r_{\text{in}}]$ membrane bleed without collider selection.
2. **Spatially Buffered Cross-Fitting (`spatial_cv.py`):** Splits across independent biological specimens (`sample_id`) when available, and within specimens purges all nuisance-training observations within physical distance $2 r_{\text{out}} + r_{\text{buf}}$ of held-out spatial blocks—eliminating shared-sender leakage without shuffled-fold or untrimmed overlap fallbacks.
3. **Experimental Spillover & First-Stage Surrogate Calibration (`perturbation.py`):** Implements degree/block-standardized Hájek experimental neighbor contrasts ($\hat{\theta}_{\text{spill}}$), sender-label permutation sensitivity tests, and three-split out-of-sample first-stage surrogate gating ($\hat{\Delta}_g$).
