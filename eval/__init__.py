"""Official-grade evaluation suite for quantized Weight Space Labs Theta checkpoints.

Reproduces Weight Space Labs' official Blog §5.2–§5.4, ``refine.ipynb``, ``embed.ipynb``,
and ``train.ipynb`` benchmarks on any ``WeightSpacePipeline`` loaded via
``WeightSpacePipeline.from_pretrained(...)``.
"""

from .latent_opt import SmallCNN, run_latent_opt_eval
from .reconstruction import (
    EVAL_NETWORK_NAMES,
    OFFICIAL_BLOG_RESULTS,
    ThetaStateDictAdapter,
    compute_pooled_embedding,
    compute_weight_metrics,
    evaluate_reconstruction_suite,
    from_theta_vit_key,
    load_eval_network,
    to_theta_vit_key,
)

__all__ = [
    "EVAL_NETWORK_NAMES",
    "OFFICIAL_BLOG_RESULTS",
    "SmallCNN",
    "ThetaStateDictAdapter",
    "compute_pooled_embedding",
    "compute_weight_metrics",
    "evaluate_reconstruction_suite",
    "from_theta_vit_key",
    "load_eval_network",
    "run_latent_opt_eval",
    "to_theta_vit_key",
]
