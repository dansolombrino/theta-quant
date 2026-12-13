"""Official-grade evaluation suite for quantized Weight Space Labs Theta checkpoints.

Reproduces Weight Space Labs' official Blog §5.2–§5.4, ``refine.ipynb``, ``embed.ipynb``,
and ``train.ipynb`` benchmarks on any ``WeightSpacePipeline`` loaded via
``WeightSpacePipeline.from_pretrained(...)``.
"""

from .latent_opt import OFFICIAL_10_SEEDS, SmallCNN, run_latent_opt_eval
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
from .smoothness import (
    DEFAULT_NOISE_LEVELS,
    OFFICIAL_SMOOTHNESS_BLOG,
    compute_smoothness_auc,
    evaluate_latent_smoothness,
    perturb_latent_window,
)

__all__ = [
    "DEFAULT_NOISE_LEVELS",
    "EVAL_NETWORK_NAMES",
    "OFFICIAL_10_SEEDS",
    "OFFICIAL_BLOG_RESULTS",
    "OFFICIAL_SMOOTHNESS_BLOG",
    "SmallCNN",
    "ThetaStateDictAdapter",
    "compute_pooled_embedding",
    "compute_smoothness_auc",
    "compute_weight_metrics",
    "evaluate_latent_smoothness",
    "evaluate_reconstruction_suite",
    "from_theta_vit_key",
    "load_eval_network",
    "perturb_latent_window",
    "run_latent_opt_eval",
    "to_theta_vit_key",
]
