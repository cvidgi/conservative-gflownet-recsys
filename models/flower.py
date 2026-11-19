"""Plain SubTB variant of the shared recommender."""

from torch import nn

from .recommender import LLMRecommender


class FlowerRecommender(LLMRecommender):
    def __init__(self, backbone: nn.Module, *, beta: float = 1.0, length_weight: float = 1.0):
        super().__init__(
            backbone, beta=beta, alpha_invalid=0.0, alpha_new=0.0,
            length_weight=length_weight,
        )
