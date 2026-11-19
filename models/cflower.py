"""Single conservative-penalty variant of the shared recommender."""

from torch import nn

from .recommender import LLMRecommender


class CFlowerRecommender(LLMRecommender):
    def __init__(
        self, backbone: nn.Module, *, beta: float = 1.0,
        alpha: float = 1.0, length_weight: float = 1.0,
    ):
        super().__init__(
            backbone, beta=beta, alpha_invalid=alpha, alpha_new=alpha,
            length_weight=length_weight,
        )
