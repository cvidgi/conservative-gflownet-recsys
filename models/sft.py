"""SFT-only variant of the shared recommender."""

from torch import nn

from .recommender import LLMRecommender


class SFTRecommender(LLMRecommender):
    def __init__(self, backbone: nn.Module):
        super().__init__(backbone, beta=0.0, alpha_invalid=0.0, alpha_new=0.0)
