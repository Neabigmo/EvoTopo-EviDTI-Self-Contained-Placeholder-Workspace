from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class EvoTopoSurrogateConfig:
    protein_vocab_size: int = 24
    drug_vocab_size: int = 24
    token_hidden_dim: int = 24
    branch_hidden_dim: int = 32
    prior_dim: int = 12
    topology_shape: tuple[int, int, int] = (3, 6, 4)
    relation_size: int = 6
    evidence_dim: int = 10


class MeanTokenEncoder(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size + 1, hidden_dim, padding_idx=0)
        self.proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU())

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(token_ids)
        mask = (token_ids != 0).unsqueeze(-1)
        denom = mask.sum(dim=1).clamp(min=1)
        pooled = (embedded * mask).sum(dim=1) / denom
        return self.proj(pooled)


class EvoTopoSurrogateModel(nn.Module):
    def __init__(self, config: EvoTopoSurrogateConfig) -> None:
        super().__init__()
        self.config = config
        self.protein_encoder = MeanTokenEncoder(config.protein_vocab_size, config.token_hidden_dim)
        self.drug_encoder = MeanTokenEncoder(config.drug_vocab_size, config.token_hidden_dim)
        self.prior_encoder = nn.Sequential(nn.Linear(config.prior_dim, config.branch_hidden_dim), nn.ReLU())
        self.topology_encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(config.topology_shape[0] * config.topology_shape[1] * config.topology_shape[2], config.branch_hidden_dim),
            nn.ReLU(),
        )
        self.relation_encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(config.relation_size * config.relation_size, config.branch_hidden_dim),
            nn.ReLU(),
        )
        self.evidence_encoder = nn.Sequential(nn.Linear(config.evidence_dim, config.branch_hidden_dim), nn.ReLU())
        fusion_input_dim = config.token_hidden_dim * 2 + config.branch_hidden_dim * 4
        self.regressor = nn.Sequential(
            nn.Linear(fusion_input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        protein_tokens: torch.Tensor,
        drug_tokens: torch.Tensor,
        prior_vector: torch.Tensor,
        topology_tensor: torch.Tensor,
        relation_matrix: torch.Tensor,
        evidence_vector: torch.Tensor,
    ) -> torch.Tensor:
        branches = [
            self.protein_encoder(protein_tokens),
            self.drug_encoder(drug_tokens),
            self.prior_encoder(prior_vector),
            self.topology_encoder(topology_tensor),
            self.relation_encoder(relation_matrix),
            self.evidence_encoder(evidence_vector),
        ]
        fused = torch.cat(branches, dim=-1)
        return self.regressor(fused).squeeze(-1)
