import torch
from torch import nn

from xcommit_core.vocab import PAD_ID


class NNv1(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        meta_dim: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.head = nn.Sequential(
            nn.Linear(2 * embed_dim + meta_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def masked_mean(embedded: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.unsqueeze(-1).to(embedded.dtype)
        total = (embedded * weights).sum(dim=1)
        count = weights.sum(dim=1).clamp(min=1.0)
        return total / count

    def forward(
        self,
        title: torch.Tensor,
        title_mask: torch.Tensor,
        desc: torch.Tensor,
        desc_mask: torch.Tensor,
        meta: torch.Tensor,
    ) -> torch.Tensor:
        title_vec = self.masked_mean(self.embedding(title), title_mask)
        desc_vec = self.masked_mean(self.embedding(desc), desc_mask)
        features = torch.cat([title_vec, desc_vec, meta], dim=-1)
        return self.head(features).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
