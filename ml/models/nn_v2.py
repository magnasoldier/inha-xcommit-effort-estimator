import torch
import torch.nn.functional as F
from torch import nn

from xcommit_core.vocab import PAD_ID


class ConvMaxBranch(nn.Module):
    def __init__(self, embed_dim: int, filters: int, kernels: tuple[int, ...]) -> None:
        super().__init__()
        self.kernels = kernels
        self.convs = nn.ModuleList(nn.Conv1d(embed_dim, filters, kernel) for kernel in kernels)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor, embedding: nn.Embedding) -> torch.Tensor:
        pooled = []
        for kernel, conv in zip(self.kernels, self.convs, strict=True):
            padded_ids = F.pad(ids, (0, kernel - 1), value=PAD_ID)
            channels = embedding(padded_ids).transpose(1, 2)
            activated = F.relu(conv(channels))
            window_starts_on_token = mask.unsqueeze(1)
            pooled.append(activated.masked_fill(~window_starts_on_token, 0.0).amax(dim=2))
        return torch.cat(pooled, dim=-1)


class NNv2CNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        meta_dim: int,
        embed_dim: int = 128,
        filters: int = 128,
        title_kernels: tuple[int, ...] = (2, 3, 4),
        desc_kernels: tuple[int, ...] = (3, 5, 7),
        meta_hidden: int = 64,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.title_branch = ConvMaxBranch(embed_dim, filters, tuple(title_kernels))
        self.desc_branch = ConvMaxBranch(embed_dim, filters, tuple(desc_kernels))
        self.meta_branch = nn.Sequential(
            nn.Linear(meta_dim, meta_hidden),
            nn.BatchNorm1d(meta_hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        text_width = filters * (len(title_kernels) + len(desc_kernels))
        self.head = nn.Sequential(
            nn.Linear(text_width + meta_hidden, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        title: torch.Tensor,
        title_mask: torch.Tensor,
        desc: torch.Tensor,
        desc_mask: torch.Tensor,
        meta: torch.Tensor,
    ) -> torch.Tensor:
        title_vec = self.title_branch(title, title_mask, self.embedding)
        desc_vec = self.desc_branch(desc, desc_mask, self.embedding)
        features = torch.cat([title_vec, desc_vec, self.meta_branch(meta)], dim=-1)
        return self.head(features).squeeze(-1)
