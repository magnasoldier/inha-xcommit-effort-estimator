import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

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


DEFAULT_META_DROPOUT = 0.2
DEFAULT_HEAD_DROPOUTS = (0.3, 0.2)


def meta_dropout(dropout: float | None) -> float:
    return DEFAULT_META_DROPOUT if dropout is None else dropout


def head_dropouts(dropout: float | None) -> tuple[float, float]:
    return DEFAULT_HEAD_DROPOUTS if dropout is None else (dropout, dropout)


def build_meta_branch(
    meta_dim: int, meta_hidden: int, dropout: float = DEFAULT_META_DROPOUT
) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(meta_dim, meta_hidden),
        nn.BatchNorm1d(meta_hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
    )


def build_head(in_features: int, dropouts: tuple[float, float] = DEFAULT_HEAD_DROPOUTS) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(dropouts[0]),
        nn.Linear(256, 64),
        nn.ReLU(),
        nn.Dropout(dropouts[1]),
        nn.Linear(64, 1),
    )


class BiLstmAttentionBranch(nn.Module):
    def __init__(self, embed_dim: int, lstm_hidden: int, attention_dim: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(embed_dim, lstm_hidden, batch_first=True, bidirectional=True)
        self.attention_projection = nn.Linear(2 * lstm_hidden, attention_dim)
        self.attention_score = nn.Linear(attention_dim, 1, bias=False)

    def attend(
        self, ids: torch.Tensor, mask: torch.Tensor, embedding: nn.Embedding
    ) -> tuple[torch.Tensor, torch.Tensor]:
        length = ids.shape[1]
        lengths = mask.sum(dim=1).clamp(min=1)
        valid = torch.arange(length, device=ids.device).unsqueeze(0) < lengths.unsqueeze(1)
        packed = pack_padded_sequence(embedding(ids), lengths.cpu(), batch_first=True, enforce_sorted=False)
        states, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=length)
        scores = self.attention_score(torch.tanh(self.attention_projection(states))).squeeze(-1)
        weights = torch.softmax(scores.masked_fill(~valid, float("-inf")), dim=1)
        return (weights.unsqueeze(-1) * states).sum(dim=1), weights

    def forward(self, ids: torch.Tensor, mask: torch.Tensor, embedding: nn.Embedding) -> torch.Tensor:
        return self.attend(ids, mask, embedding)[0]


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
        dropout: float | None = None,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.title_branch = ConvMaxBranch(embed_dim, filters, tuple(title_kernels))
        self.desc_branch = ConvMaxBranch(embed_dim, filters, tuple(desc_kernels))
        self.meta_branch = build_meta_branch(meta_dim, meta_hidden, meta_dropout(dropout))
        text_width = filters * (len(title_kernels) + len(desc_kernels))
        self.head = build_head(text_width + meta_hidden, head_dropouts(dropout))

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


class NNv2BiLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        meta_dim: int,
        embed_dim: int = 128,
        lstm_hidden: int = 128,
        attention_dim: int = 128,
        meta_hidden: int = 64,
        dropout: float | None = None,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.title_branch = BiLstmAttentionBranch(embed_dim, lstm_hidden, attention_dim)
        self.desc_branch = BiLstmAttentionBranch(embed_dim, lstm_hidden, attention_dim)
        self.meta_branch = build_meta_branch(meta_dim, meta_hidden, meta_dropout(dropout))
        self.head = build_head(2 * (2 * lstm_hidden) + meta_hidden, head_dropouts(dropout))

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
