"""
Small transformer for aromaticity classification.
CLS token -> linear head -> binary output.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)  # each (B, T, H, d_head)
        q = q.transpose(1, 2)  # (B, H, T, d_head)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scale = math.sqrt(self.d_head)
        attn = (q @ k.transpose(-2, -1)) / scale  # (B, H, T, T)
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, T, D)
        return self.out(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.ln1(x), mask))
        x = x + self.ff(self.ln2(x))
        return x


class HuckelTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        d_ff: int = 256,
        max_len: int = 64,
        dropout: float = 0.1,
        n_classes: int = 2,
        pool: str = "mean",   # "cls" or "mean" — mean is more natural for counting tasks
    ):
        super().__init__()
        self.d_model = d_model
        self.pool = pool
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_embedding = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.ln_final = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, n_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,         # (B, T)
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        padding_mask = (input_ids != 0).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, T)

        x = self.dropout(self.embedding(input_ids) + self.pos_embedding(pos))

        hidden_states = []
        for block in self.blocks:
            x = block(x, mask=padding_mask)
            if return_hidden:
                hidden_states.append(x.clone())

        x = self.ln_final(x)
        repr = self._pool(x, input_ids)
        logits = self.classifier(repr)

        if return_hidden:
            return logits, hidden_states
        return logits

    def _pool(self, x: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        if self.pool == "cls":
            return x[:, 0]
        # mean pool over non-padding tokens (excluding CLS)
        mask = (input_ids != 0).float().unsqueeze(-1)  # (B, T, 1)
        mask[:, 0] = 0.0  # exclude CLS
        denom = mask.sum(dim=1).clamp(min=1.0)
        return (x * mask).sum(dim=1) / denom

    def get_cls_representations(self, input_ids: torch.Tensor) -> list[torch.Tensor]:
        """Return pooled hidden state at each layer (for probing/Fourier analysis)."""
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0)
        padding_mask = (input_ids != 0).unsqueeze(1).unsqueeze(2)

        x = self.dropout(self.embedding(input_ids) + self.pos_embedding(pos))
        states = [self._pool(x, input_ids).detach()]

        for block in self.blocks:
            x = block(x, mask=padding_mask)
            states.append(self._pool(x, input_ids).detach())

        x = self.ln_final(x)
        states.append(self._pool(x, input_ids).detach())
        return states


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    import torch
    model = HuckelTransformer(vocab_size=30, d_model=128, n_layers=2, n_heads=4)
    print(f"Parameters: {count_params(model):,}")
    x = torch.randint(0, 30, (4, 32))
    logits = model(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {logits.shape}")
