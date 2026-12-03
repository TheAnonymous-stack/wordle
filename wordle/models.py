"""Models (proposal, Section 4).

All three models share the token embedding design, the start token, the word
encoder / scoring head and the loss; only the core differs.

Input batch (see wordle.dataset):
  letters: (B, 5, 5) long  letter index 0-25 of turn t, position j
  colors:  (B, 5, 5) long  0 gray, 1 yellow, 2 green
  n_turns: (B,)      long  number of previous guesses (0-5)
Output: scores (B, 12972) over the accepted-guess list.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

Q_DIM = 256          # query / word-vector dimension
WORD_LETTER_DIM = 64  # letter and position vectors in the word encoder


class TokenEmbedding(nn.Module):
    """e = E_letter[l] + E_color[c] + E_pos[j]."""

    def __init__(self, d: int):
        super().__init__()
        self.letter = nn.Embedding(26, d)
        self.color = nn.Embedding(3, d)
        self.pos = nn.Embedding(5, d)
        self.register_buffer("pos_ids", torch.arange(5), persistent=False)

    def forward(self, letters, colors):            # (B, T, 5) -> (B, T, 5, d)
        return self.letter(letters) + self.color(colors) + self.pos(self.pos_ids)


class WordHead(nn.Module):
    """u_w = MLP([L(w_1)+P_1; ...; L(w_5)+P_5]); scores = q . u_w for every word."""

    def __init__(self, word_letters: torch.Tensor):
        super().__init__()
        self.register_buffer("word_letters", word_letters.long(), persistent=False)  # (V, 5)
        self.L = nn.Embedding(26, WORD_LETTER_DIM)
        self.P = nn.Embedding(5, WORD_LETTER_DIM)
        self.mlp = nn.Sequential(nn.Linear(5 * WORD_LETTER_DIM, Q_DIM), nn.ReLU(),
                                 nn.Linear(Q_DIM, Q_DIM))
        self.register_buffer("pos_ids", torch.arange(5), persistent=False)

    def word_vectors(self):
        x = self.L(self.word_letters) + self.P(self.pos_ids)          # (V, 5, 64)
        return self.mlp(x.flatten(1))                                 # (V, Q_DIM)

    def forward(self, q):                                             # (B, Q_DIM)
        return q @ self.word_vectors().T / math.sqrt(Q_DIM)


class GRUPerTurn(nn.Module):
    """Each guess's 5 tokens -> concat -> Linear + LayerNorm -> one vector; a
    two-layer GRU reads the start token then one vector per previous guess."""

    def __init__(self, h: int, d_tok: int = 64):
        super().__init__()
        self.embed = TokenEmbedding(d_tok)
        self.turn_mlp = nn.Sequential(nn.Linear(5 * d_tok, h), nn.LayerNorm(h), nn.ReLU())
        self.start = nn.Parameter(torch.randn(h) * 0.02)
        self.gru = nn.GRU(h, h, num_layers=2, batch_first=True)
        self.out = nn.Linear(h, Q_DIM)

    def forward(self, letters, colors, n_turns):
        B = letters.shape[0]
        x = self.turn_mlp(self.embed(letters, colors).flatten(2))     # (B, 5, h)
        x = torch.cat([self.start.expand(B, 1, -1), x], 1)            # (B, 6, h)
        packed = nn.utils.rnn.pack_padded_sequence(x, (n_turns + 1).cpu(), batch_first=True,
                                                   enforce_sorted=False)
        _, hN = self.gru(packed)
        return self.out(hN[-1])


class GRUPerLetter(nn.Module):
    """Control: the same two-layer GRU reads the start token and then the letter
    tokens one at a time (up to 25 steps)."""

    def __init__(self, h: int, d_tok: int = 64):
        super().__init__()
        self.embed = TokenEmbedding(d_tok)
        self.proj = nn.Linear(d_tok, h)
        self.start = nn.Parameter(torch.randn(h) * 0.02)
        self.gru = nn.GRU(h, h, num_layers=2, batch_first=True)
        self.out = nn.Linear(h, Q_DIM)

    def forward(self, letters, colors, n_turns):
        B = letters.shape[0]
        x = self.proj(self.embed(letters, colors).flatten(1, 2))      # (B, 25, h)
        x = torch.cat([self.start.expand(B, 1, -1), x], 1)            # (B, 26, h)
        packed = nn.utils.rnn.pack_padded_sequence(x, (5 * n_turns + 1).cpu(), batch_first=True,
                                                   enforce_sorted=False)
        _, hN = self.gru(packed)
        return self.out(hN[-1])


class TransformerCore(nn.Module):
    """[QUERY] + start token + up to 25 letter tokens; each letter token also gets a
    turn-slot embedding. Slots are randomly permuted across turns during training,
    so the model can group letters by guess but cannot use turn order."""

    def __init__(self, d: int, layers: int = 4, head_dim: int = 32, dropout: float = 0.1):
        super().__init__()
        self.embed = TokenEmbedding(d)
        self.slot = nn.Embedding(5, d)
        self.query = nn.Parameter(torch.randn(d) * 0.02)
        self.start = nn.Parameter(torch.randn(d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, nhead=d // head_dim, dim_feedforward=4 * d,
                                           dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, Q_DIM)

    @staticmethod
    def canonical_slots(letters, n_turns):
        """Evaluation-time slot numbers that do not depend on the order of play:
        real turns are numbered in alphabetical order of their guessed word, padded
        turns get the remaining numbers. This makes the model exactly invariant to
        the order of past guesses (training already randomises the slots)."""
        B, dev = letters.shape[0], letters.device
        base = 26 ** torch.arange(4, -1, -1, device=dev)
        key = (letters * base).sum(-1)                                 # (B, 5) word as an integer
        pad = torch.arange(5, device=dev)[None, :] >= n_turns[:, None]
        key = torch.where(pad, 26 ** 5 + torch.arange(5, device=dev)[None, :], key)
        order = torch.argsort(key, dim=1, stable=True)                 # turns in canonical order
        slots = torch.empty_like(order)
        slots.scatter_(1, order, torch.arange(5, device=dev).expand(B, 5))
        return slots

    def forward(self, letters, colors, n_turns):
        B, dev = letters.shape[0], letters.device
        tok = self.embed(letters, colors)                              # (B, 5, 5, d)
        if self.training:
            slots = torch.argsort(torch.rand(B, 5, device=dev), 1)     # random permutation per example
        else:
            slots = self.canonical_slots(letters, n_turns)
        tok = tok + self.slot(slots)[:, :, None, :]
        tok = tok.flatten(1, 2)                                        # (B, 25, d)
        x = torch.cat([self.query.expand(B, 1, -1), self.start.expand(B, 1, -1), tok], 1)
        turn_of_token = torch.arange(25, device=dev) // 5
        pad = turn_of_token[None, :] >= n_turns[:, None]               # (B, 25)
        pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=dev), pad], 1)
        y = self.encoder(x, src_key_padding_mask=pad)
        return self.out(self.norm(y[:, 0]))


class WordlePolicy(nn.Module):
    def __init__(self, core: nn.Module, word_letters: torch.Tensor):
        super().__init__()
        self.core = core
        self.head = WordHead(word_letters)

    def forward(self, letters, colors, n_turns):
        return self.head(self.core(letters, colors, n_turns))


SIZES = {  # proposal Table 2: GRU hidden size h, Transformer width d
    "small": {"gru": 128, "tf": 64},
    "medium": {"gru": 256, "tf": 128},
    "large": {"gru": 512, "tf": 256},
}


def build_model(arch: str, size: str, word_letters: torch.Tensor, layers: int = 4) -> WordlePolicy:
    if arch == "gru_turn":
        core = GRUPerTurn(SIZES[size]["gru"])
    elif arch == "gru_letter":
        core = GRUPerLetter(SIZES[size]["gru"])
    elif arch == "transformer":
        core = TransformerCore(SIZES[size]["tf"], layers=layers)
    else:
        raise ValueError(arch)
    return WordlePolicy(core, word_letters)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def optimal_set_loss(scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Equation 2: -log sum_{g in O_s} p(g | s). targets: (B, M) word indices, -1 = pad."""
    logp = F.log_softmax(scores.float(), dim=-1)
    mask = targets >= 0
    picked = logp.gather(1, targets.clamp(min=0)).masked_fill(~mask, float("-inf"))
    return -(torch.logsumexp(picked, dim=1)).mean()
