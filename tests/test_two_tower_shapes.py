"""Stage 4 tests — two-tower forward-pass shapes and invariants.

These run without the full dataset: a tiny synthetic model exercises the tower
forward passes, the in-batch-negative loss shape, and the normalization
invariant. They guard the tensor plumbing that's easy to get silently wrong.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import two_tower


def _tiny_model(n_items=20, text_dim=8):
    torch.manual_seed(0)
    text = torch.randn(n_items + 1, text_dim)
    text[0] = 0.0  # pad row
    return two_tower.TwoTower(n_items, text)


def test_encode_user_shape():
    m = _tiny_model()
    B, L = 4, two_tower.MAXLEN
    hist = torch.randint(0, 21, (B, L))
    lens = (hist != 0).sum(1).float()
    uv = m.encode_user(hist, lens)
    assert uv.shape == (B, two_tower.OUT_DIM)


def test_encode_item_shape():
    m = _tiny_model()
    items = torch.tensor([1, 5, 10, 20])
    iv = m.encode_item(items)
    assert iv.shape == (4, two_tower.OUT_DIM)


def test_outputs_are_l2_normalized():
    m = _tiny_model()
    items = torch.tensor([1, 2, 3])
    iv = m.encode_item(items)
    norms = iv.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_inbatch_logits_are_square():
    m = _tiny_model()
    B = 6
    hist = torch.randint(0, 21, (B, two_tower.MAXLEN))
    lens = (hist != 0).sum(1).clamp(min=1).float()
    tg = torch.randint(1, 21, (B,))
    uv = m.encode_user(hist, lens)
    iv = m.encode_item(tg)
    logits = uv @ iv.t()
    assert logits.shape == (B, B)
    # cross-entropy against the diagonal must be finite
    loss = F.cross_entropy(logits / two_tower.TEMP, torch.arange(B))
    assert torch.isfinite(loss)


def test_padding_only_history_does_not_nan():
    """A user whose padded history is all-pad must still produce a finite vec."""
    m = _tiny_model()
    hist = torch.zeros(2, two_tower.MAXLEN, dtype=torch.long)
    lens = torch.ones(2)  # clamped denominator
    uv = m.encode_user(hist, lens)
    assert torch.isfinite(uv).all()
