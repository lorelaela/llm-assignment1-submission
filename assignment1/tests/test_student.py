"""Student tests for causal attention, masked targets, and the GELU variant."""

import torch
from torch.nn import functional as F

from model import Block, Config, GPT


def test_future_tokens_do_not_change_earlier_predictions():
    torch.manual_seed(0)
    model = GPT(Config(vocab_size=32, context=8, layers=1, heads=2, width=16))
    model.eval()

    original = torch.tensor([[1, 2, 3, 4]])
    changed = torch.tensor([[1, 2, 25, 26]])

    with torch.no_grad():
        original_logits, _ = model(original)
        changed_logits, _ = model(changed)

    torch.testing.assert_close(original_logits[:, :2], changed_logits[:, :2])


def test_loss_ignores_masked_targets():
    torch.manual_seed(0)
    model = GPT(Config(vocab_size=32, context=8, layers=1, heads=2, width=16))
    ids = torch.tensor([[1, 2, 3]])
    targets = torch.tensor([[2, -100, 4]])

    with torch.no_grad():
        logits, loss = model(ids, targets)
        expected = F.cross_entropy(logits[0, [0, 2]].float(), torch.tensor([2, 4]))

    torch.testing.assert_close(loss, expected)


def test_gelu_block_uses_gelu_for_the_gate():
    torch.manual_seed(0)
    block = Block(Config(vocab_size=32, context=8, layers=1, heads=2, width=16,
                         activation="gelu"))
    x = torch.randn(1, 3, 16)
    cos = torch.ones(3, 4)
    sin = torch.zeros(3, 4)

    with torch.no_grad():
        actual = block(x, cos, sin)

        after_attention = x + block.attn(block.attn_norm(x), cos, sin)
        normalized = block.ffn_norm(after_attention)
        gated = F.gelu(block.gate(normalized)) * block.up(normalized)
        expected = after_attention + block.down(gated)

    torch.testing.assert_close(actual, expected)