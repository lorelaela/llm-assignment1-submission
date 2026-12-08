"""Implement target construction and one optimizer update, then run the trainer."""

import torch

from helpers.infrastructure import parse_args, run_training


def make_targets(windows):
    """Split integer windows [B, T+1] into inputs and next-token targets."""
    inputs = windows[:, :-1]
    targets = windows[:, 1:]
    return inputs, targets


def train_step(model, optimizer, x, y, precision_context):
    """Perform one optimizer update and return loss and gradient norm as floats."""
    model.train()
    optimizer.zero_grad(set_to_none=True)

    with precision_context:
        _, loss = model(x, y)

    if not torch.isfinite(loss).item():
        raise ValueError(f"Nonfinite training loss: {loss.item()}")

    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=1.0, error_if_nonfinite=True
    )
    optimizer.step()

    return loss.detach().item(), grad_norm.item()


if __name__ == "__main__":
    run_training(parse_args(), make_targets, train_step)