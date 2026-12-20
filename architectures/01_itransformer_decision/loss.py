"""One-book trade loss. Four positions share a single unit of risk."""

from __future__ import annotations

from torch import Tensor


def book_weights(position: Tensor) -> Tensor:
    """Scale positions only when their gross exposure exceeds 1.

    A single position of 0.2 stays 0.2. Four positions of 1 become 0.25 each,
    so one market move is not counted four times.
    """
    gross = position.abs().sum(dim=-1, keepdim=True).clamp(min=1.0)
    return position / gross


def book_return(position: Tensor, next_ret: Tensor, spread: Tensor, cost_spreads: float) -> Tensor:
    """Net log return of the collapsed book. position, next_ret, spread: [batch, assets]."""
    weight = book_weights(position)
    earned = (weight * next_ret).sum(dim=-1)
    cost = (weight.abs() * spread.clamp(min=0.0) * cost_spreads).sum(dim=-1)
    return earned - cost


def missed_move(position: Tensor, next_ret: Tensor, spread: Tensor, cost_spreads: float) -> Tensor:
    """Penalty for a flat asset when the move was larger than the spread.

    A move inside the spread is not a missed trade: standing aside was right.
    The penalty grows with the part of the move that would have cleared the cost,
    and with how far the position was from a full stance.
    """
    cost = spread.clamp(min=0.0) * cost_spreads
    # A flat position pays the whole cleared move. A stance of 0.5 pays about
    # 37% of it, and a full stance pays about 14%. The decay stays differentiable,
    # so the sign can still change after the position leaves zero.
    idle = (-position.abs() / 0.5).exp()
    cleared = (next_ret.abs() - cost).clamp(min=0.0)
    return (idle * cleared).sum(dim=-1)


def custom_return(
    position: Tensor, next_ret: Tensor, spread: Tensor, cost_spreads: float
) -> Tensor:
    """Book return after the inaction penalty. Higher is better."""
    return book_return(position, next_ret, spread, cost_spreads) - missed_move(
        position, next_ret, spread, cost_spreads
    )


def trade_loss(
    position: Tensor, next_ret: Tensor, spread: Tensor, cost_spreads: float = 1.0
) -> Tensor:
    """Minus the mean custom return. The spread is the one known at the decision."""
    return -custom_return(position, next_ret, spread, cost_spreads).mean()
