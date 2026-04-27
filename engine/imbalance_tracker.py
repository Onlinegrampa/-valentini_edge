"""
Imbalance Tracker
==================

Identifies price levels within a candle where the bid/ask volume ratio
exceeds a user-defined threshold. This creates "one-sided prints" or
"imbalance stacks" that signal strong directional conviction.

FROM FABIO:
"One side print that is also called imbalance — you can use as a really
strong point to join the trend when it's developing."

Fabio uses a threshold of 250 (meaning buy volume at a level is 250%+
of sell volume, or vice versa).

IMBALANCE TYPES:
1. Diagonal Imbalance — Compare bid at price N vs ask at price N+1
2. Stacked Imbalance — 3+ consecutive diagonal imbalances in same direction
   → These are the strongest signals for directional continuation
"""
import numpy as np
from dataclasses import dataclass
from typing import Literal, TYPE_CHECKING

from data.feed_handler import TickEvent, TickType, Side

if TYPE_CHECKING:
    from config.settings import AppSettings


@dataclass
class ImbalanceLevel:
    price: float
    buy_volume: int
    sell_volume: int
    ratio: float                      # buy/sell or sell/buy depending on direction
    direction: Literal["buy_imbalance", "sell_imbalance"]


@dataclass
class StackedImbalance:
    """3+ consecutive imbalances in the same direction."""
    start_price: float
    end_price: float
    direction: str
    levels: list[ImbalanceLevel]
    strength: float                   # Average ratio across the stack


class ImbalanceTracker:
    def __init__(self, settings: "AppSettings"):
        # Fabio uses 250% — stored as a plain ratio (2.5) for direct comparison
        self.threshold = settings.imbalance_ratio_threshold / 100.0  # 250 → 2.5
        self.tick_size = settings.tick_size

        self._bar_levels: dict[float, dict] = {}
        self._detected_imbalances: list[ImbalanceLevel] = []
        self._stacked_imbalances: list[StackedImbalance] = []

    def on_tick(self, tick: TickEvent):
        """Accumulate volume at each price level."""
        if tick.tick_type != TickType.TRADE:
            return

        price = round(tick.price / self.tick_size) * self.tick_size
        if price not in self._bar_levels:
            self._bar_levels[price] = {"buy": 0, "sell": 0}

        if tick.side == Side.BUY:
            self._bar_levels[price]["buy"] += tick.size
        else:
            self._bar_levels[price]["sell"] += tick.size

    def compute_imbalances(self) -> list[ImbalanceLevel]:
        """
        Compute diagonal imbalances across all accumulated price levels.

        Diagonal comparison: buy vol at price N vs sell vol at price N+1 tick.
        If buy_vol(N) / sell_vol(N+1) >= threshold → buy imbalance
        If sell_vol(N) / buy_vol(N-1) >= threshold → sell imbalance
        """
        sorted_prices = sorted(self._bar_levels.keys())
        imbalances: list[ImbalanceLevel] = []

        for i in range(len(sorted_prices) - 1):
            price_low = sorted_prices[i]
            price_high = sorted_prices[i + 1]

            buy_at_low = self._bar_levels[price_low]["buy"]
            sell_at_low = self._bar_levels[price_low]["sell"]
            buy_at_high = self._bar_levels[price_high]["buy"]
            sell_at_high = self._bar_levels[price_high]["sell"]

            # Buy imbalance: aggressive buyers at lower tick vs passive sellers at upper tick
            if sell_at_high > 0 and buy_at_low / sell_at_high >= self.threshold:
                imbalances.append(ImbalanceLevel(
                    price=price_low,
                    buy_volume=buy_at_low,
                    sell_volume=sell_at_high,
                    ratio=buy_at_low / sell_at_high,
                    direction="buy_imbalance",
                ))

            # Sell imbalance: aggressive sellers at upper tick vs passive buyers at lower tick
            if buy_at_high > 0 and sell_at_low / buy_at_high >= self.threshold:
                imbalances.append(ImbalanceLevel(
                    price=price_high,
                    buy_volume=buy_at_high,
                    sell_volume=sell_at_low,
                    ratio=sell_at_low / buy_at_high,
                    direction="sell_imbalance",
                ))

        self._detected_imbalances = imbalances
        self._detect_stacks(imbalances)
        return imbalances

    def _detect_stacks(self, imbalances: list[ImbalanceLevel]):
        """Find 3+ consecutive same-direction imbalances (stacked imbalance)."""
        if len(imbalances) < 3:
            self._stacked_imbalances = []
            return

        stacks: list[StackedImbalance] = []
        current_stack = [imbalances[0]]

        for level in imbalances[1:]:
            same_dir = level.direction == current_stack[-1].direction
            close_enough = abs(level.price - current_stack[-1].price) <= self.tick_size * 2
            if same_dir and close_enough:
                current_stack.append(level)
            else:
                if len(current_stack) >= 3:
                    stacks.append(self._make_stack(current_stack))
                current_stack = [level]

        if len(current_stack) >= 3:
            stacks.append(self._make_stack(current_stack))

        self._stacked_imbalances = stacks

    @staticmethod
    def _make_stack(levels: list[ImbalanceLevel]) -> StackedImbalance:
        return StackedImbalance(
            start_price=levels[0].price,
            end_price=levels[-1].price,
            direction=levels[0].direction,
            levels=levels[:],
            strength=float(np.mean([l.ratio for l in levels])),
        )

    def get_stacked_imbalances(self) -> list[StackedImbalance]:
        return self._stacked_imbalances

    def get_imbalances(self) -> list[ImbalanceLevel]:
        return self._detected_imbalances

    def reset_bar(self):
        """Reset for the next bar/candle."""
        self._bar_levels.clear()
        self._detected_imbalances.clear()
