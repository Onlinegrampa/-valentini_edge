"""
Aggressive Break-Even Logic
=============================

FROM FABIO:
"When we manage to break all this mess here, makes sense to put
risk-free."

"With CVD — when you see that cumulative volume delta is pushing up and
you see this leg already building, you can already put to break even.
Because as the smallest retracement, aggressive buyers will continue
to push up."

"How much is precise this trade management? One minute risk-free.
Is it amazing this trade management or no?"

"Break even is a free attempt. You don't risk anything."

"Consider going to break even. Consider protecting your account."

TRIGGER CONDITIONS for moving stop to break-even:
1. Price clears a structural level (IVB boundary, effort area edge)
2. Big trades confirm continued momentum past the level
3. CVD is pushing strongly in trade direction
4. Speed of tape validates momentum continuation
5. Volume-supported acceptance beyond the key level
"""
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from config.settings import AppSettings
    from engine.cvd_engine import CVDEngine
    from engine.speed_of_tape import SpeedOfTapeEngine
    from engine.big_trades import BigTradesEngine


@dataclass
class BreakEvenTrigger:
    should_move: bool
    reason: str
    new_stop_price: float


class BreakEvenEngine:
    def __init__(
        self,
        settings: "AppSettings",
        cvd_engine: "CVDEngine",
        speed_engine: "SpeedOfTapeEngine",
        big_trades_engine: "BigTradesEngine",
    ):
        self.cvd = cvd_engine
        self.speed = speed_engine
        self.big_trades = big_trades_engine
        self.tick_size = settings.tick_size

    def check_break_even(
        self,
        entry_price: float,
        current_price: float,
        direction: str,
        key_levels: Optional[list[float]] = None,
    ) -> BreakEvenTrigger:
        """
        Evaluate whether to move stop to break-even.

        Returns a trigger decision with the reason.
        """
        if direction == "long":
            in_profit = current_price > entry_price
            profit_ticks = (current_price - entry_price) / self.tick_size
        else:
            in_profit = current_price < entry_price
            profit_ticks = (entry_price - current_price) / self.tick_size

        if not in_profit:
            return BreakEvenTrigger(False, "Not in profit", entry_price)

        # Condition 1: key structural level cleared
        level_cleared = False
        if key_levels:
            for level in key_levels:
                if direction == "long" and current_price > level > entry_price:
                    level_cleared = True
                    break
                if direction == "short" and current_price < level < entry_price:
                    level_cleared = True
                    break

        # Condition 2: CVD strongly supporting direction
        cvd_delta = self.cvd.get_cumulative_delta()
        if direction == "long" and cvd_delta > 0:
            cvd_support = self.cvd.is_cvd_leading_price("long")
        elif direction == "short" and cvd_delta < 0:
            cvd_support = self.cvd.is_cvd_leading_price("short")
        else:
            cvd_support = False

        # Condition 3: speed of tape alive and confirming
        speed_support = self.speed.is_momentum_confirmed(direction)

        # Condition 4: big trades confirming
        big_trade_support = self.big_trades.is_confirming_direction(direction)

        # Primary trigger: level cleared + 2 or more confirmations
        if level_cleared and (cvd_support + speed_support + big_trade_support) >= 2:
            parts = [
                label for flag, label in [
                    (cvd_support,       "CVD confirmation"),
                    (speed_support,     "Speed of Tape"),
                    (big_trade_support, "Big Trade confirmation"),
                ]
                if flag
            ]
            return BreakEvenTrigger(
                should_move=True,
                reason=f"Level cleared with {', '.join(parts)}",
                new_stop_price=self._be_stop(entry_price, direction),
            )

        # Aggressive trigger: CVD leads + speed confirms, no level required
        if cvd_support and speed_support and profit_ticks >= 8:
            return BreakEvenTrigger(
                should_move=True,
                reason="CVD leading + Speed confirmed (no level required)",
                new_stop_price=self._be_stop(entry_price, direction),
            )

        return BreakEvenTrigger(False, "Conditions not met", entry_price)

    def _be_stop(self, entry_price: float, direction: str) -> float:
        """Break-even stop: entry + 1 tick buffer to avoid slippage on scratch."""
        return (
            entry_price + self.tick_size
            if direction == "long"
            else entry_price - self.tick_size
        )
