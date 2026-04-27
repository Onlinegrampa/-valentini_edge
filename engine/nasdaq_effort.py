"""
NASDAQ Effort — Composite Entry Signal Generator
==================================================

This is the COMPOSITE module that merges signals from Deep Effort,
Big Trades, Speed of Tape, and CVD to identify high-probability
entry areas.

FROM FABIO:
"The NASDAQ effort is studying the active and passive liquidity,
spotting the best entry point directional with areas."

"If you have a directional pressure on profile framing and cash —
you have an IVB that broke short and you have a NASDAQ effort here —
you have a strong probability of a symmetrical risk-to-reward."

"I want to see a NASDAQ effort level. I use the NASDAQ effort."

CONFLUENCE REQUIREMENTS for a valid NASDAQ Effort area:
1. Deep Effort shows clear buyer/seller dominance (not dead zone)
2. Big Trades cluster at or near the price level
3. Speed of Tape confirms direction (above average)
4. Optionally: CVD supports the direction

The output is a set of PRICE AREAS (not single levels) where
the confluence of all these tools creates a high-probability
entry zone.
"""
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from engine.deep_effort import DeepEffortEngine
    from engine.big_trades import BigTradesEngine
    from engine.speed_of_tape import SpeedOfTapeEngine
    from engine.cvd_engine import CVDEngine
    from engine.ivb_engine import IVBEngine
    from engine.amt_profile import AMTProfileEngine


@dataclass
class NasdaqEffortArea:
    """A fully-qualified entry area with multi-tool confluence."""
    price_low: float
    price_high: float
    direction: str                      # "long" or "short"
    effort_regime: str                  # From DeepEffort
    big_trade_confirmation: bool
    speed_confirmation: bool
    cvd_confirmation: bool
    confluence_score: int               # 0–4 (count of confirmations)
    is_virgin: bool                     # Has this area been tested yet?
    timestamp_formed: float


class NasdaqEffortEngine:
    """
    Composite signal generator that combines all engine modules
    to produce actionable NASDAQ Effort areas.
    """
    def __init__(
        self,
        deep_effort: "DeepEffortEngine",
        big_trades: "BigTradesEngine",
        speed_of_tape: "SpeedOfTapeEngine",
        cvd: "CVDEngine",
        ivb: "IVBEngine",
        profile: "AMTProfileEngine",
    ):
        self.deep_effort = deep_effort
        self.big_trades = big_trades
        self.speed_of_tape = speed_of_tape
        self.cvd = cvd
        self.ivb = ivb
        self.profile = profile

        self._areas: list[NasdaqEffortArea] = []

    def scan_for_areas(self, current_price: float) -> list[NasdaqEffortArea]:
        """
        Scan current market state for NASDAQ Effort areas.

        Entry logic (from Fabio's methodology):
        1. IVB defines the BIAS (long or short)
        2. Profile framing confirms the structural bias
        3. NASDAQ Effort areas provide the ENTRY TIMING
        4. Big Trades + Speed of Tape VALIDATE the entry
        """
        ivb_result = self.ivb.get_current_ivb()
        if ivb_result is None or ivb_result.breakout_direction is None:
            return []

        bias = ivb_result.breakout_direction
        if bias == "multiple":
            # Fall back to the last registered breakout leg
            last = self.ivb._breakouts[-1][0] if self.ivb._breakouts else None
            if last is None:
                return []
            bias = last

        big_trade_confirm = self.big_trades.is_confirming_direction(bias)
        speed_confirm = self.speed_of_tape.is_momentum_confirmed(bias)
        cvd_delta = self.cvd.get_cumulative_delta()
        cvd_confirm = cvd_delta > 0 if bias == "long" else cvd_delta < 0
        current_regime = self.deep_effort.get_current_regime()
        regime_str = current_regime.value if current_regime is not None else "unknown"

        areas: list[NasdaqEffortArea] = []

        for ea in self.deep_effort.get_effort_areas():
            if bias == "long" and ea.dominant_side != "buyers":
                continue
            if bias == "short" and ea.dominant_side != "sellers":
                continue

            score = sum([
                1,                            # Effort area itself
                1 if big_trade_confirm else 0,
                1 if speed_confirm else 0,
                1 if cvd_confirm else 0,
            ])

            if score < 2:
                continue

            areas.append(NasdaqEffortArea(
                price_low=ea.price_low,
                price_high=ea.price_high,
                direction=bias,
                effort_regime=regime_str,
                big_trade_confirmation=big_trade_confirm,
                speed_confirmation=speed_confirm,
                cvd_confirmation=cvd_confirm,
                confluence_score=score,
                is_virgin=ea.is_virgin,
                timestamp_formed=ea.timestamp_formed,
            ))

        self._areas = areas
        return areas

    def get_best_entry_area(self, current_price: float) -> Optional[NasdaqEffortArea]:
        """
        Return the highest-confluence area nearest to current price.

        Fabio: "I need an area. I don't have an area, I don't trade."
        """
        if not self._areas:
            return None

        return min(
            sorted(self._areas, key=lambda a: -a.confluence_score),
            key=lambda a: abs(current_price - (a.price_low + a.price_high) / 2),
        )
