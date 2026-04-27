"""
Deep Effort / Fluid Dynamics Algorithm
=======================================

This is Fabio's PROPRIETARY analytical framework for reading the market's
"path of least resistance." It compares EFFORT (volume, aggression, speed)
against RESULT (actual price displacement) to detect:

1. INITIATIVE — Effort is rewarded: volume pushes price in the same direction.
   "Aggressive market participants putting the feet on the gas and joining the
   trend on the upside."

2. ABSORPTION — Effort is NOT rewarded: massive volume but price doesn't move.
   "All this input of volume/delta got absorbed and probably this absorption
   happened here and we will continue on the upside."
   "The same effort but more results = path of least resistance."

3. EXHAUSTION — Decreasing effort with weakening result. Volume dries up.
   "Decreasing volume, the aggression is getting lower and lower. You have
   a divergence and the price snaps back to the value/efficiency."

4. LIQUIDITY WALL — Price hits a passive order cluster and stops dead.
   "They punched a wall. They accepted the round number with a NASDAQ
   effort area that means buyers are in control."

FROM FABIO:
"The correlation between the effort and the results of the player — if the
volume is doing something and the aggressive market participants are doing
something, what is the result?"

"When the big calm guy that was absorbing these orders gets aggressive,
it brings the price back down. Absorption, I hold, I hold, I hold —
then aggression, bam bam."
"""
import numpy as np
from dataclasses import dataclass
from typing import Optional, Literal, TYPE_CHECKING
from enum import Enum
from collections import deque

from data.feed_handler import TickEvent, TickType, Side

if TYPE_CHECKING:
    from config.settings import AppSettings


class MarketRegime(str, Enum):
    INITIATIVE_BUY = "initiative_buy"
    INITIATIVE_SELL = "initiative_sell"
    ABSORPTION_AT_SUPPORT = "absorption_at_support"
    ABSORPTION_AT_RESISTANCE = "absorption_at_resistance"
    EXHAUSTION_LONG = "exhaustion_long"
    EXHAUSTION_SHORT = "exhaustion_short"
    LIQUIDITY_WALL = "liquidity_wall"
    COMPRESSION = "compression"      # Pre-breakout squeeze
    DEAD_ZONE = "dead_zone"          # No participation


@dataclass
class EffortResultReading:
    """Single effort-vs-result measurement for a range bar."""
    timestamp: float
    bar_open: float
    bar_close: float
    bar_high: float
    bar_low: float
    total_volume: int
    buy_volume: int
    sell_volume: int
    delta: int                       # buy_volume - sell_volume
    price_displacement: float        # close - open
    bar_range: float                 # high - low
    effort_score: float              # Normalized volume intensity
    result_score: float              # Normalized price displacement
    regime: MarketRegime
    big_trade_count: int
    speed_of_tape_value: float       # Populated by SpeedOfTape module


@dataclass
class EffortArea:
    """
    A detected area of significant effort — maps to "NASDAQ Effort" zones.
    These are the colored areas Fabio shows on his charts.
    """
    price_low: float
    price_high: float
    dominant_side: Literal["buyers", "sellers"]
    total_effort: float
    total_result: float
    efficiency_ratio: float          # result / effort
    is_virgin: bool                  # Has this area been tested yet?
    timestamp_formed: float


class DeepEffortEngine:
    """
    Computes effort-vs-result analysis on range-based bars.

    Fabio uses RANGE CHARTS (not time-based) for effort analysis:
    - 40 range for standard entries
    - 80 range for long-term structural analysis
    - 160 range for major reversal levels
    """
    def __init__(self, settings: "AppSettings", range_size: int = 40):
        self.settings = settings
        self.range_size = range_size  # Ticks per range bar
        self.tick_size = settings.tick_size

        # Current range bar accumulator
        self._current_bar_ticks: list[TickEvent] = []
        self._current_bar_high: float = 0.0
        self._current_bar_low: float = float('inf')
        self._current_bar_open: float = 0.0

        # Completed bars
        self._bars: deque[EffortResultReading] = deque(maxlen=500)
        self._effort_areas: list[EffortArea] = []

        # Rolling stats for normalization (EMA)
        self._volume_ema: float = 0.0
        self._displacement_ema: float = 0.0
        self._ema_alpha: float = 0.1

    def on_tick(self, tick: TickEvent):
        """Accumulate ticks into range bars and analyze completed bars."""
        if tick.tick_type != TickType.TRADE:
            return

        if not self._current_bar_ticks:
            self._current_bar_open = tick.price

        self._current_bar_ticks.append(tick)
        self._current_bar_high = max(self._current_bar_high, tick.price)
        self._current_bar_low = min(self._current_bar_low, tick.price)

        bar_range_ticks = (self._current_bar_high - self._current_bar_low) / self.tick_size
        if bar_range_ticks >= self.range_size:
            self._close_bar(tick.price)

    def _close_bar(self, close_price: float):
        """Complete a range bar and compute effort/result metrics."""
        ticks = self._current_bar_ticks
        if not ticks:
            return

        buy_vol = sum(t.size for t in ticks if t.side == Side.BUY)
        sell_vol = sum(t.size for t in ticks if t.side == Side.SELL)
        total_vol = buy_vol + sell_vol
        delta = buy_vol - sell_vol
        displacement = close_price - self._current_bar_open
        bar_range = self._current_bar_high - self._current_bar_low

        # Update EMAs for normalization
        self._volume_ema = (
            self._ema_alpha * total_vol +
            (1 - self._ema_alpha) * self._volume_ema
        )
        self._displacement_ema = (
            self._ema_alpha * abs(displacement) +
            (1 - self._ema_alpha) * self._displacement_ema
        )

        effort = total_vol / max(self._volume_ema, 1)
        result = abs(displacement) / max(self._displacement_ema, self.tick_size)

        regime = self._classify_regime(effort, result, delta, displacement)

        big_count = sum(
            1 for t in ticks if t.size >= self.settings.big_trade_threshold_nq
        )

        reading = EffortResultReading(
            timestamp=ticks[-1].timestamp.timestamp(),
            bar_open=self._current_bar_open,
            bar_close=close_price,
            bar_high=self._current_bar_high,
            bar_low=self._current_bar_low,
            total_volume=total_vol,
            buy_volume=buy_vol,
            sell_volume=sell_vol,
            delta=delta,
            price_displacement=displacement,
            bar_range=bar_range,
            effort_score=effort,
            result_score=result,
            regime=regime,
            big_trade_count=big_count,
            speed_of_tape_value=0.0
        )

        self._bars.append(reading)
        self._detect_effort_areas()

        # Reset accumulator
        self._current_bar_ticks.clear()
        self._current_bar_high = 0.0
        self._current_bar_low = float('inf')
        self._current_bar_open = 0.0

    def _classify_regime(
        self,
        effort: float,
        result: float,
        delta: int,
        displacement: float,
    ) -> MarketRegime:
        """
        Classify the current bar into a market regime.

        Key logic from Fabio:
        - High effort + High result in same direction = INITIATIVE
        - High effort + Low result = ABSORPTION
        - Decreasing effort + Price at extreme = EXHAUSTION
        - Tiny effort + No movement = DEAD ZONE
        """
        if effort < 0.3 and result < 0.3:
            return MarketRegime.DEAD_ZONE

        # ABSORPTION: large volume, price barely moves
        if effort > 1.5 and result < 0.5:
            return (
                MarketRegime.ABSORPTION_AT_RESISTANCE
                if delta > 0
                else MarketRegime.ABSORPTION_AT_SUPPORT
            )

        # INITIATIVE: volume and price move in lockstep
        if effort > 1.0 and result > 1.0:
            if displacement > 0 and delta > 0:
                return MarketRegime.INITIATIVE_BUY
            if displacement < 0 and delta < 0:
                return MarketRegime.INITIATIVE_SELL

        # EXHAUSTION: three consecutive bars of declining volume
        if len(self._bars) >= 3:
            recent_vols = [b.total_volume for b in list(self._bars)[-3:]]
            if all(recent_vols[i] > recent_vols[i + 1] for i in range(2)):
                return (
                    MarketRegime.EXHAUSTION_LONG
                    if displacement > 0
                    else MarketRegime.EXHAUSTION_SHORT
                )

        # COMPRESSION: tight price range, moderate volume — pre-breakout squeeze
        if result < 0.5 and 0.5 < effort < 1.5:
            return MarketRegime.COMPRESSION

        return MarketRegime.DEAD_ZONE

    def _detect_effort_areas(self):
        """
        Scan recent bars to identify "NASDAQ Effort" areas.

        An effort area is a price zone where:
        - Significant volume was concentrated
        - One side (buyers or sellers) was clearly dominant
        - The area can be retested as a support/resistance level

        Fabio: "You go on the NASDAQ effort and you watch the area.
        If we have a pullback on this area, we can engage."
        """
        if len(self._bars) < 3:
            return

        recent = list(self._bars)[-3:]
        total_buy = sum(b.buy_volume for b in recent)
        total_sell = sum(b.sell_volume for b in recent)
        total_effort = sum(b.effort_score for b in recent)
        total_result = sum(abs(b.price_displacement) for b in recent)

        if total_buy > total_sell * 1.3:
            dominant: Literal["buyers", "sellers"] = "buyers"
        elif total_sell > total_buy * 1.3:
            dominant = "sellers"
        else:
            return  # No clear dominance — skip

        area = EffortArea(
            price_low=min(b.bar_low for b in recent),
            price_high=max(b.bar_high for b in recent),
            dominant_side=dominant,
            total_effort=total_effort,
            total_result=total_result,
            efficiency_ratio=total_result / max(total_effort, 0.01),
            is_virgin=True,
            timestamp_formed=recent[-1].timestamp,
        )
        self._effort_areas.append(area)

    def get_current_regime(self) -> Optional[MarketRegime]:
        """Return the most recent bar's regime classification."""
        return self._bars[-1].regime if self._bars else None

    def get_effort_areas(self) -> list[EffortArea]:
        """Return all detected effort areas for the session."""
        return self._effort_areas

    def get_path_of_least_resistance(self) -> Optional[str]:
        """
        Determine overall directional pressure from the last 5 bars.

        Fabio: "When the market is rewarding which market participants,
        you are free."
        """
        if len(self._bars) < 5:
            return None

        recent = list(self._bars)[-5:]
        buy_rewarded = sum(
            1 for b in recent if b.regime == MarketRegime.INITIATIVE_BUY
        )
        sell_rewarded = sum(
            1 for b in recent if b.regime == MarketRegime.INITIATIVE_SELL
        )

        if buy_rewarded > sell_rewarded + 1:
            return "long"
        if sell_rewarded > buy_rewarded + 1:
            return "short"
        return "neutral"
