"""
Cumulative Volume Delta (CVD) Engine
=====================================

Tracks the RUNNING NET aggressive buying vs selling pressure.
CVD = cumulative sum of (buy market orders - sell market orders).

FROM FABIO:
"CVD — cumulative volume delta — gives you a benchmark for pressure of
volume. You are out of balance. The probability you will find a new point
of balance is high. With CVD you see buyers starting 1.2, 1.4, 1.6 —
it means the price is probably going up because they are interested."

"When you see CVD pushing up and you see this leg already building,
you can already put to break even. Because as the smallest retracement,
aggressive buyers will continue to push up."

KEY PATTERNS:
1. CVD CONFIRMATION — CVD and price move together. Trend is genuine.
2. CVD DIVERGENCE — Price makes new high but CVD doesn't. Trapped longs.
   "All this effort is getting absorbed. Expect a reversal."
3. CVD LEADING — CVD breaks above while price is still range-bound.
   "They are already above the top with the CVD. It means they are
   continuing to load."
"""
import numpy as np
from dataclasses import dataclass
from collections import deque
from datetime import datetime
from typing import TYPE_CHECKING

from data.feed_handler import TickEvent, TickType, Side

if TYPE_CHECKING:
    from config.settings import AppSettings


@dataclass
class CVDReading:
    timestamp: datetime
    cumulative_delta: int
    bar_delta: int
    price: float
    is_divergent: bool        # CVD vs price divergence detected
    divergence_type: str      # "bullish", "bearish", or ""


class CVDEngine:
    def __init__(self, settings: "AppSettings"):
        self._cumulative_delta: int = 0
        self._bar_delta: int = 0
        self._readings: deque[CVDReading] = deque(maxlen=5000)
        self._price_highs: deque[float] = deque(maxlen=50)
        self._cvd_at_highs: deque[int] = deque(maxlen=50)
        self._price_lows: deque[float] = deque(maxlen=50)
        self._cvd_at_lows: deque[int] = deque(maxlen=50)

    def on_tick(self, tick: TickEvent):
        if tick.tick_type != TickType.TRADE:
            return

        if tick.side == Side.BUY:
            self._cumulative_delta += tick.size
            self._bar_delta += tick.size
        elif tick.side == Side.SELL:
            self._cumulative_delta -= tick.size
            self._bar_delta -= tick.size

    def on_bar_close(
        self,
        timestamp: datetime,
        bar_close_price: float,
        bar_high: float,
        bar_low: float,
    ):
        """
        Called when a bar/candle closes. Records the CVD reading
        and checks for divergences.
        """
        self._price_highs.append(bar_high)
        self._cvd_at_highs.append(self._cumulative_delta)
        self._price_lows.append(bar_low)
        self._cvd_at_lows.append(self._cumulative_delta)

        is_divergent, div_type = self._check_divergence()

        self._readings.append(CVDReading(
            timestamp=timestamp,
            cumulative_delta=self._cumulative_delta,
            bar_delta=self._bar_delta,
            price=bar_close_price,
            is_divergent=is_divergent,
            divergence_type=div_type,
        ))
        self._bar_delta = 0

    def _check_divergence(self) -> tuple[bool, str]:
        """
        Detect CVD vs Price divergence.

        Bearish divergence: Price makes higher high, CVD makes lower high.
        → "They are getting absorbed. All this effort not rewarded."

        Bullish divergence: Price makes lower low, CVD makes higher low.
        → "Sellers effort absorbed, buyers loading passively."
        """
        if len(self._price_highs) < 2:
            return False, ""

        # Bearish: price higher high, CVD lower high
        if (self._price_highs[-1] > self._price_highs[-2] and
                self._cvd_at_highs[-1] < self._cvd_at_highs[-2]):
            return True, "bearish"

        # Bullish: price lower low, CVD higher low
        if (self._price_lows[-1] < self._price_lows[-2] and
                self._cvd_at_lows[-1] > self._cvd_at_lows[-2]):
            return True, "bullish"

        return False, ""

    def get_cumulative_delta(self) -> int:
        return self._cumulative_delta

    def get_recent_readings(self, n: int = 20) -> list[CVDReading]:
        return list(self._readings)[-n:]

    def is_cvd_leading_price(self, direction: str) -> bool:
        """
        Is CVD making new extremes while price hasn't yet?
        This signals hidden accumulation/distribution.

        Fabio: "They are already above the top with the CVD.
        It means they are continuing to load."
        """
        if len(self._readings) < 5:
            return False

        recent = list(self._readings)[-5:]
        cvd_trend = recent[-1].cumulative_delta - recent[0].cumulative_delta
        price_trend = recent[-1].price - recent[0].price

        if direction == "long":
            return cvd_trend > 0 and price_trend <= 0
        if direction == "short":
            return cvd_trend < 0 and price_trend >= 0
        return False

    def reset_session(self):
        self._cumulative_delta = 0
        self._bar_delta = 0
        self._readings.clear()
        self._price_highs.clear()
        self._cvd_at_highs.clear()
        self._price_lows.clear()
        self._cvd_at_lows.clear()
