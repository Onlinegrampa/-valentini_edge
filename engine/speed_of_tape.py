"""
Speed of Tape (Velocity Tracker)
=================================

Measures the RATE of executions (contracts filled per unit time).
This is Fabio's confirmation tool for momentum.

FROM FABIO:
"I find something that changed the momentum model — the study of not only
aggressive market participants filtered for size (big trades) — it's the
speed of these participants."

"When you see that the market is giving you not only big strong aggression
level plus cluster of speed of buy orders — treat this as a histogram.
This surge in aggression of the volume of the buyers is telling you the
auction is done. Expect an explosion up."

"Speed of tape is like a validation of the most important aggressive orders."

When speed is HIGH in the direction of bias → validates momentum.
When speed DIES → "speed of tape went to sleep" → no edge, stand aside.
"""
import numpy as np
from dataclasses import dataclass
from collections import deque
from datetime import datetime, timedelta
from typing import Optional, TYPE_CHECKING

from data.feed_handler import TickEvent, TickType, Side

if TYPE_CHECKING:
    from config.settings import AppSettings


@dataclass
class SpeedReading:
    """Single speed-of-tape measurement."""
    timestamp: datetime
    contracts_per_second: float
    buy_speed: float          # Buy-side contracts/sec
    sell_speed: float         # Sell-side contracts/sec
    dominant_side: str        # "buyers" | "sellers" | "neutral"
    is_above_average: bool
    percentile: float         # 0–100: where this reading falls historically
    acceleration: float       # Rate of change vs previous reading


class SpeedOfTapeEngine:
    """
    Tracks execution velocity in real-time using a sliding window.

    Implementation:
    - Maintains a rolling window of trade timestamps and sizes
    - Computes contracts/second for buy-side and sell-side separately
    - Compares current speed to a rolling average baseline
    - Signals when speed surges (momentum) or dies (consolidation)
    """
    def __init__(self, settings: "AppSettings"):
        self.window_ms = settings.speed_of_tape_window_ms  # 500ms default
        self.avg_period = settings.speed_of_tape_avg_period

        # Rolling trade buffer: (timestamp, size, side)
        self._trades: deque[tuple[datetime, int, Side]] = deque(maxlen=50_000)
        self._readings: deque[SpeedReading] = deque(maxlen=1000)

        # Historical speed samples for percentile/baseline computation
        self._speed_history: deque[float] = deque(maxlen=500)
        self._buy_speed_history: deque[float] = deque(maxlen=500)
        self._sell_speed_history: deque[float] = deque(maxlen=500)

    def on_tick(self, tick: TickEvent):
        """Process incoming trade tick."""
        if tick.tick_type != TickType.TRADE:
            return
        self._trades.append((tick.timestamp, tick.size, tick.side))
        self._compute_speed(tick.timestamp)

    def _compute_speed(self, now: datetime):
        """Compute current speed-of-tape reading."""
        cutoff = now - timedelta(milliseconds=self.window_ms)
        window_trades = [(ts, sz, sd) for ts, sz, sd in self._trades if ts >= cutoff]

        if not window_trades:
            return

        window_seconds = self.window_ms / 1000.0
        buy_contracts = sum(sz for _, sz, sd in window_trades if sd == Side.BUY)
        sell_contracts = sum(sz for _, sz, sd in window_trades if sd == Side.SELL)
        total_contracts = buy_contracts + sell_contracts

        cps = total_contracts / window_seconds
        buy_speed = buy_contracts / window_seconds
        sell_speed = sell_contracts / window_seconds

        self._speed_history.append(cps)
        self._buy_speed_history.append(buy_speed)
        self._sell_speed_history.append(sell_speed)

        avg_speed = float(np.mean(self._speed_history))

        if len(self._speed_history) > 10:
            sorted_history = sorted(self._speed_history)
            percentile = np.searchsorted(sorted_history, cps) / len(sorted_history) * 100
        else:
            percentile = 50.0

        accel = 0.0
        if self._readings:
            accel = cps - self._readings[-1].contracts_per_second

        if buy_speed > sell_speed * 1.5:
            dominant = "buyers"
        elif sell_speed > buy_speed * 1.5:
            dominant = "sellers"
        else:
            dominant = "neutral"

        self._readings.append(SpeedReading(
            timestamp=now,
            contracts_per_second=cps,
            buy_speed=buy_speed,
            sell_speed=sell_speed,
            dominant_side=dominant,
            is_above_average=cps > avg_speed,
            percentile=float(percentile),
            acceleration=accel,
        ))

    def get_current(self) -> Optional[SpeedReading]:
        return self._readings[-1] if self._readings else None

    def is_tape_alive(self) -> bool:
        """
        Is the tape showing meaningful activity?
        Fabio: "Speed of tape is dry" = no edge.
        """
        current = self.get_current()
        return current is not None and current.percentile > 30

    def is_momentum_confirmed(self, direction: str) -> bool:
        """
        Does speed-of-tape confirm momentum in the given direction?

        Fabio: "High speed of tape + big trades = masterpiece setup."
        """
        current = self.get_current()
        if current is None:
            return False

        if direction == "long":
            return (
                current.dominant_side == "buyers"
                and current.is_above_average
                and current.percentile > 60
            )
        if direction == "short":
            return (
                current.dominant_side == "sellers"
                and current.is_above_average
                and current.percentile > 60
            )
        return False
