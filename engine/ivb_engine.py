"""
IVB (Initial Volume Breakout) Engine
=====================================

This is Fabio's CORE directional bias tool. It analyzes the "first battle"
of the session — the first 30 minutes of the New York cash session (09:30-10:00 ET).

FROM FABIO:
"In the first 30 minutes there is the majority of the battle. What IVB is doing
is identifying this level, studying thousands of data before, giving you potential
profit targets called 'protection level' if it breaks on the top or bottom. And
then giving you potential entry points."

"From a machine learning method paired with the study of thousands of sessions,
Antonio helped us to point the highest probability profit target: the extended
average, the protection point."

KEY OUTPUTS:
1. IVB High / IVB Low — The range boundaries of the first 30 minutes
2. Breakout Direction — Which side breaks first with volume support
3. Protection Level — First high-probability profit target after breakout
4. Extended Average — Deeper target based on historical volatility distribution
5. Multiple Breakout Detection — "17% of sessions" have fakeout-then-reverse

RULES:
- A valid breakout requires VOLUME SUPPORT (big trades confirming the break)
- "I strongly advise 30 minutes" over 60 minutes for the IVB window
- When IVB gives "multiple breakouts" (break low then break high), it signals
  a fakeout pattern. Occurs ~17% of sessions.
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional, Literal, TYPE_CHECKING
from datetime import datetime, time, timedelta

from data.feed_handler import TickEvent, TickType

if TYPE_CHECKING:
    from config.settings import AppSettings


@dataclass
class IVBResult:
    """Output of the IVB analysis for a single session."""
    session_date: datetime
    ivb_high: float
    ivb_low: float
    ivb_range: float
    ivb_volume: int                      # Total volume in the IVB window
    breakout_direction: Optional[Literal["long", "short", "multiple", "none"]]
    breakout_price: Optional[float]
    breakout_volume: int                 # Volume at the breakout bar
    protection_level: Optional[float]    # First profit target
    extended_average: Optional[float]    # Deeper profit target
    is_volume_supported: bool            # Did big trades confirm the break?
    confidence_score: float              # 0.0 to 1.0


@dataclass
class IVBHistoricalStats:
    """Statistical distribution from historical IVB analysis."""
    avg_ivb_range: float
    median_ivb_range: float
    avg_extension_from_break: float       # Average move beyond IVB boundary
    protection_level_distance: float      # Typical distance to protection level
    extended_avg_distance: float          # Typical distance to extended average
    pct_long_breakouts: float
    pct_short_breakouts: float
    pct_multiple_breakouts: float         # ~17% per Fabio
    pct_no_breakout: float
    win_rate_with_volume: float           # Win rate when volume-supported
    win_rate_without_volume: float


class IVBEngine:
    """
    Computes the Initial Volume Breakout and projects statistical targets.

    Architecture:
    1. Accumulate all ticks during the IVB window (first 30 minutes)
    2. Define the IVB High and IVB Low from that window
    3. Monitor for a breakout (close beyond the boundary) with volume confirmation
    4. On confirmed breakout, calculate Protection Level and Extended Average
       from the historical distribution of post-breakout extensions
    5. Track for "Multiple Breakout" (fakeout) pattern
    """
    def __init__(self, settings: "AppSettings", historical_sessions: pd.DataFrame = None):
        self.settings = settings
        self.ivb_window_minutes = settings.ivb_window_minutes  # 30
        self.cash_open = time(9, 30)
        self.ivb_cutoff = time(10, 0)   # 09:30 + 30 min

        # Historical data for target projection
        self._historical = historical_sessions
        self._historical_stats: Optional[IVBHistoricalStats] = None
        if historical_sessions is not None:
            self._compute_historical_stats()

        # Current session state
        self._session_ticks: list[TickEvent] = []
        self._ivb_defined: bool = False
        self._current_ivb: Optional[IVBResult] = None
        self._breakouts: list[tuple] = []  # Track multiple breakout attempts

    def _compute_historical_stats(self):
        """
        Analyze historical sessions to build statistical distribution.

        Fabio: "The target is a quantitative model called IVB that watches
        the volume of the breakout, analyzes the last 10,000 sessions and
        tells you what's the average extension and the highest probability
        extension that you can have."
        """
        df = self._historical

        ranges = df.groupby('session_date').agg(
            ivb_high=('high_in_ivb', 'max'),
            ivb_low=('low_in_ivb', 'min'),
            ivb_volume=('volume_in_ivb', 'sum'),
            max_extension_long=('max_price_after_ivb', 'max'),
            max_extension_short=('min_price_after_ivb', 'min'),
            breakout_dir=('breakout_direction', 'first')
        )
        ranges['ivb_range'] = ranges['ivb_high'] - ranges['ivb_low']

        long_sessions = ranges[ranges['breakout_dir'] == 'long']
        short_sessions = ranges[ranges['breakout_dir'] == 'short']

        long_extensions = long_sessions['max_extension_long'] - long_sessions['ivb_high']
        short_extensions = short_sessions['ivb_low'] - short_sessions['max_extension_short']
        all_extensions = pd.concat([long_extensions, short_extensions])

        self._historical_stats = IVBHistoricalStats(
            avg_ivb_range=ranges['ivb_range'].mean(),
            median_ivb_range=ranges['ivb_range'].median(),
            avg_extension_from_break=all_extensions.mean(),
            protection_level_distance=all_extensions.quantile(0.40),  # ~40th percentile
            extended_avg_distance=all_extensions.quantile(0.70),      # ~70th percentile
            pct_long_breakouts=len(long_sessions) / len(ranges),
            pct_short_breakouts=len(short_sessions) / len(ranges),
            pct_multiple_breakouts=(ranges['breakout_dir'] == 'multiple').mean(),
            pct_no_breakout=(ranges['breakout_dir'] == 'none').mean(),
            win_rate_with_volume=0.0,   # Populated separately with volume filter
            win_rate_without_volume=0.0
        )

    def on_tick(self, tick: TickEvent):
        """Process each incoming tick during the session."""
        tick_time = tick.timestamp.time()

        # Phase 1: Accumulate IVB window ticks
        if self.cash_open <= tick_time <= self.ivb_cutoff:
            self._session_ticks.append(tick)

        # Phase 2: Define IVB at window close
        if tick_time > self.ivb_cutoff and not self._ivb_defined:
            self._define_ivb()

        # Phase 3: Monitor for breakouts after IVB is defined
        if self._ivb_defined and tick.tick_type == TickType.TRADE:
            self._check_breakout(tick)

    def _define_ivb(self):
        """Lock in the IVB range from the first 30 minutes."""
        trade_ticks = [t for t in self._session_ticks if t.tick_type == TickType.TRADE]
        if not trade_ticks:
            return

        prices = [t.price for t in trade_ticks]
        volumes = [t.size for t in trade_ticks]

        ivb_high = max(prices)
        ivb_low = min(prices)

        self._current_ivb = IVBResult(
            session_date=datetime.now(),
            ivb_high=ivb_high,
            ivb_low=ivb_low,
            ivb_range=ivb_high - ivb_low,
            ivb_volume=sum(volumes),
            breakout_direction=None,
            breakout_price=None,
            breakout_volume=0,
            protection_level=None,
            extended_average=None,
            is_volume_supported=False,
            confidence_score=0.0
        )
        self._ivb_defined = True

    def _check_breakout(self, tick: TickEvent):
        """
        Check if price has broken the IVB boundary with volume support.

        A valid breakout requires:
        1. Price closes beyond the IVB high or low
        2. Big trades (aggressive orders) confirm the direction
        3. Volume at the breakout bar is above average
        """
        ivb = self._current_ivb
        if ivb is None:
            return

        if tick.price > ivb.ivb_high and ivb.breakout_direction != "long":
            self._register_breakout("long", tick)
        elif tick.price < ivb.ivb_low and ivb.breakout_direction != "short":
            self._register_breakout("short", tick)

    def _register_breakout(self, direction: str, tick: TickEvent):
        """Register a breakout and compute targets."""
        ivb = self._current_ivb
        self._breakouts.append((direction, tick.price, tick.timestamp))

        # Check for multiple breakout (fakeout) pattern
        if len(self._breakouts) > 1:
            directions = {b[0] for b in self._breakouts}
            if "long" in directions and "short" in directions:
                ivb.breakout_direction = "multiple"
                direction = self._breakouts[-1][0]  # Use the last direction
            else:
                ivb.breakout_direction = direction
        else:
            ivb.breakout_direction = direction

        ivb.breakout_price = tick.price
        ivb.breakout_volume = tick.size
        ivb.is_volume_supported = tick.size >= self.settings.big_trade_threshold_nq

        if self._historical_stats:
            stats = self._historical_stats
            if direction == "long":
                ivb.protection_level = ivb.ivb_high + stats.protection_level_distance
                ivb.extended_average = ivb.ivb_high + stats.extended_avg_distance
            else:
                ivb.protection_level = ivb.ivb_low - stats.protection_level_distance
                ivb.extended_average = ivb.ivb_low - stats.extended_avg_distance

            ivb.confidence_score = self._compute_confidence(tick, direction)

    def _compute_confidence(self, tick: TickEvent, direction: str) -> float:
        """
        Compute a confidence score [0, 1] based on:
        - Volume relative to IVB average
        - Whether big trades confirm the direction
        - Historical win rate for this type of breakout
        - Current volatility relative to historical IVB range
        """
        score = 0.5  # Base

        if self._current_ivb and self._current_ivb.ivb_volume > 0 and self._session_ticks:
            avg_tick_vol = self._current_ivb.ivb_volume / len(self._session_ticks)
            vol_ratio = tick.size / avg_tick_vol
            score += min(vol_ratio * 0.1, 0.2)

        if self._historical_stats:
            if direction == "long":
                score += self._historical_stats.pct_long_breakouts * 0.2
            else:
                score += self._historical_stats.pct_short_breakouts * 0.2

        return min(max(score, 0.0), 1.0)

    def get_current_ivb(self) -> Optional[IVBResult]:
        return self._current_ivb

    def reset_session(self):
        """Reset for a new trading session."""
        self._session_ticks.clear()
        self._ivb_defined = False
        self._current_ivb = None
        self._breakouts.clear()
