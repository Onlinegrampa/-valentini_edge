"""
Big Trades Aggregator
======================

Filters and tracks large aggressive market orders in real-time.
These represent institutional or professional participants moving
significant size.

FROM FABIO:
"I spend more than 50 hours studying volume spread analysis."
"What we call the big trades — the study of the speed of these participants."
"One single order, 124 contracts on NASDAQ — nominal value of more than
$100 million. You understand who these people are playing this game."

FILTER SETTINGS (NQ):
- Default: 30-60 contracts minimum
- Fabio's setting: Uses configurable threshold per asset
- ES: ~100 contracts minimum
- Visualization: "Bubbles" showing size at price level

KEY ANALYSIS:
1. Are big trades being REWARDED? (Price moves in their direction)
2. Are big trades being ABSORBED? (Price doesn't follow despite size)
3. Where are big trades CLUSTERING? (Institutional interest zones)
4. Are big trades CONFIRMING the IVB breakout direction?
"""
import numpy as np
from dataclasses import dataclass, field
from collections import deque, defaultdict
from datetime import datetime
from typing import TYPE_CHECKING

from data.feed_handler import TickEvent, TickType, Side

if TYPE_CHECKING:
    from config.settings import AppSettings


@dataclass
class BigTrade:
    """A single large aggressive order."""
    timestamp: datetime
    price: float
    size: int
    side: Side
    was_rewarded: bool = False      # Did price follow?
    price_after_5s: float = 0.0     # Price 5 seconds later
    price_after_30s: float = 0.0    # Price 30 seconds later


@dataclass
class BigTradeCluster:
    """A cluster of big trades at a price level."""
    price_level: float
    total_buy_size: int
    total_sell_size: int
    trade_count: int
    dominant_side: str
    is_absorption_zone: bool
    net_delta: int


def _empty_cluster() -> BigTradeCluster:
    return BigTradeCluster(
        price_level=0.0,
        total_buy_size=0,
        total_sell_size=0,
        trade_count=0,
        dominant_side="",
        is_absorption_zone=False,
        net_delta=0,
    )


class BigTradesEngine:
    """
    Real-time aggregation and analysis of large aggressive orders.
    """
    def __init__(self, settings: "AppSettings"):
        self.threshold = settings.big_trade_threshold_nq       # 30 contracts
        self.max_threshold = settings.big_trade_threshold_nq_max  # 60

        self._big_trades: deque[BigTrade] = deque(maxlen=10_000)
        self._all_trades: deque[TickEvent] = deque(maxlen=100_000)
        self._clusters: dict[float, BigTradeCluster] = defaultdict(_empty_cluster)

    def on_tick(self, tick: TickEvent):
        if tick.tick_type != TickType.TRADE:
            return

        self._all_trades.append(tick)

        if tick.size >= self.threshold:
            bt = BigTrade(
                timestamp=tick.timestamp,
                price=tick.price,
                size=tick.size,
                side=tick.side,
            )
            self._big_trades.append(bt)
            self._update_cluster(bt)
            self._check_reward_for_past_trades(tick)

    def _update_cluster(self, bt: BigTrade):
        """Aggregate big trades into price-level clusters (0.5-point buckets)."""
        level = round(bt.price * 2) / 2
        cluster = self._clusters[level]
        cluster.price_level = level
        cluster.trade_count += 1

        if bt.side == Side.BUY:
            cluster.total_buy_size += bt.size
        else:
            cluster.total_sell_size += bt.size

        cluster.net_delta = cluster.total_buy_size - cluster.total_sell_size
        cluster.dominant_side = "buyers" if cluster.net_delta >= 0 else "sellers"

        # Absorption: both sides have committed significant size at this level
        min_side = min(cluster.total_buy_size, cluster.total_sell_size)
        cluster.is_absorption_zone = min_side > 50

    def _check_reward_for_past_trades(self, current_tick: TickEvent):
        """
        Check if past big trades were rewarded by subsequent price movement.

        Fabio: "Sellers getting rewarded? Buyers getting rewarded?
        When the market is rewarding which market participants, you are free."
        """
        for bt in self._big_trades:
            if bt.was_rewarded:
                continue
            elapsed = (current_tick.timestamp - bt.timestamp).total_seconds()
            if 4.5 <= elapsed <= 5.5:
                bt.price_after_5s = current_tick.price
                displacement = current_tick.price - bt.price
                if bt.side == Side.BUY and displacement > 0:
                    bt.was_rewarded = True
                elif bt.side == Side.SELL and displacement < 0:
                    bt.was_rewarded = True

    def get_session_big_trades(self) -> list[BigTrade]:
        return list(self._big_trades)

    def get_clusters(self) -> list[BigTradeCluster]:
        return [c for c in self._clusters.values() if c.trade_count > 0]

    def get_absorption_zones(self) -> list[BigTradeCluster]:
        """Return price levels where large orders are being absorbed."""
        return [c for c in self._clusters.values() if c.is_absorption_zone]

    def get_reward_rate(self, side: str, lookback: int = 20) -> float:
        """
        What percentage of recent big trades on this side were rewarded?
        High reward rate = directional momentum is genuine.
        """
        recent = [bt for bt in self._big_trades if bt.side.value == side][-lookback:]
        if not recent:
            return 0.0
        return sum(1 for bt in recent if bt.was_rewarded) / len(recent)

    def is_confirming_direction(self, direction: str) -> bool:
        """Are recent big trades confirming the given directional bias?"""
        if not self._big_trades:
            return False
        recent = list(self._big_trades)[-10:]
        buy_big = sum(bt.size for bt in recent if bt.side == Side.BUY)
        sell_big = sum(bt.size for bt in recent if bt.side == Side.SELL)
        if direction == "long":
            return buy_big > sell_big * 1.5
        if direction == "short":
            return sell_big > buy_big * 1.5
        return False
