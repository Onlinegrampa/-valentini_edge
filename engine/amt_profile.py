"""
AMT (Auction Market Theory) Profile Engine
============================================

Builds high-precision volume profiles and TPO (Time-Price-Opportunity)
profiles specifically for the CASH SESSION (09:30-16:00 ET).

FROM FABIO:
"Every time a limit order is matched with a market order we have a
transaction. Every successful transaction we can visualize distributed
for each tick. What comes out is the volume profile."

"When we are watching the volume profile we are watching how market
participants are interacting at each price level."

"When you are officially discount in the direction of the IVB —
below the Value Area Low — this is where the best opportunities are."

KEY OUTPUTS:
- POC (Point of Control): Price with highest volume concentration
- VAH (Value Area High): Upper bound of 70% volume concentration
- VAL (Value Area Low): Lower bound of 70% volume concentration
- High Volume Nodes (HVN): Price clusters with heavy activity
- Low Volume Nodes (LVN): Price gaps with minimal activity
  → "Low volume node that is giving you the possibility to capitalize"
- Delta Profile: Net aggressive delta at each price level
"""
import numpy as np
from dataclasses import dataclass
from collections import defaultdict
from typing import Optional, TYPE_CHECKING

from data.feed_handler import TickEvent, TickType, Side

if TYPE_CHECKING:
    from config.settings import AppSettings


@dataclass
class VolumeProfileResult:
    poc_price: float
    poc_volume: int
    vah: float
    val: float
    total_volume: int
    price_levels: dict[float, dict]   # price → {volume, buy_vol, sell_vol, delta, trade_count}
    high_volume_nodes: list[float]
    low_volume_nodes: list[float]
    delta_poc: float                  # Price with highest absolute net delta


def _empty_level() -> dict:
    return {"volume": 0, "buy_vol": 0, "sell_vol": 0, "delta": 0, "trade_count": 0}


class AMTProfileEngine:
    """
    Builds volume profiles from tick data.

    Operates on the cash session only (09:30-16:00 ET).
    Uses tick-level data for maximum precision.
    """
    def __init__(self, settings: "AppSettings"):
        self.tick_size = settings.tick_size
        self.value_area_pct = 0.70  # Standard 70% Value Area

        self._profile: dict[float, dict] = defaultdict(_empty_level)
        self._total_volume: int = 0

    def on_tick(self, tick: TickEvent):
        """Accumulate each trade into the profile."""
        if tick.tick_type != TickType.TRADE:
            return

        price = round(tick.price / self.tick_size) * self.tick_size
        level = self._profile[price]

        level["volume"] += tick.size
        level["trade_count"] += 1
        self._total_volume += tick.size

        if tick.side == Side.BUY:
            level["buy_vol"] += tick.size
            level["delta"] += tick.size
        elif tick.side == Side.SELL:
            level["sell_vol"] += tick.size
            level["delta"] -= tick.size

    def compute_profile(self) -> Optional[VolumeProfileResult]:
        """
        Compute the full profile statistics.

        Value Area calculation:
        1. Start at POC
        2. Alternately add the price level above or below with higher volume
        3. Continue until 70% of total volume is enclosed
        """
        if not self._profile:
            return None

        sorted_prices = sorted(self._profile.keys())
        poc_price = max(sorted_prices, key=lambda p: self._profile[p]["volume"])
        poc_volume = self._profile[poc_price]["volume"]

        # Value Area expansion from POC outward
        va_volume = poc_volume
        target_volume = self._total_volume * self.value_area_pct
        poc_idx = sorted_prices.index(poc_price)
        upper_idx = poc_idx
        lower_idx = poc_idx

        while va_volume < target_volume:
            upper_vol = (
                self._profile[sorted_prices[upper_idx + 1]]["volume"]
                if upper_idx < len(sorted_prices) - 1
                else 0
            )
            lower_vol = (
                self._profile[sorted_prices[lower_idx - 1]]["volume"]
                if lower_idx > 0
                else 0
            )

            if upper_vol == 0 and lower_vol == 0:
                break

            if upper_vol >= lower_vol:
                upper_idx += 1
                va_volume += upper_vol
            else:
                lower_idx -= 1
                va_volume += lower_vol

        vah = sorted_prices[upper_idx]
        val = sorted_prices[lower_idx]

        # High / Low Volume Nodes
        volumes = np.array([self._profile[p]["volume"] for p in sorted_prices])
        avg_vol = float(np.mean(volumes))
        std_vol = float(np.std(volumes))

        hvn = [p for p in sorted_prices if self._profile[p]["volume"] > avg_vol + std_vol]
        lvn = [p for p in sorted_prices if self._profile[p]["volume"] < avg_vol - 0.5 * std_vol]

        delta_poc = max(sorted_prices, key=lambda p: abs(self._profile[p]["delta"]))

        return VolumeProfileResult(
            poc_price=poc_price,
            poc_volume=poc_volume,
            vah=vah,
            val=val,
            total_volume=self._total_volume,
            price_levels=dict(self._profile),
            high_volume_nodes=hvn,
            low_volume_nodes=lvn,
            delta_poc=delta_poc,
        )

    def get_delta_at_price(self, price: float) -> int:
        """Get the net delta at a specific price level."""
        rounded = round(price / self.tick_size) * self.tick_size
        return self._profile.get(rounded, {}).get("delta", 0)

    def is_in_value_area(self, price: float) -> bool:
        profile = self.compute_profile()
        return profile is not None and profile.val <= price <= profile.vah

    def is_discount(self, price: float) -> bool:
        """Price below VAL — discount pricing per AMT."""
        profile = self.compute_profile()
        return profile is not None and price < profile.val

    def is_premium(self, price: float) -> bool:
        """Price above VAH — premium pricing per AMT."""
        profile = self.compute_profile()
        return profile is not None and price > profile.vah

    def reset_session(self):
        self._profile.clear()
        self._total_volume = 0
