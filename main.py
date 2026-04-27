"""
Valentini Edge — Main Application Entry Point
===============================================

This is the orchestrator that:
1. Initializes all engine modules
2. Connects to the data feed
3. Routes ticks to all engines
4. Runs the real-time dashboard
5. Manages the session lifecycle

Usage:
    python main.py --mode live      # Live trading
    python main.py --mode paper     # Paper trading with live data
    python main.py --mode replay    # Historical session replay
"""
import asyncio
import argparse
from datetime import datetime

from config.settings import AppSettings, settings
from data.feed_handler import TickBuffer, TickEvent, TickType
from engine.ivb_engine import IVBEngine
from engine.deep_effort import DeepEffortEngine
from engine.speed_of_tape import SpeedOfTapeEngine
from engine.big_trades import BigTradesEngine
from engine.amt_profile import AMTProfileEngine
from engine.imbalance_tracker import ImbalanceTracker
from engine.cvd_engine import CVDEngine
from engine.nasdaq_effort import NasdaqEffortEngine
from risk.position_manager import PositionManager
from risk.break_even_logic import BreakEvenEngine


class ValentiniEdgeApp:
    """Main application class."""

    def __init__(self, settings: AppSettings):
        self.settings = settings

        self.tick_buffer = TickBuffer()

        # Analytical engines
        self.ivb          = IVBEngine(settings)
        self.deep_effort  = DeepEffortEngine(settings, range_size=settings.effort_range_ticks)
        self.speed_of_tape = SpeedOfTapeEngine(settings)
        self.big_trades   = BigTradesEngine(settings)
        self.profile      = AMTProfileEngine(settings)
        self.imbalance    = ImbalanceTracker(settings)
        self.cvd          = CVDEngine(settings)

        # Composite engine (depends on all above)
        self.nasdaq_effort = NasdaqEffortEngine(
            deep_effort=self.deep_effort,
            big_trades=self.big_trades,
            speed_of_tape=self.speed_of_tape,
            cvd=self.cvd,
            ivb=self.ivb,
            profile=self.profile,
        )

        # Risk modules
        self.position_mgr = PositionManager(settings)
        self.break_even   = BreakEvenEngine(
            settings,
            cvd_engine=self.cvd,
            speed_engine=self.speed_of_tape,
            big_trades_engine=self.big_trades,
        )

        # Fan out every tick to all engine consumers
        for cb in [
            self.ivb.on_tick,
            self.deep_effort.on_tick,
            self.speed_of_tape.on_tick,
            self.big_trades.on_tick,
            self.profile.on_tick,
            self.imbalance.on_tick,
            self.cvd.on_tick,
        ]:
            self.tick_buffer.register_callback(cb)

    async def run(self, mode: str = "paper"):
        """Main event loop."""
        print(f"[ValentiniEdge] Starting in {mode.upper()} mode")
        print(f"[ValentiniEdge] Symbol      : {self.settings.primary_symbol}")
        print(f"[ValentiniEdge] Fixed Risk  : ${self.settings.fixed_risk_per_trade_usd:,.0f}")
        print(f"[ValentiniEdge] Daily Limit : ${self.settings.daily_max_loss_usd:,.0f}")
        print(f"[ValentiniEdge] IVB Window  : {self.settings.ivb_window_minutes} min")
        print(f"[ValentiniEdge] Bookmap WS  : ws://{self.settings.bookmap_ws_host}:{self.settings.bookmap_ws_port}")

        # TODO: Connect to Bookmap's local WebSocket API (localhost:35000)
        # for Level 2 / heatmap tick data, and initialize the Schwab API
        # client (schwab-py) for order execution via Thinkorswim.
        #
        # async for tick in bookmap_feed.stream():
        #     await self.tick_buffer.on_tick(tick)
        #     self._check_signals()

        print("[ValentiniEdge] Waiting for market data...")
        while True:
            await asyncio.sleep(1)

    def _check_signals(self, current_price: float):
        """
        Master signal check — called after each tick.

        TRADE DECISION HIERARCHY (from Fabio):
        1. Is IVB defined? What's the breakout direction?
        2. Does the profile confirm the bias? (Are we discount/premium?)
        3. Is there a NASDAQ Effort area to enter on?
        4. Do Big Trades + Speed of Tape confirm?
        5. Does CVD support the direction?
        6. ONLY THEN: Calculate position size and enter
        """
        if not self.position_mgr.can_trade():
            return  # Daily loss limit hit

        ivb = self.ivb.get_current_ivb()
        if ivb is None or ivb.breakout_direction is None:
            return  # No bias yet — IVB window not closed or no breakout

        if self.profile.compute_profile() is None:
            return  # Not enough session data for structural context

        areas = self.nasdaq_effort.scan_for_areas(current_price)
        if not areas:
            return  # Fabio: "I don't have an area, I don't trade"

        best = self.nasdaq_effort.get_best_entry_area(current_price)
        if best is None or best.confluence_score < 3:
            return  # Require at least 3/4 confluence before entry

        # Entry signal emitted — position sizing handled by PositionManager
        # Execution routed through signal_router → order_manager
        # (wired in live_session.py)

    def reset_session(self):
        """Reset all stateful modules for a new trading session."""
        self.ivb.reset_session()
        self.profile.reset_session()
        self.cvd.reset_session()
        self.position_mgr.reset_session()
        self.imbalance.reset_bar()


def main():
    parser = argparse.ArgumentParser(description="Valentini Edge Trading System")
    parser.add_argument(
        "--mode",
        choices=["live", "paper", "replay"],
        default="paper",
        help="Execution mode (default: paper)",
    )
    args = parser.parse_args()

    app = ValentiniEdgeApp(settings)
    asyncio.run(app.run(mode=args.mode))


if __name__ == "__main__":
    main()
