"""
Global application settings using Pydantic for validation.
All time references use US/Eastern timezone for CME cash session alignment.
"""
from pydantic_settings import BaseSettings
from pydantic import Field
from enum import Enum


class DataFeedProvider(str, Enum):
    BOOKMAP = "bookmap"            # Primary: Level 2/MBO heatmap data via local WebSocket API


class BrokerProvider(str, Enum):
    THINKORSWIM = "thinkorswim"    # Execution via Schwab API (schwab-py)


class AppSettings(BaseSettings):
    # --- Data Feed (Bookmap) ---
    feed_provider: DataFeedProvider = DataFeedProvider.BOOKMAP
    bookmap_ws_host: str = "localhost"
    bookmap_ws_port: int = 35000       # Bookmap local API default port
    bookmap_api_enabled: bool = True

    # --- Broker (Thinkorswim / Schwab API) ---
    broker_provider: BrokerProvider = BrokerProvider.THINKORSWIM
    schwab_app_key: str = ""           # From developer.schwab.com
    schwab_app_secret: str = ""
    schwab_callback_url: str = "https://127.0.0.1"
    schwab_token_path: str = "./config/schwab_token.json"
    schwab_account_id: str = ""        # Futures-enabled account

    # --- Instrument ---
    primary_symbol: str = "NQ"        # or "ES"
    tick_size: float = 0.25           # NQ tick size
    tick_value: float = 5.0           # NQ: $5 per tick. ES: $12.50
    point_value: float = 20.0         # NQ: $20/point. ES: $50/point
    contract_multiplier: float = 20.0

    # --- Session Timing (US/Eastern) ---
    globex_open: str = "18:00"        # Sunday-Thursday
    cash_open: str = "09:30"
    cash_close: str = "16:00"
    ivb_window_minutes: int = 30      # Fabio uses 30-minute Initial Balance
    # NOTE: Fabio explicitly says "30 to 15 minutes" — the first 30 minutes
    # contain the majority of the "first battle". He strongly advises
    # 30 minutes over 60 for the IVB calculation.

    # --- Risk Defaults ---
    fixed_risk_per_trade_usd: float = 2500.0
    daily_max_loss_usd: float = 5000.0
    daily_max_loss_pct: float = 0.02   # 2% max daily drawdown
    default_rr_ratio: float = 2.0      # 1:2 risk-to-reward default
    # Fabio's settings: "$2,500 risk and $5,000 profit. Can bring to $7,500."
    profit_target_usd: float = 5000.0
    extended_profit_target_usd: float = 7500.0

    # --- Big Trades Filter ---
    big_trade_threshold_nq: int = 30   # Minimum contracts for "big trade" on NQ
    big_trade_threshold_nq_max: int = 60
    big_trade_threshold_es: int = 100

    # --- Imbalance ---
    imbalance_ratio_threshold: float = 250.0  # Fabio uses 250% diagonal imbalance

    # --- IVB Machine Learning ---
    ivb_historical_sessions: int = 10000  # "analyze the last 10,000 sessions"

    # --- Speed of Tape ---
    speed_of_tape_window_ms: int = 500   # Rolling window for velocity calc
    speed_of_tape_avg_period: int = 20   # Bars for average speed baseline

    # --- NASDAQ Effort ---
    effort_range_ticks: int = 40         # Fabio uses "40 range" for effort areas
    effort_range_ticks_high: int = 80    # "80 range" for long-term moves
    effort_range_ticks_reversal: int = 160  # For counter-trend analysis

    model_config = {
        "env_prefix": "VE_",
        "env_file": ".env",
    }


settings = AppSettings()
