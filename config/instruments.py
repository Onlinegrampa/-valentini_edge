"""
CME Futures contract specifications.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class FuturesContract:
    symbol: str
    exchange: str
    tick_size: float
    tick_value: float      # Dollar value per tick
    point_value: float     # Dollar value per point
    trading_hours: str     # Description
    margin_initial: float  # Approximate initial margin
    margin_day: float      # Approximate day-trade margin


NQ_CONTRACT = FuturesContract(
    symbol="NQ",
    exchange="CME",
    tick_size=0.25,
    tick_value=5.0,        # Each 0.25 tick = $5
    point_value=20.0,      # Each 1.0 point = $20
    trading_hours="Sun 18:00 - Fri 17:00 ET",
    margin_initial=18000.0,
    margin_day=500.0       # Varies by broker
)

ES_CONTRACT = FuturesContract(
    symbol="ES",
    exchange="CME",
    tick_size=0.25,
    tick_value=12.50,
    point_value=50.0,
    trading_hours="Sun 18:00 - Fri 17:00 ET",
    margin_initial=14000.0,
    margin_day=500.0
)

MNQ_CONTRACT = FuturesContract(
    symbol="MNQ",
    exchange="CME",
    tick_size=0.25,
    tick_value=0.50,       # Micro NQ: $0.50 per tick
    point_value=2.0,
    trading_hours="Sun 18:00 - Fri 17:00 ET",
    margin_initial=1800.0,
    margin_day=50.0
)

CONTRACTS: dict[str, FuturesContract] = {
    "NQ": NQ_CONTRACT,
    "ES": ES_CONTRACT,
    "MNQ": MNQ_CONTRACT,
}


def get_contract(symbol: str) -> FuturesContract:
    try:
        return CONTRACTS[symbol.upper()]
    except KeyError:
        raise ValueError(f"Unknown contract symbol: {symbol!r}. Available: {list(CONTRACTS)}")
