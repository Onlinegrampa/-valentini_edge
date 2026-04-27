"""
Position Manager — Fixed Dollar Risk Architecture
===================================================

FROM FABIO:
"If you want to go fixed risk, you set risk here. I have it fixed
$2,500 and $5,000 of profit. For now it's a one to two set."

"For example, I can set $1,500 each trade. It doesn't matter how much
is big my stop loss. It's always $1,500. And then I put my risk. But
the stop loss is fixed and is telling me, look, it's a risk-reward 1:2.8.
Risk three contracts. Don't risk more."

"If I make a bigger stop-loss, I am always risking the same amount.
But it tells me now you risk two. Now you risk one."

ARCHITECTURE:
- User sets a FIXED DOLLAR RISK per trade (e.g., $2,500)
- System calculates contract size from: contracts = risk_usd / (stop_distance * point_value)
- Maximum daily drawdown is capped at a percentage (Fabio uses 2%)
- Profit-based scaling: "Build profit for the day, risk the profit in directional days"
"""
import math
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from config.settings import AppSettings


@dataclass
class PositionSize:
    """Calculated position parameters for a trade."""
    contracts: int
    stop_loss_points: float
    stop_loss_price: float
    risk_per_contract: float
    total_risk_usd: float
    target_price: float
    reward_usd: float
    risk_reward_ratio: float


class PositionManager:
    def __init__(self, settings: "AppSettings"):
        self.fixed_risk_usd = settings.fixed_risk_per_trade_usd   # $2,500
        self.point_value = settings.point_value                    # $20 for NQ
        self.tick_size = settings.tick_size                        # 0.25
        self.daily_max_loss = settings.daily_max_loss_usd          # $5,000
        self.default_rr = settings.default_rr_ratio                # 2.0

        self._daily_pnl: float = 0.0
        self._trades_today: int = 0
        self._consecutive_losses: int = 0

    def calculate_position(
        self,
        entry_price: float,
        stop_loss_price: float,
        target_price: Optional[float] = None,
        direction: str = "long",
    ) -> Optional[PositionSize]:
        """
        Calculate contract size for fixed dollar risk.

        contracts = risk_usd / (|entry - stop| * point_value)

        Fabio: "Risk three contracts. Don't risk more. If I make a
        bigger stop-loss, I am always risking the same amount."
        """
        stop_distance = abs(entry_price - stop_loss_price)
        if stop_distance == 0:
            raise ValueError("Stop loss cannot be at entry price")

        risk_per_contract = stop_distance * self.point_value

        # Enforce daily loss limit: scale down or block if limit is consumed
        remaining_risk = self.daily_max_loss - abs(min(self._daily_pnl, 0))
        effective_risk = min(self.fixed_risk_usd, remaining_risk)
        contracts = math.floor(effective_risk / risk_per_contract)
        if contracts < 1:
            return None  # Daily limit reached — cannot trade

        total_risk = contracts * risk_per_contract

        if target_price is None:
            if direction == "long":
                target_price = entry_price + stop_distance * self.default_rr
            else:
                target_price = entry_price - stop_distance * self.default_rr

        reward_distance = abs(target_price - entry_price)
        reward_usd = contracts * reward_distance * self.point_value
        rr_ratio = reward_distance / stop_distance

        return PositionSize(
            contracts=contracts,
            stop_loss_points=stop_distance,
            stop_loss_price=stop_loss_price,
            risk_per_contract=risk_per_contract,
            total_risk_usd=total_risk,
            target_price=target_price,
            reward_usd=reward_usd,
            risk_reward_ratio=rr_ratio,
        )

    def update_pnl(self, pnl: float):
        """Update daily P&L after a trade closes."""
        self._daily_pnl += pnl
        self._trades_today += 1
        if pnl < 0:
            self._consecutive_losses += 1
        else:
            self._consecutive_losses = 0

    def can_trade(self) -> bool:
        """Check if we're allowed to take another trade today."""
        return self._daily_pnl > -self.daily_max_loss

    def get_scaled_risk(self) -> float:
        """
        Profit-based scaling: if in profit, can risk more.
        If in drawdown, scale DOWN.

        Fabio: "In directional days I risk the profit that I made for
        the day. If the day gets close, this profit is locked in."

        "Professional brain says: scale down. I'm risking peanuts now.
        Because the model is not performing."
        """
        if self._daily_pnl > 0:
            # Can risk up to half of today's profit on top of base risk
            return self.fixed_risk_usd + self._daily_pnl * 0.5
        if self._consecutive_losses >= 3:
            # Scale down after 3 consecutive losses
            return self.fixed_risk_usd * 0.5
        return self.fixed_risk_usd

    def reset_session(self):
        self._daily_pnl = 0.0
        self._trades_today = 0
        self._consecutive_losses = 0
