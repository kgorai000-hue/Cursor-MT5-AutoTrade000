"""
risk_manager.py - リスク管理モジュール

【変更履歴】
v1.0 (2026-06-02): リスク管理機能の追加
"""

import logging
from datetime import datetime, timezone
from typing import Dict, Optional

from config import (
    MAX_DAILY_LOSS_PCT, MAX_CONSECUTIVE_LOSSES, EQUITY_RISK_LIMIT,
    DD_STOP, MAX_POSITIONS,
)

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class RiskManager:
    """リスク管理を担当"""

    def __init__(self):
        self._daily_start_equity: Optional[float] = None
        self._daily_start_date: Optional[datetime] = None
        self._consecutive_losses: int = 0
        self._total_risk_exposure: float = 0.0

    def check_daily_loss_limit(self, current_equity: float, initial_balance: float) -> bool:
        """
        1日の最大損失制限をチェック
        
        Returns:
            True: 制限内（取引可能）, False: 制限超過（取引停止）
        """
        today = _now().date()
        
        # 日付変更時にリセット
        if self._daily_start_date is None or self._daily_start_date.date() != today:
            self._daily_start_equity = current_equity
            self._daily_start_date = _now()
            logger.info(f"Daily risk reset: start_equity={current_equity:.2f}")
            return True

        if self._daily_start_equity is None:
            self._daily_start_equity = current_equity

        daily_pnl = current_equity - self._daily_start_equity
        daily_loss_pct = abs(daily_pnl) / self._daily_start_equity if daily_pnl < 0 else 0.0

        if daily_loss_pct > MAX_DAILY_LOSS_PCT:
            logger.critical(
                f"Daily loss limit exceeded: {daily_loss_pct:.2%} > {MAX_DAILY_LOSS_PCT:.2%}. "
                "Trading stopped for today."
            )
            return False

        return True

    def check_consecutive_losses(self, trade_result: float) -> bool:
        """
        連続敗北数をチェック
        
        Returns:
            True: 制限内（取引可能）, False: 制限超過（取引停止）
        """
        if trade_result < 0:
            self._consecutive_losses += 1
            logger.warning(f"Consecutive losses: {self._consecutive_losses}/{MAX_CONSECUTIVE_LOSSES}")
        else:
            self._consecutive_losses = 0

        if self._consecutive_losses >= MAX_CONSECUTIVE_LOSSES:
            logger.critical(
                f"Consecutive losses limit exceeded: {self._consecutive_losses} >= {MAX_CONSECUTIVE_LOSSES}. "
                "Trading stopped."
            )
            return False

        return True

    def check_equity_risk_limit(self, current_equity: float, open_positions_risk: float) -> bool:
        """
        残高に対するリスク制限をチェック
        
        Args:
            current_equity: 現在の残高
            open_positions_risk: オープンポジションの総リスク（SL距離 × ロット）
        
        Returns:
            True: 制限内（取引可能）, False: 制限超過（取引停止）
        """
        total_risk_pct = open_positions_risk / current_equity if current_equity > 0 else 0.0

        if total_risk_pct >= EQUITY_RISK_LIMIT:
            logger.warning(
                f"Equity risk limit: {total_risk_pct:.2%} >= {EQUITY_RISK_LIMIT:.2%}. "
                "No new entries."
            )
            return False

        return True

    def check_drawdown_limit(self, current_equity: float, peak_equity: float) -> bool:
        """
        ドローダウン制限をチェック
        
        Returns:
            True: 制限内（取引可能）, False: 制限超過（取引停止）
        """
        if peak_equity <= 0:
            return True

        drawdown = (peak_equity - current_equity) / peak_equity

        if drawdown >= DD_STOP:
            logger.critical(
                f"Drawdown limit exceeded: {drawdown:.2%} >= {DD_STOP:.2%}. "
                "System STOP triggered."
            )
            return False

        return True

    def check_position_count_limit(self, current_positions: int) -> bool:
        """
        ポジション数制限をチェック
        
        Returns:
            True: 制限内（取引可能）, False: 制限超過（取引停止）
        """
        if current_positions >= MAX_POSITIONS:
            logger.debug(f"Position limit reached: {current_positions}/{MAX_POSITIONS}")
            return False

        return True

    def reset_daily(self):
        """日次リスク管理をリセット"""
        self._daily_start_equity = None
        self._daily_start_date = None
        self._consecutive_losses = 0
        logger.info("Daily risk management reset")
