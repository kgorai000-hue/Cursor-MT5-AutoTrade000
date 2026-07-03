"""
system_controller.py - システム制御モジュール

【変更履歴】
v1.0 (2026-06-02): main.pyからシステム制御機能を分離
"""

import logging
import signal
import time
from typing import Callable, List, Optional

from config import (
    RETCODE_MARKET_CLOSED,
    STANDBY_MARKET_CLOSED_RETRY_SEC,
    STANDBY_RETRY_INTERVAL_SEC,
)

logger = logging.getLogger(__name__)


class SystemController:
    """システム制御（シャットダウン、スタンバイモード）を担当"""

    def __init__(self):
        self._running = True
        self._shutdown_signal: Optional[int] = None
        signal.signal(signal.SIGINT, self._handle_shutdown)
        signal.signal(signal.SIGTERM, self._handle_shutdown)

    @property
    def running(self) -> bool:
        return self._running

    @property
    def shutdown_signal(self) -> Optional[int]:
        return self._shutdown_signal

    def stop(self):
        """システムを停止"""
        self._running = False

    def _handle_shutdown(self, signum, frame):
        """シグナルハンドラ"""
        logger.info(f"Received signal {signum}. Shutting down gracefully...")
        self._shutdown_signal = signum
        self._running = False

    def standby_until_manual_reset(
        self,
        failed_tickets: List[int],
        executor,
        connection,
        on_closed: Optional[Callable[[int], None]] = None,
    ):
        """
        STOP後の待機ループ。
        決済失敗ポジションが解消されるまで待機。
        """
        logger.critical("=== STANDBY MODE ===")
        logger.critical(f"Remaining positions: {failed_tickets}")
        logger.critical("Press Ctrl+C to exit.")
        pending = list(failed_tickets)

        while self._running and pending:
            retry_interval = self._standby_retry_interval(pending, executor)
            logger.warning(
                f"Standby: {len(pending)} positions still open: {pending}. "
                f"Next retry in {retry_interval}s."
            )
            time.sleep(retry_interval)

            if not connection.is_connected():
                logger.warning("MT5 disconnected in standby. Reconnecting...")
                connection.reconnect()
                continue

            still_failed = []
            for ticket in pending:
                logger.info(f"Standby: retrying close for ticket={ticket}...")
                if executor.close_position(ticket):
                    logger.info(f"Standby: ticket={ticket} closed successfully.")
                    if on_closed is not None:
                        try:
                            on_closed(ticket)
                        except Exception as ex:
                            logger.error(
                                f"Standby close callback failed for ticket={ticket}: {ex}",
                                exc_info=True,
                            )
                else:
                    still_failed.append(ticket)
                    logger.warning(
                        f"Standby: ticket={ticket} still open."
                    )
            pending = still_failed

            if not pending:
                logger.info("Standby: All positions closed. System stopping safely.")

        self._running = False
        logger.info("Standby mode ended.")

    @staticmethod
    def _standby_retry_interval(pending: List[int], executor) -> int:
        errors = getattr(executor, "close_errors_by_ticket", {})
        pending_errors = [errors.get(ticket, {}) for ticket in pending]
        if pending_errors and all(
            error.get("retcode") == RETCODE_MARKET_CLOSED
            for error in pending_errors
        ):
            return max(1, STANDBY_MARKET_CLOSED_RETRY_SEC)
        return max(1, STANDBY_RETRY_INTERVAL_SEC)
