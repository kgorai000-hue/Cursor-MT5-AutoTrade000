"""
main.py - メインループ

【変更履歴】
v1.1 (2026-05-26): マージン誤判定修正、tradeable 二重チェック、utcnow 修正
v1.2 (2026-05-27): STOP 後の待機ループ、close_all 戻り値対応
v1.3 (2026-05-28):
  - 問題①: LOT_SAFETY_MAX による絶対ロット上限ガード（erc_allocator 側に実装済、
            main では SL/TP=0 の場合の警告ログを追加）
  - 問題②: _is_market_hours() による市場時間外エントリー禁止
  - 問題④: SL_TP_RETRY_ON_OPEN による発注後 SL/TP 二段階設定
            （SL/TP=0 の場合の警告も追加）
"""

import time
import signal
import logging
import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    ASSET_GROUPS, TF_REGIME, TF_DECISION, TF_MAP,
    HMM_LOOKBACK_BARS, HMM_RETRAIN_DAYS, MAX_POSITIONS,
    ANOMALY_SPREAD_MULT, FORWARD_LOT, LOG_DIR, CYCLE_STATE_FILE,
    BACKTEST_BAR_OFFSET, BACKTEST_BARS, BACKTEST_DATA_SOURCE,
    BACKTEST_ALLOWED_SYMBOL_REGIMES,
    BACKTEST_ALLOWED_DIRECTIONS,
    BACKTEST_ALLOWED_SESSIONS_UTC,
    BACKTEST_ALL_SYMBOLS_MODE,
    BACKTEST_COMMISSION_PER_LOT_ROUND_TURN,
    BACKTEST_COST_MULTIPLIER,
    BACKTEST_ENTRY_SCORE_MAX_EXCLUSIVE,
    BACKTEST_ENTRY_SCORE_MIN,
    BACKTEST_EXCLUDED_WEEKDAYS_UTC,
    BACKTEST_FX_TREND_FOLLOWING_ENABLED,
    BACKTEST_MIN_SPREAD_POINTS,
    BACKTEST_INITIAL_BALANCE, BACKTEST_START_IDX,
    BACKTEST_SELECTION_MIN_PROFITABLE_PERIODS,
    BACKTEST_SELECTION_MIN_PROFIT_FACTOR,
    BACKTEST_SELECTION_MIN_TRADES,
    BACKTEST_SELECTION_REQUIRED_PERIODS,
    BACKTEST_SLIPPAGE_POINTS_PER_SIDE,
    BACKTEST_UNRESTRICTED_REGIMES,
    MT5_PATH,
    MARGIN_MIN_LEVEL,
    MARKET_HOURS_FILTER, MARKET_MON_OPEN_HOUR, MARKET_FRI_CLOSE_HOUR,
    WEEKEND_FLATTEN_ENABLED, WEEKEND_FLATTEN_MINUTES_BEFORE_CLOSE,
    SL_TP_RETRY_ON_OPEN, LOT_SAFETY_MAX,
    SL_ATR_MULT, TP_ATR_MULT,
    DEFAULT_FORWARD_TEST,
    CYCLE_TRAILING_ACTIVATION_PCT, CYCLE_TRAILING_DRAWDOWN_PCT,
    CYCLE_TRAILING_STOP_ENABLED, EARLY_STEALTH_TP_ENABLED,
    EARLY_STEALTH_TP_EQUITY_PCT,
    FORWARD_CYCLE_RISK_PCT, FORWARD_LOT_MODE,
    FORWARD_LOT_SAFETY_MAX, FORWARD_MARGIN_UTILIZATION,
    FORWARD_HIGH_VOL_LOT_FACTOR, FORWARD_HIGH_VOL_MAX_LOT,
    FORWARD_RANGE_MAX_LOT, FORWARD_RISK_PER_TRADE_PCT,
    RANGE_DISABLED_SYMBOLS,
    RANGE_MIN_EDGE_SCORE, RANGE_UNFAVORABLE_ENTRY_FILTER_ENABLED,
    REGIME_DISABLED_SYMBOLS,
    MAX_NEW_ORDERS_PER_TICK, ORDER_COOLDOWN_SEC, ORDER_REQUEST_COOLDOWN_SEC,
    SL_REENTRY_COOLDOWN_MINUTES, MARKET_CLOSED_SKIP_MINUTES,
    SPREAD_SPIKE_COOLDOWN_MINUTES,
    SYMBOL_DAILY_SL_BLOCK_HOURS, SYMBOL_DAILY_SL_LIMIT,
    COOLDOWN_LOG_INTERVAL_MINUTES, SHUTDOWN_CLOSE_POSITIONS,
    RETCODE_MARKET_CLOSED, RETCODE_TOO_MANY_REQUESTS,
    EXECUTION_MAGIC_NUMBER,
)
from data_handler      import MT5Connection, DataHandler
from mt5_runtime       import MT5_AVAILABLE
from feature_engine    import FeatureEngine, compute_features_for_all
from hmm_module        import RegimeManager
from strategy_engine   import GroupScorer, StrategyEngine, StopLossCalculator
from erc_allocator     import ERCAllocator, PositionSizer
from anomaly_detection import AnomalyDetector, SystemStateController, AdaptiveController
from mt5_execution     import MT5Executor
from logging_system    import setup_logging, TradingLogger
from backtester        import SimpleBacktester
from position_manager  import PositionManager
from entry_manager     import EntryManager
from system_controller import SystemController
from risk_manager      import RiskManager
from notification_manager import NotificationManager, LogNotification
from cycle_manager     import CycleManager

logger = logging.getLogger("trading_system")


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _env_int(key: str, default: int = 0) -> int:
    try:
        return int(os.getenv(key, str(default)) or default)
    except (TypeError, ValueError):
        return default


def _log_symbol_regime_selection(selection: dict):
    criteria = selection.get("criteria", {})
    logger.info(
        "Symbol-Regime Selection: scope=%s periods=%s "
        "min_trades=%s min_pf=%s profitable_periods=%s/%s",
        selection.get("scope", "UNKNOWN"),
        selection.get("periods_loaded", 1),
        criteria.get("min_trades"),
        criteria.get("min_profit_factor"),
        criteria.get("min_profitable_periods"),
        criteria.get("required_periods"),
    )
    logger.info(
        "  %-12s %-9s %7s %7s %14s %9s %10s %s",
        "symbol",
        "regime",
        "trades",
        "PF",
        "net_pnl",
        "periods",
        "decision",
        "reasons",
    )
    for row in selection.get("combinations", []):
        periods = row.get("periods_tested", 1)
        profitable_periods = row.get(
            "profitable_periods",
            1 if float(row.get("total_pnl", 0.0) or 0.0) > 0 else 0,
        )
        logger.info(
            "  %-12s %-9s %7d %7.3f %14.2f %4d/%-4d %-10s %s",
            row.get("symbol", "UNKNOWN"),
            row.get("regime", "UNKNOWN"),
            int(row.get("trades", 0) or 0),
            float(row.get("profit_factor", 0.0) or 0.0),
            float(row.get("total_pnl", 0.0) or 0.0),
            profitable_periods,
            periods,
            row.get("classification", "UNKNOWN"),
            ",".join(row.get("reasons", [])) or "-",
        )
    logger.info(
        "Selection counts: %s",
        selection.get("classification_counts", {}),
    )


def _log_trade_dimension_audit(audit: dict):
    logger.info(
        "Trade Dimension Audit: periods=%s time_basis=%s",
        audit.get("periods_loaded", 1),
        audit.get("time_basis", "UTC"),
    )
    for combination in audit.get("combinations", []):
        logger.info(
            "  [%s / %s]",
            combination.get("symbol", "UNKNOWN"),
            combination.get("regime", "UNKNOWN"),
        )
        for dimension, categories in combination.get(
            "dimensions", {}
        ).items():
            logger.info("    %s:", dimension)
            for category, stats in categories.items():
                if int(stats.get("trades", 0) or 0) <= 0:
                    continue
                logger.info(
                    "      %-14s trades=%4d WR=%.3f PF=%6.3f "
                    "net=%11.2f cost=%9.2f",
                    category,
                    int(stats.get("trades", 0) or 0),
                    float(stats.get("win_rate", 0.0) or 0.0),
                    float(stats.get("profit_factor", 0.0) or 0.0),
                    float(stats.get("total_pnl", 0.0) or 0.0),
                    float(stats.get("transaction_cost", 0.0) or 0.0),
                )


def _load_backtest_reports(paths: List[str]) -> list:
    reports = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as handle:
            report = json.load(handle)
        selection = report.get("symbol_regime_selection", report)
        if not isinstance(selection, dict) or "combinations" not in selection:
            raise ValueError(
                f"Backtest report has no symbol_regime_selection: {path}"
            )
        report["_source_path"] = os.path.abspath(path)
        reports.append(report)
    return reports


def _log_walk_forward_validation(validation: dict):
    criteria = validation.get("criteria", {})
    logger.info(
        "Strict Walk-Forward: reports=%s train=%s test=%s "
        "min_trades=%s min_pf=%s cost_model_valid=%s",
        validation.get("reports_loaded", 0),
        criteria.get("train_periods"),
        criteria.get("test_periods"),
        criteria.get("selection_min_trades"),
        criteria.get("selection_min_profit_factor"),
        validation.get("cost_model_valid", False),
    )
    for warning in validation.get("data_quality_warnings", []):
        logger.warning("  Walk-forward data quality: %s", warning)
    for fold in validation.get("folds", []):
        selected = ", ".join(
            f"{row['symbol']}/{row['regime']}"
            for row in fold.get("selected_pairs", [])
        ) or "-"
        test_stats = fold.get("test_portfolio", {})
        logger.info(
            "  fold=%d selected=%s OOS trades=%d PF=%.3f "
            "net=%.2f periods=%d/%d verdict=%s reasons=%s",
            int(fold.get("fold", 0) or 0),
            selected,
            int(test_stats.get("trades", 0) or 0),
            float(test_stats.get("profit_factor", 0.0) or 0.0),
            float(test_stats.get("total_pnl", 0.0) or 0.0),
            int(test_stats.get("profitable_periods", 0) or 0),
            int(test_stats.get("periods_tested", 0) or 0),
            fold.get("verdict", "UNKNOWN"),
            ",".join(fold.get("reasons", [])) or "-",
        )
    aggregate = validation.get("aggregate_oos", {})
    logger.info(
        "Walk-Forward OOS Result: trades=%d PF=%.3f net=%.2f "
        "profitable_periods=%d/%d deployed_folds=%d/%d "
        "verdict=%s reasons=%s",
        int(aggregate.get("trades", 0) or 0),
        float(aggregate.get("profit_factor", 0.0) or 0.0),
        float(aggregate.get("total_pnl", 0.0) or 0.0),
        int(aggregate.get("profitable_periods", 0) or 0),
        int(aggregate.get("periods_tested", 0) or 0),
        int(aggregate.get("deployed_folds", 0) or 0),
        int(aggregate.get("total_folds", 0) or 0),
        aggregate.get("verdict", "UNKNOWN"),
        ",".join(aggregate.get("reasons", [])) or "-",
    )


# ============================================================
# メインシステムクラス
# ============================================================

def _account_scoped_state_path(base_path: str, account_login: int) -> str:
    account_key = str(int(account_login)) if account_login else "unknown"
    if "{account}" in base_path:
        return base_path.format(account=account_key)
    stem, extension = os.path.splitext(base_path)
    return f"{stem}_{account_key}{extension}"


class TradingSystem:
    """全モジュールを統合したマルチ戦略自動売買システム"""

    def __init__(
        self,
        mt5_login:    int  = 0,
        mt5_password: str  = "",
        mt5_server:   str  = "",
        mt5_path:     str  = "",
        forward_test: bool = False,
    ):
        self.forward_test = forward_test

        self.conn          = MT5Connection(
            mt5_login, mt5_password, mt5_server, terminal_path=mt5_path
        )
        self.data_handler  = DataHandler(self.conn)
        self.feat_engine   = FeatureEngine()
        self.regime_mgr    = RegimeManager()
        self.group_scorer  = GroupScorer()
        self.strategy_eng  = StrategyEngine()
        self.sl_calc       = StopLossCalculator()
        self.erc_alloc     = ERCAllocator()
        self.pos_sizer     = PositionSizer()
        self.anomaly_det   = AnomalyDetector()
        self.state_ctrl    = SystemStateController()
        self.adaptive_ctrl = AdaptiveController()
        self.executor      = MT5Executor(self.anomaly_det)
        self.trade_logger  = TradingLogger(LOG_DIR)

        self.position_mgr  = PositionManager()
        self.entry_mgr     = EntryManager(self.strategy_eng, self.sl_calc, self.pos_sizer, self.data_handler)
        self.sys_ctrl      = SystemController()
        self.risk_mgr      = RiskManager()
        self._cycle_state_base_path = CYCLE_STATE_FILE
        self.cycle_mgr     = CycleManager()
        self.notification_mgr = NotificationManager()
        self.notification_mgr.add_channel(LogNotification())
        self._risk_stop_reason: Optional[str] = None
        self._symbol_cooldowns: Dict[str, datetime] = {}
        self._group_cooldowns: Dict[str, datetime] = {}
        self._cooldown_log_times: Dict[str, datetime] = {}
        self._symbol_sl_counts: Dict[str, int] = {}
        self._symbol_sl_count_day = _now().date()
        self._order_block_until: Optional[datetime] = None
        self._last_order_time: Optional[datetime] = None
        self._pending_close_reasons: Dict[int, str] = {}
        self._shutdown_finalized = False

    # ----------------------------------------------------------
    # 起動・停止
    # ----------------------------------------------------------

    def start(self):
        logger.info("=" * 60)
        logger.info("  Trading System Starting  v1.3")
        logger.info(f"  Mode: {'FORWARD TEST' if self.forward_test else 'LIVE'}")
        logger.info(f"  LOT_SAFETY_MAX = {LOT_SAFETY_MAX}")
        logger.info(f"  FORWARD_LOT_MODE = {FORWARD_LOT_MODE}")
        logger.info(f"  FORWARD_LOT_SAFETY_MAX = {FORWARD_LOT_SAFETY_MAX}")
        logger.info(
            f"  FORWARD_RISK_PER_TRADE_PCT = {FORWARD_RISK_PER_TRADE_PCT:.3%}"
        )
        logger.info(f"  FORWARD_CYCLE_RISK_PCT = {FORWARD_CYCLE_RISK_PCT:.3%}")
        logger.info(f"  FORWARD_MARGIN_UTILIZATION = {FORWARD_MARGIN_UTILIZATION:.3%}")
        logger.info(
            f"  CYCLE_TRAILING_STOP_ENABLED = {CYCLE_TRAILING_STOP_ENABLED} "
            f"activation={CYCLE_TRAILING_ACTIVATION_PCT:.3%} "
            f"drawdown={CYCLE_TRAILING_DRAWDOWN_PCT:.3%}"
        )
        logger.info(
            f"  EARLY_STEALTH_TP_ENABLED = {EARLY_STEALTH_TP_ENABLED} "
            f"profit_cap={EARLY_STEALTH_TP_EQUITY_PCT:.3%}"
        )
        logger.info(f"  FORWARD_RANGE_MAX_LOT = {FORWARD_RANGE_MAX_LOT}")
        logger.info(
            "  RANGE_UNFAVORABLE_ENTRY_FILTER_ENABLED = %s "
            "minimum_edge_score=%.3f",
            RANGE_UNFAVORABLE_ENTRY_FILTER_ENABLED,
            RANGE_MIN_EDGE_SCORE,
        )
        logger.info(f"  RANGE_DISABLED_SYMBOLS = {RANGE_DISABLED_SYMBOLS}")
        logger.info(f"  REGIME_DISABLED_SYMBOLS = {REGIME_DISABLED_SYMBOLS}")
        logger.info(
            f"  FORWARD_HIGH_VOL_LOT_FACTOR = {FORWARD_HIGH_VOL_LOT_FACTOR:.2f}"
        )
        logger.info(f"  FORWARD_HIGH_VOL_MAX_LOT = {FORWARD_HIGH_VOL_MAX_LOT}")
        logger.info(
            f"  SYMBOL_DAILY_SL_LIMIT = {SYMBOL_DAILY_SL_LIMIT} "
            f"block_hours={SYMBOL_DAILY_SL_BLOCK_HOURS}"
        )
        logger.info(
            f"  SPREAD_SPIKE_COOLDOWN_MINUTES = {SPREAD_SPIKE_COOLDOWN_MINUTES}"
        )
        logger.info(
            f"  WEEKEND_FLATTEN_ENABLED = {WEEKEND_FLATTEN_ENABLED} "
            f"minutes_before_close={WEEKEND_FLATTEN_MINUTES_BEFORE_CLOSE}"
        )
        logger.info(f"  MARKET_HOURS_FILTER = {MARKET_HOURS_FILTER}")
        logger.info(
            f"  HMM_LOOKBACK_BARS = {HMM_LOOKBACK_BARS} "
            f"HMM_RETRAIN_DAYS = {HMM_RETRAIN_DAYS}"
        )
        logger.info(
            f"  SHUTDOWN_CLOSE_POSITIONS = {SHUTDOWN_CLOSE_POSITIONS} "
            f"cooldown_log_interval={COOLDOWN_LOG_INTERVAL_MINUTES}m"
        )
        logger.info("=" * 60)

        if not self.conn.connect():
            logger.error("MT5 connection failed. Exiting.")
            return

        account = self.data_handler.get_account_info()
        if account is None:
            logger.error("MT5 account info unavailable. Exiting.")
            self.conn.disconnect()
            return
        account_login = int(account.get("login") or self.conn.login or 0)
        cycle_state_path = _account_scoped_state_path(
            self._cycle_state_base_path, account_login
        )
        self.cycle_mgr.bind_state_path(cycle_state_path)
        logger.info(
            "Cycle state bound to account=%s path=%s",
            account_login or "unknown",
            cycle_state_path,
        )

        logger.info("MT5 connected. Entering main loop...")
        try:
            self._main_loop()
        finally:
            self._finalize_runtime_shutdown()

    def stop(self, close_all: bool = True):
        logger.info("Stopping trading system...")
        self.sys_ctrl.stop()
        self._finalize_runtime_shutdown(
            close_positions=close_all,
            reason="programmatic stop",
        )

    def _finalize_runtime_shutdown(
        self,
        close_positions: Optional[bool] = None,
        reason: Optional[str] = None,
    ):
        if self._shutdown_finalized:
            return
        self._shutdown_finalized = True

        close_positions = (
            SHUTDOWN_CLOSE_POSITIONS
            if close_positions is None
            else bool(close_positions)
        )
        signal_number = getattr(self.sys_ctrl, "shutdown_signal", None)
        shutdown_reason = reason or (
            f"signal {signal_number}"
            if signal_number is not None
            else "controller stop"
        )
        logger.info(
            "Finalizing shutdown: reason=%s close_positions=%s",
            shutdown_reason,
            close_positions,
        )

        managed_positions: List[dict] = []
        connected = False
        try:
            connected = bool(self.conn.is_connected())
        except Exception as exc:
            logger.error(
                "Could not confirm MT5 connection during shutdown: %s", exc
            )

        if connected:
            try:
                managed_positions = self._managed_positions(
                    self.data_handler.get_open_positions()
                )
            except Exception as exc:
                logger.error(
                    "Could not inspect open positions during shutdown: %s",
                    exc,
                    exc_info=True,
                )

        if managed_positions:
            logger.critical(
                "Shutdown requested with %d managed position(s) still open.",
                len(managed_positions),
            )
            for position in managed_positions:
                logger.critical(
                    "  OPEN ticket=%s symbol=%s direction=%s volume=%.4f "
                    "profit=%+.2f sl=%s tp=%s",
                    position.get("ticket"),
                    position.get("symbol", "UNKNOWN"),
                    position.get("type", "UNKNOWN"),
                    float(position.get("volume", 0.0) or 0.0),
                    float(position.get("profit", 0.0) or 0.0),
                    position.get("sl", 0.0),
                    position.get("tp", 0.0),
                )

            if close_positions:
                closed, failed = self._close_all_managed_positions(
                    "MANUAL_SHUTDOWN"
                )
                logger.critical(
                    "Shutdown close result: closed=%d failed_tickets=%s",
                    closed,
                    failed,
                )
                if failed:
                    logger.critical(
                        "Shutdown is continuing with managed positions still "
                        "open: %s",
                        failed,
                    )
            else:
                logger.critical(
                    "Managed positions are being left open by configuration. "
                    "Broker-side SL/TP remain active, but stealth TP, cycle "
                    "target, trailing protection, and other system-managed "
                    "exits are inactive until this system is restarted."
                )
        elif connected:
            logger.info("Shutdown position check: no managed positions open.")
        else:
            logger.warning(
                "MT5 is disconnected; open managed positions could not be "
                "verified during shutdown."
            )

        try:
            self.conn.disconnect()
        finally:
            self.trade_logger.print_daily_summary()
        logger.info("System stopped.")

    def _stop_and_close_managed_positions(
        self, reason: str, close_reason: str = "SYSTEM_STOP"
    ):
        logger.critical(f"{reason}. Attempting to close managed positions.")
        closed, failed = self._close_all_managed_positions(close_reason)
        logger.critical(
            f"close_all result: closed={closed} failed_tickets={failed}"
        )
        if failed:
            logger.critical(
                f"{len(failed)} managed positions could not be closed. "
                "Entering standby mode."
            )
            self.sys_ctrl.standby_until_manual_reset(
                failed,
                self.executor,
                self.conn,
                on_closed=lambda ticket: self._finalize_forced_close(
                    ticket, close_reason
                ),
            )
        else:
            logger.critical("Managed positions closed. System stopped safely.")
            self.sys_ctrl.stop()

    def _close_all_managed_positions(
        self, close_reason: str
    ) -> Tuple[int, List[int]]:
        result = self.executor.close_all_positions()
        closed_count, failed_tickets = result
        closed_tickets = getattr(result, "closed_tickets", [])
        for ticket in closed_tickets:
            self._finalize_forced_close(ticket, close_reason)
        return closed_count, failed_tickets

    def _finalize_forced_close(self, ticket: int, close_reason: str):
        pos_info = self.position_mgr.get_position_info(ticket)
        if not pos_info:
            logger.warning(
                f"Closed ticket={ticket} has no tracked metadata; "
                "realized PnL cannot be assigned to adaptive statistics."
            )
            return

        self._pending_close_reasons[ticket] = close_reason
        try:
            self._handle_position_closed(ticket, pos_info)
        finally:
            self.position_mgr.remove_position(ticket)

    def _estimate_open_positions_risk(self, open_positions: List[dict]) -> float:
        total_risk = 0.0
        for pos in open_positions:
            symbol = pos.get("symbol", "")
            volume = float(pos.get("volume", 0.0) or 0.0)
            price_open = float(pos.get("price_open", 0.0) or 0.0)
            sl = float(pos.get("sl", 0.0) or 0.0)

            if volume <= 0 or price_open <= 0:
                continue
            if sl <= 0:
                logger.warning(
                    f"{symbol} position has no SL. Treating open-position risk as unlimited."
                )
                return float("inf")

            symbol_info = self.data_handler.get_symbol_info(symbol) or {}
            value_per_price_unit = self._value_per_price_unit(symbol_info)

            total_risk += abs(price_open - sl) * volume * value_per_price_unit

        return total_risk

    def _cooldown_remaining_seconds(self, cooldowns: Dict[str, datetime], key: str) -> float:
        until = cooldowns.get(key)
        if until is None:
            return 0.0

        remaining = (until - _now()).total_seconds()
        if remaining <= 0:
            cooldowns.pop(key, None)
            return 0.0
        return remaining

    def _log_cooldown_message(
        self,
        key: str,
        level: int,
        message: str,
    ):
        now = _now()
        interval_seconds = COOLDOWN_LOG_INTERVAL_MINUTES * 60
        last_logged = self._cooldown_log_times.get(key)
        if (
            interval_seconds > 0
            and last_logged is not None
            and (now - last_logged).total_seconds() < interval_seconds
        ):
            return
        self._cooldown_log_times[key] = now
        logger.log(level, message)

    def _set_symbol_cooldown(self, symbol: str, minutes: int, reason: str):
        if minutes <= 0:
            return
        until = _now() + timedelta(minutes=minutes)
        self._symbol_cooldowns[symbol] = until
        reason_key = str(reason).split(maxsplit=1)[0]
        self._log_cooldown_message(
            f"set:symbol:{symbol}:{reason_key}",
            logging.WARNING,
            f"Entry cooldown set for {symbol}: {minutes}m reason={reason}",
        )

    def _set_group_cooldown(self, group: str, minutes: int, reason: str):
        if minutes <= 0 or not group:
            return
        until = _now() + timedelta(minutes=minutes)
        self._group_cooldowns[group] = until
        reason_key = str(reason).split(maxsplit=1)[0]
        self._log_cooldown_message(
            f"set:group:{group}:{reason_key}",
            logging.WARNING,
            f"Entry cooldown set for {group}: {minutes}m reason={reason}",
        )

    def _apply_anomaly_entry_blocks(self, anomalies: List[str]):
        if SPREAD_SPIKE_COOLDOWN_MINUTES <= 0:
            return

        prefix = "MARKET:SPREAD_SPIKE="
        for anomaly in anomalies:
            if not anomaly.startswith(prefix):
                continue
            symbol = anomaly[len(prefix):].strip()
            if not symbol:
                continue
            self._set_symbol_cooldown(
                symbol,
                SPREAD_SPIKE_COOLDOWN_MINUTES,
                f"spread_spike anomaly={anomaly}",
            )

    def _reset_symbol_sl_counts_if_new_day(self):
        today = _now().date()
        if today != self._symbol_sl_count_day:
            self._symbol_sl_count_day = today
            self._symbol_sl_counts.clear()

    def _record_symbol_sl(self, symbol: str, ticket: int, profit: float):
        self._reset_symbol_sl_counts_if_new_day()
        count = self._symbol_sl_counts.get(symbol, 0) + 1
        self._symbol_sl_counts[symbol] = count
        if count >= SYMBOL_DAILY_SL_LIMIT:
            block_minutes = int(SYMBOL_DAILY_SL_BLOCK_HOURS * 60)
            self._set_symbol_cooldown(
                symbol,
                block_minutes,
                (
                    f"daily_sl_limit count={count}/{SYMBOL_DAILY_SL_LIMIT} "
                    f"ticket={ticket} profit={profit:+.2f}"
                ),
            )

    def _is_entry_on_cooldown(self, symbol: str, group: str) -> bool:
        symbol_remaining = self._cooldown_remaining_seconds(
            self._symbol_cooldowns, symbol
        )
        if symbol_remaining > 0:
            self._log_cooldown_message(
                f"skip:symbol:{symbol}",
                logging.INFO,
                (
                    f"Skip {symbol}: symbol cooldown remaining "
                    f"{symbol_remaining / 60:.1f}m"
                ),
            )
            return True

        group_remaining = self._cooldown_remaining_seconds(
            self._group_cooldowns, group
        )
        if group_remaining > 0:
            self._log_cooldown_message(
                f"skip:group:{group}",
                logging.INFO,
                (
                    f"Skip {symbol}: group {group} cooldown remaining "
                    f"{group_remaining / 60:.1f}m"
                ),
            )
            return True

        return False

    def _entry_candidates_for_group(self, group: str) -> Tuple[str, ...]:
        return tuple(
            symbol
            for symbol in ASSET_GROUPS[group]["symbols"]
            if not self._is_entry_on_cooldown(symbol, group)
        )

    def _is_order_rate_limited(self) -> bool:
        if self._order_block_until is not None:
            remaining = (self._order_block_until - _now()).total_seconds()
            if remaining > 0:
                logger.info(
                    f"Order submission blocked for {remaining:.0f}s "
                    "after broker request throttle."
                )
                return True
            self._order_block_until = None

        if ORDER_COOLDOWN_SEC <= 0 or self._last_order_time is None:
            return False

        elapsed = (_now() - self._last_order_time).total_seconds()
        if elapsed < ORDER_COOLDOWN_SEC:
            logger.info(
                f"Order cooldown active: {ORDER_COOLDOWN_SEC - elapsed:.1f}s remaining"
            )
            return True

        return False

    def _handle_order_failure(self, symbol: str, group: str):
        error = getattr(self.executor, "last_order_error", None)
        if not error:
            return

        retcode = error.get("retcode")
        comment = error.get("comment", "")
        if retcode == RETCODE_MARKET_CLOSED:
            self._set_symbol_cooldown(
                symbol, MARKET_CLOSED_SKIP_MINUTES,
                f"market_closed retcode={retcode} comment={comment}",
            )
            return

        if retcode == RETCODE_TOO_MANY_REQUESTS:
            self._order_block_until = (
                _now() + timedelta(seconds=ORDER_REQUEST_COOLDOWN_SEC)
            )
            logger.warning(
                f"Broker request throttle for {symbol} ({group}): "
                f"retcode={retcode} comment={comment}. "
                f"Blocking new orders for {ORDER_REQUEST_COOLDOWN_SEC:.0f}s."
            )

    def _managed_positions(self, open_positions: List[dict]) -> List[dict]:
        return [
            p for p in open_positions
            if p.get("magic") == EXECUTION_MAGIC_NUMBER
        ]

    def _handle_cycle_controls(
        self,
        equity: float,
        managed_positions: List[dict],
        current_atrs: Dict[str, float],
    ) -> bool:
        self.cycle_mgr.sync_reference(equity, len(managed_positions))
        levels = self.cycle_mgr.levels
        if levels is None:
            return False

        if self.cycle_mgr.stop_reached(equity):
            reason = (
                f"Equity stop reached: equity={equity:.2f} <= "
                f"stop={levels.stop_loss_equity:.2f} "
                f"(stop_reference={levels.stop_reference_equity:.2f}, "
                f"cycle_reference={levels.reference_equity:.2f})"
            )
            self._risk_stop_reason = reason
            self._stop_and_close_managed_positions(reason, "CYCLE_STOP")
            self.cycle_mgr.mark_cycle_closed()
            return True

        if not managed_positions:
            return False

        if self.cycle_mgr.target_reached(equity):
            closed_ok = self._close_cycle_positions(
                f"Cycle target reached: equity={equity:.2f} > "
                f"target={levels.target_equity:.2f}",
                "CYCLE_TARGET",
            )
            if closed_ok:
                self.cycle_mgr.mark_cycle_closed()
            return True

        if self.cycle_mgr.trailing_stop_reached(equity):
            closed_ok = self._close_cycle_positions(
                f"Cycle trailing protection reached: equity={equity:.2f} <= "
                f"trailing_stop={levels.trailing_stop_equity:.2f} "
                f"peak={levels.peak_equity:.2f} "
                f"reference={levels.reference_equity:.2f}",
                "CYCLE_TRAILING",
            )
            if closed_ok:
                self.cycle_mgr.mark_cycle_closed()
            return True

        return self._handle_stealth_take_profits(
            equity, managed_positions, current_atrs
        )

    def _close_cycle_positions(
        self, reason: str, close_reason: str = "CYCLE_CLOSE"
    ) -> bool:
        logger.info(f"{reason}. Closing managed positions.")
        closed, failed = self._close_all_managed_positions(close_reason)
        logger.info(
            f"cycle close_all result: closed={closed} failed_tickets={failed}"
        )
        if failed:
            logger.critical(
                f"{len(failed)} managed positions could not be closed after "
                "managed close request. Entering standby mode."
            )
            self.sys_ctrl.standby_until_manual_reset(
                failed,
                self.executor,
                self.conn,
                on_closed=lambda ticket: self._finalize_forced_close(
                    ticket, close_reason
                ),
            )
            return False
        return True

    def _is_weekend_flatten_window(self, now: Optional[datetime] = None) -> bool:
        if not WEEKEND_FLATTEN_ENABLED:
            return False

        now = now or _now()
        if now.weekday() != 4:
            return False

        close_time = now.replace(
            hour=MARKET_FRI_CLOSE_HOUR, minute=0, second=0, microsecond=0
        )
        minutes_until_close = (close_time - now).total_seconds() / 60.0
        return 0 <= minutes_until_close <= WEEKEND_FLATTEN_MINUTES_BEFORE_CLOSE

    def _handle_weekend_flatten(
        self,
        managed_positions: List[dict],
        now: Optional[datetime] = None,
    ) -> bool:
        if not managed_positions or not self._is_weekend_flatten_window(now):
            return False

        close_time = (now or _now()).replace(
            hour=MARKET_FRI_CLOSE_HOUR, minute=0, second=0, microsecond=0
        )
        reason = (
            "Weekend flatten window reached: "
            f"market_close_utc={close_time:%Y-%m-%d %H:%M}"
        )
        closed_ok = self._close_cycle_positions(reason, "WEEKEND_FLATTEN")
        if closed_ok:
            self.cycle_mgr.mark_cycle_closed()
        return True

    def _handle_stealth_take_profits(
        self,
        equity: float,
        managed_positions: List[dict],
        current_atrs: Dict[str, float],
    ) -> bool:
        non_range_positions = [
            p for p in managed_positions
            if not self._is_range_position(p)
        ]
        if not non_range_positions:
            return False

        profit_share = self.cycle_mgr.stealth_profit_share(
            equity, len(non_range_positions)
        )
        if profit_share <= 0:
            return False
        closed_any = False

        for pos in non_range_positions:
            target_price = self._stealth_tp_price(
                pos, profit_share, current_atrs
            )
            if target_price is None:
                continue

            exit_price = self._current_exit_price(pos)
            if exit_price is None:
                continue

            direction = pos.get("type", "")
            hit = (
                direction == "buy" and exit_price >= target_price
            ) or (
                direction == "sell" and exit_price <= target_price
            )
            if not hit:
                continue

            ticket = int(pos["ticket"])
            symbol = pos.get("symbol", "")
            logger.info(
                f"Stealth TP reached: ticket={ticket} symbol={symbol} "
                f"direction={direction} exit={exit_price:.5f} "
                f"target={target_price:.5f} share={profit_share:.2f}"
            )
            if self.executor.close_position(ticket):
                self._pending_close_reasons[ticket] = "STEALTH_TP"
                closed_any = True
            else:
                self._pending_close_reasons.pop(ticket, None)
                logger.warning(
                    f"Stealth TP close failed: ticket={ticket} symbol={symbol}"
                )

        return closed_any

    def _is_range_position(self, pos: dict) -> bool:
        ticket = pos.get("ticket")
        meta = self.position_mgr.get_position_info(ticket) if ticket else {}
        regime = str(meta.get("regime", "") or "").upper()
        return regime == "RANGE"

    def _stealth_tp_price(
        self,
        pos: dict,
        profit_share: float,
        current_atrs: Dict[str, float],
    ) -> Optional[float]:
        symbol = pos.get("symbol", "")
        direction = pos.get("type", "")
        entry_price = float(pos.get("price_open", 0.0) or 0.0)
        volume = float(pos.get("volume", 0.0) or 0.0)
        atr = float(current_atrs.get(symbol, 0.0) or 0.0)
        if entry_price <= 0 or volume <= 0 or atr <= 0 or profit_share <= 0:
            return None

        symbol_info = self.data_handler.get_symbol_info(symbol) or {}
        value_per_price_unit = self._value_per_price_unit(symbol_info)
        profit_per_price_unit = volume * value_per_price_unit
        if profit_per_price_unit <= 0:
            return None

        required_distance = profit_share / profit_per_price_unit
        max_distance = atr * self.cycle_mgr.stealth_tp_atr_mult
        distance = min(required_distance, max_distance)
        if distance <= 0:
            return None

        if direction == "buy":
            target = entry_price + distance
        elif direction == "sell":
            target = entry_price - distance
        else:
            return None

        digits = int(symbol_info.get("digits", 0) or 0)
        point = float(symbol_info.get("point", 0.0) or 0.0)
        if digits <= 0 and point > 0:
            digits = max(0, int(round(-np.log10(point))))
        return round(target, digits if digits > 0 else 5)

    def _current_exit_price(self, pos: dict) -> Optional[float]:
        symbol = pos.get("symbol", "")
        direction = pos.get("type", "")
        symbol_info = self.data_handler.get_symbol_info(symbol) or {}
        if direction == "buy":
            price = float(symbol_info.get("bid", 0.0) or 0.0)
        elif direction == "sell":
            price = float(symbol_info.get("ask", 0.0) or 0.0)
        else:
            return None
        return price if price > 0 else None

    @staticmethod
    def _value_per_price_unit(symbol_info: dict) -> float:
        return PositionSizer.value_per_price_unit(symbol_info)

    # ----------------------------------------------------------
    # メインループ
    # ----------------------------------------------------------

    def _main_loop(self):
        loop_interval = 60

        while self.sys_ctrl.running:
            loop_start = _now()
            try:
                self._tick()
            except Exception as e:
                logger.error(f"Main loop error: {e}", exc_info=True)

            if loop_start.hour == 0 and loop_start.minute < 2:
                self.trade_logger.print_daily_summary()

            elapsed = (_now() - loop_start).total_seconds()
            sleep_time = max(0, loop_interval - elapsed)
            time.sleep(sleep_time)

    def _tick(self):
        """1ループの処理"""

        # ── 0. MT5 接続確認 ──────────────────────────────────
        if not self.conn.is_connected():
            logger.error("MT5 disconnected. Attempting reconnect...")
            if not self.conn.reconnect():
                logger.error("Reconnect failed. Sleeping 30s.")
                time.sleep(30)
                return

        # ── 1. データ取得 ────────────────────────────────────
        all_symbols = [s for g in ASSET_GROUPS.values() for s in g["symbols"]]
        ohlcv_h1  = {}
        ohlcv_m15 = {}
        for sym in all_symbols:
            df_h1  = self.data_handler.get_ohlcv(sym, TF_REGIME,   HMM_LOOKBACK_BARS)
            df_m15 = self.data_handler.get_ohlcv(sym, TF_DECISION, 300)
            if df_h1  is not None: ohlcv_h1[sym]  = df_h1
            if df_m15 is not None: ohlcv_m15[sym] = df_m15

        # ── 2. フィーチャー計算 ──────────────────────────────
        features_m15 = compute_features_for_all(ohlcv_m15, self.feat_engine)
        for sym, df in ohlcv_m15.items():
            if sym in features_m15:
                features_m15[sym]["close"]   = float(df["close"].iloc[-1])
                features_m15[sym]["atr_raw"] = float(
                    self.feat_engine._atr(df).iloc[-1]
                )

        # ── 3. レジーム検出 ──────────────────────────────────
        regimes = self.regime_mgr.update_regimes(ohlcv_h1)

        # ── 4. 口座情報取得 ──────────────────────────────────
        account = self.data_handler.get_account_info()
        if account is None:
            logger.error("Failed to get account info")
            return

        equity       = account["equity"]
        margin_level = account.get("margin_level", 99999.0)

        # ── 5. ERC 更新（週次） ──────────────────────────────
        returns_dict = {
            sym: np.log(df["close"] / df["close"].shift(1)).dropna()
            for sym, df in ohlcv_m15.items() if len(df) >= 20
        }
        erc_weights = self.erc_alloc.update(returns_dict)

        # ── 6. 異常検知 ──────────────────────────────────────
        open_positions = self.data_handler.get_open_positions()

        # --- ポジションの決済検知と同期 ---
        closed_tickets = self.position_mgr.sync_positions(open_positions)

        for ticket in closed_tickets:
            pos_info = self.position_mgr.get_position_info(ticket)
            try:
                self._handle_position_closed(ticket, pos_info)
            except Exception as ex:
                logger.error(
                    f"Closed-position handling failed for ticket={ticket}: {ex}",
                    exc_info=True,
                )
            self.position_mgr.remove_position(ticket)
        current_spreads = {}
        current_atrs    = {}
        for sym in all_symbols:
            current_spreads[sym] = self.data_handler.get_spread(sym)
            if sym in features_m15:
                current_atrs[sym] = features_m15[sym].get("atr_raw", 0.0)
            self.anomaly_det.update_normal_spread(sym, current_spreads[sym])
            if sym in current_atrs:
                self.anomaly_det.update_normal_atr(sym, current_atrs[sym])

        anomalies = self.anomaly_det.check_all(
            self.conn.is_connected(), current_spreads, current_atrs, open_positions
        )
        if anomalies:
            self.trade_logger.log_anomaly(anomalies, {"equity": equity})
            self._apply_anomaly_entry_blocks(anomalies)

        # ── 7. システム状態更新 ───────────────────────────────
        state = self.state_ctrl.update(equity, open_positions, anomalies)

        peak = self.state_ctrl._peak_equity
        dd   = max(0.0, (peak - equity) / peak) if peak > 0 else 0.0
        self.trade_logger.log_system_state(
            state=state, equity=equity, drawdown=dd,
            open_count=len(open_positions),
            threshold=self.adaptive_ctrl.threshold,
            lot_factor=self.adaptive_ctrl.lot_factor,
        )

        # ── STOP 処理 ─────────────────────────────────────────
        managed_positions = self._managed_positions(open_positions)
        if self._handle_cycle_controls(equity, managed_positions, current_atrs):
            return

        if self._handle_weekend_flatten(managed_positions):
            return

        if state == "STOP":
            self._stop_and_close_managed_positions(
                self._risk_stop_reason or "System state STOP"
            )
            return

        if state == "DEFENSE":
            logger.warning("System state DEFENSE. No new entries.")
            return

        # ── 8. マージンレベルチェック ─────────────────────────
        if len(open_positions) > 0 and margin_level < MARGIN_MIN_LEVEL:
            logger.warning(
                f"Margin level critical ({margin_level:.1f}% < {MARGIN_MIN_LEVEL:.1f}%). "
                "No new entries."
            )
            return

        # ── リスク管理チェック ───────────────────────────────
        if not self.risk_mgr.check_drawdown_limit(equity, peak):
            logger.critical("Drawdown limit reached. System STOP.")
            state = "STOP"
            # STOP処理へスキップ
            if state == "STOP":
                self._stop_and_close_managed_positions("Drawdown limit reached")
                return

        if not self.risk_mgr.check_position_count_limit(len(open_positions)):
            logger.warning("Position count limit reached. No new entries.")
            return

        open_positions_risk = self._estimate_open_positions_risk(open_positions)
        if not self.risk_mgr.check_equity_risk_limit(equity, open_positions_risk):
            logger.warning("Equity risk limit reached. No new entries.")
            return

        sizing_account = dict(account)
        cycle_levels = self.cycle_mgr.levels
        sizing_account["cycle_reference_equity"] = (
            cycle_levels.reference_equity if cycle_levels else equity
        )
        sizing_account["open_positions_risk"] = open_positions_risk

        # ── 問題②: 市場時間外フィルター ─────────────────────
        if MARKET_HOURS_FILTER and not self.entry_mgr.is_market_hours():
            logger.info("Outside market hours. No new entries.")
            return

        # ── 9. グループスコアリング ───────────────────────────
        top_groups = self.group_scorer.select_top_groups(features_m15, regimes)
        all_scores = self.group_scorer.score_all_groups(features_m15, regimes)
        self.trade_logger.log_group_scores(all_scores, top_groups)

        # ── 10. エントリー判断 ────────────────────────────────
        n_open = len(open_positions)
        new_orders_this_tick = 0
        max_orders_this_tick = max(0, MAX_NEW_ORDERS_PER_TICK)

        self.adaptive_ctrl.update()
        self.pos_sizer.update_adaptive_factor(self.adaptive_ctrl.lot_factor)

        for group in top_groups:
            if new_orders_this_tick >= max_orders_this_tick:
                logger.info(
                    f"New order limit reached for this tick: "
                    f"{new_orders_this_tick}/{max_orders_this_tick}"
                )
                break

            if n_open >= MAX_POSITIONS:
                break

            if not ASSET_GROUPS[group].get("tradeable", True):
                logger.debug(f"{group} is non-tradeable, skipping entry")
                continue

            group_remaining = self._cooldown_remaining_seconds(
                self._group_cooldowns, group
            )
            if group_remaining > 0:
                self._log_cooldown_message(
                    f"skip:group:{group}",
                    logging.INFO,
                    (
                        f"Skip {group}: group cooldown remaining "
                        f"{group_remaining / 60:.1f}m"
                    ),
                )
                continue

            if self.position_mgr.group_has_position(group, open_positions):
                continue

            candidate_symbols = self._entry_candidates_for_group(group)
            if not candidate_symbols:
                continue

            best_result = self.entry_mgr.select_best_entry(
                group, features_m15, regimes, sizing_account, erc_weights, state,
                self.adaptive_ctrl, self.forward_test,
                candidate_symbols=candidate_symbols,
            )
            if best_result is None:
                continue

            symbol, direction, lot, sl, tp, score, regime, atr, point = best_result

            if self._is_entry_on_cooldown(symbol, group):
                continue

            # 問題④: SL/TP = 0 の場合は発注しない
            if sl == 0 or tp == 0:
                logger.error(
                    f"SL/TP is zero for {symbol} (sl={sl}, tp={tp}). "
                    "Skipping entry to protect account."
                )
                continue

            is_range_entry = str(regime).upper() == "RANGE"
            broker_tp = tp if is_range_entry else 0.0
            entry_metadata = (
                self.entry_mgr.range_entry_metrics(
                    direction,
                    features_m15.get(symbol),
                    float(features_m15[symbol]["close"]),
                    sl,
                    tp,
                )
                if is_range_entry
                else {}
            )

            if not self.anomaly_det.is_spread_normal(
                symbol, current_spreads.get(symbol, 999)
            ):
                logger.warning(f"Skip {symbol}: abnormal spread")
                continue
            # Unify spread baseline: use AnomalyDetector's EMA "normal spread"
            # as the reference for order-time max_spread_points too.
            fallback_normal = self.data_handler.get_normal_spread(symbol)
            normal_spread = self.anomaly_det.get_normal_spread(symbol, default=fallback_normal)

            if self._is_order_rate_limited():
                break

            ticket = self.executor.open_position(
                symbol=symbol, direction=direction, lot=lot,
                sl=sl, tp=broker_tp,
                comment=f"TS|{group}|{regime}|{score:.2f}",
                max_spread_points=normal_spread * ANOMALY_SPREAD_MULT,
            )

            if ticket:
                new_orders_this_tick += 1
                self._last_order_time = _now()
                logged_sl = sl
                logged_broker_tp = broker_tp
                filled_price = None
                # 問題④: 発注後 SL/TP 二段階設定
                # IOC フィリングで SL/TP が通らないブローカーへの対策
                if SL_TP_RETRY_ON_OPEN:
                    filled_price = self.executor.get_position_open_price(ticket)
                    if filled_price is not None and filled_price > 0:
                        symbol_info = self.data_handler.get_symbol_info(symbol) or {}
                        min_stop_points = self.entry_mgr._min_stop_points(symbol_info)
                        sl2, tp2 = self.sl_calc.calculate(
                            direction, filled_price, atr, point,
                            sl_atr_mult=SL_ATR_MULT, tp_atr_mult=TP_ATR_MULT,
                            min_stop_points=min_stop_points,
                        )
                    else:
                        sl2, tp2 = sl, tp

                    broker_tp2 = tp2 if is_range_entry else 0.0
                    ok = self.executor.modify_sl_tp(ticket, sl2, broker_tp2)
                    if not ok:
                        protection = self.executor.get_position_protection(ticket)
                        has_protection = (
                            protection
                            and protection["sl"] > 0
                            and (broker_tp2 <= 0 or protection["tp"] > 0)
                        )
                        if has_protection:
                            logged_sl = protection["sl"]
                            logged_broker_tp = (
                                protection["tp"] if broker_tp2 > 0 else 0.0
                            )
                            tp_msg = (
                                f"tp={protection['tp']:.5f}"
                                if broker_tp2 > 0
                                else "tp=stealth"
                            )
                            logger.warning(
                                f"modify_sl_tp failed for ticket={ticket}, but existing "
                                f"SL/TP is present: sl={protection['sl']:.5f} "
                                f"{tp_msg}"
                            )
                        else:
                            logger.warning(
                                f"modify_sl_tp failed for ticket={ticket}. "
                                "SL/TP may not be set correctly!"
                            )
                    else:
                        logged_sl = sl2
                        logged_broker_tp = broker_tp2
                        logger.info(
                            f"SL/TP confirmed: ticket={ticket} "
                            f"sl={sl2:.5f} tp={broker_tp2:.5f}"
                        )

                # アクティブポジションを登録
                self.position_mgr.register_position(
                    ticket, symbol, direction, lot, group, regime, score,
                    entry_metadata=entry_metadata,
                )

                n_open += 1
                price = (
                    float(filled_price)
                    if filled_price is not None and filled_price > 0
                    else float(ohlcv_m15[symbol]["close"].iloc[-1])
                )
                self.trade_logger.log_trade_open(
                    ticket=ticket, symbol=symbol, direction=direction,
                    lot=lot, price=price, sl=logged_sl, tp=logged_broker_tp,
                    regime=regime, group=group, entry_score=score,
                    **entry_metadata,
                )
                trade_record = {
                    "symbol": symbol, "lot": lot,
                    "regime": regime, "group": group, "profit": 0.0,
                }
                self.anomaly_det.record_trade(trade_record)  # アノマリー検知用にオープンを記録
            else:
                self._handle_order_failure(symbol, group)

    # ----------------------------------------------------------
    # 決済ハンドリング
    # ----------------------------------------------------------

    def _handle_position_closed(self, ticket: int, pos_info: dict):
        """Feed a closed MT5 position back into logs and controllers."""
        pos_info = pos_info or {}
        close_info = self.data_handler.get_closed_position_result(ticket)
        profit = float(close_info.get("profit", 0.0))
        history_reason = close_info.get("reason", "closed")
        reason = self._resolve_close_reason(ticket, history_reason)
        symbol = pos_info.get("symbol", "UNKNOWN")
        group = pos_info.get("group", "Unknown")

        logger.info(
            f"Position Closed: Ticket {ticket} | Symbol {symbol} | "
            f"PnL: {profit:+.2f} | Reason: {reason}"
        )

        self.trade_logger.log_trade_close(
            ticket,
            symbol,
            profit,
            reason,
            regime=pos_info.get("regime", ""),
            group=group,
            range_position=pos_info.get("range_position"),
            range_edge_score=pos_info.get("range_edge_score"),
            range_entry_zone=pos_info.get("range_entry_zone", ""),
        )

        if str(reason).upper() == "SL":
            self._set_symbol_cooldown(
                symbol, SL_REENTRY_COOLDOWN_MINUTES,
                f"closed_by_sl ticket={ticket} profit={profit:+.2f}",
            )
            self._record_symbol_sl(symbol, ticket, profit)
            if group not in ("", "Unknown"):
                self._set_group_cooldown(
                    group, SL_REENTRY_COOLDOWN_MINUTES,
                    f"closed_by_sl ticket={ticket} symbol={symbol}",
                )

        # Record the closed trade for system-state and adaptive controllers.
        trade_result = {
            "ticket": ticket,
            "symbol": symbol,
            "lot":    pos_info.get("lot", 0.0),
            "regime": pos_info.get("regime", "UNKNOWN"),
            "group":  group,
            "profit": profit,
            "reason": reason,
            "time":   _now(),
            "range_position": pos_info.get("range_position"),
            "range_edge_score": pos_info.get("range_edge_score"),
            "range_entry_zone": pos_info.get("range_entry_zone", ""),
        }
        self.state_ctrl.record_trade_result(trade_result)
        self.adaptive_ctrl.record(trade_result)

    def _resolve_close_reason(self, ticket: int, history_reason: str) -> str:
        pending_reason = self._pending_close_reasons.pop(ticket, None)
        if not pending_reason:
            return history_reason

        normalized = str(history_reason or "").upper()
        if normalized in {"SL", "TP"}:
            return history_reason
        if normalized.startswith("OUT(") or normalized in {
            "EXPERT",
            "CLIENT",
            "MOBILE",
            "WEB",
            "HISTORY_CLOSED",
            "CLOSED",
            "NO_HISTORY",
            "HISTORY_ERROR",
        }:
            logger.info(
                f"Close reason override: ticket={ticket} "
                f"history_reason={history_reason} resolved={pending_reason}"
            )
            return pending_reason
        return history_reason


# ============================================================
# エントリーポイント
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="MT5 Trading System v1.3")
    parser.add_argument("--login",    type=int, default=None)
    parser.add_argument("--password", type=str, default=None)
    parser.add_argument("--server",   type=str, default=None)
    parser.add_argument("--mt5-path",  type=str, default=None)
    parser.add_argument("--forward",  dest="forward", action="store_true",
                        default=DEFAULT_FORWARD_TEST,
                        help="Forward test mode (fixed 0.01 lot)")
    parser.add_argument("--live",     dest="forward", action="store_false",
                        help="Live lot sizing mode")
    parser.add_argument("--backtest", action="store_true",
                        help="Backtest with mock data")
    parser.add_argument("--backtest-source", choices=("mock", "mt5"),
                        default=BACKTEST_DATA_SOURCE,
                        help="Backtest data source: mock or MT5 history")
    parser.add_argument(
        "--backtest-report",
        type=str,
        default=None,
        help="Write the backtest result to a JSON file",
    )
    parser.add_argument(
        "--compare-backtest-reports",
        nargs="+",
        default=None,
        metavar="JSON",
        help="Compare saved backtest JSON reports by symbol and regime",
    )
    parser.add_argument(
        "--walk-forward-backtest-reports",
        nargs="+",
        default=None,
        metavar="JSON",
        help=(
            "Run strict chronological walk-forward validation over saved "
            "backtest reports"
        ),
    )
    parser.add_argument(
        "--walk-forward-train-periods",
        type=int,
        default=3,
        help="Number of past reports used for each training window",
    )
    parser.add_argument(
        "--walk-forward-test-periods",
        type=int,
        default=1,
        help="Number of immediately following unseen reports per fold",
    )
    parser.add_argument(
        "--walk-forward-report",
        type=str,
        default=None,
        help="Write the walk-forward validation result to JSON",
    )
    args = parser.parse_args()

    setup_logging()
    password_arg_used = any(
        arg == "--password" or arg.startswith("--password=")
        for arg in sys.argv[1:]
    )
    if password_arg_used:
        logger.warning(
            "MT5 password was supplied on the command line. "
            "Prefer MT5_PASSWORD environment variable to avoid terminal logs."
        )

    if args.walk_forward_backtest_reports:
        try:
            reports = _load_backtest_reports(
                args.walk_forward_backtest_reports
            )
            validation = SimpleBacktester.walk_forward_validate_reports(
                reports,
                train_periods=args.walk_forward_train_periods,
                test_periods=args.walk_forward_test_periods,
                min_trades=BACKTEST_SELECTION_MIN_TRADES,
                min_profit_factor=BACKTEST_SELECTION_MIN_PROFIT_FACTOR,
                min_profitable_train_periods=(
                    BACKTEST_SELECTION_MIN_PROFITABLE_PERIODS
                ),
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.error("Could not run walk-forward validation: %s", exc)
            return
        _log_walk_forward_validation(validation)
        if args.walk_forward_report:
            report_path = os.path.abspath(args.walk_forward_report)
            report_dir = os.path.dirname(report_path)
            if report_dir:
                os.makedirs(report_dir, exist_ok=True)
            with open(report_path, "w", encoding="utf-8") as handle:
                json.dump(
                    validation,
                    handle,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
            logger.info("Walk-forward JSON report: %s", report_path)
        return

    if args.compare_backtest_reports:
        try:
            reports = _load_backtest_reports(
                args.compare_backtest_reports
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.error("Could not load backtest reports: %s", exc)
            return
        selections = [
            report.get("symbol_regime_selection", report)
            for report in reports
        ]
        comparison = SimpleBacktester.aggregate_symbol_regime_selections(
            selections,
            min_trades=BACKTEST_SELECTION_MIN_TRADES,
            min_profit_factor=BACKTEST_SELECTION_MIN_PROFIT_FACTOR,
            required_periods=BACKTEST_SELECTION_REQUIRED_PERIODS,
            min_profitable_periods=(
                BACKTEST_SELECTION_MIN_PROFITABLE_PERIODS
            ),
        )
        _log_symbol_regime_selection(comparison)
        dimension_audits = [
            report.get("trade_dimension_audit")
            for report in reports
            if report.get("trade_dimension_audit")
        ]
        if dimension_audits:
            dimension_comparison = (
                SimpleBacktester.aggregate_trade_dimension_audits(
                    dimension_audits
                )
            )
            _log_trade_dimension_audit(dimension_comparison)
        else:
            logger.info(
                "Trade dimension audit is unavailable in these reports. "
                "Rerun the backtests with the current code."
            )
        return

    if args.backtest:
        source = str(args.backtest_source or "mock").lower()
        mt5_path = args.mt5_path if args.mt5_path is not None else MT5_PATH
        logger.info(f"Running backtest with {source} data...")
        for noisy_logger in ("strategy_engine", "entry_manager", "erc_allocator"):
            logging.getLogger(noisy_logger).setLevel(logging.WARNING)
        from data_handler import MT5Connection, DataHandler
        conn = MT5Connection(
            args.login if args.login is not None else _env_int("MT5_LOGIN", 0),
            args.password if args.password is not None else os.getenv("MT5_PASSWORD", ""),
            args.server if args.server is not None else os.getenv("MT5_SERVER", ""),
            terminal_path=mt5_path,
        )
        handler = DataHandler(conn)
        all_symbols = [
            sym for group in ASSET_GROUPS.values() for sym in group["symbols"]
        ]
        decision_minutes = int(TF_MAP.get(TF_DECISION, 15))
        regime_minutes = int(TF_MAP.get(TF_REGIME, 60))
        regime_span_bars = (
            BACKTEST_BARS * decision_minutes + regime_minutes - 1
        ) // regime_minutes
        regime_bar_offset = (
            BACKTEST_BAR_OFFSET * decision_minutes + regime_minutes - 1
        ) // regime_minutes
        backtest_regime_bars = (
            HMM_LOOKBACK_BARS + regime_span_bars + 10
        )
        if source == "mt5":
            if not MT5_AVAILABLE:
                logger.error(
                    "MetaTrader5 Python package is not installed in this Python. "
                    "Install requirements into the active interpreter before "
                    "using --backtest-source mt5."
                )
                return
            if not conn.connect():
                logger.error("MT5 connection failed. Backtest aborted.")
                return
            decision_ohlcv = {}
            regime_ohlcv = {}
            for sym in all_symbols:
                decision_df = handler.get_ohlcv(
                    sym,
                    TF_DECISION,
                    BACKTEST_BARS,
                    force_refresh=True,
                    start_pos=BACKTEST_BAR_OFFSET,
                )
                regime_df = handler.get_ohlcv(
                    sym,
                    TF_REGIME,
                    backtest_regime_bars,
                    force_refresh=True,
                    start_pos=regime_bar_offset,
                )
                if decision_df is None or decision_df.empty:
                    logger.warning(
                        f"No MT5 {TF_DECISION} history for {sym}; skipping."
                    )
                    continue
                if regime_df is None or regime_df.empty:
                    logger.warning(
                        f"No MT5 {TF_REGIME} history for {sym}; skipping."
                    )
                    continue
                decision_ohlcv[sym] = decision_df
                regime_ohlcv[sym] = regime_df
            if not decision_ohlcv:
                logger.error("No MT5 history data was loaded. Backtest aborted.")
                conn.disconnect()
                return
        else:
            warmup_decision_bars = (
                HMM_LOOKBACK_BARS * regime_minutes + decision_minutes - 1
            ) // decision_minutes
            total_mock_bars = (
                BACKTEST_BARS
                + warmup_decision_bars
                + BACKTEST_BAR_OFFSET
            )
            decision_ohlcv = {}
            regime_ohlcv = {}
            mock_end_time = _now()
            for sym in all_symbols:
                full_df = handler._generate_mock_data(
                    sym,
                    total_mock_bars,
                    end_time=mock_end_time,
                )
                end = len(full_df) - BACKTEST_BAR_OFFSET
                start = max(0, end - BACKTEST_BARS)
                decision_ohlcv[sym] = full_df.iloc[start:end].copy()
                regime_ohlcv[sym] = SimpleBacktester.resample_ohlcv(
                    full_df, "1h"
                )
        logger.info(
            "Backtest timeframes: decision=%s bars=%s offset=%s, "
            "regime=%s bars<=%s offset=%s "
            "(HMM lookback=%s retrain_days=%s)",
            TF_DECISION,
            BACKTEST_BARS,
            BACKTEST_BAR_OFFSET,
            TF_REGIME,
            backtest_regime_bars,
            regime_bar_offset,
            HMM_LOOKBACK_BARS,
            HMM_RETRAIN_DAYS,
        )
        logger.info(
            "Backtest costs: multiplier=%.2f "
            "min_spread_points=%.2f "
            "slippage_points_per_side=%.2f "
            "commission_per_lot_round_turn=%.2f",
            BACKTEST_COST_MULTIPLIER,
            BACKTEST_MIN_SPREAD_POINTS,
            BACKTEST_SLIPPAGE_POINTS_PER_SIDE,
            BACKTEST_COMMISSION_PER_LOT_ROUND_TURN,
        )
        logger.info(
            "Backtest experiment mode: all_symbols=%s "
            "unrestricted_regimes=%s allowed_symbol_regimes=%s",
            BACKTEST_ALL_SYMBOLS_MODE,
            BACKTEST_UNRESTRICTED_REGIMES,
            BACKTEST_ALLOWED_SYMBOL_REGIMES,
        )
        logger.info(
            "Backtest diagnostic entry filters: directions=%s "
            "excluded_weekdays_utc=%s sessions_utc=%s "
            "score_min=%.3f score_max_exclusive=%.3f",
            BACKTEST_ALLOWED_DIRECTIONS,
            BACKTEST_EXCLUDED_WEEKDAYS_UTC,
            BACKTEST_ALLOWED_SESSIONS_UTC,
            BACKTEST_ENTRY_SCORE_MIN,
            BACKTEST_ENTRY_SCORE_MAX_EXCLUSIVE,
        )
        logger.info(
            "Backtest FX TREND strategy override: trend_following=%s "
            "direction_source=closed_H1_ma_slope",
            BACKTEST_FX_TREND_FOLLOWING_ENABLED,
        )
        symbol_info_map = {}
        for sym in all_symbols:
            symbol_info = (
                handler.get_symbol_info(sym) or handler._mock_symbol_info(sym)
            )
            if source == "mt5":
                reference_price = (
                    float(symbol_info.get("bid", 0.0) or 0.0)
                    + float(symbol_info.get("ask", 0.0) or 0.0)
                ) / 2.0
                resolved_value = handler.get_profit_value_per_price_unit(
                    sym,
                    reference_price,
                )
                if resolved_value is not None and resolved_value > 0:
                    symbol_info["profit_value_per_price_unit"] = resolved_value
                    symbol_info["profit_valuation_source"] = (
                        "MT5_ORDER_CALC_PROFIT"
                    )
            symbol_info_map[sym] = symbol_info
        bt = SimpleBacktester(
            initial_balance=BACKTEST_INITIAL_BALANCE,
            symbol_info_map=symbol_info_map,
            forward_test=True,
            cost_multiplier=BACKTEST_COST_MULTIPLIER,
            min_spread_points=BACKTEST_MIN_SPREAD_POINTS,
            slippage_points_per_side=BACKTEST_SLIPPAGE_POINTS_PER_SIDE,
            commission_per_lot_round_turn=(
                BACKTEST_COMMISSION_PER_LOT_ROUND_TURN
            ),
            profit_value_resolver=(
                handler.get_profit_value_per_price_unit
                if source == "mt5"
                else None
            ),
        )
        result = bt.run(
            decision_ohlcv,
            regime_ohlcv_dict=regime_ohlcv,
            start_idx=BACKTEST_START_IDX,
        )
        logger.info("=" * 50)
        logger.info("Backtest Result:")
        for k, v in result.items():
            if k in {
                "symbol_regime_selection",
                "trade_dimension_audit",
            }:
                continue
            logger.info(f"  {k:20s}: {v}")
        _log_symbol_regime_selection(result["symbol_regime_selection"])
        _log_trade_dimension_audit(result["trade_dimension_audit"])
        if args.backtest_report:
            report_path = os.path.abspath(args.backtest_report)
            report_dir = os.path.dirname(report_path)
            if report_dir:
                os.makedirs(report_dir, exist_ok=True)
            with open(report_path, "w", encoding="utf-8") as handle:
                json.dump(
                    result,
                    handle,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
            logger.info("Backtest JSON report: %s", report_path)
        logger.info("=" * 50)
        if source == "mt5":
            conn.disconnect()
        return

    system = TradingSystem(
        mt5_login=args.login if args.login is not None else _env_int("MT5_LOGIN", 0),
        mt5_password=args.password if args.password is not None else os.getenv("MT5_PASSWORD", ""),
        mt5_server=args.server if args.server is not None else os.getenv("MT5_SERVER", ""),
        mt5_path=args.mt5_path if args.mt5_path is not None else MT5_PATH,
        forward_test=args.forward,
    )
    system.start()


if __name__ == "__main__":
    main()
