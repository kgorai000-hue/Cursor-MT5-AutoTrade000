"""
backtester.py - lightweight forward-logic backtest/audit engine.

This module is intentionally not an optimizer.  Its main job is to answer:
"Do the current live/forward rules behave as intended under simulated bars?"
"""

import logging
import math
from datetime import datetime
from types import SimpleNamespace
from typing import Callable, Dict, Optional, Set

import numpy as np
import pandas as pd

from config import (
    ASSET_GROUPS,
    BACKTEST_ALLOWED_DIRECTIONS,
    BACKTEST_ALLOWED_SESSIONS_UTC,
    BACKTEST_ALLOWED_SYMBOL_REGIMES,
    BACKTEST_ALL_SYMBOLS_MODE,
    BACKTEST_BAR_OFFSET,
    BACKTEST_COMMISSION_PER_LOT_ROUND_TURN,
    BACKTEST_COST_MULTIPLIER,
    BACKTEST_ENTRY_SCORE_MAX_EXCLUSIVE,
    BACKTEST_ENTRY_SCORE_MIN,
    BACKTEST_EXCLUDED_WEEKDAYS_UTC,
    BACKTEST_FX_TREND_FOLLOWING_ENABLED,
    BACKTEST_MIN_SPREAD_POINTS,
    BACKTEST_SELECTION_MIN_PROFITABLE_PERIODS,
    BACKTEST_SELECTION_MIN_PROFIT_FACTOR,
    BACKTEST_SELECTION_MIN_TRADES,
    BACKTEST_SELECTION_REQUIRED_PERIODS,
    BACKTEST_SLIPPAGE_POINTS_PER_SIDE,
    BACKTEST_UNRESTRICTED_REGIMES,
    FORWARD_LOT,
    FORWARD_LOT_MODE,
    HMM_LOOKBACK_BARS,
    HMM_RETRAIN_DAYS,
    MARKET_FRI_CLOSE_HOUR,
    MARKET_HOURS_FILTER,
    MARKET_MON_OPEN_HOUR,
    MAX_NEW_ORDERS_PER_TICK,
    MAX_POSITIONS,
    TF_DECISION,
    TF_REGIME,
    WEEKEND_FLATTEN_ENABLED,
    WEEKEND_FLATTEN_MINUTES_BEFORE_CLOSE,
)
from cycle_manager import CycleManager
from entry_manager import EntryManager
from erc_allocator import PositionSizer
from feature_engine import FeatureEngine
from hmm_module import HMM_AVAILABLE, RegimeDetector
from strategy_engine import GroupScorer, StrategyEngine, StopLossCalculator

logger = logging.getLogger(__name__)

_UTC_WEEKDAYS = (
    "MONDAY",
    "TUESDAY",
    "WEDNESDAY",
    "THURSDAY",
    "FRIDAY",
)
_UTC_SESSIONS = (
    "ASIA_00_07",
    "EUROPE_08_15",
    "US_16_23",
)
_SCORE_BANDS = (
    "LT_0.50",
    "0.50_0.75",
    "0.75_1.00",
    "1.00_1.50",
    "1.50_2.00",
    "GE_2.00",
)


class _BacktestDataHandler:
    def __init__(
        self,
        symbol_info_map: Dict[str, dict],
        profit_value_resolver: Optional[Callable[[str, float], Optional[float]]] = None,
    ):
        self._symbol_info_map = symbol_info_map
        self._profit_value_resolver = profit_value_resolver
        self._reference_prices: Dict[str, float] = {}
        self._resolved_values: Dict[tuple, float] = {}

    def set_reference_prices(self, features: Dict[str, dict]):
        self._reference_prices = {
            symbol: float(feature.get("close", 0.0) or 0.0)
            for symbol, feature in features.items()
        }

    def get_symbol_info(self, symbol: str) -> dict:
        info = dict(
            self._symbol_info_map.get(symbol, _default_symbol_info(symbol))
        )
        if self._profit_value_resolver is None:
            return info
        reference_price = self._reference_prices.get(symbol, 0.0)
        cache_key = (symbol, reference_price)
        value = self._resolved_values.get(cache_key)
        if value is None:
            value = self._profit_value_resolver(symbol, reference_price)
            if value is not None and value > 0:
                self._resolved_values[cache_key] = float(value)
        if value is not None and value > 0:
            info["profit_value_per_price_unit"] = float(value)
            info["profit_valuation_source"] = "MT5_ORDER_CALC_PROFIT"
        return info


def _default_symbol_info(symbol: str) -> dict:
    point = 0.001 if symbol.endswith("JPY") else 0.00001
    digits = 3 if symbol.endswith("JPY") else 5
    return {
        "symbol": symbol,
        "point": point,
        "digits": digits,
        "lot_min": 0.01,
        "lot_max": 100.0,
        "lot_step": 0.01,
        "contract_size": 100000.0,
        "margin_initial": 1000.0,
        "margin_per_lot": 1000.0,
        "tick_size": 0.0,
        "tick_value": 0.0,
        "stops_level": 0,
        "freeze_level": 0,
        "profit_to_account_rate": 1.0,
    }


class SimpleBacktester:
    """A compact backtester that mirrors the current forward safety rules."""

    def __init__(
        self,
        initial_balance: float = 10000.0,
        symbol_info_map: Optional[Dict[str, dict]] = None,
        forward_test: bool = True,
        cost_multiplier: Optional[float] = None,
        slippage_points_per_side: Optional[float] = None,
        commission_per_lot_round_turn: Optional[float] = None,
        min_spread_points: Optional[float] = None,
        profit_value_resolver: Optional[
            Callable[[str, float], Optional[float]]
        ] = None,
        all_symbols_mode: Optional[bool] = None,
        unrestricted_regimes: Optional[bool] = None,
        allowed_symbol_regimes: Optional[dict] = None,
        allowed_directions: Optional[tuple] = None,
        excluded_weekdays_utc: Optional[tuple] = None,
        allowed_sessions_utc: Optional[tuple] = None,
        entry_score_min: Optional[float] = None,
        entry_score_max_exclusive: Optional[float] = None,
        fx_trend_following: Optional[bool] = None,
    ):
        self.balance = float(initial_balance)
        self.equity = float(initial_balance)
        self.peak_equity = float(initial_balance)
        self.min_equity = float(initial_balance)
        self.max_drawdown = 0.0
        self.forward_test = forward_test
        self.all_symbols_mode = (
            BACKTEST_ALL_SYMBOLS_MODE
            if all_symbols_mode is None
            else bool(all_symbols_mode)
        )
        self.unrestricted_regimes = (
            BACKTEST_UNRESTRICTED_REGIMES
            if unrestricted_regimes is None
            else bool(unrestricted_regimes)
        )
        configured_allowlist = (
            BACKTEST_ALLOWED_SYMBOL_REGIMES
            if allowed_symbol_regimes is None
            else allowed_symbol_regimes
        )
        self.allowed_symbol_regimes = {
            str(regime).upper(): frozenset(
                str(symbol)
                for symbol in symbols
                if str(symbol)
            )
            for regime, symbols in configured_allowlist.items()
            if symbols
        }
        self.allowed_directions = frozenset(
            str(value).upper()
            for value in (
                BACKTEST_ALLOWED_DIRECTIONS
                if allowed_directions is None
                else allowed_directions
            )
            if str(value)
        )
        self.excluded_weekdays_utc = frozenset(
            str(value).upper()
            for value in (
                BACKTEST_EXCLUDED_WEEKDAYS_UTC
                if excluded_weekdays_utc is None
                else excluded_weekdays_utc
            )
            if str(value)
        )
        self.allowed_sessions_utc = frozenset(
            str(value).upper()
            for value in (
                BACKTEST_ALLOWED_SESSIONS_UTC
                if allowed_sessions_utc is None
                else allowed_sessions_utc
            )
            if str(value)
        )
        self.entry_score_min = max(
            0.0,
            float(
                BACKTEST_ENTRY_SCORE_MIN
                if entry_score_min is None
                else entry_score_min
            ),
        )
        self.entry_score_max_exclusive = max(
            0.0,
            float(
                BACKTEST_ENTRY_SCORE_MAX_EXCLUSIVE
                if entry_score_max_exclusive is None
                else entry_score_max_exclusive
            ),
        )
        self.fx_trend_following = (
            BACKTEST_FX_TREND_FOLLOWING_ENABLED
            if fx_trend_following is None
            else bool(fx_trend_following)
        )
        self._all_symbol_pairs = self._build_symbol_group_pairs()
        all_symbol_count = len(self._all_symbol_pairs)
        self._effective_max_positions = (
            all_symbol_count if self.all_symbols_mode else MAX_POSITIONS
        )
        self._effective_max_new_orders = (
            all_symbol_count
            if self.all_symbols_mode
            else max(1, MAX_NEW_ORDERS_PER_TICK)
        )
        self._profit_value_resolver_configured = (
            profit_value_resolver is not None
        )
        self.cost_multiplier = max(
            0.0,
            float(
                BACKTEST_COST_MULTIPLIER
                if cost_multiplier is None
                else cost_multiplier
            ),
        )
        self.slippage_points_per_side = max(
            0.0,
            float(
                BACKTEST_SLIPPAGE_POINTS_PER_SIDE
                if slippage_points_per_side is None
                else slippage_points_per_side
            ),
        )
        self.commission_per_lot_round_turn = max(
            0.0,
            float(
                BACKTEST_COMMISSION_PER_LOT_ROUND_TURN
                if commission_per_lot_round_turn is None
                else commission_per_lot_round_turn
            ),
        )
        self.min_spread_points = max(
            0.0,
            float(
                BACKTEST_MIN_SPREAD_POINTS
                if min_spread_points is None
                else min_spread_points
            ),
        )

        self.feat_engine = FeatureEngine()
        self.group_scorer = GroupScorer()
        self.strategy_eng = StrategyEngine()
        self.sl_calc = StopLossCalculator()
        self.pos_sizer = PositionSizer()
        self.cycle_mgr = CycleManager(state_path=None)
        self._symbol_info_map: Dict[str, dict] = symbol_info_map or {}
        self._backtest_data_handler = _BacktestDataHandler(
            self._symbol_info_map,
            profit_value_resolver,
        )
        self.entry_mgr = EntryManager(
            self.strategy_eng,
            self.sl_calc,
            self.pos_sizer,
            self._backtest_data_handler,
        )

        self.trade_log: list = []
        self._positions: list = []
        self._next_ticket = 1
        self._stopped = False
        self._audit = {
            "decision_timeframe": TF_DECISION,
            "regime_timeframe": TF_REGIME,
            "hmm_lookback_bars": HMM_LOOKBACK_BARS,
            "hmm_retrain_days": HMM_RETRAIN_DAYS,
            "backtest_bar_offset": BACKTEST_BAR_OFFSET,
            "timestamp_aligned": True,
            "all_symbols_mode": self.all_symbols_mode,
            "unrestricted_regimes": self.unrestricted_regimes,
            "symbol_regime_allowlist_enabled": bool(
                self.allowed_symbol_regimes
            ),
            "allowed_symbol_regimes": {
                regime: sorted(symbols)
                for regime, symbols in sorted(
                    self.allowed_symbol_regimes.items()
                )
            },
            "allowed_directions": sorted(self.allowed_directions),
            "excluded_weekdays_utc": sorted(
                self.excluded_weekdays_utc
            ),
            "allowed_sessions_utc": sorted(
                self.allowed_sessions_utc
            ),
            "entry_score_min": self.entry_score_min,
            "entry_score_max_exclusive": (
                self.entry_score_max_exclusive
            ),
            "fx_trend_following": self.fx_trend_following,
            "effective_max_positions": self._effective_max_positions,
            "effective_max_new_orders_per_bar": (
                self._effective_max_new_orders
            ),
            "cost_multiplier": self.cost_multiplier,
            "slippage_points_per_side": self.slippage_points_per_side,
            "commission_per_lot_round_turn": (
                self.commission_per_lot_round_turn
            ),
            "min_spread_points": self.min_spread_points,
            "orders_opened": 0,
            "dynamic_lot_orders": 0,
            "range_broker_tp_orders": 0,
            "stealth_tp_orders": 0,
            "sl_closes": 0,
            "broker_tp_closes": 0,
            "stealth_tp_closes": 0,
            "cycle_target_closes": 0,
            "cycle_stop_closes": 0,
            "cycle_trailing_closes": 0,
            "weekend_flatten_closes": 0,
            "eod_closes": 0,
            "cycle_reference_sets": 0,
            "max_open_positions": 0,
            "max_margin_utilization": 0.0,
            "hmm_regime_fits": 0,
            "hmm_regime_predictions": 0,
            "fallback_regime_predictions": 0,
            "spread_cost_total": 0.0,
            "slippage_cost_total": 0.0,
            "commission_cost_total": 0.0,
            "transaction_cost_total": 0.0,
            "spread_floor_applied_orders": 0,
            "spread_symbol_fallback_applied_orders": 0,
            "mt5_profit_valued_orders": 0,
            "fallback_profit_valued_orders": 0,
            "all_symbol_candidate_evaluations": 0,
            "symbol_regime_allowlist_skips": 0,
            "diagnostic_entry_filter_skips": 0,
        }
        self._transaction_cost_by_symbol: Dict[str, float] = {}
        self._spread_floor_applied_by_symbol: Dict[str, int] = {}
        self._spread_symbol_fallback_by_symbol: Dict[str, int] = {}
        self._profit_value_range_by_symbol: Dict[str, dict] = {}
        self._symbol_regime_allowlist_skips_by_pair: Dict[str, int] = {}
        self._diagnostic_entry_filter_skips_by_reason: Dict[str, int] = {}

    def run(
        self,
        ohlcv_dict: Dict[str, pd.DataFrame],
        start_idx: int = 100,
        regime_ohlcv_dict: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> dict:
        logger.info("Starting backtest audit simulation...")
        if not ohlcv_dict:
            return {"trades": 0, "audit_warnings": ["no input data"]}

        normalized_ohlcv = {
            sym: self._normalize_datetime_index(df)
            for sym, df in ohlcv_dict.items()
            if df is not None and not df.empty
        }
        active_symbols = self._active_backtest_symbols()
        if active_symbols:
            normalized_ohlcv = {
                sym: df
                for sym, df in normalized_ohlcv.items()
                if sym in active_symbols
            }
            regime_ohlcv_dict = {
                sym: df
                for sym, df in (regime_ohlcv_dict or {}).items()
                if sym in active_symbols
            }
        self._audit["simulation_symbols"] = sorted(normalized_ohlcv)
        if not normalized_ohlcv or any(
            len(df) <= start_idx + 1 for df in normalized_ohlcv.values()
        ):
            return {"trades": 0, "audit_warnings": ["not enough bars"]}

        timeline = self._build_simulation_timeline(
            normalized_ohlcv,
            start_idx,
        )
        if len(timeline) <= 1:
            return {"trades": 0, "audit_warnings": ["no overlapping timeline"]}
        timeline = timeline[:-1]

        feature_cache = self._precompute_feature_cache(normalized_ohlcv)
        self._audit["data_window_start"] = str(timeline[0])
        self._audit["data_window_end"] = str(timeline[-1])
        self._audit["timeline_steps"] = len(timeline)
        regime_cache = self._precompute_regime_cache(
            normalized_ohlcv,
            regime_ohlcv_dict,
        )
        h1_trend_cache = self._precompute_h1_trend_cache(
            normalized_ohlcv,
            regime_ohlcv_dict,
        )
        total_steps = max(1, len(timeline))

        for step, timestamp in enumerate(timeline):
            sliced = {}
            fresh_symbols: Set[str] = set()
            for sym, df in normalized_ohlcv.items():
                end_pos = int(df.index.searchsorted(timestamp, side="right"))
                if end_pos > 0:
                    sliced[sym] = df.iloc[:end_pos]
                if timestamp in df.index:
                    fresh_symbols.add(sym)

            if step % 250 == 0 and step > 0:
                logger.info(
                    "Backtest progress: %s/%s bars equity=%.2f trades=%s open=%s",
                    step,
                    total_steps,
                    self.equity,
                    len(self.trade_log),
                    len(self._positions),
                )

            features = self._features_for_timestamp(
                feature_cache,
                timestamp,
                fresh_symbols,
            )
            self._attach_h1_trend_features(
                features,
                h1_trend_cache,
                timestamp,
            )
            regimes = self._regimes_for_timestamp(
                regime_cache,
                timestamp,
                fresh_symbols,
            )
            current_atrs = {
                sym: float(feat.get("atr_raw", 0.0) or 0.0)
                for sym, feat in features.items()
            }

            self._update_positions(
                sliced,
                current_atrs,
                fresh_symbols=fresh_symbols,
            )
            self._mark_to_market(sliced)

            if self._handle_cycle_controls(sliced):
                if self._stopped:
                    break
                continue

            timestamp_value = timestamp.to_pydatetime().replace(tzinfo=None)
            if self._handle_weekend_flatten(sliced, timestamp_value):
                continue

            if self._stopped:
                break

            if (
                MARKET_HOURS_FILTER
                and not self._is_entry_time_open(timestamp_value)
            ):
                continue

            self._open_entries(features, regimes, sliced)

        open_positions_at_end = len(self._positions)
        if self._positions:
            last_sliced = {
                sym: df.loc[:timeline[-1]]
                for sym, df in normalized_ohlcv.items()
            }
            self._close_all_positions(last_sliced, "EOD")
            self._mark_to_market(last_sliced)

        return self._summary(open_positions_at_end)

    def _active_backtest_symbols(self) -> Set[str]:
        return {
            symbol
            for symbols in self.allowed_symbol_regimes.values()
            for symbol in symbols
        }

    @staticmethod
    def _build_simulation_timeline(
        ohlcv_dict: Dict[str, pd.DataFrame],
        start_idx: int,
    ) -> pd.DatetimeIndex:
        if not ohlcv_dict:
            return pd.DatetimeIndex([])
        start_time = max(df.index[start_idx] for df in ohlcv_dict.values())
        end_time = min(df.index[-1] for df in ohlcv_dict.values())
        if start_time > end_time:
            return pd.DatetimeIndex([])

        timeline = pd.DatetimeIndex([])
        for df in ohlcv_dict.values():
            active = df.index[(df.index >= start_time) & (df.index <= end_time)]
            timeline = timeline.union(active)
        return timeline.sort_values()

    def _precompute_feature_cache(
        self,
        ohlcv_dict: Dict[str, pd.DataFrame],
    ) -> Dict[str, pd.DataFrame]:
        cache: Dict[str, pd.DataFrame] = {}
        for sym, df in ohlcv_dict.items():
            feat = self.feat_engine.compute(df)
            if feat is None or feat.empty:
                logger.warning("Feature precompute failed for %s", sym)
                continue

            feat = feat.copy()
            feat["close"] = df["close"].reindex(feat.index)
            feat["atr_raw"] = self.feat_engine._atr(df).reindex(feat.index)
            cache[sym] = feat.reindex(df.index, method="ffill")
        return cache

    def _precompute_h1_trend_cache(
        self,
        decision_ohlcv_dict: Dict[str, pd.DataFrame],
        regime_ohlcv_dict: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Dict[str, pd.Series]:
        if not self.fx_trend_following:
            return {}

        cache: Dict[str, pd.Series] = {}
        regime_ohlcv_dict = regime_ohlcv_dict or {}
        for symbol, decision_df in decision_ohlcv_dict.items():
            if decision_df is None or decision_df.empty:
                continue
            h1_df = regime_ohlcv_dict.get(symbol)
            if h1_df is None or h1_df.empty:
                h1_df = self.resample_ohlcv(decision_df, "1h")
            if h1_df is None or h1_df.empty:
                continue

            normalized_decision = self._normalize_datetime_index(decision_df)
            normalized_h1 = self._normalize_datetime_index(h1_df)
            h1_slope = self.feat_engine._ma_slope(normalized_h1)
            h1_slope.index = h1_slope.index + pd.Timedelta(hours=1)
            cache[symbol] = h1_slope.reindex(
                normalized_decision.index,
                method="ffill",
            ).fillna(0.0)
        return cache

    @staticmethod
    def _attach_h1_trend_features(
        features: Dict[str, dict],
        h1_trend_cache: Dict[str, pd.Series],
        timestamp: pd.Timestamp,
    ):
        for symbol, feature in features.items():
            series = h1_trend_cache.get(symbol)
            if series is None or timestamp not in series.index:
                continue
            value = series.loc[timestamp]
            if isinstance(value, pd.Series):
                value = value.iloc[-1]
            try:
                feature["h1_ma_slope_raw"] = float(value)
            except (TypeError, ValueError):
                continue

    @staticmethod
    def _features_for_index(
        feature_cache: Dict[str, pd.DataFrame],
        idx: int,
    ) -> Dict[str, dict]:
        features: Dict[str, dict] = {}
        for sym, feat in feature_cache.items():
            if idx >= len(feat):
                continue
            row = feat.iloc[idx]
            if row.isna().all():
                continue
            data = row.to_dict()
            if pd.isna(data.get("close")) or pd.isna(data.get("atr_raw")):
                continue
            features[sym] = data
        return features

    @staticmethod
    def _features_for_timestamp(
        feature_cache: Dict[str, pd.DataFrame],
        timestamp: pd.Timestamp,
        fresh_symbols: Set[str],
    ) -> Dict[str, dict]:
        features: Dict[str, dict] = {}
        for sym in fresh_symbols:
            feat = feature_cache.get(sym)
            if feat is None or timestamp not in feat.index:
                continue
            row = feat.loc[timestamp]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[-1]
            if row.isna().all():
                continue
            data = row.to_dict()
            if pd.isna(data.get("close")) or pd.isna(data.get("atr_raw")):
                continue
            features[sym] = data
        return features

    def _precompute_regime_cache(
        self,
        decision_ohlcv_dict: Dict[str, pd.DataFrame],
        regime_ohlcv_dict: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> Dict[str, pd.Series]:
        cache: Dict[str, pd.Series] = {}
        regime_ohlcv_dict = regime_ohlcv_dict or {}

        for sym, decision_df in decision_ohlcv_dict.items():
            if decision_df is None or decision_df.empty:
                continue

            h1_df = regime_ohlcv_dict.get(sym)
            if h1_df is None or h1_df.empty:
                logger.warning(
                    "No H1 regime data for %s; resampling M15 decision data.",
                    sym,
                )
                h1_df = self.resample_ohlcv(decision_df, "1h")
            if h1_df is None or h1_df.empty:
                continue

            decision_df = self._normalize_datetime_index(decision_df)
            h1_df = self._normalize_datetime_index(h1_df)
            h1_regimes = self._precompute_h1_regime_series(
                sym,
                h1_df,
                decision_df.index[0],
                decision_df.index[-1],
            )
            if h1_regimes.empty:
                cache[sym] = pd.Series(
                    "RANGE", index=decision_df.index, dtype=object
                )
                continue

            # MT5 indexes bars by open time. An H1 bar stamped 09:00 is only
            # available to a decision at 10:00 or later.
            available_regimes = h1_regimes.copy()
            available_regimes.index = (
                available_regimes.index + pd.Timedelta(hours=1)
            )
            aligned = available_regimes.reindex(
                decision_df.index,
                method="ffill",
            ).fillna("RANGE")
            cache[sym] = aligned.astype(object)
        return cache

    def _precompute_h1_regime_series(
        self,
        symbol: str,
        h1_df: pd.DataFrame,
        decision_start: pd.Timestamp,
        decision_end: pd.Timestamp,
    ) -> pd.Series:
        h1_df = h1_df.sort_index()
        close_times = h1_df.index + pd.Timedelta(hours=1)
        relevant = np.flatnonzero(
            (close_times >= decision_start) & (close_times <= decision_end)
        )

        previous = np.flatnonzero(close_times <= decision_start)
        if len(previous):
            first_idx = int(previous[-1])
        elif len(relevant):
            first_idx = int(relevant[0])
        else:
            return pd.Series(dtype=object)

        ending = np.flatnonzero(close_times <= decision_end)
        if not len(ending):
            return pd.Series(dtype=object)
        last_idx = int(ending[-1])

        detector = RegimeDetector(symbol, persist_model=False)
        regimes = {}
        last_train_time: Optional[pd.Timestamp] = None
        last_train_attempt: Optional[pd.Timestamp] = None

        for idx in range(first_idx, last_idx + 1):
            history = h1_df.iloc[
                max(0, idx + 1 - HMM_LOOKBACK_BARS): idx + 1
            ]
            bar_close_time = close_times[idx]
            enough_history = len(history) >= 50
            retrain_due = (
                last_train_time is None
                or (
                    bar_close_time - last_train_time
                ).total_seconds() >= HMM_RETRAIN_DAYS * 86400
            )
            retry_due = (
                last_train_attempt is None
                or (
                    bar_close_time - last_train_attempt
                ).total_seconds() >= 86400
            )

            if (
                HMM_AVAILABLE
                and enough_history
                and retrain_due
                and retry_due
            ):
                last_train_attempt = bar_close_time
                if detector.fit(history):
                    last_train_time = bar_close_time
                    self._audit["hmm_regime_fits"] += 1

            regime = detector.predict(history)
            if detector.model is None:
                self._audit["fallback_regime_predictions"] += 1
            else:
                self._audit["hmm_regime_predictions"] += 1
            regimes[h1_df.index[idx]] = regime

        return pd.Series(regimes, dtype=object)

    @staticmethod
    def _normalize_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
        normalized = df.copy()
        index = pd.DatetimeIndex(pd.to_datetime(normalized.index))
        if index.tz is not None:
            index = index.tz_convert("UTC").tz_localize(None)
        normalized.index = index
        return normalized[~normalized.index.duplicated(keep="last")].sort_index()

    @staticmethod
    def resample_ohlcv(
        df: pd.DataFrame,
        rule: str = "1h",
    ) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame()
        normalized = SimpleBacktester._normalize_datetime_index(df)
        resampled = normalized.resample(
            rule,
            label="left",
            closed="left",
        ).agg(
            {
                "open": "first",
                "high": "max",
                "low": "min",
                "close": "last",
                "volume": "sum",
            }
        )
        return resampled.dropna(subset=["open", "high", "low", "close"])

    @staticmethod
    def _regimes_for_index(
        regime_cache: Dict[str, pd.Series],
        idx: int,
    ) -> Dict[str, str]:
        regimes: Dict[str, str] = {}
        for sym, series in regime_cache.items():
            if idx < len(series):
                regimes[sym] = str(series.iloc[idx])
        return regimes

    @staticmethod
    def _regimes_for_timestamp(
        regime_cache: Dict[str, pd.Series],
        timestamp: pd.Timestamp,
        fresh_symbols: Set[str],
    ) -> Dict[str, str]:
        regimes: Dict[str, str] = {}
        for sym in fresh_symbols:
            series = regime_cache.get(sym)
            if series is None or series.empty:
                continue
            if timestamp in series.index:
                regimes[sym] = str(series.loc[timestamp])
                continue
            prior = series.loc[:timestamp]
            if not prior.empty:
                regimes[sym] = str(prior.iloc[-1])
        return regimes

    @staticmethod
    def _regimes_for_slice(sliced: Dict[str, pd.DataFrame]) -> Dict[str, str]:
        from hmm_module import RegimeDetector

        return {
            sym: RegimeDetector(sym)._fallback_regime(df)
            for sym, df in sliced.items()
        }

    @staticmethod
    def _current_timestamp(sliced: Dict[str, pd.DataFrame]) -> Optional[datetime]:
        for df in sliced.values():
            if df.empty:
                continue
            ts = df.index[-1]
            if isinstance(ts, pd.Timestamp):
                return ts.to_pydatetime().replace(tzinfo=None)
            if isinstance(ts, datetime):
                return ts.replace(tzinfo=None)
        return None

    @staticmethod
    def _is_entry_time_open(timestamp: Optional[datetime]) -> bool:
        if timestamp is None:
            return True

        weekday = timestamp.weekday()
        if weekday in (5, 6):
            return False
        if weekday == 0 and timestamp.hour < MARKET_MON_OPEN_HOUR:
            return False
        if weekday == 4 and timestamp.hour >= MARKET_FRI_CLOSE_HOUR:
            return False
        return True

    @staticmethod
    def _is_weekend_flatten_window(timestamp: Optional[datetime]) -> bool:
        if not WEEKEND_FLATTEN_ENABLED or timestamp is None:
            return False
        if timestamp.weekday() != 4:
            return False

        close_time = timestamp.replace(
            hour=MARKET_FRI_CLOSE_HOUR, minute=0, second=0, microsecond=0
        )
        minutes_until_close = (close_time - timestamp).total_seconds() / 60.0
        return 0 <= minutes_until_close <= WEEKEND_FLATTEN_MINUTES_BEFORE_CLOSE

    def _open_entries(
        self,
        features: Dict[str, dict],
        regimes: Dict[str, str],
        sliced: Dict[str, pd.DataFrame],
    ):
        if len(self._positions) >= self._effective_max_positions:
            return

        returns_dict = {
            sym: np.log(df["close"] / df["close"].shift(1)).dropna()
            for sym, df in sliced.items()
            if len(df) >= 20
        }
        if returns_dict:
            n = len(returns_dict)
            erc_weights = {sym: 1.0 / n for sym in returns_dict}
        else:
            erc_weights = {}

        self._backtest_data_handler.set_reference_prices(features)
        if self.all_symbols_mode:
            self._open_all_symbol_entries(
                features,
                regimes,
                sliced,
                erc_weights,
            )
            return

        account = self._entry_account_info()
        top_groups = self.group_scorer.select_top_groups(features, regimes)
        new_orders_this_bar = 0
        for group in top_groups:
            if new_orders_this_bar >= self._effective_max_new_orders:
                break
            if len(self._positions) >= self._effective_max_positions:
                break
            if not ASSET_GROUPS[group].get("tradeable", True):
                continue
            if self._group_has_position(group):
                continue

            result = self.entry_mgr.select_best_entry(
                group,
                features,
                regimes,
                account,
                erc_weights,
                "NORMAL",
                SimpleNamespace(threshold=0.5),
                self.forward_test,
                fx_trend_following=self.fx_trend_following,
            )
            if result is None:
                continue

            if self._record_open_position(group, result, features, sliced):
                new_orders_this_bar += 1
        if new_orders_this_bar:
            self._mark_to_market(sliced)

    def _open_all_symbol_entries(
        self,
        features: Dict[str, dict],
        regimes: Dict[str, str],
        sliced: Dict[str, pd.DataFrame],
        erc_weights: Dict[str, float],
    ):
        candidates = []
        for group, symbol in self._all_symbol_pairs:
            if not ASSET_GROUPS[group].get("tradeable", True):
                continue
            feature = features.get(symbol)
            if feature is None:
                continue
            regime = regimes.get(symbol, "RANGE")
            if not self._symbol_regime_entry_allowed(symbol, regime):
                self._record_symbol_regime_allowlist_skip(symbol, regime)
                continue
            score = self.group_scorer._symbol_score(
                feature,
                regime,
            )
            candidates.append((score, group, symbol))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

        new_orders_this_bar = 0
        for _, group, symbol in candidates:
            if new_orders_this_bar >= self._effective_max_new_orders:
                break
            if len(self._positions) >= self._effective_max_positions:
                break
            if self._symbol_has_position(symbol):
                continue

            self._audit["all_symbol_candidate_evaluations"] += 1
            account = self._entry_account_info()
            result = self.entry_mgr.select_best_entry(
                group,
                features,
                regimes,
                account,
                erc_weights,
                "NORMAL",
                SimpleNamespace(threshold=0.5),
                self.forward_test,
                candidate_symbols=(symbol,),
                ignore_entry_filters=self.unrestricted_regimes,
                ignore_regime_restrictions=self.unrestricted_regimes,
                fx_trend_following=self.fx_trend_following,
            )
            if result is None:
                continue
            if self._record_open_position(group, result, features, sliced):
                new_orders_this_bar += 1
                self._mark_to_market(sliced)

    def _symbol_regime_entry_allowed(
        self,
        symbol: str,
        regime: str,
    ) -> bool:
        if not self.allowed_symbol_regimes:
            return True
        normalized_regime = str(regime or "UNKNOWN").upper()
        return symbol in self.allowed_symbol_regimes.get(
            normalized_regime,
            frozenset(),
        )

    def _record_symbol_regime_allowlist_skip(
        self,
        symbol: str,
        regime: str,
    ):
        normalized_regime = str(regime or "UNKNOWN").upper()
        pair = f"{normalized_regime}:{symbol}"
        self._audit["symbol_regime_allowlist_skips"] += 1
        self._symbol_regime_allowlist_skips_by_pair[pair] = (
            self._symbol_regime_allowlist_skips_by_pair.get(pair, 0) + 1
        )

    def _record_open_position(
        self,
        group: str,
        result: tuple,
        features: Dict[str, dict],
        sliced: Dict[str, pd.DataFrame],
    ) -> bool:
        symbol, direction, lot, sl, tp, score, regime, atr, point = result
        if sl == 0 or tp == 0 or lot <= 0:
            return False
        entry_time_utc = self._current_timestamp(
            {symbol: sliced.get(symbol, pd.DataFrame())}
        )
        rejection_reason = self._diagnostic_entry_rejection_reason(
            direction,
            score,
            entry_time_utc,
        )
        if rejection_reason:
            self._audit["diagnostic_entry_filter_skips"] += 1
            self._diagnostic_entry_filter_skips_by_reason[
                rejection_reason
            ] = (
                self._diagnostic_entry_filter_skips_by_reason.get(
                    rejection_reason, 0
                )
                + 1
            )
            return False

        is_range = str(regime).upper() == "RANGE"
        broker_tp = tp if is_range else 0.0
        entry_price = float(features[symbol]["close"])
        entry_metadata = (
            self.entry_mgr.range_entry_metrics(
                direction,
                features.get(symbol),
                entry_price,
                sl,
                tp,
            )
            if is_range
            else {}
        )
        position = {
            "ticket": self._next_ticket,
            "symbol": symbol,
            "direction": direction,
            "type": direction,
            "lot": float(lot),
            "volume": float(lot),
            "entry": entry_price,
            "price_open": entry_price,
            "sl": float(sl),
            "tp": float(broker_tp),
            "model_tp": float(tp),
            "group": group,
            "regime": regime,
            "score": float(score),
            "entry_time_utc": entry_time_utc,
            "atr": float(atr),
            "point": float(point),
            "broker_tp_sent": broker_tp > 0,
            **entry_metadata,
        }
        valuation_info = self._backtest_data_handler.get_symbol_info(symbol)
        position["pnl_value_per_price_unit"] = (
            PositionSizer.value_per_price_unit(valuation_info)
        )
        position["profit_valuation_source"] = valuation_info.get(
            "profit_valuation_source",
            "SYMBOL_INFO_FALLBACK",
        )
        if position["profit_valuation_source"] == "MT5_ORDER_CALC_PROFIT":
            self._audit["mt5_profit_valued_orders"] += 1
        else:
            self._audit["fallback_profit_valued_orders"] += 1
        self._record_profit_value(
            symbol,
            position["pnl_value_per_price_unit"],
        )
        spread_points = self._entry_spread_points(symbol, sliced)
        self._apply_entry_transaction_cost(position, spread_points)
        self._positions.append(position)
        self._next_ticket += 1
        self._audit["orders_opened"] += 1
        self._audit["max_open_positions"] = max(
            self._audit["max_open_positions"], len(self._positions)
        )
        if self.forward_test and FORWARD_LOT_MODE != "fixed":
            self._audit["dynamic_lot_orders"] += 1
        if is_range and broker_tp > 0:
            self._audit["range_broker_tp_orders"] += 1
        if not is_range and broker_tp == 0:
            self._audit["stealth_tp_orders"] += 1
        return True

    def _diagnostic_entry_rejection_reason(
        self,
        direction: str,
        score: float,
        entry_time_utc: Optional[datetime],
    ) -> str:
        normalized_direction = str(direction or "UNKNOWN").upper()
        if (
            self.allowed_directions
            and normalized_direction not in self.allowed_directions
        ):
            return f"DIRECTION:{normalized_direction}"

        weekday = self._weekday_name_utc(entry_time_utc)
        if weekday in self.excluded_weekdays_utc:
            return f"WEEKDAY:{weekday}"

        session = self._session_name_utc(entry_time_utc)
        if (
            self.allowed_sessions_utc
            and session not in self.allowed_sessions_utc
        ):
            return f"SESSION:{session}"

        numeric_score = float(score or 0.0)
        if numeric_score < self.entry_score_min:
            return "SCORE:BELOW_MIN"
        if (
            self.entry_score_max_exclusive > 0
            and numeric_score >= self.entry_score_max_exclusive
        ):
            return "SCORE:AT_OR_ABOVE_MAX"
        return ""

    def _update_positions(
        self,
        sliced: Dict[str, pd.DataFrame],
        current_atrs: Dict[str, float],
        fresh_symbols: Optional[Set[str]] = None,
    ):
        if not self._positions:
            return

        closed = []
        for pos in list(self._positions):
            sym = pos["symbol"]
            if fresh_symbols is not None and sym not in fresh_symbols:
                continue
            if sym not in sliced or sliced[sym].empty:
                continue
            bar = sliced[sym].iloc[-1]
            high, low = float(bar["high"]), float(bar["low"])
            hit_sl = (
                (pos["direction"] == "buy" and low <= pos["sl"])
                or (pos["direction"] == "sell" and high >= pos["sl"])
            )
            hit_tp = (
                pos["broker_tp_sent"]
                and (
                    (pos["direction"] == "buy" and high >= pos["tp"])
                    or (pos["direction"] == "sell" and low <= pos["tp"])
                )
            )
            if not (hit_sl or hit_tp):
                continue

            reason = "SL" if hit_sl else "BROKER_TP"
            exit_price = pos["sl"] if hit_sl else pos["tp"]
            self._close_position(pos, exit_price, reason)
            closed.append(pos)

        if closed:
            self._positions = [p for p in self._positions if p not in closed]
            self._mark_to_market(sliced)

        self._handle_stealth_take_profits(
            sliced,
            current_atrs,
            fresh_symbols=fresh_symbols,
        )

    def _handle_stealth_take_profits(
        self,
        sliced: Dict[str, pd.DataFrame],
        current_atrs: Dict[str, float],
        fresh_symbols: Optional[Set[str]] = None,
    ) -> bool:
        non_range_positions = [
            p for p in self._positions
            if str(p.get("regime", "")).upper() != "RANGE"
        ]
        if not non_range_positions:
            return False

        profit_share = self.cycle_mgr.stealth_profit_share(
            self.equity, len(non_range_positions)
        )
        if profit_share <= 0:
            return False
        closed = []
        for pos in non_range_positions:
            sym = pos["symbol"]
            if fresh_symbols is not None and sym not in fresh_symbols:
                continue
            if sym not in sliced or sliced[sym].empty:
                continue
            target_price = self._stealth_tp_price(pos, profit_share, current_atrs)
            if target_price is None:
                continue

            bar = sliced[sym].iloc[-1]
            high, low = float(bar["high"]), float(bar["low"])
            hit = (
                (pos["direction"] == "buy" and high >= target_price)
                or (pos["direction"] == "sell" and low <= target_price)
            )
            if not hit:
                continue

            self._close_position(pos, target_price, "STEALTH_TP")
            closed.append(pos)

        if closed:
            self._positions = [p for p in self._positions if p not in closed]
            self._mark_to_market(sliced)
            return True
        return False

    def _handle_cycle_controls(self, sliced: Dict[str, pd.DataFrame]) -> bool:
        before_cycle_id = self.cycle_mgr.cycle_id
        self.cycle_mgr.sync_reference(self.equity, len(self._positions))
        if self.cycle_mgr.cycle_id != before_cycle_id:
            self._audit["cycle_reference_sets"] += 1

        levels = self.cycle_mgr.levels
        if levels is None:
            return False

        if self.cycle_mgr.stop_reached(self.equity):
            closed_count = self._close_all_positions(sliced, "CYCLE_STOP")
            self._audit["cycle_stop_closes"] += closed_count
            self.cycle_mgr.mark_cycle_closed()
            self._stopped = True
            return True

        if not self._positions:
            return False

        if self.cycle_mgr.target_reached(self.equity):
            closed_count = self._close_all_positions(sliced, "CYCLE_TARGET")
            self._audit["cycle_target_closes"] += closed_count
            self.cycle_mgr.mark_cycle_closed()
            return True

        if self.cycle_mgr.trailing_stop_reached(self.equity):
            closed_count = self._close_all_positions(sliced, "CYCLE_TRAILING")
            self._audit["cycle_trailing_closes"] += closed_count
            self.cycle_mgr.mark_cycle_closed()
            return True

        return False

    def _handle_weekend_flatten(
        self,
        sliced: Dict[str, pd.DataFrame],
        timestamp: Optional[datetime],
    ) -> bool:
        if not self._positions or not self._is_weekend_flatten_window(timestamp):
            return False

        closed_count = self._close_all_positions(sliced, "WEEKEND_FLATTEN")
        self._audit["weekend_flatten_closes"] += closed_count
        self.cycle_mgr.mark_cycle_closed()
        return True

    def _close_all_positions(
        self,
        sliced: Dict[str, pd.DataFrame],
        reason: str,
    ) -> int:
        closed_count = 0
        for pos in list(self._positions):
            price = self._last_close_price(pos["symbol"], sliced, pos["entry"])
            self._close_position(pos, price, reason)
            closed_count += 1
        self._positions = []
        self._mark_to_market(sliced)
        return closed_count

    def _close_position(self, pos: dict, exit_price: float, reason: str):
        gross_pnl = self._calc_pnl(pos, exit_price)
        transaction_cost = float(pos.get("transaction_cost", 0.0) or 0.0)
        net_pnl = gross_pnl - transaction_cost
        self.balance += gross_pnl
        self.trade_log.append(
            {
                **pos,
                "gross_profit": gross_pnl,
                "profit": net_pnl,
                "exit": float(exit_price),
                "reason": reason,
            }
        )
        if reason == "SL":
            self._audit["sl_closes"] += 1
        elif reason == "BROKER_TP":
            self._audit["broker_tp_closes"] += 1
        elif reason == "STEALTH_TP":
            self._audit["stealth_tp_closes"] += 1
        elif reason == "EOD":
            self._audit["eod_closes"] += 1

    def _mark_to_market(self, sliced: Dict[str, pd.DataFrame]):
        floating = 0.0
        for pos in self._positions:
            price = self._last_close_price(pos["symbol"], sliced, pos["entry"])
            floating += self._calc_pnl(pos, price)
        self.equity = self.balance + floating
        self.peak_equity = max(self.peak_equity, self.equity)
        self.min_equity = min(self.min_equity, self.equity)
        if self.peak_equity > 0:
            self.max_drawdown = max(
                self.max_drawdown,
                (self.peak_equity - self.equity) / self.peak_equity,
            )

        margin = self._current_margin()
        if self.equity > 0:
            self._audit["max_margin_utilization"] = max(
                self._audit["max_margin_utilization"],
                margin / self.equity,
            )

    @staticmethod
    def _last_close_price(
        symbol: str,
        sliced: Dict[str, pd.DataFrame],
        fallback: float,
    ) -> float:
        if symbol not in sliced or sliced[symbol].empty:
            return float(fallback)
        return float(sliced[symbol]["close"].iloc[-1])

    def _calc_pnl(self, pos: dict, exit_price: float) -> float:
        diff = (
            (exit_price - pos["entry"])
            if pos["direction"] == "buy"
            else (pos["entry"] - exit_price)
        )
        value_per_price_unit = self._position_value_per_price_unit(pos)
        return diff * float(pos["lot"]) * value_per_price_unit

    def _position_value_per_price_unit(self, pos: dict) -> float:
        stored = float(pos.get("pnl_value_per_price_unit", 0.0) or 0.0)
        if stored > 0:
            return stored
        symbol = pos.get("symbol", "")
        si = self._symbol_info_map.get(symbol, {}) or _default_symbol_info(symbol)
        return PositionSizer.value_per_price_unit(si)

    def _record_profit_value(self, symbol: str, value: float):
        if value <= 0:
            return
        current = self._profit_value_range_by_symbol.setdefault(
            symbol,
            {"min": float(value), "max": float(value)},
        )
        current["min"] = min(current["min"], float(value))
        current["max"] = max(current["max"], float(value))

    def _entry_spread_points(
        self,
        symbol: str,
        sliced: Dict[str, pd.DataFrame],
    ) -> float:
        historical_spread = None
        df = sliced.get(symbol)
        if df is not None and not df.empty and "spread" in df.columns:
            try:
                spread = float(df["spread"].iloc[-1])
                if np.isfinite(spread) and spread >= 0:
                    historical_spread = spread
            except (TypeError, ValueError):
                pass
        si = self._symbol_info_map.get(symbol, {}) or {}
        try:
            symbol_spread = float(
                si.get("spread_points", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            symbol_spread = 0.0
        if not np.isfinite(symbol_spread) or symbol_spread < 0:
            symbol_spread = 0.0

        if historical_spread is not None and historical_spread > 0:
            candidate_spread = historical_spread
        else:
            candidate_spread = symbol_spread
            if symbol_spread > 0:
                self._audit[
                    "spread_symbol_fallback_applied_orders"
                ] += 1
                self._spread_symbol_fallback_by_symbol[symbol] = (
                    self._spread_symbol_fallback_by_symbol.get(
                        symbol, 0
                    )
                    + 1
                )

        effective_spread = max(
            candidate_spread,
            self.min_spread_points,
        )
        if effective_spread > candidate_spread:
            self._audit["spread_floor_applied_orders"] += 1
            self._spread_floor_applied_by_symbol[symbol] = (
                self._spread_floor_applied_by_symbol.get(symbol, 0) + 1
            )
        return effective_spread

    def _apply_entry_transaction_cost(
        self,
        position: dict,
        spread_points: float,
    ) -> float:
        symbol = str(position.get("symbol", "") or "")
        lot = float(position.get("lot", 0.0) or 0.0)
        si = self._symbol_info_map.get(symbol, {}) or _default_symbol_info(symbol)
        point = float(si.get("point", 0.0) or 0.0)
        value_per_price_unit = self._position_value_per_price_unit(position)

        spread_cost = (
            max(0.0, float(spread_points))
            * point
            * lot
            * value_per_price_unit
            * self.cost_multiplier
        )
        slippage_cost = (
            self.slippage_points_per_side
            * 2.0
            * point
            * lot
            * value_per_price_unit
            * self.cost_multiplier
        )
        commission_cost = (
            self.commission_per_lot_round_turn
            * lot
            * self.cost_multiplier
        )
        total_cost = spread_cost + slippage_cost + commission_cost

        position.update(
            {
                "spread_points": float(spread_points),
                "spread_cost": spread_cost,
                "slippage_cost": slippage_cost,
                "commission_cost": commission_cost,
                "transaction_cost": total_cost,
            }
        )
        self.balance -= total_cost
        self._audit["spread_cost_total"] += spread_cost
        self._audit["slippage_cost_total"] += slippage_cost
        self._audit["commission_cost_total"] += commission_cost
        self._audit["transaction_cost_total"] += total_cost
        self._transaction_cost_by_symbol[symbol] = (
            self._transaction_cost_by_symbol.get(symbol, 0.0) + total_cost
        )
        return total_cost

    def _stealth_tp_price(
        self,
        pos: dict,
        profit_share: float,
        current_atrs: Dict[str, float],
    ) -> Optional[float]:
        symbol = pos.get("symbol", "")
        entry_price = float(pos.get("entry", 0.0) or 0.0)
        volume = float(pos.get("lot", 0.0) or 0.0)
        atr = float(current_atrs.get(symbol, pos.get("atr", 0.0)) or 0.0)
        if entry_price <= 0 or volume <= 0 or atr <= 0 or profit_share <= 0:
            return None

        value_per_price_unit = self._position_value_per_price_unit(pos)
        profit_per_price_unit = volume * value_per_price_unit
        if profit_per_price_unit <= 0:
            return None

        required_distance = profit_share / profit_per_price_unit
        max_distance = atr * self.cycle_mgr.stealth_tp_atr_mult
        distance = min(required_distance, max_distance)
        if pos.get("direction") == "buy":
            return entry_price + distance
        return entry_price - distance

    def _estimate_open_positions_risk(self) -> float:
        total = 0.0
        for pos in self._positions:
            si = self._symbol_info_map.get(pos["symbol"], {}) or _default_symbol_info(
                pos["symbol"]
            )
            si = dict(si)
            si["profit_value_per_price_unit"] = (
                self._position_value_per_price_unit(pos)
            )
            total += PositionSizer.estimate_sl_loss(
                float(pos["lot"]),
                abs(float(pos["entry"]) - float(pos["sl"])),
                si,
            )
        return total

    def _current_margin(self) -> float:
        margin = 0.0
        for pos in self._positions:
            si = self._symbol_info_map.get(pos["symbol"], {}) or _default_symbol_info(
                pos["symbol"]
            )
            margin_per_lot = float(
                si.get("margin_per_lot") or si.get("margin_initial") or 0.0
            )
            margin += float(pos["lot"]) * margin_per_lot
        return margin

    def _account_info(self) -> dict:
        margin = self._current_margin()
        return {
            "balance": self.balance,
            "equity": self.equity,
            "margin": margin,
            "free_margin": max(0.0, self.equity - margin),
            "margin_level": (self.equity / margin * 100.0) if margin > 0 else 99999.0,
            "profit": self.equity - self.balance,
            "leverage": 100,
            "currency": "USD",
        }

    def _entry_account_info(self) -> dict:
        account = self._account_info()
        levels = self.cycle_mgr.levels
        account["cycle_reference_equity"] = (
            levels.reference_equity if levels else self.equity
        )
        account["open_positions_risk"] = self._estimate_open_positions_risk()
        return account

    @staticmethod
    def _build_symbol_group_pairs() -> list:
        pairs = []
        seen = set()
        for group, config in ASSET_GROUPS.items():
            for symbol in config.get("symbols", ()):
                if symbol in seen:
                    continue
                seen.add(symbol)
                pairs.append((group, symbol))
        return pairs

    def _group_has_position(self, group: str) -> bool:
        symbols = set(ASSET_GROUPS[group]["symbols"])
        return any(p["symbol"] in symbols for p in self._positions)

    def _symbol_has_position(self, symbol: str) -> bool:
        return any(p["symbol"] == symbol for p in self._positions)

    def _summary(self, open_positions_at_end: int) -> dict:
        profits = [float(t["profit"]) for t in self.trade_log]
        gross_profits = [
            float(t.get("gross_profit", t["profit"])) for t in self.trade_log
        ]
        if not profits:
            return {
                "trades": 0,
                "final_equity": round(self.equity, 2),
                "audit": self._audit_summary(),
                "regime_audit": self._regime_audit_summary(),
                "symbol_audit": self._symbol_audit_summary(),
                "symbol_regime_selection": (
                    self._symbol_regime_selection_summary()
                ),
                "trade_dimension_audit": (
                    self._trade_dimension_audit_summary()
                ),
                "range_audit": self._range_audit_summary(),
                "audit_warnings": self._audit_warnings(open_positions_at_end),
            }

        wins = [p for p in profits if p > 0]
        losses = [p for p in profits if p < 0]
        return {
            "trades": len(profits),
            "win_rate": round(len(wins) / len(profits), 3),
            "profit_factor": round(sum(wins) / abs(sum(losses)), 3)
            if losses
            else 99,
            "gross_total_pnl": round(sum(gross_profits), 2),
            "transaction_cost_total": round(
                self._audit["transaction_cost_total"], 2
            ),
            "total_pnl": round(sum(profits), 2),
            "max_drawdown": round(self.max_drawdown, 3),
            "min_equity": round(self.min_equity, 2),
            "final_equity": round(self.equity, 2),
            "open_positions_at_end": open_positions_at_end,
            "stopped": self._stopped,
            "audit": self._audit_summary(),
            "regime_audit": self._regime_audit_summary(),
            "symbol_audit": self._symbol_audit_summary(),
            "symbol_regime_selection": (
                self._symbol_regime_selection_summary()
            ),
            "trade_dimension_audit": (
                self._trade_dimension_audit_summary()
            ),
            "range_audit": self._range_audit_summary(),
            "audit_warnings": self._audit_warnings(open_positions_at_end),
        }

    @staticmethod
    def _trade_stats(trades: list) -> dict:
        profits = [float(t.get("profit", 0.0) or 0.0) for t in trades]
        gross_profits = [
            float(t.get("gross_profit", t.get("profit", 0.0)) or 0.0)
            for t in trades
        ]
        transaction_costs = [
            float(t.get("transaction_cost", 0.0) or 0.0)
            for t in trades
        ]
        wins = [p for p in profits if p > 0]
        losses = [p for p in profits if p < 0]
        cumulative_pnl = 0.0
        cumulative_peak = 0.0
        max_closed_trade_drawdown = 0.0
        for profit in profits:
            cumulative_pnl += profit
            cumulative_peak = max(cumulative_peak, cumulative_pnl)
            max_closed_trade_drawdown = max(
                max_closed_trade_drawdown,
                cumulative_peak - cumulative_pnl,
            )
        return {
            "trades": len(trades),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": round(len(wins) / len(trades), 3) if trades else 0.0,
            "profit_factor": (
                round(sum(wins) / abs(sum(losses)), 3)
                if losses
                else (99 if wins else 0.0)
            ),
            "winning_pnl": round(sum(wins), 2),
            "losing_pnl": round(sum(losses), 2),
            "gross_total_pnl": round(sum(gross_profits), 2),
            "transaction_cost": round(sum(transaction_costs), 2),
            "total_pnl": round(sum(profits), 2),
            "avg_pnl": round(sum(profits) / len(trades), 2) if trades else 0.0,
            "avg_win": round(sum(wins) / len(wins), 2) if wins else 0.0,
            "avg_loss": round(sum(losses) / len(losses), 2) if losses else 0.0,
            "max_trade_loss": round(min(losses), 2) if losses else 0.0,
            "max_closed_trade_drawdown": round(
                max_closed_trade_drawdown, 2
            ),
        }

    def _regime_audit_summary(self) -> dict:
        grouped = {
            "TREND": [],
            "RANGE": [],
            "HIGH_VOL": [],
        }
        for trade in self.trade_log:
            regime = str(trade.get("regime", "") or "UNKNOWN").upper()
            grouped.setdefault(regime, []).append(trade)

        summary = {}
        for regime, trades in grouped.items():
            stats = self._trade_stats(trades)
            stats.update(
                {
                    "closes_by_reason": self._close_reason_counts(trades),
                    "by_symbol": self._group_trade_stats(trades, "symbol"),
                }
            )
            summary[regime] = stats
        return summary

    def _symbol_audit_summary(self) -> dict:
        configured_symbols = (
            self._active_backtest_symbols()
            or {
                symbol
                for _, symbol in self._all_symbol_pairs
            }
        )
        grouped = {
            symbol: []
            for symbol in configured_symbols
        }
        for trade in self.trade_log:
            symbol = str(trade.get("symbol", "") or "UNKNOWN")
            grouped.setdefault(symbol, []).append(trade)

        summary = {}
        for symbol, trades in grouped.items():
            stats = self._trade_stats(trades)
            stats.update(
                {
                    "transaction_cost": round(
                        self._transaction_cost_by_symbol.get(symbol, 0.0),
                        2,
                    ),
                    "closes_by_reason": self._close_reason_counts(trades),
                    "by_regime": self._group_trade_stats(trades, "regime"),
                }
            )
            summary[symbol] = stats
        return {
            symbol: summary[symbol]
            for symbol in sorted(summary)
        }

    def _symbol_regime_selection_summary(
        self,
        min_trades: Optional[int] = None,
        min_profit_factor: Optional[float] = None,
    ) -> dict:
        min_trades = max(
            1,
            int(
                BACKTEST_SELECTION_MIN_TRADES
                if min_trades is None
                else min_trades
            ),
        )
        min_profit_factor = max(
            0.0,
            float(
                BACKTEST_SELECTION_MIN_PROFIT_FACTOR
                if min_profit_factor is None
                else min_profit_factor
            ),
        )
        configured_pairs = self._configured_symbol_regime_pairs()
        grouped: Dict[tuple, list] = {
            pair: []
            for pair in configured_pairs
        }
        for trade in self.trade_log:
            symbol = str(trade.get("symbol", "") or "UNKNOWN")
            regime = str(trade.get("regime", "") or "UNKNOWN").upper()
            grouped.setdefault((symbol, regime), []).append(trade)

        combinations = []
        classification_counts: Dict[str, int] = {}
        for symbol, regime in sorted(grouped):
            stats = self._trade_stats(grouped[(symbol, regime)])
            classification, reasons = self._single_period_classification(
                stats,
                min_trades,
                min_profit_factor,
            )
            row = {
                "symbol": symbol,
                "regime": regime,
                **stats,
                "closes_by_reason": self._close_reason_counts(
                    grouped[(symbol, regime)]
                ),
                "classification": classification,
                "reasons": reasons,
            }
            combinations.append(row)
            classification_counts[classification] = (
                classification_counts.get(classification, 0) + 1
            )

        return {
            "scope": "SINGLE_PERIOD_CANDIDATE",
            "criteria": {
                "min_trades": min_trades,
                "min_profit_factor": min_profit_factor,
                "required_periods": BACKTEST_SELECTION_REQUIRED_PERIODS,
                "min_profitable_periods": (
                    BACKTEST_SELECTION_MIN_PROFITABLE_PERIODS
                ),
                "positive_total_pnl_required": True,
            },
            "classification_counts": {
                name: classification_counts[name]
                for name in sorted(classification_counts)
            },
            "combinations": combinations,
        }

    def _configured_symbol_regime_pairs(self) -> Set[tuple]:
        if self.allowed_symbol_regimes:
            return {
                (symbol, regime)
                for regime, symbols in self.allowed_symbol_regimes.items()
                for symbol in symbols
            }
        return {
            (symbol, regime)
            for _, symbol in self._all_symbol_pairs
            for regime in ("TREND", "RANGE", "HIGH_VOL")
        }

    def _trade_dimension_audit_summary(self) -> dict:
        grouped: Dict[tuple, list] = {
            pair: []
            for pair in self._configured_symbol_regime_pairs()
        }
        for trade in self.trade_log:
            key = (
                str(trade.get("symbol", "") or "UNKNOWN"),
                str(trade.get("regime", "") or "UNKNOWN").upper(),
            )
            grouped.setdefault(key, []).append(trade)

        combinations = []
        for symbol, regime in sorted(grouped):
            trades = grouped[(symbol, regime)]
            combinations.append(
                {
                    "symbol": symbol,
                    "regime": regime,
                    "overall": self._trade_stats(trades),
                    "dimensions": {
                        "direction": self._dimension_trade_stats(
                            trades,
                            lambda trade: str(
                                trade.get("direction", "UNKNOWN")
                            ).upper(),
                            ("BUY", "SELL"),
                        ),
                        "weekday_utc": self._dimension_trade_stats(
                            trades,
                            self._trade_weekday_utc,
                            _UTC_WEEKDAYS,
                        ),
                        "session_utc": self._dimension_trade_stats(
                            trades,
                            self._trade_session_utc,
                            _UTC_SESSIONS,
                        ),
                        "score_band": self._dimension_trade_stats(
                            trades,
                            self._trade_score_band,
                            _SCORE_BANDS,
                        ),
                        "close_reason": self._dimension_trade_stats(
                            trades,
                            lambda trade: str(
                                trade.get("reason", "UNKNOWN")
                            ).upper(),
                        ),
                    },
                }
            )
        return {
            "time_basis": "UTC",
            "session_definitions": {
                "ASIA_00_07": "00:00-07:59 UTC",
                "EUROPE_08_15": "08:00-15:59 UTC",
                "US_16_23": "16:00-23:59 UTC",
            },
            "score_band_definitions": list(_SCORE_BANDS),
            "combinations": combinations,
        }

    @classmethod
    def _dimension_trade_stats(
        cls,
        trades: list,
        classifier: Callable[[dict], str],
        standard_keys: tuple = (),
    ) -> dict:
        grouped = {
            key: []
            for key in standard_keys
        }
        for trade in trades:
            key = str(classifier(trade) or "UNKNOWN")
            grouped.setdefault(key, []).append(trade)
        return {
            key: cls._trade_stats(grouped[key])
            for key in grouped
        }

    @staticmethod
    def _trade_entry_time_utc(trade: dict) -> Optional[datetime]:
        value = trade.get("entry_time_utc")
        if value is None or value == "":
            return None
        if isinstance(value, pd.Timestamp):
            return value.to_pydatetime().replace(tzinfo=None)
        if isinstance(value, datetime):
            return value.replace(tzinfo=None)
        try:
            return pd.Timestamp(value).to_pydatetime().replace(tzinfo=None)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _trade_weekday_utc(cls, trade: dict) -> str:
        timestamp = cls._trade_entry_time_utc(trade)
        return cls._weekday_name_utc(timestamp)

    @staticmethod
    def _weekday_name_utc(
        timestamp: Optional[datetime],
    ) -> str:
        if timestamp is None:
            return "UNKNOWN"
        weekday = timestamp.weekday()
        if 0 <= weekday < len(_UTC_WEEKDAYS):
            return _UTC_WEEKDAYS[weekday]
        return "WEEKEND"

    @classmethod
    def _trade_session_utc(cls, trade: dict) -> str:
        timestamp = cls._trade_entry_time_utc(trade)
        return cls._session_name_utc(timestamp)

    @staticmethod
    def _session_name_utc(
        timestamp: Optional[datetime],
    ) -> str:
        if timestamp is None:
            return "UNKNOWN"
        if timestamp.hour < 8:
            return "ASIA_00_07"
        if timestamp.hour < 16:
            return "EUROPE_08_15"
        return "US_16_23"

    @staticmethod
    def _trade_score_band(trade: dict) -> str:
        try:
            score = float(trade.get("score", 0.0) or 0.0)
        except (TypeError, ValueError):
            return "UNKNOWN"
        if score < 0.50:
            return "LT_0.50"
        if score < 0.75:
            return "0.50_0.75"
        if score < 1.00:
            return "0.75_1.00"
        if score < 1.50:
            return "1.00_1.50"
        if score < 2.00:
            return "1.50_2.00"
        return "GE_2.00"

    @staticmethod
    def _single_period_classification(
        stats: dict,
        min_trades: int,
        min_profit_factor: float,
    ) -> tuple:
        trades = int(stats.get("trades", 0) or 0)
        total_pnl = float(stats.get("total_pnl", 0.0) or 0.0)
        profit_factor = float(stats.get("profit_factor", 0.0) or 0.0)
        if trades < min_trades:
            return (
                "HOLD",
                [f"trades<{min_trades}"],
            )
        if total_pnl <= 0:
            return (
                "STOP_CANDIDATE",
                ["total_pnl<=0"],
            )
        if profit_factor < min_profit_factor:
            return (
                "CONDITIONAL",
                [f"profit_factor<{min_profit_factor:g}"],
            )
        return (
            "ADOPT_CANDIDATE",
            ["requires_multi_period_confirmation"],
        )

    @classmethod
    def aggregate_symbol_regime_selections(
        cls,
        period_selections: list,
        min_trades: Optional[int] = None,
        min_profit_factor: Optional[float] = None,
        required_periods: Optional[int] = None,
        min_profitable_periods: Optional[int] = None,
    ) -> dict:
        min_trades = max(
            1,
            int(
                BACKTEST_SELECTION_MIN_TRADES
                if min_trades is None
                else min_trades
            ),
        )
        min_profit_factor = max(
            0.0,
            float(
                BACKTEST_SELECTION_MIN_PROFIT_FACTOR
                if min_profit_factor is None
                else min_profit_factor
            ),
        )
        required_periods = max(
            1,
            int(
                BACKTEST_SELECTION_REQUIRED_PERIODS
                if required_periods is None
                else required_periods
            ),
        )
        min_profitable_periods = min(
            required_periods,
            max(
                1,
                int(
                    BACKTEST_SELECTION_MIN_PROFITABLE_PERIODS
                    if min_profitable_periods is None
                    else min_profitable_periods
                ),
            ),
        )

        grouped: Dict[tuple, list] = {}
        for period_index, selection in enumerate(period_selections, start=1):
            for row in selection.get("combinations", []):
                key = (
                    str(row.get("symbol", "") or "UNKNOWN"),
                    str(row.get("regime", "") or "UNKNOWN").upper(),
                )
                grouped.setdefault(key, []).append(
                    {"period_index": period_index, **row}
                )

        combinations = []
        classification_counts: Dict[str, int] = {}
        for (symbol, regime), rows in sorted(grouped.items()):
            trades = sum(int(row.get("trades", 0) or 0) for row in rows)
            wins = sum(int(row.get("wins", 0) or 0) for row in rows)
            losses = sum(int(row.get("losses", 0) or 0) for row in rows)
            winning_pnl = sum(
                float(row.get("winning_pnl", 0.0) or 0.0)
                for row in rows
            )
            losing_pnl = sum(
                float(row.get("losing_pnl", 0.0) or 0.0)
                for row in rows
            )
            gross_total_pnl = sum(
                float(row.get("gross_total_pnl", 0.0) or 0.0)
                for row in rows
            )
            transaction_cost = sum(
                float(row.get("transaction_cost", 0.0) or 0.0)
                for row in rows
            )
            total_pnl = sum(
                float(row.get("total_pnl", 0.0) or 0.0)
                for row in rows
            )
            profitable_periods = sum(
                1
                for row in rows
                if float(row.get("total_pnl", 0.0) or 0.0) > 0
            )
            profit_factor = (
                winning_pnl / abs(losing_pnl)
                if losing_pnl < 0
                else (99.0 if winning_pnl > 0 else 0.0)
            )
            periods_tested = len(rows)
            classification, reasons = cls._multi_period_classification(
                periods_tested=periods_tested,
                profitable_periods=profitable_periods,
                trades=trades,
                total_pnl=total_pnl,
                profit_factor=profit_factor,
                min_trades=min_trades,
                min_profit_factor=min_profit_factor,
                required_periods=required_periods,
                min_profitable_periods=min_profitable_periods,
            )
            row = {
                "symbol": symbol,
                "regime": regime,
                "periods_tested": periods_tested,
                "profitable_periods": profitable_periods,
                "trades": trades,
                "wins": wins,
                "losses": losses,
                "win_rate": round(wins / trades, 3) if trades else 0.0,
                "profit_factor": round(profit_factor, 3),
                "winning_pnl": round(winning_pnl, 2),
                "losing_pnl": round(losing_pnl, 2),
                "gross_total_pnl": round(gross_total_pnl, 2),
                "transaction_cost": round(transaction_cost, 2),
                "total_pnl": round(total_pnl, 2),
                "max_period_drawdown": round(
                    max(
                        (
                            float(
                                period.get(
                                    "max_closed_trade_drawdown", 0.0
                                )
                                or 0.0
                            )
                            for period in rows
                        ),
                        default=0.0,
                    ),
                    2,
                ),
                "classification": classification,
                "reasons": reasons,
                "period_results": [
                    {
                        "period_index": period["period_index"],
                        "trades": int(period.get("trades", 0) or 0),
                        "profit_factor": float(
                            period.get("profit_factor", 0.0) or 0.0
                        ),
                        "total_pnl": float(
                            period.get("total_pnl", 0.0) or 0.0
                        ),
                    }
                    for period in rows
                ],
            }
            combinations.append(row)
            classification_counts[classification] = (
                classification_counts.get(classification, 0) + 1
            )

        return {
            "scope": "MULTI_PERIOD_FINAL",
            "periods_loaded": len(period_selections),
            "criteria": {
                "min_trades": min_trades,
                "min_profit_factor": min_profit_factor,
                "required_periods": required_periods,
                "min_profitable_periods": min_profitable_periods,
                "positive_total_pnl_required": True,
            },
            "classification_counts": {
                name: classification_counts[name]
                for name in sorted(classification_counts)
            },
            "combinations": combinations,
        }

    @classmethod
    def walk_forward_validate_reports(
        cls,
        reports: list,
        *,
        train_periods: int = 3,
        test_periods: int = 1,
        min_trades: Optional[int] = None,
        min_profit_factor: Optional[float] = None,
        min_profitable_train_periods: Optional[int] = None,
    ) -> dict:
        train_periods = max(1, int(train_periods))
        test_periods = max(1, int(test_periods))
        min_trades = max(
            1,
            int(
                BACKTEST_SELECTION_MIN_TRADES
                if min_trades is None
                else min_trades
            ),
        )
        min_profit_factor = max(
            0.0,
            float(
                BACKTEST_SELECTION_MIN_PROFIT_FACTOR
                if min_profit_factor is None
                else min_profit_factor
            ),
        )
        min_profitable_train_periods = min(
            train_periods,
            max(
                1,
                int(
                    math.ceil(train_periods * 2.0 / 3.0)
                    if min_profitable_train_periods is None
                    else min_profitable_train_periods
                ),
            ),
        )

        ordered = cls._ordered_non_overlapping_reports(reports)
        data_quality_warnings = cls._walk_forward_data_quality_warnings(
            ordered
        )
        minimum_reports = train_periods + test_periods
        if len(ordered) < minimum_reports:
            raise ValueError(
                "Walk-forward validation needs at least "
                f"{minimum_reports} non-overlapping reports"
            )

        folds = []
        deployed_period_rows = []
        fold_start = 0
        fold_index = 1
        while fold_start + minimum_reports <= len(ordered):
            train_reports = ordered[
                fold_start:fold_start + train_periods
            ]
            test_start = fold_start + train_periods
            test_reports = ordered[test_start:test_start + test_periods]
            train_selection = cls.aggregate_symbol_regime_selections(
                [
                    report.get("symbol_regime_selection", report)
                    for report in train_reports
                ],
                min_trades=min_trades,
                min_profit_factor=min_profit_factor,
                required_periods=train_periods,
                min_profitable_periods=min_profitable_train_periods,
            )
            selected_pairs = {
                (
                    str(row.get("symbol", "") or "UNKNOWN"),
                    str(row.get("regime", "") or "UNKNOWN").upper(),
                )
                for row in train_selection.get("combinations", [])
                if row.get("classification") == "ADOPT"
            }

            test_period_rows = []
            for report in test_reports:
                selection = report.get("symbol_regime_selection", report)
                selected_rows = [
                    row
                    for row in selection.get("combinations", [])
                    if (
                        str(row.get("symbol", "") or "UNKNOWN"),
                        str(
                            row.get("regime", "") or "UNKNOWN"
                        ).upper(),
                    )
                    in selected_pairs
                ]
                portfolio_stats = cls._aggregate_stats_rows(selected_rows)
                window = cls._report_window(report)
                period_row = {
                    "source": window["source"],
                    "data_window_start": window["start_text"],
                    "data_window_end": window["end_text"],
                    **portfolio_stats,
                }
                test_period_rows.append(period_row)
                if selected_pairs:
                    deployed_period_rows.append(period_row)

            test_portfolio = cls._aggregate_stats_rows(test_period_rows)
            profitable_test_periods = sum(
                1
                for row in test_period_rows
                if float(row.get("total_pnl", 0.0) or 0.0) > 0
            )
            if not selected_pairs:
                verdict = "NO_SELECTION"
                reasons = ["training_selected_no_pairs"]
            else:
                verdict, reasons = cls._out_of_sample_verdict(
                    test_portfolio,
                    profitable_periods=profitable_test_periods,
                    required_profitable_periods=max(
                        1, math.ceil(test_periods * 2.0 / 3.0)
                    ),
                    min_trades=1,
                    min_profit_factor=min_profit_factor,
                )

            folds.append(
                {
                    "fold": fold_index,
                    "train_reports": [
                        cls._report_window(report)
                        for report in train_reports
                    ],
                    "test_reports": [
                        cls._report_window(report)
                        for report in test_reports
                    ],
                    "selected_pairs": [
                        {"symbol": symbol, "regime": regime}
                        for symbol, regime in sorted(selected_pairs)
                    ],
                    "training_selection": train_selection,
                    "test_period_results": test_period_rows,
                    "test_portfolio": {
                        **test_portfolio,
                        "profitable_periods": profitable_test_periods,
                        "periods_tested": len(test_period_rows),
                    },
                    "verdict": verdict,
                    "reasons": reasons,
                }
            )
            fold_start += test_periods
            fold_index += 1

        deployed_folds = [
            fold for fold in folds if fold["selected_pairs"]
        ]
        aggregate_oos = cls._aggregate_stats_rows(deployed_period_rows)
        profitable_oos_periods = sum(
            1
            for row in deployed_period_rows
            if float(row.get("total_pnl", 0.0) or 0.0) > 0
        )
        required_profitable_oos_periods = (
            max(1, math.ceil(len(deployed_period_rows) * 2.0 / 3.0))
            if deployed_period_rows
            else 0
        )
        if not deployed_folds:
            overall_verdict = "NO_SELECTION"
            overall_reasons = ["no_fold_selected_any_pair"]
        else:
            overall_verdict, overall_reasons = cls._out_of_sample_verdict(
                aggregate_oos,
                profitable_periods=profitable_oos_periods,
                required_profitable_periods=(
                    required_profitable_oos_periods
                ),
                min_trades=min_trades,
                min_profit_factor=min_profit_factor,
            )
        if data_quality_warnings:
            overall_verdict = "INVALID_DATA"
            overall_reasons = ["report_cost_model_incomplete"]

        return {
            "scope": "STRICT_WALK_FORWARD",
            "strictly_out_of_sample": True,
            "reports_loaded": len(ordered),
            "cost_model_valid": not data_quality_warnings,
            "data_quality_warnings": data_quality_warnings,
            "criteria": {
                "train_periods": train_periods,
                "test_periods": test_periods,
                "selection_min_trades": min_trades,
                "selection_min_profit_factor": min_profit_factor,
                "selection_min_profitable_train_periods": (
                    min_profitable_train_periods
                ),
                "selected_training_classification": "ADOPT",
                "minimum_profitable_oos_ratio": "2/3",
            },
            "folds": folds,
            "aggregate_oos": {
                **aggregate_oos,
                "periods_tested": len(deployed_period_rows),
                "profitable_periods": profitable_oos_periods,
                "required_profitable_periods": (
                    required_profitable_oos_periods
                ),
                "deployed_folds": len(deployed_folds),
                "total_folds": len(folds),
                "verdict": overall_verdict,
                "reasons": overall_reasons,
            },
        }

    @classmethod
    def _walk_forward_data_quality_warnings(
        cls,
        reports: list,
    ) -> list:
        warnings = []
        for report in reports:
            window = cls._report_window(report)
            source = window["source"]
            audit = report.get("audit", {})
            try:
                cost_multiplier = float(
                    audit.get("cost_multiplier", 0.0) or 0.0
                )
            except (TypeError, ValueError):
                cost_multiplier = 0.0
            try:
                min_spread_points = float(
                    audit.get("min_spread_points", 0.0) or 0.0
                )
            except (TypeError, ValueError):
                min_spread_points = 0.0
            trades = int(report.get("trades", 0) or 0)
            transaction_cost = float(
                report.get(
                    "transaction_cost_total",
                    audit.get("transaction_cost_total", 0.0),
                )
                or 0.0
            )
            if cost_multiplier <= 0:
                warnings.append(
                    f"{source}: BACKTEST_COST_MULTIPLIER was disabled"
                )
            if min_spread_points <= 0:
                warnings.append(
                    f"{source}: minimum spread floor is missing or disabled"
                )
            if trades > 0 and transaction_cost <= 0:
                warnings.append(
                    f"{source}: {trades} trades recorded zero transaction cost"
                )
        return warnings

    @classmethod
    def _ordered_non_overlapping_reports(cls, reports: list) -> list:
        if not reports:
            raise ValueError("No backtest reports were supplied")
        windows = [
            (cls._report_window(report), report)
            for report in reports
        ]
        windows.sort(key=lambda item: item[0]["start"])
        for index in range(1, len(windows)):
            previous = windows[index - 1][0]
            current = windows[index][0]
            if current["start"] <= previous["end"]:
                raise ValueError(
                    "Backtest report windows overlap: "
                    f"{previous['source']} ends {previous['end_text']}, "
                    f"{current['source']} starts {current['start_text']}"
                )
        return [report for _, report in windows]

    @staticmethod
    def _report_window(report: dict) -> dict:
        audit = report.get("audit", {})
        start_value = audit.get("data_window_start")
        end_value = audit.get("data_window_end")
        source = str(report.get("_source_path", "<memory>"))
        if not start_value or not end_value:
            raise ValueError(
                "Backtest report has no audit data window: "
                f"{source}"
            )
        try:
            start = pd.Timestamp(start_value)
            end = pd.Timestamp(end_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid backtest report data window: {source}"
            ) from exc
        if start.tzinfo is not None:
            start = start.tz_convert("UTC").tz_localize(None)
        if end.tzinfo is not None:
            end = end.tz_convert("UTC").tz_localize(None)
        if end < start:
            raise ValueError(
                f"Backtest report ends before it starts: {source}"
            )
        return {
            "source": source,
            "start": start,
            "end": end,
            "start_text": str(start),
            "end_text": str(end),
        }

    @staticmethod
    def _out_of_sample_verdict(
        stats: dict,
        *,
        profitable_periods: int,
        required_profitable_periods: int,
        min_trades: int,
        min_profit_factor: float,
    ) -> tuple:
        reasons = []
        trades = int(stats.get("trades", 0) or 0)
        total_pnl = float(stats.get("total_pnl", 0.0) or 0.0)
        profit_factor = float(stats.get("profit_factor", 0.0) or 0.0)
        if trades < min_trades:
            reasons.append(f"trades<{min_trades}")
        if total_pnl <= 0:
            reasons.append("total_pnl<=0")
        if profit_factor < min_profit_factor:
            reasons.append(f"profit_factor<{min_profit_factor:g}")
        if profitable_periods < required_profitable_periods:
            reasons.append(
                f"profitable_periods<{required_profitable_periods}"
            )
        return ("FAIL", reasons) if reasons else ("PASS", [])

    @staticmethod
    def _multi_period_classification(
        *,
        periods_tested: int,
        profitable_periods: int,
        trades: int,
        total_pnl: float,
        profit_factor: float,
        min_trades: int,
        min_profit_factor: float,
        required_periods: int,
        min_profitable_periods: int,
    ) -> tuple:
        reasons = []
        if periods_tested < required_periods:
            reasons.append(f"periods<{required_periods}")
        if trades < min_trades:
            reasons.append(f"trades<{min_trades}")
        if reasons:
            return "HOLD", reasons
        if total_pnl <= 0:
            return "STOP", ["total_pnl<=0"]
        if profit_factor < min_profit_factor:
            reasons.append(f"profit_factor<{min_profit_factor:g}")
        if profitable_periods < min_profitable_periods:
            reasons.append(
                f"profitable_periods<{min_profitable_periods}"
            )
        if reasons:
            return "CONDITIONAL", reasons
        return "ADOPT", []

    @classmethod
    def aggregate_trade_dimension_audits(cls, audits: list) -> dict:
        grouped: Dict[tuple, Dict[str, Dict[str, list]]] = {}
        metadata = next((audit for audit in audits if audit), {})
        for audit in audits:
            for combination in audit.get("combinations", []):
                pair = (
                    str(combination.get("symbol", "") or "UNKNOWN"),
                    str(combination.get("regime", "") or "UNKNOWN").upper(),
                )
                pair_dimensions = grouped.setdefault(pair, {})
                for dimension, categories in combination.get(
                    "dimensions", {}
                ).items():
                    category_rows = pair_dimensions.setdefault(dimension, {})
                    for category, stats in categories.items():
                        category_rows.setdefault(category, []).append(stats)

        combinations = []
        for (symbol, regime), dimensions in sorted(grouped.items()):
            aggregated_dimensions = {}
            for dimension, categories in dimensions.items():
                aggregated_dimensions[dimension] = {
                    category: cls._aggregate_stats_rows(rows)
                    for category, rows in categories.items()
                }
            combinations.append(
                {
                    "symbol": symbol,
                    "regime": regime,
                    "dimensions": aggregated_dimensions,
                }
            )
        return {
            "time_basis": metadata.get("time_basis", "UTC"),
            "session_definitions": metadata.get(
                "session_definitions", {}
            ),
            "score_band_definitions": metadata.get(
                "score_band_definitions", list(_SCORE_BANDS)
            ),
            "periods_loaded": len(audits),
            "combinations": combinations,
        }

    @staticmethod
    def _aggregate_stats_rows(rows: list) -> dict:
        trades = sum(int(row.get("trades", 0) or 0) for row in rows)
        wins = sum(int(row.get("wins", 0) or 0) for row in rows)
        losses = sum(int(row.get("losses", 0) or 0) for row in rows)
        winning_pnl = sum(
            float(row.get("winning_pnl", 0.0) or 0.0)
            for row in rows
        )
        losing_pnl = sum(
            float(row.get("losing_pnl", 0.0) or 0.0)
            for row in rows
        )
        gross_total_pnl = sum(
            float(row.get("gross_total_pnl", 0.0) or 0.0)
            for row in rows
        )
        transaction_cost = sum(
            float(row.get("transaction_cost", 0.0) or 0.0)
            for row in rows
        )
        total_pnl = sum(
            float(row.get("total_pnl", 0.0) or 0.0)
            for row in rows
        )
        profit_factor = (
            winning_pnl / abs(losing_pnl)
            if losing_pnl < 0
            else (99.0 if winning_pnl > 0 else 0.0)
        )
        return {
            "trades": trades,
            "wins": wins,
            "losses": losses,
            "win_rate": round(wins / trades, 3) if trades else 0.0,
            "profit_factor": round(profit_factor, 3),
            "winning_pnl": round(winning_pnl, 2),
            "losing_pnl": round(losing_pnl, 2),
            "gross_total_pnl": round(gross_total_pnl, 2),
            "transaction_cost": round(transaction_cost, 2),
            "total_pnl": round(total_pnl, 2),
            "avg_pnl": round(total_pnl / trades, 2) if trades else 0.0,
            "avg_win": round(winning_pnl / wins, 2) if wins else 0.0,
            "avg_loss": round(losing_pnl / losses, 2) if losses else 0.0,
            "max_trade_loss": round(
                min(
                    (
                        float(row.get("max_trade_loss", 0.0) or 0.0)
                        for row in rows
                    ),
                    default=0.0,
                ),
                2,
            ),
            "max_closed_trade_drawdown": round(
                max(
                    (
                        float(
                            row.get("max_closed_trade_drawdown", 0.0)
                            or 0.0
                        )
                        for row in rows
                    ),
                    default=0.0,
                ),
                2,
            ),
        }

    def _range_audit_summary(self) -> dict:
        trades = [
            trade
            for trade in self.trade_log
            if str(trade.get("regime", "")).upper() == "RANGE"
        ]
        summary = self._trade_stats(trades)
        summary.update(
            {
                "broker_tp_closes": sum(
                    1 for trade in trades if trade.get("reason") == "BROKER_TP"
                ),
                "sl_closes": sum(
                    1 for trade in trades if trade.get("reason") == "SL"
                ),
                "other_closes": sum(
                    1
                    for trade in trades
                    if trade.get("reason") not in {"BROKER_TP", "SL"}
                ),
                "avg_entry_position": self._average_trade_value(
                    trades, "range_position"
                ),
                "avg_edge_score": self._average_trade_value(
                    trades, "range_edge_score"
                ),
                "avg_range_width_atr": self._average_trade_value(
                    trades, "range_width_atr"
                ),
                "avg_planned_rr": self._average_trade_value(
                    trades, "planned_rr"
                ),
                "by_entry_zone": self._range_group_stats(
                    trades, "range_entry_zone"
                ),
                "by_symbol": self._range_group_stats(trades, "symbol"),
            }
        )
        return summary

    @staticmethod
    def _average_trade_value(trades: list, key: str) -> float:
        values = []
        for trade in trades:
            value = trade.get(key)
            if value is None:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(number):
                values.append(number)
        return round(sum(values) / len(values), 3) if values else 0.0

    @staticmethod
    def _close_reason_counts(trades: list) -> dict:
        counts: Dict[str, int] = {}
        for trade in trades:
            reason = str(trade.get("reason", "") or "UNKNOWN").upper()
            counts[reason] = counts.get(reason, 0) + 1
        return {reason: counts[reason] for reason in sorted(counts)}

    @classmethod
    def _group_trade_stats(cls, trades: list, key: str) -> dict:
        grouped: Dict[str, list] = {}
        for trade in trades:
            name = str(trade.get(key, "") or "UNKNOWN")
            grouped.setdefault(name, []).append(trade)
        return {
            name: cls._trade_stats(grouped[name])
            for name in sorted(grouped)
        }

    @classmethod
    def _range_group_stats(cls, trades: list, key: str) -> dict:
        return cls._group_trade_stats(trades, key)

    def _audit_summary(self) -> dict:
        return {
            **self._audit,
            "range_unfavorable_entries_skipped": (
                self.entry_mgr.range_filter_skips
            ),
            "range_disabled_symbol_entries_skipped": (
                self.entry_mgr.range_symbol_filter_skips
            ),
            "regime_disabled_symbol_entries_skipped": (
                self.entry_mgr.regime_symbol_filter_skips
            ),
            "regime_disabled_symbol_entries_skipped_by_pair": dict(
                sorted(
                    self.entry_mgr.regime_symbol_filter_skips_by_pair.items()
                )
            ),
            "symbol_regime_allowlist_skips_by_pair": dict(
                sorted(self._symbol_regime_allowlist_skips_by_pair.items())
            ),
            "diagnostic_entry_filter_skips_by_reason": dict(
                sorted(
                    self._diagnostic_entry_filter_skips_by_reason.items()
                )
            ),
            "transaction_cost_by_symbol": {
                symbol: round(cost, 2)
                for symbol, cost in sorted(
                    self._transaction_cost_by_symbol.items()
                )
            },
            "spread_floor_applied_by_symbol": dict(
                sorted(self._spread_floor_applied_by_symbol.items())
            ),
            "spread_symbol_fallback_by_symbol": dict(
                sorted(self._spread_symbol_fallback_by_symbol.items())
            ),
            "profit_value_per_price_unit_by_symbol": {
                symbol: {
                    "min": round(values["min"], 6),
                    "max": round(values["max"], 6),
                }
                for symbol, values in sorted(
                    self._profit_value_range_by_symbol.items()
                )
            },
            "spread_cost_total": round(
                self._audit["spread_cost_total"], 2
            ),
            "slippage_cost_total": round(
                self._audit["slippage_cost_total"], 2
            ),
            "commission_cost_total": round(
                self._audit["commission_cost_total"], 2
            ),
            "transaction_cost_total": round(
                self._audit["transaction_cost_total"], 2
            ),
            "max_margin_utilization": round(
                self._audit["max_margin_utilization"], 6
            ),
            "max_margin_utilization_pct": round(
                self._audit["max_margin_utilization"] * 100.0, 3
            ),
        }

    def _audit_warnings(self, open_positions_at_end: int) -> list:
        warnings = []
        if open_positions_at_end:
            warnings.append(
                f"{open_positions_at_end} positions remained open until end-of-data"
            )
        if self.forward_test and FORWARD_LOT_MODE != "fixed":
            if self._audit["orders_opened"] and not self._audit["dynamic_lot_orders"]:
                warnings.append("dynamic lot mode did not record dynamic orders")
        if self._audit["orders_opened"] and not self._audit["cycle_reference_sets"]:
            warnings.append("cycle reference was never set")
        if (
            self._profit_value_resolver_configured
            and
            self._audit["orders_opened"]
            and self._audit["fallback_profit_valued_orders"]
        ):
            warnings.append(
                "some orders used fallback profit valuation instead of "
                "MT5 order_calc_profit"
            )
        return warnings
