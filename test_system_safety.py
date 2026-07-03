import unittest
import os
from datetime import datetime, timedelta
from types import SimpleNamespace

import pandas as pd

import data_handler
from anomaly_detection import AnomalyDetector, SystemStateController
from backtester import SimpleBacktester
from config import (
    EXECUTION_MAGIC_NUMBER,
    HMM_LOOKBACK_BARS,
    HMM_RETRAIN_DAYS,
    PERFORMANCE_STOP_MIN_TRADES,
    RETCODE_MARKET_CLOSED,
    RETCODE_NO_CHANGES,
    RETCODE_TOO_MANY_REQUESTS,
)
import entry_manager
from cycle_manager import CycleManager
from entry_manager import EntryManager
from erc_allocator import PositionSizer
from main import TradingSystem, _account_scoped_state_path, _now
import mt5_execution
from mt5_execution import CloseAllResult, MT5Executor
from strategy_engine import StopLossCalculator, StrategyEngine
import system_controller


class TestSystemStateController(unittest.TestCase):
    def test_single_loss_does_not_trigger_performance_stop(self):
        ctrl = SystemStateController()
        ctrl.update(10000.0, [], [])
        ctrl.record_trade_result({"profit": -100.0})

        self.assertEqual(ctrl.update(10000.0, [], []), "NORMAL")

    def test_performance_stop_is_disabled_by_default(self):
        ctrl = SystemStateController()
        ctrl.update(10000.0, [], [])
        for _ in range(PERFORMANCE_STOP_MIN_TRADES):
            ctrl.record_trade_result({"profit": -100.0})

        self.assertEqual(ctrl.update(10000.0, [], []), "NORMAL")

    def test_performance_stop_can_be_enabled_explicitly(self):
        ctrl = SystemStateController(performance_stop_enabled=True)
        ctrl.update(10000.0, [], [])
        for _ in range(PERFORMANCE_STOP_MIN_TRADES):
            ctrl.record_trade_result({"profit": -100.0})

        self.assertEqual(ctrl.update(10000.0, [], []), "STOP")


class TestAnomalyDetector(unittest.TestCase):
    def test_lot_spike_is_reported_once_for_same_trade(self):
        detector = AnomalyDetector()
        for lot in [0.01, 0.01, 0.01, 0.01, 0.10]:
            detector.record_trade({"symbol": "EURUSD", "lot": lot})

        first = detector.check_all(True, {}, {}, [])
        second = detector.check_all(True, {}, {}, [])

        self.assertIn("LOGIC:LOT_SPIKE=0.10", first)
        self.assertNotIn("LOGIC:LOT_SPIKE=0.10", second)


class TestMT5DealReasonLabels(unittest.TestCase):
    def test_expert_deal_reason_is_labeled(self):
        old_mt5 = data_handler.mt5
        try:
            data_handler.mt5 = SimpleNamespace(
                DEAL_REASON_SL=4,
                DEAL_REASON_TP=5,
                DEAL_REASON_CLIENT=0,
                DEAL_REASON_MOBILE=1,
                DEAL_REASON_WEB=2,
                DEAL_REASON_EXPERT=3,
            )

            self.assertEqual(data_handler.DataHandler._deal_reason_label(3), "EXPERT")
        finally:
            data_handler.mt5 = old_mt5


class TestDataHandlerHistoryOffset(unittest.TestCase):
    def test_get_ohlcv_passes_start_position_and_separates_cache_entries(self):
        handler = data_handler.DataHandler(SimpleNamespace())
        calls = []

        def fake_fetch(symbol, timeframe, n_bars, start_pos=0):
            calls.append((symbol, timeframe, n_bars, start_pos))
            return pd.DataFrame(
                {
                    "open": [1.0],
                    "high": [1.0],
                    "low": [1.0],
                    "close": [1.0],
                    "volume": [1.0],
                },
                index=[pd.Timestamp("2026-06-01")],
            )

        handler._fetch_ohlcv = fake_fetch

        handler.get_ohlcv("EURUSD", "M15", 5000, start_pos=0)
        handler.get_ohlcv("EURUSD", "M15", 5000, start_pos=5000)
        handler.get_ohlcv("EURUSD", "M15", 5000, start_pos=5000)

        self.assertEqual(
            calls,
            [
                ("EURUSD", "M15", 5000, 0),
                ("EURUSD", "M15", 5000, 5000),
            ],
        )

    def test_profit_value_uses_mt5_order_calc_profit_account_currency(self):
        old_mt5 = data_handler.mt5
        old_available = data_handler.MT5_AVAILABLE
        calls = []

        class _ProfitMT5:
            ORDER_TYPE_BUY = 0
            ORDER_TYPE_SELL = 1

            @staticmethod
            def symbol_info(symbol):
                return SimpleNamespace(point=0.01, trade_tick_size=0.01)

            @staticmethod
            def symbol_info_tick(symbol):
                return SimpleNamespace(bid=70.0, ask=70.02)

            @staticmethod
            def order_calc_profit(order_type, symbol, volume, opened, closed):
                calls.append((order_type, symbol, volume, opened, closed))
                return abs(closed - opened) * 150000.0

        try:
            data_handler.mt5 = _ProfitMT5()
            data_handler.MT5_AVAILABLE = True
            handler = data_handler.DataHandler(SimpleNamespace())

            value = handler.get_profit_value_per_price_unit("WTI", 70.0)

            self.assertAlmostEqual(value, 150000.0, places=4)
            self.assertEqual(len(calls), 2)
        finally:
            data_handler.mt5 = old_mt5
            data_handler.MT5_AVAILABLE = old_available


class _FakeStrategy:
    def evaluate(self, group, symbol, feat, regime, threshold):
        return "sell", 1.0


class _FakeStopLoss:
    def calculate(self, direction, price, atr, point, **kwargs):
        return price + atr, price - atr


class _FakeSizer:
    def calculate(self, **kwargs):
        return 0.03

    @staticmethod
    def value_per_price_unit(symbol_info):
        return float(symbol_info.get("contract_size", 100000.0) or 100000.0)

    @classmethod
    def estimate_sl_loss(cls, lot, sl_distance, symbol_info):
        return lot * sl_distance * cls.value_per_price_unit(symbol_info)

    @classmethod
    def lot_for_loss_amount(cls, max_loss_amount, sl_distance, symbol_info):
        value = cls.value_per_price_unit(symbol_info)
        if max_loss_amount <= 0 or sl_distance <= 0 or value <= 0:
            return 0.0
        return max_loss_amount / (sl_distance * value)


class _FakeDataHandler:
    def get_symbol_info(self, symbol):
        return {
            "symbol": symbol,
            "point": 0.01,
            "lot_min": 0.01,
            "lot_max": 10.0,
            "lot_step": 0.01,
            "stops_level": 0,
            "freeze_level": 0,
            "margin_per_lot": 1000.0,
        }


class _Adaptive:
    threshold = 0.5


class TestEntryManager(unittest.TestCase):
    def setUp(self):
        self._old_forward_lot_mode = entry_manager.FORWARD_LOT_MODE
        self._old_forward_range_max_lot = entry_manager.FORWARD_RANGE_MAX_LOT
        self._old_forward_high_vol_lot_factor = entry_manager.FORWARD_HIGH_VOL_LOT_FACTOR
        self._old_forward_high_vol_max_lot = entry_manager.FORWARD_HIGH_VOL_MAX_LOT
        self._old_forward_lot_safety_max = entry_manager.FORWARD_LOT_SAFETY_MAX
        self._old_forward_margin_utilization = entry_manager.FORWARD_MARGIN_UTILIZATION
        self._old_range_filter_enabled = (
            entry_manager.RANGE_UNFAVORABLE_ENTRY_FILTER_ENABLED
        )
        self._old_range_min_edge_score = entry_manager.RANGE_MIN_EDGE_SCORE
        self._old_range_disabled_symbols = entry_manager.RANGE_DISABLED_SYMBOLS
        self._old_regime_disabled_symbols = (
            entry_manager.REGIME_DISABLED_SYMBOLS
        )

    def tearDown(self):
        entry_manager.FORWARD_LOT_MODE = self._old_forward_lot_mode
        entry_manager.FORWARD_RANGE_MAX_LOT = self._old_forward_range_max_lot
        entry_manager.FORWARD_HIGH_VOL_LOT_FACTOR = self._old_forward_high_vol_lot_factor
        entry_manager.FORWARD_HIGH_VOL_MAX_LOT = self._old_forward_high_vol_max_lot
        entry_manager.FORWARD_LOT_SAFETY_MAX = self._old_forward_lot_safety_max
        entry_manager.FORWARD_MARGIN_UTILIZATION = self._old_forward_margin_utilization
        entry_manager.RANGE_UNFAVORABLE_ENTRY_FILTER_ENABLED = (
            self._old_range_filter_enabled
        )
        entry_manager.RANGE_MIN_EDGE_SCORE = self._old_range_min_edge_score
        entry_manager.RANGE_DISABLED_SYMBOLS = self._old_range_disabled_symbols
        entry_manager.REGIME_DISABLED_SYMBOLS = (
            self._old_regime_disabled_symbols
        )

    def test_lot_is_normalized_after_group_multiplier(self):
        manager = EntryManager(
            _FakeStrategy(), _FakeStopLoss(), _FakeSizer(), _FakeDataHandler()
        )

        result = manager.select_best_entry(
            "Group5",
            {"WTI": {"close": 90.0, "atr_raw": 1.0}},
            {"WTI": "TREND"},
            {"equity": 10000.0},
            {"WTI": 0.05},
            "NORMAL",
            _Adaptive(),
            False,
        )

        self.assertIsNotNone(result)
        self.assertEqual(result[2], 0.02)

    def test_forward_fixed_mode_keeps_minimum_test_lot(self):
        entry_manager.FORWARD_LOT_MODE = "fixed"
        manager = EntryManager(
            _FakeStrategy(), _FakeStopLoss(), _FakeSizer(), _FakeDataHandler()
        )

        result = manager.select_best_entry(
            "Group4",
            {"EURUSD": {"close": 1.10, "atr_raw": 0.01}},
            {"EURUSD": "TREND"},
            {"equity": 10000.0},
            {"EURUSD": 0.05},
            "NORMAL",
            _Adaptive(),
            True,
        )

        self.assertIsNotNone(result)
        self.assertEqual(result[2], 0.01)

    def test_forward_dynamic_mode_uses_calculated_lot(self):
        entry_manager.FORWARD_LOT_MODE = "dynamic"
        manager = EntryManager(
            _FakeStrategy(), _FakeStopLoss(), _FakeSizer(), _FakeDataHandler()
        )

        result = manager.select_best_entry(
            "Group4",
            {"EURUSD": {"close": 1.10, "atr_raw": 0.01}},
            {"EURUSD": "TREND"},
            {
                "equity": 10000.0,
                "cycle_reference_equity": 10000.0,
                "open_positions_risk": 0.0,
            },
            {"EURUSD": 0.05},
            "NORMAL",
            _Adaptive(),
            True,
        )

        self.assertIsNotNone(result)
        self.assertEqual(result[2], 0.05)

    def test_forward_dynamic_mode_caps_by_cycle_remaining_risk(self):
        entry_manager.FORWARD_LOT_MODE = "dynamic"
        manager = EntryManager(
            _FakeStrategy(), _FakeStopLoss(), _FakeSizer(), _FakeDataHandler()
        )

        result = manager.select_best_entry(
            "Group4",
            {"EURUSD": {"close": 1.10, "atr_raw": 0.01}},
            {"EURUSD": "TREND"},
            {
                "equity": 10000.0,
                "cycle_reference_equity": 10000.0,
                "open_positions_risk": 280.0,
            },
            {"EURUSD": 0.05},
            "NORMAL",
            _Adaptive(),
            True,
        )

        self.assertIsNotNone(result)
        self.assertEqual(result[2], 0.02)

    def test_forward_dynamic_mode_skips_when_min_lot_exceeds_risk_cap(self):
        entry_manager.FORWARD_LOT_MODE = "dynamic"
        manager = EntryManager(
            _FakeStrategy(), _FakeStopLoss(), _FakeSizer(), _FakeDataHandler()
        )

        result = manager.select_best_entry(
            "Group4",
            {"EURUSD": {"close": 1.10, "atr_raw": 0.01}},
            {"EURUSD": "TREND"},
            {
                "equity": 10000.0,
                "cycle_reference_equity": 10000.0,
                "open_positions_risk": 299.0,
            },
            {"EURUSD": 0.05},
            "NORMAL",
            _Adaptive(),
            True,
        )

        self.assertIsNone(result)

    def test_forward_dynamic_mode_caps_by_margin_budget(self):
        entry_manager.FORWARD_LOT_MODE = "dynamic"
        entry_manager.FORWARD_LOT_SAFETY_MAX = 3.0
        entry_manager.FORWARD_MARGIN_UTILIZATION = 0.40
        manager = EntryManager(
            _FakeStrategy(), _FakeStopLoss(), _FakeSizer(), _FakeDataHandler()
        )

        result = manager.select_best_entry(
            "Group4",
            {"EURUSD": {"close": 1.10, "atr_raw": 0.01}},
            {"EURUSD": "TREND"},
            {
                "equity": 100000.0,
                "cycle_reference_equity": 100000.0,
                "open_positions_risk": 0.0,
                "margin": 39700.0,
                "free_margin": 60300.0,
            },
            {"EURUSD": 0.05},
            "NORMAL",
            _Adaptive(),
            True,
        )

        self.assertIsNotNone(result)
        self.assertEqual(result[2], 0.30)

    def test_forward_dynamic_mode_caps_range_lot(self):
        entry_manager.FORWARD_LOT_MODE = "dynamic"
        entry_manager.FORWARD_LOT_SAFETY_MAX = 3.0
        entry_manager.FORWARD_RANGE_MAX_LOT = 0.05
        manager = EntryManager(
            _FakeStrategy(), _FakeStopLoss(), _FakeSizer(), _FakeDataHandler()
        )

        result = manager.select_best_entry(
            "Group4",
            {"EURUSD": {"close": 1.10, "atr_raw": 0.01}},
            {"EURUSD": "RANGE"},
            {
                "equity": 100000.0,
                "cycle_reference_equity": 100000.0,
                "open_positions_risk": 0.0,
                "margin": 0.0,
                "free_margin": 100000.0,
            },
            {"EURUSD": 0.05},
            "NORMAL",
            _Adaptive(),
            True,
        )

        self.assertIsNotNone(result)
        self.assertEqual(result[2], 0.05)

    def test_forward_dynamic_mode_caps_high_vol_lot(self):
        entry_manager.FORWARD_LOT_MODE = "dynamic"
        entry_manager.FORWARD_LOT_SAFETY_MAX = 3.0
        entry_manager.FORWARD_HIGH_VOL_LOT_FACTOR = 0.50
        entry_manager.FORWARD_HIGH_VOL_MAX_LOT = 0.30
        manager = EntryManager(
            _FakeStrategy(), _FakeStopLoss(), _FakeSizer(), _FakeDataHandler()
        )

        result = manager.select_best_entry(
            "Group4",
            {"EURUSD": {"close": 1.10, "atr_raw": 0.01}},
            {"EURUSD": "HIGH_VOL"},
            {
                "equity": 200000.0,
                "cycle_reference_equity": 200000.0,
                "open_positions_risk": 0.0,
                "margin": 0.0,
                "free_margin": 200000.0,
            },
            {"EURUSD": 0.05},
            "NORMAL",
            _Adaptive(),
            True,
        )

        self.assertIsNotNone(result)
        self.assertEqual(result[2], 0.30)

    def test_min_stop_points_uses_larger_broker_constraint_plus_buffer(self):
        value = EntryManager._min_stop_points(
            {"stops_level": 10, "freeze_level": 20}
        )

        self.assertEqual(value, 22)

    def test_range_entry_metrics_identify_favorable_buy_edge(self):
        metrics = EntryManager.range_entry_metrics(
            "buy",
            {"range_position": 0.10, "range_width_atr": 4.0},
            entry_price=100.0,
            sl=98.0,
            tp=103.0,
        )

        self.assertAlmostEqual(metrics["range_edge_score"], 0.90)
        self.assertEqual(metrics["range_entry_zone"], "FAVORABLE_EDGE")
        self.assertAlmostEqual(metrics["planned_rr"], 1.5)

    def test_range_entry_metrics_identify_unfavorable_sell_edge(self):
        metrics = EntryManager.range_entry_metrics(
            "sell",
            {"range_position": 0.10},
            entry_price=100.0,
            sl=102.0,
            tp=97.0,
        )

        self.assertAlmostEqual(metrics["range_edge_score"], 0.10)
        self.assertEqual(metrics["range_entry_zone"], "UNFAVORABLE_EDGE")

    def test_range_filter_rejects_edge_score_below_one_third(self):
        entry_manager.RANGE_UNFAVORABLE_ENTRY_FILTER_ENABLED = True
        entry_manager.RANGE_MIN_EDGE_SCORE = 1.0 / 3.0
        manager = EntryManager(
            _FakeStrategy(), _FakeStopLoss(), _FakeSizer(), _FakeDataHandler()
        )

        result = manager.select_best_entry(
            "Group4",
            {
                "EURUSD": {
                    "close": 1.10,
                    "atr_raw": 0.01,
                    "range_position": 0.20,
                }
            },
            {"EURUSD": "RANGE"},
            {"equity": 10000.0},
            {"EURUSD": 0.05},
            "NORMAL",
            _Adaptive(),
            False,
        )

        self.assertIsNone(result)
        self.assertEqual(manager.range_filter_skips, 1)

    def test_range_filter_allows_edge_score_exactly_one_third(self):
        entry_manager.RANGE_UNFAVORABLE_ENTRY_FILTER_ENABLED = True
        entry_manager.RANGE_MIN_EDGE_SCORE = 1.0 / 3.0
        manager = EntryManager(
            _FakeStrategy(), _FakeStopLoss(), _FakeSizer(), _FakeDataHandler()
        )

        result = manager.select_best_entry(
            "Group4",
            {
                "EURUSD": {
                    "close": 1.10,
                    "atr_raw": 0.01,
                    "range_position": 1.0 / 3.0,
                }
            },
            {"EURUSD": "RANGE"},
            {"equity": 10000.0},
            {"EURUSD": 0.05},
            "NORMAL",
            _Adaptive(),
            False,
        )

        self.assertIsNotNone(result)
        self.assertEqual(manager.range_filter_skips, 0)

    def test_range_filter_can_be_disabled(self):
        entry_manager.RANGE_UNFAVORABLE_ENTRY_FILTER_ENABLED = False
        manager = EntryManager(
            _FakeStrategy(), _FakeStopLoss(), _FakeSizer(), _FakeDataHandler()
        )

        result = manager.select_best_entry(
            "Group4",
            {
                "EURUSD": {
                    "close": 1.10,
                    "atr_raw": 0.01,
                    "range_position": 0.10,
                }
            },
            {"EURUSD": "RANGE"},
            {"equity": 10000.0},
            {"EURUSD": 0.05},
            "NORMAL",
            _Adaptive(),
            False,
        )

        self.assertIsNotNone(result)

    def test_disabled_range_symbol_is_skipped_and_group_uses_next_symbol(self):
        entry_manager.RANGE_DISABLED_SYMBOLS = ("#Germany40",)
        manager = EntryManager(
            _FakeStrategy(), _FakeStopLoss(), _FakeSizer(), _FakeDataHandler()
        )
        features = {
            "#Germany40": {
                "close": 24000.0,
                "atr_raw": 100.0,
                "range_position": 0.90,
            },
            "#UK100": {
                "close": 10000.0,
                "atr_raw": 50.0,
                "range_position": 0.90,
            },
        }

        result = manager.select_best_entry(
            "Group2",
            features,
            {"#Germany40": "RANGE", "#UK100": "RANGE"},
            {"equity": 10000.0},
            {"#Germany40": 0.05, "#UK100": 0.05},
            "NORMAL",
            _Adaptive(),
            False,
        )

        self.assertIsNotNone(result)
        self.assertEqual(result[0], "#UK100")
        self.assertEqual(manager.range_symbol_filter_skips, 1)

    def test_disabled_range_symbol_still_allows_trend_entry(self):
        entry_manager.RANGE_DISABLED_SYMBOLS = ("#Germany40",)
        manager = EntryManager(
            _FakeStrategy(), _FakeStopLoss(), _FakeSizer(), _FakeDataHandler()
        )

        result = manager.select_best_entry(
            "Group2",
            {"#Germany40": {"close": 24000.0, "atr_raw": 100.0}},
            {"#Germany40": "TREND"},
            {"equity": 10000.0},
            {"#Germany40": 0.05},
            "NORMAL",
            _Adaptive(),
            False,
        )

        self.assertIsNotNone(result)
        self.assertEqual(result[0], "#Germany40")
        self.assertEqual(manager.range_symbol_filter_skips, 0)

    def test_regime_disabled_symbol_uses_next_group_symbol(self):
        entry_manager.REGIME_DISABLED_SYMBOLS = {
            "TREND": ("#UK100",),
        }
        manager = EntryManager(
            _FakeStrategy(), _FakeStopLoss(), _FakeSizer(), _FakeDataHandler()
        )
        features = {
            "#Germany40": {"close": 24000.0, "atr_raw": 100.0},
            "#UK100": {"close": 10000.0, "atr_raw": 50.0},
        }

        result = manager.select_best_entry(
            "Group2",
            features,
            {"#Germany40": "TREND", "#UK100": "TREND"},
            {"equity": 10000.0},
            {"#Germany40": 0.05, "#UK100": 0.05},
            "NORMAL",
            _Adaptive(),
            False,
        )

        self.assertIsNotNone(result)
        self.assertEqual(result[0], "#Germany40")
        self.assertEqual(manager.regime_symbol_filter_skips, 1)
        self.assertEqual(
            manager.regime_symbol_filter_skips_by_pair,
            {"TREND:#UK100": 1},
        )

    def test_regime_disabled_symbol_is_allowed_in_other_regime(self):
        entry_manager.REGIME_DISABLED_SYMBOLS = {
            "TREND": ("#UK100",),
        }
        manager = EntryManager(
            _FakeStrategy(), _FakeStopLoss(), _FakeSizer(), _FakeDataHandler()
        )

        result = manager.select_best_entry(
            "Group2",
            {
                "#UK100": {
                    "close": 10000.0,
                    "atr_raw": 50.0,
                    "range_position": 0.90,
                }
            },
            {"#UK100": "RANGE"},
            {"equity": 10000.0},
            {"#UK100": 0.05},
            "NORMAL",
            _Adaptive(),
            False,
        )

        self.assertIsNotNone(result)
        self.assertEqual(result[0], "#UK100")
        self.assertEqual(manager.regime_symbol_filter_skips, 0)

    def test_unrestricted_mode_bypasses_all_regime_entry_filters(self):
        class _UnrestrictedStrategy:
            def evaluate(self, *args, **kwargs):
                self.ignore_regime_restrictions = kwargs.get(
                    "ignore_regime_restrictions",
                    False,
                )
                return "sell", 1.0

        entry_manager.REGIME_DISABLED_SYMBOLS = {
            "RANGE": ("#Germany40",),
        }
        entry_manager.RANGE_DISABLED_SYMBOLS = ("#Germany40",)
        entry_manager.RANGE_UNFAVORABLE_ENTRY_FILTER_ENABLED = True
        strategy = _UnrestrictedStrategy()
        manager = EntryManager(
            strategy, _FakeStopLoss(), _FakeSizer(), _FakeDataHandler()
        )

        result = manager.select_best_entry(
            "Group2",
            {
                "#Germany40": {
                    "close": 24000.0,
                    "atr_raw": 100.0,
                    "range_position": 0.10,
                }
            },
            {"#Germany40": "RANGE"},
            {"equity": 10000.0},
            {"#Germany40": 0.05},
            "NORMAL",
            _Adaptive(),
            False,
            candidate_symbols=("#Germany40",),
            ignore_entry_filters=True,
            ignore_regime_restrictions=True,
        )

        self.assertIsNotNone(result)
        self.assertEqual(result[0], "#Germany40")
        self.assertTrue(strategy.ignore_regime_restrictions)
        self.assertEqual(manager.regime_symbol_filter_skips, 0)
        self.assertEqual(manager.range_symbol_filter_skips, 0)
        self.assertEqual(manager.range_filter_skips, 0)


class TestStrategyRegimeRestrictions(unittest.TestCase):
    def setUp(self):
        self.engine = StrategyEngine()
        self.features = {
            "atr": 0.02,
            "ma_slope": 0.02,
            "ma_slope_raw": 0.02,
            "adx": 2.0,
            "autocorr_lag1": 0.2,
            "z_score": 1.0,
            "z_score_raw": 1.0,
        }

    def test_metals_range_entry_requires_unrestricted_mode(self):
        restricted = self.engine.evaluate(
            "Group3", "GOLD", self.features, "RANGE", 0.5
        )
        unrestricted = self.engine.evaluate(
            "Group3",
            "GOLD",
            self.features,
            "RANGE",
            0.5,
            ignore_regime_restrictions=True,
        )

        self.assertIsNone(restricted)
        self.assertIsNotNone(unrestricted)

    def test_fx_high_vol_entry_requires_unrestricted_mode(self):
        restricted = self.engine.evaluate(
            "Group4", "EURUSD", self.features, "HIGH_VOL", 0.5
        )
        unrestricted = self.engine.evaluate(
            "Group4",
            "EURUSD",
            self.features,
            "HIGH_VOL",
            0.5,
            ignore_regime_restrictions=True,
        )

        self.assertIsNone(restricted)
        self.assertIsNotNone(unrestricted)

    def test_fx_trend_following_uses_closed_h1_slope_direction(self):
        normal = self.engine.evaluate(
            "Group4",
            "EURUSD",
            self.features,
            "TREND",
            0.0,
            ignore_regime_restrictions=True,
        )
        rising = self.engine.evaluate(
            "Group4",
            "EURUSD",
            dict(self.features, h1_ma_slope_raw=0.001),
            "TREND",
            0.0,
            ignore_regime_restrictions=True,
            fx_trend_following=True,
        )
        falling = self.engine.evaluate(
            "Group4",
            "EURUSD",
            dict(self.features, h1_ma_slope_raw=-0.001),
            "TREND",
            0.0,
            ignore_regime_restrictions=True,
            fx_trend_following=True,
        )

        self.assertEqual(normal[0], "sell")
        self.assertEqual(rising[0], "buy")
        self.assertEqual(falling[0], "sell")

    def test_fx_trend_following_requires_available_h1_slope(self):
        result = self.engine.evaluate(
            "Group4",
            "EURUSD",
            self.features,
            "TREND",
            0.0,
            ignore_regime_restrictions=True,
            fx_trend_following=True,
        )

        self.assertIsNone(result)


class TestCycleManager(unittest.TestCase):
    def test_cycle_levels_and_boundaries(self):
        manager = CycleManager()
        manager.sync_reference(10000.0, 0)

        self.assertEqual(manager.levels.reference_equity, 10000.0)
        self.assertEqual(manager.levels.target_equity, 10300.0)
        self.assertEqual(manager.levels.stop_loss_equity, 9000.0)
        self.assertFalse(manager.target_reached(10300.0))
        self.assertTrue(manager.target_reached(10300.01))
        self.assertTrue(manager.stop_reached(9000.0))
        self.assertFalse(manager.levels.trailing_active)

    def test_cycle_reference_refreshes_after_flat(self):
        manager = CycleManager()
        manager.sync_reference(10000.0, 0)
        manager.sync_reference(10050.0, 1)
        manager.sync_reference(10020.0, 0)

        self.assertEqual(manager.reference_equity, 10020.0)
        self.assertEqual(manager.stop_reference_equity, 10020.0)

    def test_stop_reference_does_not_decline_after_losing_cycle(self):
        manager = CycleManager()
        manager.sync_reference(10000.0, 0)
        manager.sync_reference(9500.0, 1)
        manager.sync_reference(9200.0, 0)

        self.assertEqual(manager.reference_equity, 9200.0)
        self.assertEqual(manager.stop_reference_equity, 10000.0)
        self.assertEqual(manager.levels.stop_loss_equity, 9000.0)
        self.assertTrue(manager.stop_reached(9000.0))

    def test_stop_reference_ratchets_up_after_profitable_cycle(self):
        manager = CycleManager()
        manager.sync_reference(10000.0, 0)
        manager.sync_reference(10500.0, 1)
        manager.sync_reference(11000.0, 0)

        self.assertEqual(manager.reference_equity, 11000.0)
        self.assertEqual(manager.stop_reference_equity, 11000.0)
        self.assertEqual(manager.levels.stop_loss_equity, 9900.0)

    def test_cycle_reference_persists_across_restart(self):
        state_path = os.path.abspath("cycle_state_test.json")
        if os.path.exists(state_path):
            os.remove(state_path)
        try:
            manager = CycleManager(state_path=state_path)
            manager.sync_reference(10000.0, 0)
            manager.sync_reference(10050.0, 1)

            restored = CycleManager(state_path=state_path)

            self.assertEqual(restored.reference_equity, 10000.0)
            self.assertEqual(restored.stop_reference_equity, 10000.0)
            self.assertTrue(restored._had_positions)

            restored.mark_cycle_closed()
            self.assertTrue(os.path.exists(state_path))

            closed = CycleManager(state_path=state_path)
            self.assertIsNone(closed.reference_equity)
            self.assertEqual(closed.stop_reference_equity, 10000.0)
        finally:
            if os.path.exists(state_path):
                os.remove(state_path)

    def test_cycle_trailing_stop_activates_after_peak_gain(self):
        manager = CycleManager(
            trailing_stop_enabled=True,
            trailing_activation_pct=0.02,
            trailing_drawdown_pct=0.015,
        )
        manager.sync_reference(10000.0, 0)
        manager.sync_reference(10200.0, 1)

        self.assertTrue(manager.levels.trailing_active)
        self.assertEqual(manager.levels.peak_equity, 10200.0)
        self.assertAlmostEqual(manager.levels.trailing_stop_equity, 10047.0)
        self.assertFalse(manager.trailing_stop_reached(10047.01))
        self.assertTrue(manager.trailing_stop_reached(10047.0))

    def test_early_stealth_profit_share_caps_cycle_target_share(self):
        manager = CycleManager(
            early_stealth_tp_enabled=True,
            early_stealth_tp_equity_pct=0.005,
        )
        manager.sync_reference(10000.0, 0)

        self.assertEqual(manager.stealth_profit_share(9900.0, 1), 50.0)
        self.assertEqual(manager.stealth_profit_share(10280.0, 1), 20.0)

    def test_early_stealth_profit_share_can_be_disabled(self):
        manager = CycleManager(early_stealth_tp_enabled=False)
        manager.sync_reference(10000.0, 0)

        self.assertEqual(manager.stealth_profit_share(9900.0, 1), 400.0)

    def test_cycle_trailing_peak_persists_across_restart(self):
        state_path = os.path.abspath("cycle_state_trailing_test.json")
        if os.path.exists(state_path):
            os.remove(state_path)
        try:
            manager = CycleManager(state_path=state_path)
            manager.sync_reference(10000.0, 0)
            manager.sync_reference(10250.0, 1)

            restored = CycleManager(state_path=state_path)

            self.assertEqual(restored.reference_equity, 10000.0)
            self.assertEqual(restored.levels.peak_equity, 10250.0)
            self.assertTrue(restored.levels.trailing_active)

            restored.mark_cycle_closed()
            self.assertTrue(os.path.exists(state_path))
        finally:
            if os.path.exists(state_path):
                os.remove(state_path)

    def test_account_scoped_state_paths_are_isolated(self):
        base_path = os.path.join("logs", "cycle_state.json")

        first = _account_scoped_state_path(base_path, 111)
        second = _account_scoped_state_path(base_path, 222)

        self.assertEqual(first, os.path.join("logs", "cycle_state_111.json"))
        self.assertEqual(second, os.path.join("logs", "cycle_state_222.json"))
        self.assertNotEqual(first, second)


class TestPositionSizerCurrencyConversion(unittest.TestCase):
    def test_explicit_account_currency_profit_value_takes_priority(self):
        symbol_info = {
            "profit_value_per_price_unit": 2500.0,
            "tick_size": 0.01,
            "tick_value": 10.0,
            "profit_to_account_rate": 150.0,
        }

        value = PositionSizer.value_per_price_unit(symbol_info)

        self.assertEqual(value, 2500.0)

    def test_estimated_sl_loss_uses_profit_to_account_rate(self):
        symbol_info = {
            "tick_size": 0.01,
            "tick_value": 10.0,
            "profit_to_account_rate": 150.0,
        }

        loss = PositionSizer.estimate_sl_loss(
            lot=0.03,
            sl_distance=0.8,
            symbol_info=symbol_info,
        )

        self.assertEqual(loss, 3600.0)

    def test_lot_for_loss_amount_uses_profit_to_account_rate(self):
        symbol_info = {
            "tick_size": 0.01,
            "tick_value": 10.0,
            "profit_to_account_rate": 150.0,
        }

        lot = PositionSizer.lot_for_loss_amount(
            max_loss_amount=3600.0,
            sl_distance=0.8,
            symbol_info=symbol_info,
        )

        self.assertAlmostEqual(lot, 0.03)


class _FakeMT5:
    def __init__(self):
        self.positions = [
            SimpleNamespace(
                ticket=1, symbol="EURUSD", magic=EXECUTION_MAGIC_NUMBER,
                sl=1.1, tp=1.2, price_open=1.15,
            ),
            SimpleNamespace(
                ticket=2, symbol="USDJPY", magic=999,
                sl=150.0, tp=160.0, price_open=155.0,
            ),
        ]
        self.last_request = None
        self.next_result = SimpleNamespace(
            retcode=self.TRADE_RETCODE_DONE,
            comment="done",
            order=1,
            deal=1,
            price=1.10,
        )
        self.symbol_info_result = SimpleNamespace(
            point=0.01,
            digits=2,
            visible=True,
            trade_mode=1,
            trade_stops_level=0,
            trade_freeze_level=0,
        )

    def positions_get(self, ticket=None, symbol=None):
        if ticket is not None:
            return [p for p in self.positions if p.ticket == ticket]
        if symbol is not None:
            return [p for p in self.positions if p.symbol == symbol]
        return self.positions

    def symbol_info_tick(self, symbol):
        return SimpleNamespace(bid=1.00, ask=1.10)

    def symbol_info(self, symbol):
        return self.symbol_info_result

    def symbol_select(self, symbol, visible):
        return True

    def order_send(self, request):
        self.last_request = request
        return self.next_result

    def last_error(self):
        return (0, "")

    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    TRADE_ACTION_DEAL = 1
    TRADE_ACTION_SLTP = 6
    ORDER_TIME_GTC = 0
    ORDER_FILLING_IOC = 1
    TRADE_RETCODE_DONE = 10009
    TRADE_RETCODE_REQUOTE = 10004
    TRADE_RETCODE_PRICE_CHANGED = 10020
    TRADE_RETCODE_PRICE_OFF = 10021
    TRADE_RETCODE_TIMEOUT = 10012


class _FakeInitMT5:
    def __init__(self):
        self.initialize_args = None
        self.login_args = None

    def initialize(self, *args, **kwargs):
        self.initialize_args = (args, kwargs)
        return True

    def login(self, login, password="", server=""):
        self.login_args = (login, password, server)
        return True

    def account_info(self):
        return SimpleNamespace(login=123, balance=10000.0)

    def shutdown(self):
        return True

    def terminal_info(self):
        return SimpleNamespace()


class _RecordingAnomaly:
    def __init__(self):
        self.failures = []

    def record_order_failure(self, reason):
        self.failures.append(reason)


class _RecordingExecutor(MT5Executor):
    def __init__(self):
        super().__init__()
        self.closed = []

    def close_position(self, ticket):
        self.closed.append(ticket)
        return True


class TestMT5ExecutorSafety(unittest.TestCase):
    def test_close_all_positions_defaults_to_managed_magic_only(self):
        old_available = mt5_execution.MT5_AVAILABLE
        old_mt5 = mt5_execution.mt5
        try:
            mt5_execution.MT5_AVAILABLE = True
            mt5_execution.mt5 = _FakeMT5()
            executor = _RecordingExecutor()

            result = executor.close_all_positions()
            closed, failed = result

            self.assertEqual(closed, 1)
            self.assertEqual(failed, [])
            self.assertEqual(result.closed_tickets, [1])
            self.assertEqual(executor.closed, [1])
        finally:
            mt5_execution.MT5_AVAILABLE = old_available
            mt5_execution.mt5 = old_mt5

    def test_market_closed_close_is_deferred_without_internal_sleep(self):
        old_available = mt5_execution.MT5_AVAILABLE
        old_mt5 = mt5_execution.mt5
        old_sleep = mt5_execution.time.sleep
        fake_mt5 = _FakeMT5()
        fake_mt5.positions = [
            SimpleNamespace(
                ticket=1,
                symbol="#UK100",
                magic=EXECUTION_MAGIC_NUMBER,
                type=0,
                volume=0.05,
            )
        ]
        fake_mt5.next_result = SimpleNamespace(
            retcode=RETCODE_MARKET_CLOSED,
            comment="Market closed",
        )
        sleep_calls = []
        try:
            mt5_execution.MT5_AVAILABLE = True
            mt5_execution.mt5 = fake_mt5
            mt5_execution.time.sleep = sleep_calls.append
            executor = MT5Executor()

            self.assertFalse(executor.close_position(1))

            self.assertEqual(sleep_calls, [])
            self.assertEqual(
                executor.close_errors_by_ticket[1]["retcode"],
                RETCODE_MARKET_CLOSED,
            )
        finally:
            mt5_execution.MT5_AVAILABLE = old_available
            mt5_execution.mt5 = old_mt5
            mt5_execution.time.sleep = old_sleep

    def test_modify_sl_tp_includes_symbol(self):
        old_available = mt5_execution.MT5_AVAILABLE
        old_mt5 = mt5_execution.mt5
        fake_mt5 = _FakeMT5()
        try:
            mt5_execution.MT5_AVAILABLE = True
            mt5_execution.mt5 = fake_mt5
            executor = MT5Executor()

            self.assertTrue(executor.modify_sl_tp(1, 1.05, 1.25))

            self.assertEqual(fake_mt5.last_request["symbol"], "EURUSD")
            self.assertEqual(fake_mt5.last_request["position"], 1)
            self.assertEqual(fake_mt5.last_request["magic"], EXECUTION_MAGIC_NUMBER)
        finally:
            mt5_execution.MT5_AVAILABLE = old_available
            mt5_execution.mt5 = old_mt5

    def test_modify_sl_tp_no_changes_is_success(self):
        old_available = mt5_execution.MT5_AVAILABLE
        old_mt5 = mt5_execution.mt5
        fake_mt5 = _FakeMT5()
        fake_mt5.next_result = SimpleNamespace(
            retcode=RETCODE_NO_CHANGES,
            comment="No changes",
        )
        try:
            mt5_execution.MT5_AVAILABLE = True
            mt5_execution.mt5 = fake_mt5
            executor = MT5Executor()

            self.assertTrue(executor.modify_sl_tp(1, 1.1, 1.2))
        finally:
            mt5_execution.MT5_AVAILABLE = old_available
            mt5_execution.mt5 = old_mt5

    def test_too_many_requests_sets_last_order_error_without_anomaly_failure(self):
        old_available = mt5_execution.MT5_AVAILABLE
        old_mt5 = mt5_execution.mt5
        fake_mt5 = _FakeMT5()
        fake_mt5.next_result = SimpleNamespace(
            retcode=RETCODE_TOO_MANY_REQUESTS,
            comment="Too many trade requests",
        )
        anomaly = _RecordingAnomaly()
        try:
            mt5_execution.MT5_AVAILABLE = True
            mt5_execution.mt5 = fake_mt5
            executor = MT5Executor(anomaly)

            ticket = executor.open_position("EURUSD", "buy", 0.01, 0.95, 1.20)

            self.assertIsNone(ticket)
            self.assertEqual(
                executor.last_order_error["retcode"], RETCODE_TOO_MANY_REQUESTS
            )
            self.assertEqual(anomaly.failures, [])
        finally:
            mt5_execution.MT5_AVAILABLE = old_available
            mt5_execution.mt5 = old_mt5

    def test_open_position_adjusts_stops_to_live_broker_minimum(self):
        old_available = mt5_execution.MT5_AVAILABLE
        old_mt5 = mt5_execution.mt5
        fake_mt5 = _FakeMT5()
        fake_mt5.symbol_info_result.trade_stops_level = 5
        try:
            mt5_execution.MT5_AVAILABLE = True
            mt5_execution.mt5 = fake_mt5
            executor = MT5Executor()

            ticket = executor.open_position("EURUSD", "buy", 0.01, 1.09, 1.11)

            self.assertEqual(ticket, 1)
            self.assertEqual(fake_mt5.last_request["sl"], 1.03)
            self.assertEqual(fake_mt5.last_request["tp"], 1.17)
        finally:
            mt5_execution.MT5_AVAILABLE = old_available
            mt5_execution.mt5 = old_mt5

    def test_open_position_keeps_zero_tp_for_stealth_mode(self):
        old_available = mt5_execution.MT5_AVAILABLE
        old_mt5 = mt5_execution.mt5
        fake_mt5 = _FakeMT5()
        fake_mt5.symbol_info_result.trade_stops_level = 5
        try:
            mt5_execution.MT5_AVAILABLE = True
            mt5_execution.mt5 = fake_mt5
            executor = MT5Executor()

            ticket = executor.open_position("EURUSD", "buy", 0.01, 1.09, 0.0)

            self.assertEqual(ticket, 1)
            self.assertEqual(fake_mt5.last_request["sl"], 1.03)
            self.assertEqual(fake_mt5.last_request["tp"], 0.0)
        finally:
            mt5_execution.MT5_AVAILABLE = old_available
            mt5_execution.mt5 = old_mt5


class TestSystemControllerStandby(unittest.TestCase):
    def test_signal_handler_records_shutdown_signal(self):
        controller = system_controller.SystemController.__new__(
            system_controller.SystemController
        )
        controller._running = True
        controller._shutdown_signal = None

        controller._handle_shutdown(2, None)

        self.assertFalse(controller.running)
        self.assertEqual(controller.shutdown_signal, 2)

    def test_market_closed_ticket_uses_long_retry_and_close_callback(self):
        old_sleep = system_controller.time.sleep
        sleep_calls = []
        closed_callbacks = []

        class _StandbyExecutor:
            def __init__(self):
                self.close_errors_by_ticket = {
                    1: {"retcode": RETCODE_MARKET_CLOSED}
                }

            def close_position(self, ticket):
                self.close_errors_by_ticket.pop(ticket, None)
                return True

        controller = system_controller.SystemController.__new__(
            system_controller.SystemController
        )
        controller._running = True
        connection = SimpleNamespace(is_connected=lambda: True)
        try:
            system_controller.time.sleep = sleep_calls.append
            controller.standby_until_manual_reset(
                [1],
                _StandbyExecutor(),
                connection,
                on_closed=closed_callbacks.append,
            )

            self.assertEqual(
                sleep_calls,
                [system_controller.STANDBY_MARKET_CLOSED_RETRY_SEC],
            )
            self.assertEqual(closed_callbacks, [1])
            self.assertFalse(controller.running)
        finally:
            system_controller.time.sleep = old_sleep


class TestTradingSystemShutdown(unittest.TestCase):
    @staticmethod
    def _managed_position():
        return {
            "ticket": 101,
            "symbol": "EURUSD",
            "type": "sell",
            "volume": 0.10,
            "profit": 123.0,
            "sl": 1.10,
            "tp": 0.0,
            "magic": EXECUTION_MAGIC_NUMBER,
        }

    def _build_system(self):
        system = TradingSystem()
        calls = {"disconnect": 0, "summary": 0, "close": 0}

        def disconnect():
            calls["disconnect"] += 1

        def print_summary():
            calls["summary"] += 1

        def close_all_positions():
            calls["close"] += 1
            return 1, []

        system.conn = SimpleNamespace(
            is_connected=lambda: True,
            disconnect=disconnect,
        )
        system.data_handler = SimpleNamespace(
            get_open_positions=lambda: [self._managed_position()]
        )
        system.trade_logger = SimpleNamespace(
            print_daily_summary=print_summary
        )
        system.executor = SimpleNamespace(
            close_all_positions=close_all_positions
        )
        return system, calls

    def test_shutdown_keeps_positions_open_by_default_path(self):
        system, calls = self._build_system()

        with self.assertLogs("trading_system", level="CRITICAL") as captured:
            system._finalize_runtime_shutdown(close_positions=False)

        self.assertEqual(calls["close"], 0)
        self.assertEqual(calls["disconnect"], 1)
        self.assertEqual(calls["summary"], 1)
        self.assertTrue(
            any("stealth TP" in message for message in captured.output)
        )

    def test_shutdown_can_close_managed_positions_explicitly(self):
        system, calls = self._build_system()

        system._finalize_runtime_shutdown(close_positions=True)
        system._finalize_runtime_shutdown(close_positions=True)

        self.assertEqual(calls["close"], 1)
        self.assertEqual(calls["disconnect"], 1)
        self.assertEqual(calls["summary"], 1)


class TestMT5Connection(unittest.TestCase):
    def test_connect_initializes_configured_terminal_path(self):
        old_available = data_handler.MT5_AVAILABLE
        old_mt5 = data_handler.mt5
        fake_mt5 = _FakeInitMT5()
        try:
            data_handler.MT5_AVAILABLE = True
            data_handler.mt5 = fake_mt5
            conn = data_handler.MT5Connection(
                login=123,
                password="pass",
                server="Demo",
                terminal_path=r"C:\Users\kgora\Documents\MT5_test\terminal64.exe",
            )

            self.assertTrue(conn.connect())

            self.assertEqual(
                fake_mt5.initialize_args[0][0],
                r"C:\Users\kgora\Documents\MT5_test\terminal64.exe",
            )
            self.assertEqual(fake_mt5.login_args, (123, "pass", "Demo"))
        finally:
            data_handler.MT5_AVAILABLE = old_available
            data_handler.mt5 = old_mt5


class _CycleExecutor:
    def __init__(self, failed=None):
        self.closed = []
        self.close_all_called = False
        self.failed = failed or []

    def close_position(self, ticket):
        self.closed.append(ticket)
        return True

    def close_all_positions(self):
        self.close_all_called = True
        return 1, list(self.failed)


class _DetailedCycleExecutor:
    def __init__(self):
        self.close_errors_by_ticket = {
            2: {"retcode": RETCODE_MARKET_CLOSED}
        }

    def close_all_positions(self):
        return CloseAllResult([1], [2])


class TestTradingSystemCycleControls(unittest.TestCase):
    def _system_with_cycle_test_data(self):
        system = TradingSystem()
        system.cycle_mgr = CycleManager()
        system.executor = _CycleExecutor()
        system.data_handler = SimpleNamespace(
            get_symbol_info=lambda symbol: {
                "symbol": symbol,
                "bid": 1.151,
                "ask": 1.152,
                "point": 0.00001,
                "digits": 5,
                "contract_size": 100000,
                "tick_size": 0,
                "tick_value": 0,
            }
        )
        return system

    def test_cycle_target_closes_managed_positions(self):
        system = self._system_with_cycle_test_data()
        system.cycle_mgr.sync_reference(10000.0, 0)

        handled = system._handle_cycle_controls(
            10300.01,
            [{"ticket": 1, "magic": EXECUTION_MAGIC_NUMBER}],
            {},
        )

        self.assertTrue(handled)
        self.assertTrue(system.executor.close_all_called)
        self.assertIsNone(system.cycle_mgr.reference_equity)

    def test_cycle_target_keeps_reference_when_close_fails(self):
        system = self._system_with_cycle_test_data()
        system.executor = _CycleExecutor(failed=[1])
        system.sys_ctrl = SimpleNamespace(
            standby_until_manual_reset=lambda *args, **kwargs: None
        )
        system.cycle_mgr.sync_reference(10000.0, 0)

        handled = system._handle_cycle_controls(
            10300.01,
            [{"ticket": 1, "magic": EXECUTION_MAGIC_NUMBER}],
            {},
        )

        self.assertTrue(handled)
        self.assertEqual(system.cycle_mgr.reference_equity, 10000.0)

    def test_partial_forced_close_is_recorded_before_standby(self):
        system = TradingSystem()
        system.executor = _DetailedCycleExecutor()
        system.position_mgr.register_position(
            1, "USDJPY", "sell", 0.05, "Group4", "RANGE", 0.7
        )
        system.position_mgr.register_position(
            2, "#UK100", "sell", 0.05, "Group2", "RANGE", 0.8
        )
        system.data_handler = SimpleNamespace(
            get_closed_position_result=lambda ticket: {
                "profit": 321.0,
                "reason": "EXPERT",
                "history_found": True,
            }
        )
        recorded = []
        system.trade_logger = SimpleNamespace(
            log_trade_close=lambda ticket, symbol, profit, reason, **kwargs:
                recorded.append((ticket, symbol, profit, reason))
        )
        standby_calls = []
        system.sys_ctrl = SimpleNamespace(
            standby_until_manual_reset=lambda *args, **kwargs:
                standby_calls.append((args, kwargs))
        )

        closed_ok = system._close_cycle_positions(
            "Weekend flatten", "WEEKEND_FLATTEN"
        )

        self.assertFalse(closed_ok)
        self.assertEqual(
            recorded,
            [(1, "USDJPY", 321.0, "WEEKEND_FLATTEN")],
        )
        self.assertEqual(system.position_mgr.get_position_info(1), {})
        self.assertNotEqual(system.position_mgr.get_position_info(2), {})
        self.assertEqual(len(standby_calls), 1)
        self.assertIn("on_closed", standby_calls[0][1])

    def test_equity_stop_triggers_even_after_last_position_is_flat(self):
        system = self._system_with_cycle_test_data()
        system.cycle_mgr.sync_reference(10000.0, 0)
        system.cycle_mgr.sync_reference(9500.0, 1)

        handled = system._handle_cycle_controls(9000.0, [], {})

        self.assertTrue(handled)
        self.assertTrue(system.executor.close_all_called)
        self.assertIsNotNone(system._risk_stop_reason)
        self.assertIn("stop_reference=10000.00", system._risk_stop_reason)

    def test_cycle_trailing_protection_closes_without_stopping_system(self):
        system = self._system_with_cycle_test_data()
        system.cycle_mgr = CycleManager(
            trailing_stop_enabled=True,
            trailing_activation_pct=0.02,
            trailing_drawdown_pct=0.015,
        )
        system.cycle_mgr.sync_reference(10000.0, 0)

        self.assertFalse(
            system._handle_cycle_controls(
                10200.0,
                [{"ticket": 1, "magic": EXECUTION_MAGIC_NUMBER}],
                {},
            )
        )

        handled = system._handle_cycle_controls(
            10040.0,
            [{"ticket": 1, "magic": EXECUTION_MAGIC_NUMBER}],
            {},
        )

        self.assertTrue(handled)
        self.assertTrue(system.executor.close_all_called)
        self.assertIsNone(system.cycle_mgr.reference_equity)
        self.assertIsNone(system._risk_stop_reason)

    def test_stealth_tp_closes_non_range_and_ignores_range(self):
        system = self._system_with_cycle_test_data()
        system.cycle_mgr.sync_reference(10000.0, 0)
        system.position_mgr.register_position(
            1, "EURUSD", "buy", 0.01, "Group1", "TREND", 1.0
        )
        system.position_mgr.register_position(
            2, "GBPUSD", "buy", 0.01, "Group1", "RANGE", 1.0
        )

        handled = system._handle_stealth_take_profits(
            10250.0,
            [
                {
                    "ticket": 1,
                    "symbol": "EURUSD",
                    "type": "buy",
                    "price_open": 1.10,
                    "volume": 0.01,
                    "magic": EXECUTION_MAGIC_NUMBER,
                },
                {
                    "ticket": 2,
                    "symbol": "GBPUSD",
                    "type": "buy",
                    "price_open": 1.10,
                    "volume": 0.01,
                    "magic": EXECUTION_MAGIC_NUMBER,
                },
            ],
            {"EURUSD": 0.05, "GBPUSD": 0.05},
        )

        self.assertTrue(handled)
        self.assertEqual(system.executor.closed, [1])
        self.assertEqual(system._pending_close_reasons[1], "STEALTH_TP")

    def test_stealth_tp_is_capped_at_configured_atr_multiple(self):
        system = self._system_with_cycle_test_data()

        target = system._stealth_tp_price(
            {
                "ticket": 1,
                "symbol": "EURUSD",
                "type": "buy",
                "price_open": 1.10,
                "volume": 0.01,
            },
            profit_share=1000.0,
            current_atrs={"EURUSD": 0.01},
        )

        self.assertEqual(target, 1.15)

    def test_weekend_flatten_closes_positions_before_friday_close(self):
        system = self._system_with_cycle_test_data()
        system.cycle_mgr.sync_reference(10000.0, 0)

        handled = system._handle_weekend_flatten(
            [{"ticket": 1, "magic": EXECUTION_MAGIC_NUMBER}],
            now=datetime(2026, 6, 5, 20, 30),
        )

        self.assertTrue(handled)
        self.assertTrue(system.executor.close_all_called)
        self.assertIsNone(system.cycle_mgr.reference_equity)

    def test_weekend_flatten_ignores_non_friday_window(self):
        system = self._system_with_cycle_test_data()

        handled = system._handle_weekend_flatten(
            [{"ticket": 1, "magic": EXECUTION_MAGIC_NUMBER}],
            now=datetime(2026, 6, 4, 20, 30),
        )

        self.assertFalse(handled)
        self.assertFalse(system.executor.close_all_called)


class TestBacktesterAuditControls(unittest.TestCase):
    def _symbol_info(self):
        return {
            "symbol": "EURUSD",
            "spread_points": 3.0,
            "point": 0.00001,
            "digits": 5,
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

    def _bt(self):
        return SimpleBacktester(
            initial_balance=10000.0,
            symbol_info_map={"EURUSD": self._symbol_info()},
        )

    def _sliced(self, high=1.10, low=1.10, close=1.10):
        df = pd.DataFrame(
            {
                "open": [1.10],
                "high": [high],
                "low": [low],
                "close": [close],
                "volume": [1000.0],
            },
            index=[pd.Timestamp("2026-06-05 20:30:00")],
        )
        return {"EURUSD": df}

    def _position(self, **overrides):
        pos = {
            "ticket": 1,
            "symbol": "EURUSD",
            "direction": "buy",
            "type": "buy",
            "lot": 1.0,
            "volume": 1.0,
            "entry": 1.10,
            "price_open": 1.10,
            "sl": 1.09,
            "tp": 0.0,
            "model_tp": 1.20,
            "group": "Group1",
            "regime": "TREND",
            "score": 1.0,
            "atr": 0.01,
            "broker_tp_sent": False,
        }
        pos.update(overrides)
        return pos

    def test_backtester_stealth_tp_closes_non_range_position(self):
        bt = self._bt()
        bt.cycle_mgr.sync_reference(10000.0, 0)
        bt._positions = [self._position()]

        handled = bt._handle_stealth_take_profits(
            self._sliced(high=1.104, close=1.10),
            {"EURUSD": 0.01},
        )

        self.assertTrue(handled)
        self.assertEqual(bt.trade_log[0]["reason"], "STEALTH_TP")
        self.assertEqual(bt._positions, [])

    def test_backtester_range_position_uses_broker_tp(self):
        bt = self._bt()
        bt._positions = [
            self._position(regime="RANGE", tp=1.105, broker_tp_sent=True)
        ]

        bt._update_positions(self._sliced(high=1.106), {"EURUSD": 0.01})

        self.assertEqual(bt.trade_log[0]["reason"], "BROKER_TP")
        self.assertEqual(bt._positions, [])

    def test_backtester_range_audit_groups_zone_and_symbol_results(self):
        bt = self._bt()
        bt.trade_log = [
            {
                "symbol": "EURUSD",
                "regime": "RANGE",
                "profit": 150.0,
                "reason": "BROKER_TP",
                "range_position": 0.10,
                "range_edge_score": 0.90,
                "range_entry_zone": "FAVORABLE_EDGE",
                "range_width_atr": 4.0,
                "planned_rr": 1.5,
            },
            {
                "symbol": "EURUSD",
                "regime": "RANGE",
                "profit": -100.0,
                "reason": "SL",
                "range_position": 0.50,
                "range_edge_score": 0.50,
                "range_entry_zone": "MIDDLE",
                "range_width_atr": 3.0,
                "planned_rr": 1.5,
            },
            {
                "symbol": "GOLD",
                "regime": "TREND",
                "profit": 999.0,
                "reason": "STEALTH_TP",
            },
        ]

        audit = bt._range_audit_summary()

        self.assertEqual(audit["trades"], 2)
        self.assertEqual(audit["total_pnl"], 50.0)
        self.assertEqual(audit["profit_factor"], 1.5)
        self.assertEqual(audit["broker_tp_closes"], 1)
        self.assertEqual(audit["sl_closes"], 1)
        self.assertEqual(audit["by_symbol"]["EURUSD"]["trades"], 2)
        self.assertEqual(
            audit["by_entry_zone"]["FAVORABLE_EDGE"]["total_pnl"], 150.0
        )

    def test_backtester_regime_audit_separates_results_and_close_reasons(self):
        bt = self._bt()
        bt.trade_log = [
            {
                "symbol": "EURUSD",
                "regime": "TREND",
                "profit": 200.0,
                "reason": "STEALTH_TP",
            },
            {
                "symbol": "EURUSD",
                "regime": "TREND",
                "profit": -100.0,
                "reason": "SL",
            },
            {
                "symbol": "USDJPY",
                "regime": "RANGE",
                "profit": 150.0,
                "reason": "BROKER_TP",
            },
            {
                "symbol": "GOLD",
                "regime": "HIGH_VOL",
                "profit": -50.0,
                "reason": "WEEKEND_FLATTEN",
            },
        ]

        audit = bt._regime_audit_summary()

        self.assertEqual(audit["TREND"]["trades"], 2)
        self.assertEqual(audit["TREND"]["total_pnl"], 100.0)
        self.assertEqual(audit["TREND"]["profit_factor"], 2.0)
        self.assertEqual(
            audit["TREND"]["closes_by_reason"],
            {"SL": 1, "STEALTH_TP": 1},
        )
        self.assertEqual(
            audit["TREND"]["by_symbol"]["EURUSD"]["total_pnl"],
            100.0,
        )
        self.assertEqual(audit["RANGE"]["total_pnl"], 150.0)
        self.assertEqual(audit["HIGH_VOL"]["total_pnl"], -50.0)

    def test_backtester_regime_audit_includes_empty_standard_regimes(self):
        bt = self._bt()

        audit = bt._regime_audit_summary()

        self.assertEqual(set(audit), {"TREND", "RANGE", "HIGH_VOL"})
        self.assertEqual(audit["TREND"]["trades"], 0)
        self.assertEqual(audit["RANGE"]["by_symbol"], {})
        self.assertEqual(audit["HIGH_VOL"]["closes_by_reason"], {})

    def test_backtester_aligns_only_closed_h1_regimes_to_m15(self):
        bt = self._bt()
        decision_index = pd.DatetimeIndex(
            [
                "2026-06-08 10:00:00",
                "2026-06-08 10:15:00",
                "2026-06-08 11:00:00",
            ]
        )
        decision_df = pd.DataFrame(
            {
                "open": [1.10, 1.10, 1.10],
                "high": [1.11, 1.11, 1.11],
                "low": [1.09, 1.09, 1.09],
                "close": [1.10, 1.10, 1.10],
                "volume": [100.0, 100.0, 100.0],
            },
            index=decision_index,
        )
        h1_index = pd.DatetimeIndex(
            [
                "2026-06-08 09:00:00",
                "2026-06-08 10:00:00",
            ]
        )
        h1_df = pd.DataFrame(
            {
                "open": [1.10, 1.20],
                "high": [1.11, 1.21],
                "low": [1.09, 1.19],
                "close": [1.10, 1.20],
                "volume": [400.0, 400.0],
            },
            index=h1_index,
        )
        bt._precompute_h1_regime_series = (
            lambda symbol, df, decision_start, decision_end:
            pd.Series(["TREND", "HIGH_VOL"], index=h1_index)
        )

        cache = bt._precompute_regime_cache(
            {"EURUSD": decision_df},
            {"EURUSD": h1_df},
        )

        self.assertEqual(cache["EURUSD"].iloc[0], "TREND")
        self.assertEqual(cache["EURUSD"].iloc[1], "TREND")
        self.assertEqual(cache["EURUSD"].iloc[2], "HIGH_VOL")

    def test_backtester_h1_trend_slope_uses_only_closed_bars(self):
        bt = SimpleBacktester(
            initial_balance=10000.0,
            fx_trend_following=True,
        )
        h1_index = pd.date_range(
            "2026-06-01 00:00:00",
            periods=40,
            freq="1h",
        )
        closes = [1.0 + index * 0.001 for index in range(40)]
        h1_df = pd.DataFrame(
            {
                "open": closes,
                "high": [value + 0.001 for value in closes],
                "low": [value - 0.001 for value in closes],
                "close": closes,
                "volume": [100.0] * 40,
            },
            index=h1_index,
        )
        decision_index = pd.DatetimeIndex(
            [
                h1_index[-1] + pd.Timedelta(minutes=45),
                h1_index[-1] + pd.Timedelta(hours=1),
            ]
        )
        decision_df = pd.DataFrame(
            {
                "open": [closes[-1], closes[-1]],
                "high": [closes[-1], closes[-1]],
                "low": [closes[-1], closes[-1]],
                "close": [closes[-1], closes[-1]],
                "volume": [100.0, 100.0],
            },
            index=decision_index,
        )

        cache = bt._precompute_h1_trend_cache(
            {"EURUSD": decision_df},
            {"EURUSD": h1_df},
        )
        expected = bt.feat_engine._ma_slope(h1_df)

        self.assertAlmostEqual(
            cache["EURUSD"].iloc[0],
            expected.iloc[-2],
        )
        self.assertAlmostEqual(
            cache["EURUSD"].iloc[1],
            expected.iloc[-1],
        )

    def test_backtester_resamples_m15_ohlcv_to_h1(self):
        index = pd.date_range(
            "2026-06-08 09:00:00",
            periods=4,
            freq="15min",
        )
        m15 = pd.DataFrame(
            {
                "open": [1.0, 2.0, 3.0, 4.0],
                "high": [1.5, 2.5, 3.5, 4.5],
                "low": [0.5, 1.5, 2.5, 3.5],
                "close": [1.2, 2.2, 3.2, 4.2],
                "volume": [10.0, 20.0, 30.0, 40.0],
            },
            index=index,
        )

        h1 = SimpleBacktester.resample_ohlcv(m15)

        self.assertEqual(len(h1), 1)
        self.assertEqual(h1.iloc[0]["open"], 1.0)
        self.assertEqual(h1.iloc[0]["high"], 4.5)
        self.assertEqual(h1.iloc[0]["low"], 0.5)
        self.assertEqual(h1.iloc[0]["close"], 4.2)
        self.assertEqual(h1.iloc[0]["volume"], 100.0)

    def test_backtester_audit_records_hmm_parameters(self):
        bt = self._bt()

        audit = bt._audit_summary()

        self.assertEqual(audit["hmm_lookback_bars"], HMM_LOOKBACK_BARS)
        self.assertEqual(audit["hmm_retrain_days"], HMM_RETRAIN_DAYS)

    def test_backtester_all_symbols_mode_expands_position_capacity(self):
        bt = SimpleBacktester(
            initial_balance=10000.0,
            all_symbols_mode=True,
            unrestricted_regimes=True,
        )

        audit = bt._audit_summary()

        self.assertTrue(audit["all_symbols_mode"])
        self.assertTrue(audit["unrestricted_regimes"])
        self.assertEqual(audit["effective_max_positions"], 12)
        self.assertEqual(audit["effective_max_new_orders_per_bar"], 12)

    def test_backtester_all_symbols_mode_opens_same_group_symbols(self):
        first_info = self._symbol_info()
        first_info["symbol"] = "#US30"
        first_info["point"] = 0.1
        first_info["profit_value_per_price_unit"] = 200.0
        second_info = dict(first_info)
        second_info["symbol"] = "#USSPX500"
        bt = SimpleBacktester(
            initial_balance=1000000.0,
            symbol_info_map={
                "#US30": first_info,
                "#USSPX500": second_info,
            },
            forward_test=False,
            all_symbols_mode=True,
            unrestricted_regimes=True,
        )
        bt._all_symbol_pairs = [
            ("Group1", "#US30"),
            ("Group1", "#USSPX500"),
        ]
        bt._effective_max_positions = 2
        bt._effective_max_new_orders = 2
        bt.entry_mgr.pos_sizer = _FakeSizer()
        index = pd.date_range("2026-06-08 10:00:00", periods=30, freq="15min")
        sliced = {}
        features = {}
        regimes = {}
        for symbol in ("#US30", "#USSPX500"):
            sliced[symbol] = pd.DataFrame(
                {
                    "open": [100.0] * 30,
                    "high": [101.0] * 30,
                    "low": [99.0] * 30,
                    "close": [100.0] * 30,
                    "volume": [1000.0] * 30,
                    "spread": [1.0] * 30,
                },
                index=index,
            )
            features[symbol] = {
                "close": 100.0,
                "atr": 0.02,
                "atr_raw": 1.0,
                "ma_slope": 0.02,
                "ma_slope_raw": 0.02,
                "adx": 2.0,
                "autocorr_lag1": 0.2,
                "z_score": 0.0,
                "z_score_raw": 0.0,
            }
            regimes[symbol] = "TREND"

        bt._open_entries(features, regimes, sliced)

        self.assertEqual(
            {position["symbol"] for position in bt._positions},
            {"#US30", "#USSPX500"},
        )
        self.assertEqual(bt._audit["max_open_positions"], 2)
        self.assertEqual(bt._audit["all_symbol_candidate_evaluations"], 2)

    def test_backtester_symbol_regime_allowlist_filters_entries(self):
        first_info = self._symbol_info()
        first_info["symbol"] = "#US30"
        first_info["point"] = 0.1
        first_info["profit_value_per_price_unit"] = 200.0
        second_info = dict(first_info)
        second_info["symbol"] = "#USSPX500"
        bt = SimpleBacktester(
            initial_balance=1000000.0,
            symbol_info_map={
                "#US30": first_info,
                "#USSPX500": second_info,
            },
            forward_test=False,
            all_symbols_mode=True,
            unrestricted_regimes=True,
            allowed_symbol_regimes={"TREND": ("#US30",)},
        )
        bt._all_symbol_pairs = [
            ("Group1", "#US30"),
            ("Group1", "#USSPX500"),
        ]
        bt._effective_max_positions = 2
        bt._effective_max_new_orders = 2
        bt.entry_mgr.pos_sizer = _FakeSizer()
        index = pd.date_range(
            "2026-06-08 10:00:00",
            periods=30,
            freq="15min",
        )
        sliced = {}
        features = {}
        regimes = {}
        for symbol in ("#US30", "#USSPX500"):
            sliced[symbol] = pd.DataFrame(
                {
                    "open": [100.0] * 30,
                    "high": [101.0] * 30,
                    "low": [99.0] * 30,
                    "close": [100.0] * 30,
                    "volume": [1000.0] * 30,
                    "spread": [1.0] * 30,
                },
                index=index,
            )
            features[symbol] = {
                "close": 100.0,
                "atr": 0.02,
                "atr_raw": 1.0,
                "ma_slope": 0.02,
                "ma_slope_raw": 0.02,
                "adx": 2.0,
                "autocorr_lag1": 0.2,
                "z_score": 0.0,
                "z_score_raw": 0.0,
            }
            regimes[symbol] = "TREND"

        bt._open_entries(features, regimes, sliced)
        audit = bt._audit_summary()

        self.assertEqual(
            {position["symbol"] for position in bt._positions},
            {"#US30"},
        )
        self.assertTrue(audit["symbol_regime_allowlist_enabled"])
        self.assertEqual(audit["all_symbol_candidate_evaluations"], 1)
        self.assertEqual(audit["symbol_regime_allowlist_skips"], 1)
        self.assertEqual(
            audit["symbol_regime_allowlist_skips_by_pair"],
            {"TREND:#USSPX500": 1},
        )

    def test_backtester_allowlist_defines_active_simulation_symbols(self):
        bt = SimpleBacktester(
            initial_balance=10000.0,
            all_symbols_mode=True,
            unrestricted_regimes=True,
            allowed_symbol_regimes={
                "TREND": ("EURUSD", "USDJPY"),
                "RANGE": ("GBPUSD",),
                "HIGH_VOL": ("GBPUSD",),
            },
        )

        self.assertEqual(
            bt._active_backtest_symbols(),
            {"EURUSD", "GBPUSD", "USDJPY"},
        )

    def test_backtester_selection_only_lists_allowlisted_pairs(self):
        bt = SimpleBacktester(
            initial_balance=10000.0,
            all_symbols_mode=True,
            unrestricted_regimes=True,
            allowed_symbol_regimes={
                "TREND": ("EURUSD", "USDJPY"),
                "RANGE": ("GBPUSD",),
                "HIGH_VOL": ("GBPUSD",),
            },
        )

        selection = bt._symbol_regime_selection_summary()
        pairs = {
            (row["symbol"], row["regime"])
            for row in selection["combinations"]
        }

        self.assertEqual(
            pairs,
            {
                ("EURUSD", "TREND"),
                ("USDJPY", "TREND"),
                ("GBPUSD", "RANGE"),
                ("GBPUSD", "HIGH_VOL"),
            },
        )

    def test_backtester_symbol_audit_aggregates_regimes_and_cost(self):
        bt = self._bt()
        bt._transaction_cost_by_symbol = {"EURUSD": 12.5}
        bt.trade_log = [
            {
                "symbol": "EURUSD",
                "regime": "TREND",
                "profit": 100.0,
                "reason": "STEALTH_TP",
            },
            {
                "symbol": "EURUSD",
                "regime": "RANGE",
                "profit": -40.0,
                "reason": "SL",
            },
        ]

        audit = bt._symbol_audit_summary()["EURUSD"]

        self.assertEqual(audit["trades"], 2)
        self.assertEqual(audit["total_pnl"], 60.0)
        self.assertEqual(audit["transaction_cost"], 12.5)
        self.assertEqual(audit["by_regime"]["TREND"]["total_pnl"], 100.0)
        self.assertEqual(audit["by_regime"]["RANGE"]["total_pnl"], -40.0)

    def test_backtester_trade_stats_include_cost_and_closed_drawdown(self):
        stats = SimpleBacktester._trade_stats(
            [
                {
                    "profit": 100.0,
                    "gross_profit": 110.0,
                    "transaction_cost": 10.0,
                },
                {
                    "profit": -40.0,
                    "gross_profit": -30.0,
                    "transaction_cost": 10.0,
                },
            ]
        )

        self.assertEqual(stats["wins"], 1)
        self.assertEqual(stats["losses"], 1)
        self.assertEqual(stats["winning_pnl"], 100.0)
        self.assertEqual(stats["losing_pnl"], -40.0)
        self.assertEqual(stats["gross_total_pnl"], 80.0)
        self.assertEqual(stats["transaction_cost"], 20.0)
        self.assertEqual(stats["total_pnl"], 60.0)
        self.assertEqual(stats["max_trade_loss"], -40.0)
        self.assertEqual(stats["max_closed_trade_drawdown"], 40.0)

    def test_symbol_regime_selection_marks_single_period_candidates(self):
        bt = self._bt()
        bt.trade_log = [
            {
                "symbol": "EURUSD",
                "regime": "TREND",
                "profit": 200.0,
                "reason": "STEALTH_TP",
            },
            {
                "symbol": "EURUSD",
                "regime": "TREND",
                "profit": -100.0,
                "reason": "SL",
            },
            {
                "symbol": "EURUSD",
                "regime": "RANGE",
                "profit": 50.0,
                "reason": "BROKER_TP",
            },
        ]

        selection = bt._symbol_regime_selection_summary(
            min_trades=2,
            min_profit_factor=1.05,
        )
        rows = {
            (row["symbol"], row["regime"]): row
            for row in selection["combinations"]
        }

        self.assertEqual(
            rows[("EURUSD", "TREND")]["classification"],
            "ADOPT_CANDIDATE",
        )
        self.assertEqual(
            rows[("EURUSD", "RANGE")]["classification"],
            "HOLD",
        )
        self.assertEqual(
            rows[("EURUSD", "HIGH_VOL")]["classification"],
            "HOLD",
        )

    def test_symbol_regime_selection_combines_three_periods(self):
        period_rows = [
            {
                "symbol": "EURUSD",
                "regime": "TREND",
                "trades": 10,
                "wins": 5,
                "losses": 5,
                "winning_pnl": 120.0,
                "losing_pnl": -80.0,
                "total_pnl": 40.0,
                "profit_factor": 1.5,
            },
            {
                "symbol": "EURUSD",
                "regime": "TREND",
                "trades": 10,
                "wins": 5,
                "losses": 5,
                "winning_pnl": 90.0,
                "losing_pnl": -100.0,
                "total_pnl": -10.0,
                "profit_factor": 0.9,
            },
            {
                "symbol": "EURUSD",
                "regime": "TREND",
                "trades": 10,
                "wins": 5,
                "losses": 5,
                "winning_pnl": 130.0,
                "losing_pnl": -100.0,
                "total_pnl": 30.0,
                "profit_factor": 1.3,
            },
        ]
        selections = [
            {"combinations": [row]}
            for row in period_rows
        ]

        comparison = SimpleBacktester.aggregate_symbol_regime_selections(
            selections,
            min_trades=30,
            min_profit_factor=1.05,
            required_periods=3,
            min_profitable_periods=2,
        )
        row = comparison["combinations"][0]

        self.assertEqual(row["periods_tested"], 3)
        self.assertEqual(row["profitable_periods"], 2)
        self.assertEqual(row["trades"], 30)
        self.assertEqual(row["total_pnl"], 60.0)
        self.assertEqual(row["profit_factor"], 1.214)
        self.assertEqual(row["classification"], "ADOPT")

    def test_symbol_regime_selection_requires_period_coverage(self):
        selection = {
            "combinations": [
                {
                    "symbol": "WTI",
                    "regime": "HIGH_VOL",
                    "trades": 40,
                    "wins": 25,
                    "losses": 15,
                    "winning_pnl": 200.0,
                    "losing_pnl": -100.0,
                    "total_pnl": 100.0,
                }
            ]
        }

        comparison = SimpleBacktester.aggregate_symbol_regime_selections(
            [selection],
            min_trades=30,
            min_profit_factor=1.05,
            required_periods=3,
            min_profitable_periods=2,
        )

        self.assertEqual(
            comparison["combinations"][0]["classification"],
            "HOLD",
        )
        self.assertIn(
            "periods<3",
            comparison["combinations"][0]["reasons"],
        )

    def test_walk_forward_uses_only_later_unseen_report(self):
        def report(start, end, pnl):
            winning_pnl = max(0.0, pnl + 100.0)
            losing_pnl = -100.0
            return {
                "_source_path": f"{start}.json",
                "audit": {
                    "data_window_start": start,
                    "data_window_end": end,
                    "cost_multiplier": 1.0,
                    "min_spread_points": 1.0,
                    "transaction_cost_total": 10.0,
                },
                "trades": 20,
                "transaction_cost_total": 10.0,
                "symbol_regime_selection": {
                    "combinations": [
                        {
                            "symbol": "EURUSD",
                            "regime": "TREND",
                            "trades": 20,
                            "wins": 10,
                            "losses": 10,
                            "winning_pnl": winning_pnl,
                            "losing_pnl": losing_pnl,
                            "gross_total_pnl": pnl,
                            "transaction_cost": 0.0,
                            "total_pnl": pnl,
                            "profit_factor": (
                                winning_pnl / abs(losing_pnl)
                            ),
                        }
                    ]
                },
            }

        oldest = report(
            "2024-01-01 00:00:00",
            "2024-01-31 23:45:00",
            100.0,
        )
        middle = report(
            "2024-02-01 00:00:00",
            "2024-02-29 23:45:00",
            100.0,
        )
        unseen = report(
            "2024-03-01 00:00:00",
            "2024-03-31 23:45:00",
            -50.0,
        )

        validation = SimpleBacktester.walk_forward_validate_reports(
            [unseen, oldest, middle],
            train_periods=2,
            test_periods=1,
            min_trades=30,
            min_profit_factor=1.05,
            min_profitable_train_periods=2,
        )

        fold = validation["folds"][0]
        self.assertEqual(
            fold["selected_pairs"],
            [{"symbol": "EURUSD", "regime": "TREND"}],
        )
        self.assertEqual(
            fold["test_reports"][0]["start_text"],
            "2024-03-01 00:00:00",
        )
        self.assertEqual(fold["test_portfolio"]["total_pnl"], -50.0)
        self.assertEqual(fold["verdict"], "FAIL")
        self.assertEqual(
            validation["aggregate_oos"]["verdict"],
            "FAIL",
        )

    def test_walk_forward_invalidates_legacy_zero_cost_reports(self):
        reports = []
        for month in (1, 2):
            reports.append(
                {
                    "_source_path": f"legacy-{month}.json",
                    "audit": {
                        "data_window_start": f"2024-{month:02d}-01",
                        "data_window_end": f"2024-{month:02d}-15",
                        "cost_multiplier": 0.0,
                    },
                    "trades": 10,
                    "transaction_cost_total": 0.0,
                    "symbol_regime_selection": {
                        "combinations": []
                    },
                }
            )

        validation = SimpleBacktester.walk_forward_validate_reports(
            reports,
            train_periods=1,
            test_periods=1,
        )

        self.assertFalse(validation["cost_model_valid"])
        self.assertEqual(
            validation["aggregate_oos"]["verdict"],
            "INVALID_DATA",
        )
        self.assertTrue(validation["data_quality_warnings"])

    def test_walk_forward_rejects_overlapping_report_windows(self):
        reports = [
            {
                "_source_path": "first.json",
                "audit": {
                    "data_window_start": "2024-01-01",
                    "data_window_end": "2024-02-01",
                },
                "symbol_regime_selection": {"combinations": []},
            },
            {
                "_source_path": "second.json",
                "audit": {
                    "data_window_start": "2024-01-15",
                    "data_window_end": "2024-02-15",
                },
                "symbol_regime_selection": {"combinations": []},
            },
        ]

        with self.assertRaisesRegex(ValueError, "overlap"):
            SimpleBacktester.walk_forward_validate_reports(
                reports,
                train_periods=1,
                test_periods=1,
            )

    def test_trade_dimension_audit_splits_entry_characteristics(self):
        bt = SimpleBacktester(
            initial_balance=10000.0,
            allowed_symbol_regimes={"TREND": ("EURUSD",)},
        )
        bt.trade_log = [
            {
                "symbol": "EURUSD",
                "regime": "TREND",
                "direction": "buy",
                "entry_time_utc": datetime(2026, 6, 8, 3, 0),
                "score": 0.60,
                "profit": 100.0,
                "gross_profit": 110.0,
                "transaction_cost": 10.0,
                "reason": "STEALTH_TP",
            },
            {
                "symbol": "EURUSD",
                "regime": "TREND",
                "direction": "sell",
                "entry_time_utc": datetime(2026, 6, 9, 10, 0),
                "score": 1.20,
                "profit": -50.0,
                "gross_profit": -40.0,
                "transaction_cost": 10.0,
                "reason": "SL",
            },
            {
                "symbol": "EURUSD",
                "regime": "TREND",
                "direction": "sell",
                "entry_time_utc": datetime(2026, 6, 10, 18, 0),
                "score": 2.20,
                "profit": 30.0,
                "gross_profit": 35.0,
                "transaction_cost": 5.0,
                "reason": "STEALTH_TP",
            },
        ]

        audit = bt._trade_dimension_audit_summary()
        dimensions = audit["combinations"][0]["dimensions"]

        self.assertEqual(dimensions["direction"]["BUY"]["total_pnl"], 100.0)
        self.assertEqual(dimensions["direction"]["SELL"]["trades"], 2)
        self.assertEqual(
            dimensions["weekday_utc"]["MONDAY"]["trades"], 1
        )
        self.assertEqual(
            dimensions["session_utc"]["ASIA_00_07"]["trades"], 1
        )
        self.assertEqual(
            dimensions["session_utc"]["EUROPE_08_15"]["trades"], 1
        )
        self.assertEqual(
            dimensions["session_utc"]["US_16_23"]["trades"], 1
        )
        self.assertEqual(
            dimensions["score_band"]["0.50_0.75"]["total_pnl"], 100.0
        )
        self.assertEqual(
            dimensions["score_band"]["1.00_1.50"]["total_pnl"], -50.0
        )
        self.assertEqual(
            dimensions["close_reason"]["STEALTH_TP"]["trades"], 2
        )
        self.assertEqual(dimensions["close_reason"]["SL"]["trades"], 1)

    def test_trade_dimension_audit_combines_period_summaries(self):
        period = {
            "time_basis": "UTC",
            "combinations": [
                {
                    "symbol": "EURUSD",
                    "regime": "TREND",
                    "dimensions": {
                        "direction": {
                            "BUY": {
                                "trades": 2,
                                "wins": 1,
                                "losses": 1,
                                "winning_pnl": 100.0,
                                "losing_pnl": -40.0,
                                "gross_total_pnl": 80.0,
                                "transaction_cost": 20.0,
                                "total_pnl": 60.0,
                                "max_trade_loss": -40.0,
                                "max_closed_trade_drawdown": 40.0,
                            }
                        }
                    },
                }
            ],
        }

        audit = SimpleBacktester.aggregate_trade_dimension_audits(
            [period, period, period]
        )
        stats = audit["combinations"][0]["dimensions"]["direction"]["BUY"]

        self.assertEqual(audit["periods_loaded"], 3)
        self.assertEqual(stats["trades"], 6)
        self.assertEqual(stats["total_pnl"], 180.0)
        self.assertEqual(stats["transaction_cost"], 60.0)
        self.assertEqual(stats["profit_factor"], 2.5)

    def test_backtester_diagnostic_entry_filters(self):
        bt = SimpleBacktester(
            initial_balance=10000.0,
            allowed_directions=("SELL",),
            excluded_weekdays_utc=("TUESDAY",),
            allowed_sessions_utc=("EUROPE_08_15",),
            entry_score_min=0.75,
            entry_score_max_exclusive=2.0,
        )

        self.assertEqual(
            bt._diagnostic_entry_rejection_reason(
                "buy",
                1.0,
                datetime(2026, 6, 8, 10, 0),
            ),
            "DIRECTION:BUY",
        )
        self.assertEqual(
            bt._diagnostic_entry_rejection_reason(
                "sell",
                1.0,
                datetime(2026, 6, 9, 10, 0),
            ),
            "WEEKDAY:TUESDAY",
        )
        self.assertEqual(
            bt._diagnostic_entry_rejection_reason(
                "sell",
                1.0,
                datetime(2026, 6, 8, 18, 0),
            ),
            "SESSION:US_16_23",
        )
        self.assertEqual(
            bt._diagnostic_entry_rejection_reason(
                "sell",
                0.74,
                datetime(2026, 6, 8, 10, 0),
            ),
            "SCORE:BELOW_MIN",
        )
        self.assertEqual(
            bt._diagnostic_entry_rejection_reason(
                "sell",
                2.0,
                datetime(2026, 6, 8, 10, 0),
            ),
            "SCORE:AT_OR_ABOVE_MAX",
        )
        self.assertEqual(
            bt._diagnostic_entry_rejection_reason(
                "sell",
                1.5,
                datetime(2026, 6, 8, 10, 0),
            ),
            "",
        )

    def test_backtester_diagnostic_entry_filters_default_to_disabled(self):
        bt = SimpleBacktester(
            initial_balance=10000.0,
            allowed_directions=(),
            excluded_weekdays_utc=(),
            allowed_sessions_utc=(),
            entry_score_min=0.0,
            entry_score_max_exclusive=0.0,
        )

        self.assertEqual(
            bt._diagnostic_entry_rejection_reason(
                "buy",
                5.0,
                datetime(2026, 6, 9, 3, 0),
            ),
            "",
        )

    def test_backtester_builds_union_timeline_inside_common_window(self):
        first = self._sliced()["EURUSD"].iloc[[0]].copy()
        first = pd.concat([first] * 4)
        first.index = pd.DatetimeIndex(
            [
                "2026-06-08 10:00:00",
                "2026-06-08 10:15:00",
                "2026-06-08 10:30:00",
                "2026-06-08 10:45:00",
            ]
        )
        second = first.copy()
        second.index = pd.DatetimeIndex(
            [
                "2026-06-08 10:05:00",
                "2026-06-08 10:30:00",
                "2026-06-08 10:45:00",
                "2026-06-08 11:00:00",
            ]
        )

        timeline = SimpleBacktester._build_simulation_timeline(
            {"EURUSD": first, "WTI": second},
            start_idx=1,
        )

        self.assertEqual(
            list(timeline),
            [
                pd.Timestamp("2026-06-08 10:30:00"),
                pd.Timestamp("2026-06-08 10:45:00"),
            ],
        )

    def test_backtester_features_only_include_fresh_symbols(self):
        timestamp = pd.Timestamp("2026-06-08 10:15:00")
        cache = {
            "EURUSD": pd.DataFrame(
                {"close": [1.1], "atr_raw": [0.01]},
                index=[timestamp],
            ),
            "WTI": pd.DataFrame(
                {"close": [70.0], "atr_raw": [1.0]},
                index=[timestamp],
            ),
        }

        features = SimpleBacktester._features_for_timestamp(
            cache,
            timestamp,
            {"EURUSD"},
        )

        self.assertEqual(set(features), {"EURUSD"})

    def test_backtester_does_not_reprocess_stale_bar_for_position_exit(self):
        bt = self._bt()
        bt._positions = [
            self._position(regime="RANGE", tp=1.105, broker_tp_sent=True)
        ]

        bt._update_positions(
            self._sliced(high=1.106),
            {"EURUSD": 0.01},
            fresh_symbols={"WTI"},
        )

        self.assertEqual(len(bt._positions), 1)
        self.assertEqual(bt.trade_log, [])

        bt._update_positions(
            self._sliced(high=1.106),
            {"EURUSD": 0.01},
            fresh_symbols={"EURUSD"},
        )

        self.assertEqual(bt.trade_log[0]["reason"], "BROKER_TP")

    def test_backtester_uses_position_account_currency_value(self):
        bt = self._bt()
        position = self._position(
            lot=2.0,
            volume=2.0,
            pnl_value_per_price_unit=2500.0,
        )

        pnl = bt._calc_pnl(position, 1.101)

        self.assertAlmostEqual(pnl, 5.0)

    def test_backtester_prefers_historical_bar_spread(self):
        bt = self._bt()
        sliced = self._sliced()
        sliced["EURUSD"]["spread"] = [17.0]

        spread = bt._entry_spread_points("EURUSD", sliced)

        self.assertEqual(spread, 17.0)

    def test_backtester_falls_back_to_symbol_spread(self):
        bt = self._bt()

        spread = bt._entry_spread_points("EURUSD", self._sliced())

        self.assertEqual(spread, 3.0)

    def test_backtester_applies_minimum_spread_to_zero_history(self):
        symbol_info = self._symbol_info()
        symbol_info["spread_points"] = 0.0
        bt = SimpleBacktester(
            initial_balance=10000.0,
            symbol_info_map={"EURUSD": symbol_info},
            min_spread_points=1.5,
        )
        sliced = self._sliced()
        sliced["EURUSD"]["spread"] = [0.0]

        spread = bt._entry_spread_points("EURUSD", sliced)
        audit = bt._audit_summary()

        self.assertEqual(spread, 1.5)
        self.assertEqual(audit["spread_floor_applied_orders"], 1)
        self.assertEqual(
            audit["spread_floor_applied_by_symbol"],
            {"EURUSD": 1},
        )

    def test_backtester_uses_symbol_spread_when_history_is_zero(self):
        bt = SimpleBacktester(
            initial_balance=10000.0,
            symbol_info_map={"EURUSD": self._symbol_info()},
            min_spread_points=1.0,
        )
        sliced = self._sliced()
        sliced["EURUSD"]["spread"] = [0.0]

        spread = bt._entry_spread_points("EURUSD", sliced)
        audit = bt._audit_summary()

        self.assertEqual(spread, 3.0)
        self.assertEqual(
            audit["spread_symbol_fallback_applied_orders"],
            1,
        )
        self.assertEqual(
            audit["spread_symbol_fallback_by_symbol"],
            {"EURUSD": 1},
        )

    def test_backtester_charges_transaction_cost_once(self):
        bt = SimpleBacktester(
            initial_balance=10000.0,
            symbol_info_map={"EURUSD": self._symbol_info()},
            cost_multiplier=1.0,
            slippage_points_per_side=2.0,
            commission_per_lot_round_turn=7.0,
        )
        position = self._position(lot=1.0, volume=1.0)

        cost = bt._apply_entry_transaction_cost(position, spread_points=10.0)
        bt._close_position(position, 1.101, "EOD")

        self.assertAlmostEqual(cost, 21.0)
        self.assertAlmostEqual(bt.trade_log[0]["gross_profit"], 100.0)
        self.assertAlmostEqual(bt.trade_log[0]["profit"], 79.0)
        self.assertAlmostEqual(bt.balance, 10079.0)
        self.assertAlmostEqual(bt._audit["spread_cost_total"], 10.0)
        self.assertAlmostEqual(bt._audit["slippage_cost_total"], 4.0)
        self.assertAlmostEqual(bt._audit["commission_cost_total"], 7.0)
        self.assertAlmostEqual(bt._audit["transaction_cost_total"], 21.0)

    def test_backtester_zero_cost_multiplier_preserves_gross_profit(self):
        bt = SimpleBacktester(
            initial_balance=10000.0,
            symbol_info_map={"EURUSD": self._symbol_info()},
            cost_multiplier=0.0,
            slippage_points_per_side=5.0,
            commission_per_lot_round_turn=10.0,
        )
        position = self._position(lot=1.0, volume=1.0)

        bt._apply_entry_transaction_cost(position, spread_points=20.0)
        bt._close_position(position, 1.101, "EOD")

        self.assertAlmostEqual(bt.trade_log[0]["profit"], 100.0)
        self.assertAlmostEqual(bt.balance, 10100.0)
        self.assertEqual(bt._audit["transaction_cost_total"], 0.0)

    def test_backtester_cycle_target_closes_all_positions(self):
        bt = self._bt()
        bt.cycle_mgr.sync_reference(10000.0, 0)
        bt._positions = [self._position()]
        sliced = self._sliced(high=1.104, close=1.104)
        bt._mark_to_market(sliced)

        handled = bt._handle_cycle_controls(sliced)

        self.assertTrue(handled)
        self.assertEqual(bt.trade_log[0]["reason"], "CYCLE_TARGET")
        self.assertEqual(bt._audit["cycle_target_closes"], 1)

    def test_backtester_cycle_trailing_closes_all_positions(self):
        bt = self._bt()
        bt.cycle_mgr = CycleManager(
            trailing_stop_enabled=True,
            trailing_activation_pct=0.02,
            trailing_drawdown_pct=0.015,
        )
        bt.cycle_mgr.sync_reference(10000.0, 0)
        bt._positions = [self._position()]

        peak_slice = self._sliced(high=1.102, close=1.102)
        bt._mark_to_market(peak_slice)
        self.assertFalse(bt._handle_cycle_controls(peak_slice))

        drop_slice = self._sliced(high=1.1004, close=1.1004)
        bt._mark_to_market(drop_slice)
        handled = bt._handle_cycle_controls(drop_slice)

        self.assertTrue(handled)
        self.assertEqual(bt.trade_log[0]["reason"], "CYCLE_TRAILING")
        self.assertEqual(bt._audit["cycle_trailing_closes"], 1)
        self.assertFalse(bt._stopped)

    def test_backtester_weekend_flatten_closes_positions(self):
        bt = self._bt()
        bt.cycle_mgr.sync_reference(10000.0, 0)
        bt._positions = [self._position()]

        handled = bt._handle_weekend_flatten(
            self._sliced(close=1.101),
            datetime(2026, 6, 5, 20, 30),
        )

        self.assertTrue(handled)
        self.assertEqual(bt.trade_log[0]["reason"], "WEEKEND_FLATTEN")
        self.assertEqual(bt._audit["weekend_flatten_closes"], 1)


class TestTradingSystemCooldowns(unittest.TestCase):
    def test_symbol_and_group_cooldowns_block_entries(self):
        system = TradingSystem()

        system._set_symbol_cooldown("USDJPY", 1, "test")
        self.assertTrue(system._is_entry_on_cooldown("USDJPY", "Group4"))

        system._symbol_cooldowns["USDJPY"] = _now() - timedelta(seconds=1)
        self.assertFalse(system._is_entry_on_cooldown("USDJPY", "Group4"))

        system._set_group_cooldown("Group4", 1, "test")
        self.assertTrue(system._is_entry_on_cooldown("EURUSD", "Group4"))

    def test_cooldown_skip_log_is_rate_limited(self):
        system = TradingSystem()
        system._symbol_cooldowns["USDJPY"] = _now() + timedelta(minutes=30)

        with self.assertLogs("trading_system", level="INFO") as captured:
            self.assertTrue(
                system._is_entry_on_cooldown("USDJPY", "Group4")
            )
            self.assertTrue(
                system._is_entry_on_cooldown("USDJPY", "Group4")
            )

        skip_messages = [
            message
            for message in captured.output
            if "Skip USDJPY: symbol cooldown remaining" in message
        ]
        self.assertEqual(len(skip_messages), 1)

    def test_cooldown_symbols_are_removed_before_entry_selection(self):
        system = TradingSystem()
        system._symbol_cooldowns["EURUSD"] = _now() + timedelta(minutes=30)

        candidates = system._entry_candidates_for_group("Group4")

        self.assertNotIn("EURUSD", candidates)
        self.assertIn("GBPUSD", candidates)
        self.assertIn("USDJPY", candidates)

    def test_order_failure_sets_market_closed_and_request_cooldowns(self):
        system = TradingSystem()

        system.executor = SimpleNamespace(
            last_order_error={
                "retcode": RETCODE_MARKET_CLOSED,
                "comment": "Market closed",
            }
        )
        system._handle_order_failure("WTI", "Group5")
        self.assertIn("WTI", system._symbol_cooldowns)

        system.executor = SimpleNamespace(
            last_order_error={
                "retcode": RETCODE_TOO_MANY_REQUESTS,
                "comment": "Too many trade requests",
            }
        )
        system._handle_order_failure("#US30", "Group1")
        self.assertTrue(system._is_order_rate_limited())

    def test_spread_spike_anomaly_sets_symbol_cooldown(self):
        system = TradingSystem()

        system._apply_anomaly_entry_blocks(["MARKET:SPREAD_SPIKE=EURUSD"])

        self.assertIn("EURUSD", system._symbol_cooldowns)

    def test_sl_close_sets_symbol_and_group_cooldowns(self):
        system = TradingSystem()
        system.data_handler = SimpleNamespace(
            get_closed_position_result=lambda ticket: {
                "profit": -77.0,
                "reason": "SL",
            }
        )
        system.trade_logger = SimpleNamespace(
            log_trade_close=lambda *args, **kwargs: None
        )

        system._handle_position_closed(
            123,
            {
                "symbol": "USDJPY",
                "lot": 0.01,
                "regime": "RANGE",
                "group": "Group4",
            },
        )

        self.assertIn("USDJPY", system._symbol_cooldowns)
        self.assertIn("Group4", system._group_cooldowns)

    def test_pending_stealth_tp_reason_overrides_expert_history_reason(self):
        system = TradingSystem()
        seen = {}
        system._pending_close_reasons[123] = "STEALTH_TP"
        system.data_handler = SimpleNamespace(
            get_closed_position_result=lambda ticket: {
                "profit": 88.0,
                "reason": "EXPERT",
            }
        )
        system.trade_logger = SimpleNamespace(
            log_trade_close=lambda ticket, symbol, profit, reason, **kwargs: seen.update(
                reason=reason
            )
        )

        system._handle_position_closed(
            123,
            {
                "symbol": "#US30",
                "lot": 0.20,
                "regime": "TREND",
                "group": "Group1",
            },
        )

        self.assertEqual(seen["reason"], "STEALTH_TP")

    def test_pending_close_reason_does_not_override_sl(self):
        system = TradingSystem()
        seen = {}
        system._pending_close_reasons[123] = "STEALTH_TP"
        system.data_handler = SimpleNamespace(
            get_closed_position_result=lambda ticket: {
                "profit": -88.0,
                "reason": "SL",
            }
        )
        system.trade_logger = SimpleNamespace(
            log_trade_close=lambda ticket, symbol, profit, reason, **kwargs: seen.update(
                reason=reason
            )
        )

        system._handle_position_closed(
            123,
            {
                "symbol": "#US30",
                "lot": 0.20,
                "regime": "TREND",
                "group": "Group1",
            },
        )

        self.assertEqual(seen["reason"], "SL")

    def test_repeated_symbol_sl_sets_long_symbol_block(self):
        system = TradingSystem()

        system._record_symbol_sl("WTI", 1, -100.0)
        self.assertNotIn("WTI", system._symbol_cooldowns)

        system._record_symbol_sl("WTI", 2, -100.0)
        remaining = system._cooldown_remaining_seconds(
            system._symbol_cooldowns, "WTI"
        )

        self.assertGreater(remaining, 60 * 60 * 6)


class TestStopLossCalculator(unittest.TestCase):
    def test_jpy_point_keeps_three_decimal_precision(self):
        sl, tp = StopLossCalculator().calculate(
            "sell", entry_price=159.865, atr=0.037, symbol_point=0.001
        )

        self.assertEqual(sl, 159.939)
        self.assertEqual(tp, 159.754)

    def test_min_stop_points_expands_too_close_stops(self):
        sl, tp = StopLossCalculator().calculate(
            "buy",
            entry_price=100.0,
            atr=0.1,
            symbol_point=0.01,
            min_stop_points=50,
        )

        self.assertEqual(sl, 99.5)
        self.assertEqual(tp, 100.5)


if __name__ == "__main__":
    unittest.main()
