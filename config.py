"""
config.py - システム設定ファイル

【変更履歴】
v1.1 (2026-05-26): tradeable フラグ追加、HMM diag 化
v1.2 (2026-05-27): MAX_POSITIONS/GROUPS を 5 に拡大、DD 閾値緩和
v1.3 (2026-05-28):
  - MAX_RISK_PER_TRADE : 0.01 → 0.001（問題①：ロット過大防止）
  - LOT_SAFETY_MAX     : 0.10 追加（問題①：絶対ロット上限）
  - WEIGHT_BOUND_HIGH  : 0.60 → 0.30（問題⑤：ERC 偏り防止）
  - MARKET_HOURS_FILTER設定追加（問題②：市場時間外フィルター）
  - SL_TP_RETRY_ON_OPEN追加（問題④：SL/TP 二段階設定）
v1.4 (2026-06-02): 環境変数対応、リスク管理設定追加
"""

import os
from typing import Optional


def _get_env(key: str, default, cast_type=str):
    """環境変数を取得し、型変換する"""
    value = os.getenv(key)
    if value is None:
        return default
    try:
        return cast_type(value)
    except (ValueError, TypeError):
        return default


def _get_env_bool(key: str, default: bool) -> bool:
    value = os.getenv(key)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _get_env_regime_symbol_map(key: str, default: str = "") -> dict:
    """Parse rules such as 'TREND:#UK100;HIGH_VOL:#Japan225,#USNDAQ100'."""
    value = str(_get_env(key, default, str) or "")
    rules = {}
    for raw_rule in value.split(";"):
        regime, separator, symbols = raw_rule.partition(":")
        regime = regime.strip().upper()
        if not separator or not regime:
            continue
        parsed_symbols = tuple(
            symbol.strip()
            for symbol in symbols.split(",")
            if symbol.strip()
        )
        if parsed_symbols:
            rules[regime] = parsed_symbols
    return rules


MT5_PATH = _get_env("MT5_PATH", "", str)

# ============================================================
# アセットグループ定義
# ============================================================
ASSET_GROUPS = {
    "Group1": {
        "symbols": ["#US30", "#USSPX500", "#USNDAQ100", "#Japan225"],
        "strategy": "momentum_breakout",
        "description": "US & JP Indices",
        "tradeable": True,
    },
    "Group2": {
        "symbols": ["#Germany40", "#UK100"],
        "strategy": "hybrid",
        "description": "EU Indices",
        "tradeable": True,
    },
    "Group3": {
        "symbols": ["GOLD", "SILVER"],
        "strategy": "breakout_high_vol",
        "description": "Metals",
        "tradeable": True,
    },
    "Group4": {
        "symbols": ["EURUSD", "GBPUSD", "USDJPY"],
        "strategy": "mean_reversion",
        "description": "FX",
        "tradeable": True,
    },
    "Group5": {
        "symbols": ["WTI"],
        "strategy": "breakout",
        "description": "Energy",
        "lot_multiplier": 0.5,
        "tradeable": True,
    },
}

# ============================================================
# タイムフレーム設定
# ============================================================
TF_REGIME    = "H1"
TF_DECISION  = "M15"
TF_EXECUTION = "M5"

TF_MAP = {
    "M1": 1, "M5": 5, "M15": 15, "M30": 30,
    "H1": 60, "H4": 240, "D1": 1440,
}

# ============================================================
# HMM 設定
# ============================================================
HMM_N_STATES        = 3
HMM_STATES          = {0: "TREND", 1: "RANGE", 2: "HIGH_VOL"}
HMM_RETRAIN_DAYS    = max(1, _get_env("HMM_RETRAIN_DAYS", 30, int))
HMM_LOOKBACK_BARS   = max(50, _get_env("HMM_LOOKBACK_BARS", 500, int))
HMM_COVARIANCE_TYPE = "diag"
HMM_MIN_COVAR       = 1e-3

# ============================================================
# フィーチャーエンジニアリング
# ============================================================
FEATURE_ATR_PERIOD   = 14
FEATURE_ADX_PERIOD   = 14
FEATURE_MA_PERIOD    = 20
FEATURE_ZSCORE_WIN   = 20
FEATURE_AUTOCORR_LAG = 1
FEATURE_ROLLSTD_WIN  = 20

# ============================================================
# スコアリング重み
# ============================================================
SCORE_TREND_W        = 0.4
SCORE_VOL_W          = 0.3
SCORE_OPPORTUNITY_W  = 0.3

ENTRY_SCORE_TREND_W    = 0.5
ENTRY_SCORE_ADX_W      = 0.3
ENTRY_SCORE_AUTOCORR_W = 0.2

# ============================================================
# ポジション・リスク管理
# ============================================================
MAX_POSITIONS        = _get_env("MAX_POSITIONS", 5, int)
MAX_GROUPS_ACTIVE    = _get_env("MAX_GROUPS_ACTIVE", 5, int)
INITIAL_LOT          = _get_env("INITIAL_LOT", 0.01, float)
MAX_RISK_PER_TRADE   = _get_env("MAX_RISK_PER_TRADE", 0.001, float)  # v1.3: 1%→0.1%（問題①ロット過大防止）
LOT_SAFETY_MAX       = _get_env("LOT_SAFETY_MAX", 0.10, float)   # v1.3: 絶対ロット上限（問題①追加）
LOT_STEP             = _get_env("LOT_STEP", 0.01, float)
LOT_MIN              = _get_env("LOT_MIN", 0.01, float)
LOT_MAX              = _get_env("LOT_MAX", 10.0, float)
WEIGHT_BOUND_LOW     = _get_env("WEIGHT_BOUND_LOW", 0.05, float)
WEIGHT_BOUND_HIGH    = _get_env("WEIGHT_BOUND_HIGH", 0.30, float)   # v1.3: 0.60→0.30（問題⑤ERC偏り防止）

MARGIN_TARGET_LEVEL  = _get_env("MARGIN_TARGET_LEVEL", 1000.0, float)
MARGIN_MIN_LEVEL     = _get_env("MARGIN_MIN_LEVEL", 500.0, float)

# 追加のリスク管理設定
MAX_DAILY_LOSS_PCT   = _get_env("MAX_DAILY_LOSS_PCT", 0.05, float)   # 1日の最大損失（残高の5%）
MAX_CONSECUTIVE_LOSSES = _get_env("MAX_CONSECUTIVE_LOSSES", 5, int)    # 連続敗北数による停止
EQUITY_RISK_LIMIT    = _get_env("EQUITY_RISK_LIMIT", 0.10, float)   # 残高に対する最大リスク（10%）

# ============================================================
# 市場時間フィルター（UTC 基準）  ← v1.3 追加（問題②）
# ============================================================
MARKET_HOURS_FILTER   = True   # False でフィルター無効
MARKET_MON_OPEN_HOUR  = 5      # 月曜 UTC 05:00 以降にエントリー許可
MARKET_FRI_CLOSE_HOUR = 21     # 金曜 UTC 21:00 以降はエントリー禁止
MARKET_CLOSED_SKIP_MINUTES = _get_env("MARKET_CLOSED_SKIP_MINUTES", 60, int)
WEEKEND_FLATTEN_ENABLED = _get_env_bool("WEEKEND_FLATTEN_ENABLED", True)
WEEKEND_FLATTEN_MINUTES_BEFORE_CLOSE = _get_env(
    "WEEKEND_FLATTEN_MINUTES_BEFORE_CLOSE", 60, int
)
STANDBY_RETRY_INTERVAL_SEC = _get_env(
    "STANDBY_RETRY_INTERVAL_SEC", 300, int
)
STANDBY_MARKET_CLOSED_RETRY_SEC = _get_env(
    "STANDBY_MARKET_CLOSED_RETRY_SEC", 3600, int
)
SHUTDOWN_CLOSE_POSITIONS = _get_env_bool(
    "SHUTDOWN_CLOSE_POSITIONS", False
)
COOLDOWN_LOG_INTERVAL_MINUTES = max(
    0, _get_env("COOLDOWN_LOG_INTERVAL_MINUTES", 15, int)
)

# ============================================================
# SL/TP 設定  ← v1.3 追加（問題④）
# ============================================================
SL_TP_RETRY_ON_OPEN = True   # 発注後に modify_sl_tp で再設定するか
SL_ATR_MULT         = 2.0
TP_ATR_MULT         = 3.0
STOP_LEVEL_BUFFER_POINTS = _get_env("STOP_LEVEL_BUFFER_POINTS", 2, int)

# Cycle-level profit/stop management.
CYCLE_TARGET_PCT = _get_env("CYCLE_TARGET_PCT", 0.03, float)
CYCLE_STOP_LOSS_PCT = _get_env("CYCLE_STOP_LOSS_PCT", 0.10, float)
STEALTH_TP_ATR_MULT = _get_env("STEALTH_TP_ATR_MULT", 5.0, float)
EARLY_STEALTH_TP_ENABLED = _get_env_bool("EARLY_STEALTH_TP_ENABLED", True)
EARLY_STEALTH_TP_EQUITY_PCT = _get_env(
    "EARLY_STEALTH_TP_EQUITY_PCT", 0.005, float
)
CYCLE_TRAILING_STOP_ENABLED = _get_env_bool("CYCLE_TRAILING_STOP_ENABLED", True)
CYCLE_TRAILING_ACTIVATION_PCT = _get_env(
    "CYCLE_TRAILING_ACTIVATION_PCT", 0.0125, float
)
CYCLE_TRAILING_DRAWDOWN_PCT = _get_env(
    "CYCLE_TRAILING_DRAWDOWN_PCT", 0.0075, float
)

# ============================================================
# アダプティブ制御
# ============================================================
ADAPTIVE_EVAL_TRADES    = 20
PERFORMANCE_STOP_MIN_TRADES = _get_env("PERFORMANCE_STOP_MIN_TRADES", ADAPTIVE_EVAL_TRADES, int)
PERFORMANCE_STOP_ENABLED = _get_env_bool("PERFORMANCE_STOP_ENABLED", False)
ADAPTIVE_THRESHOLD_STEP = 0.10
ADAPTIVE_LOT_STEP       = 0.20
ADAPTIVE_UPDATE_DAYS    = 7

ERC_SMOOTH_OLD = 0.80
ERC_SMOOTH_NEW = 0.20

# ============================================================
# システム状態・ドローダウン閾値
# ============================================================
DD_WARNING       = 0.15
DD_DEFENSE       = 0.25
DD_STOP          = 0.35
PF_MIN_STOP      = 1.0
WINRATE_MIN_STOP = 0.30

# ============================================================
# 異常検知
# ============================================================
ANOMALY_NO_TRADE_HOURS  = 24
ANOMALY_SPREAD_MULT     = 2.0
ANOMALY_ATR_SPIKE_MULT  = 3.0
ANOMALY_LOT_SPIKE_MULT  = 3.0
ANOMALY_OVERTRADE_MAX   = 20
SPREAD_SPIKE_COOLDOWN_MINUTES = _get_env("SPREAD_SPIKE_COOLDOWN_MINUTES", 5, int)

# ============================================================
# 執行設定
# ============================================================
EXECUTION_SLIPPAGE_MAX  = 5
EXECUTION_RETRY_MAX     = 3
EXECUTION_RETRY_WAIT    = 1.0
EXECUTION_MAGIC_NUMBER  = 20240101
CLOSE_ALL_MAGIC_ONLY    = _get_env_bool("CLOSE_ALL_MAGIC_ONLY", True)
RETCODE_MARKET_CLOSED   = 10018
RETCODE_INVALID_STOPS   = 10016
RETCODE_TOO_MANY_REQUESTS = 10024
RETCODE_NO_CHANGES      = 10025
MAX_NEW_ORDERS_PER_TICK = _get_env("MAX_NEW_ORDERS_PER_TICK", 1, int)
ORDER_COOLDOWN_SEC = _get_env("ORDER_COOLDOWN_SEC", 2.0, float)
ORDER_REQUEST_COOLDOWN_SEC = _get_env("ORDER_REQUEST_COOLDOWN_SEC", 60.0, float)
SL_REENTRY_COOLDOWN_MINUTES = _get_env("SL_REENTRY_COOLDOWN_MINUTES", 30, int)

# ============================================================
# ログ設定
# ============================================================
LOG_DIR       = "logs"
LOG_LEVEL     = "INFO"
LOG_ROTATION  = "1 day"
LOG_RETENTION = "30 days"
CYCLE_STATE_FILE = _get_env("CYCLE_STATE_FILE", os.path.join(LOG_DIR, "cycle_state.json"), str)

# ============================================================
# バックテスト / フォワードテスト
# ============================================================
BACKTEST_START  = "2022-01-01"
BACKTEST_END    = "2024-01-01"
BACKTEST_INITIAL_BALANCE = _get_env("BACKTEST_INITIAL_BALANCE", 1000000.0, float)
BACKTEST_BARS = _get_env("BACKTEST_BARS", 240, int)
BACKTEST_START_IDX = _get_env("BACKTEST_START_IDX", 80, int)
BACKTEST_BAR_OFFSET = max(0, _get_env("BACKTEST_BAR_OFFSET", 0, int))
BACKTEST_COST_MULTIPLIER = max(
    0.0, _get_env("BACKTEST_COST_MULTIPLIER", 1.0, float)
)
BACKTEST_MIN_SPREAD_POINTS = max(
    0.0, _get_env("BACKTEST_MIN_SPREAD_POINTS", 1.0, float)
)
BACKTEST_SLIPPAGE_POINTS_PER_SIDE = max(
    0.0, _get_env("BACKTEST_SLIPPAGE_POINTS_PER_SIDE", 0.0, float)
)
BACKTEST_COMMISSION_PER_LOT_ROUND_TURN = max(
    0.0,
    _get_env("BACKTEST_COMMISSION_PER_LOT_ROUND_TURN", 0.0, float),
)
BACKTEST_DATA_SOURCE = str(_get_env("BACKTEST_DATA_SOURCE", "mock", str)).lower()
BACKTEST_ALL_SYMBOLS_MODE = _get_env_bool(
    "BACKTEST_ALL_SYMBOLS_MODE", False
)
BACKTEST_UNRESTRICTED_REGIMES = _get_env_bool(
    "BACKTEST_UNRESTRICTED_REGIMES", False
)
BACKTEST_ALLOWED_SYMBOL_REGIMES = _get_env_regime_symbol_map(
    "BACKTEST_ALLOWED_SYMBOL_REGIMES", ""
)
BACKTEST_ALLOWED_DIRECTIONS = tuple(
    value.strip().upper()
    for value in _get_env(
        "BACKTEST_ALLOWED_DIRECTIONS", "", str
    ).split(",")
    if value.strip()
)
BACKTEST_EXCLUDED_WEEKDAYS_UTC = tuple(
    value.strip().upper()
    for value in _get_env(
        "BACKTEST_EXCLUDED_WEEKDAYS_UTC", "", str
    ).split(",")
    if value.strip()
)
BACKTEST_ALLOWED_SESSIONS_UTC = tuple(
    value.strip().upper()
    for value in _get_env(
        "BACKTEST_ALLOWED_SESSIONS_UTC", "", str
    ).split(",")
    if value.strip()
)
BACKTEST_ENTRY_SCORE_MIN = max(
    0.0, _get_env("BACKTEST_ENTRY_SCORE_MIN", 0.0, float)
)
BACKTEST_ENTRY_SCORE_MAX_EXCLUSIVE = max(
    0.0,
    _get_env("BACKTEST_ENTRY_SCORE_MAX_EXCLUSIVE", 0.0, float),
)
BACKTEST_FX_TREND_FOLLOWING_ENABLED = _get_env_bool(
    "BACKTEST_FX_TREND_FOLLOWING_ENABLED", False
)
BACKTEST_SELECTION_MIN_TRADES = max(
    1, _get_env("BACKTEST_SELECTION_MIN_TRADES", 30, int)
)
BACKTEST_SELECTION_MIN_PROFIT_FACTOR = max(
    0.0,
    _get_env("BACKTEST_SELECTION_MIN_PROFIT_FACTOR", 1.05, float),
)
BACKTEST_SELECTION_REQUIRED_PERIODS = max(
    1, _get_env("BACKTEST_SELECTION_REQUIRED_PERIODS", 3, int)
)
BACKTEST_SELECTION_MIN_PROFITABLE_PERIODS = min(
    BACKTEST_SELECTION_REQUIRED_PERIODS,
    max(
        1,
        _get_env(
            "BACKTEST_SELECTION_MIN_PROFITABLE_PERIODS",
            2,
            int,
        ),
    ),
)
FORWARD_LOT     = 0.01
FORWARD_NO_OPT  = True
DEFAULT_FORWARD_TEST = _get_env_bool("DEFAULT_FORWARD_TEST", True)
FORWARD_LOT_MODE = str(_get_env("FORWARD_LOT_MODE", "dynamic", str)).lower()
FORWARD_RISK_PER_TRADE_PCT = _get_env("FORWARD_RISK_PER_TRADE_PCT", 0.005, float)
FORWARD_CYCLE_RISK_PCT = _get_env("FORWARD_CYCLE_RISK_PCT", 0.03, float)
FORWARD_RISK_UTILIZATION = _get_env("FORWARD_RISK_UTILIZATION", 1.0, float)
FORWARD_MARGIN_UTILIZATION = _get_env("FORWARD_MARGIN_UTILIZATION", 0.40, float)
FORWARD_LOT_SAFETY_MAX = _get_env("FORWARD_LOT_SAFETY_MAX", 3.0, float)
FORWARD_RANGE_MAX_LOT = _get_env("FORWARD_RANGE_MAX_LOT", 0.05, float)
FORWARD_RANGE_LOT_FACTOR = _get_env("FORWARD_RANGE_LOT_FACTOR", 0.75, float)
FORWARD_HIGH_VOL_LOT_FACTOR = _get_env("FORWARD_HIGH_VOL_LOT_FACTOR", 0.50, float)
FORWARD_HIGH_VOL_MAX_LOT = _get_env("FORWARD_HIGH_VOL_MAX_LOT", 0.30, float)
FORWARD_NON_RANGE_LOT_FACTOR = _get_env("FORWARD_NON_RANGE_LOT_FACTOR", 1.0, float)
RANGE_UNFAVORABLE_ENTRY_FILTER_ENABLED = _get_env_bool(
    "RANGE_UNFAVORABLE_ENTRY_FILTER_ENABLED", True
)
RANGE_MIN_EDGE_SCORE = _get_env("RANGE_MIN_EDGE_SCORE", 1.0 / 3.0, float)
RANGE_DISABLED_SYMBOLS = tuple(
    symbol.strip()
    for symbol in _get_env("RANGE_DISABLED_SYMBOLS", "#Germany40", str).split(",")
    if symbol.strip()
)
REGIME_DISABLED_SYMBOLS = _get_env_regime_symbol_map(
    "REGIME_DISABLED_SYMBOLS", ""
)

# Repeated same-symbol SL protection for forward testing.
SYMBOL_DAILY_SL_LIMIT = _get_env("SYMBOL_DAILY_SL_LIMIT", 2, int)
SYMBOL_DAILY_SL_BLOCK_HOURS = _get_env("SYMBOL_DAILY_SL_BLOCK_HOURS", 12.0, float)
