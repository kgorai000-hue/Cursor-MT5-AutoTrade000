"""
anomaly_detection.py - 異常検知・システム状態コントローラー・アダプティブ制御

【変更履歴】
v1.1 (2026-05-26):
  - datetime.utcnow() → datetime.now(timezone.utc) に統一
"""

import logging
from collections import deque, Counter
from datetime import datetime, timezone
from typing import List, Dict, Optional, Deque, Tuple

import numpy as np

from config import (
    ANOMALY_NO_TRADE_HOURS, ANOMALY_SPREAD_MULT, ANOMALY_ATR_SPIKE_MULT,
    ANOMALY_LOT_SPIKE_MULT, ANOMALY_OVERTRADE_MAX,
    DD_WARNING, DD_DEFENSE, DD_STOP, PF_MIN_STOP, WINRATE_MIN_STOP,
    ADAPTIVE_EVAL_TRADES, PERFORMANCE_STOP_ENABLED,
    PERFORMANCE_STOP_MIN_TRADES,
    ADAPTIVE_THRESHOLD_STEP, ADAPTIVE_LOT_STEP,
)

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ============================================================
# 異常検知
# ============================================================

class AnomalyDetector:
    """
    3カテゴリの異常を検知する。
    1. テクニカル: MT5切断・注文失敗
    2. ロジック:  無取引・過多取引・ロットスパイク・集中
    3. マーケット: スプレッド異常・ATRスパイク
    """

    def __init__(self):
        self._trade_log:       Deque[dict]       = deque(maxlen=500)
        self._order_failures:  int               = 0
        self._last_trade_time: Optional[datetime]= None
        self._normal_spreads:  Dict[str, float]  = {}
        self._normal_atrs:     Dict[str, float]  = {}
        self._anomalies:       List[str]          = []
        self._last_lot_spike_key: Optional[Tuple[str, datetime, float]] = None

    def record_trade(self, trade: dict):
        trade.setdefault("time", _now())
        self._trade_log.append(trade)
        self._last_trade_time = trade["time"]
        self._order_failures  = 0

    def record_order_failure(self, reason: str = ""):
        self._order_failures += 1
        logger.warning(f"Order failure #{self._order_failures}: {reason}")

    def update_normal_spread(self, symbol: str, spread: float):
        prev = self._normal_spreads.get(symbol, spread)
        self._normal_spreads[symbol] = 0.95 * prev + 0.05 * spread

    def update_normal_atr(self, symbol: str, atr: float):
        prev = self._normal_atrs.get(symbol, atr)
        self._normal_atrs[symbol] = 0.95 * prev + 0.05 * atr

    def check_all(
        self,
        mt5_connected:   bool,
        current_spread:  Dict[str, float],
        current_atr:     Dict[str, float],
        open_positions:  List[dict],
    ) -> List[str]:
        self._anomalies = []

        if not mt5_connected:
            self._anomalies.append("TECH:MT5_DISCONNECTED")
        if self._order_failures >= 3:
            self._anomalies.append(f"TECH:ORDER_FAILURES={self._order_failures}")

        self._check_logic(open_positions)
        self._check_market(current_spread, current_atr)

        if self._anomalies:
            logger.warning(f"Anomalies detected: {self._anomalies}")
        return self._anomalies.copy()

    def is_spread_normal(self, symbol: str, current_spread: float) -> bool:
        normal = self._normal_spreads.get(symbol, current_spread)
        if normal <= 0:
            return True
        return current_spread <= normal * ANOMALY_SPREAD_MULT

    def get_normal_spread(self, symbol: str, default: float = 0.0) -> float:
        """
        Return the internally tracked "normal" spread (EMA).
        This is used to keep spread gating consistent across entry filters.
        """
        val = self._normal_spreads.get(symbol, default)
        try:
            return float(val)
        except Exception:
            return float(default)

    def is_atr_normal(self, symbol: str, current_atr: float) -> bool:
        normal = self._normal_atrs.get(symbol, current_atr)
        if normal <= 0:
            return True
        return current_atr <= normal * ANOMALY_ATR_SPIKE_MULT

    def _check_logic(self, open_positions: List[dict]):
        if self._last_trade_time is not None:
            idle_hours = (_now() - self._last_trade_time).total_seconds() / 3600
            if idle_hours >= ANOMALY_NO_TRADE_HOURS:
                self._anomalies.append(f"LOGIC:NO_TRADE_{idle_hours:.1f}h")

        today_start = _now().replace(hour=0, minute=0, second=0, microsecond=0)
        today_trades = sum(
            1 for t in self._trade_log
            if t.get("time", datetime.min) >= today_start
        )
        if today_trades > ANOMALY_OVERTRADE_MAX:
            self._anomalies.append(f"LOGIC:OVERTRADING={today_trades}")

        if len(self._trade_log) >= 5:
            recent_trades = list(self._trade_log)[-5:]
            recent_lots = [t.get("lot", 0.01) for t in recent_trades]
            mean_lot = np.mean(recent_lots[:-1])
            last_lot = recent_lots[-1]
            if mean_lot > 0 and last_lot > mean_lot * ANOMALY_LOT_SPIKE_MULT:
                last_trade = recent_trades[-1]
                spike_key = (
                    str(last_trade.get("symbol", "")),
                    last_trade.get("time", datetime.min),
                    round(float(last_lot), 8),
                )
                if spike_key != self._last_lot_spike_key:
                    self._anomalies.append(f"LOGIC:LOT_SPIKE={last_lot:.2f}")
                    self._last_lot_spike_key = spike_key
            else:
                self._last_lot_spike_key = None

        if open_positions:
            sym_count = Counter(p["symbol"] for p in open_positions)
            for sym, cnt in sym_count.items():
                if cnt >= 3:
                    self._anomalies.append(f"LOGIC:CONCENTRATION={sym}({cnt})")

    def _check_market(
        self,
        current_spread: Dict[str, float],
        current_atr:    Dict[str, float],
    ):
        for sym, spread in current_spread.items():
            if not self.is_spread_normal(sym, spread):
                self._anomalies.append(f"MARKET:SPREAD_SPIKE={sym}")
        for sym, atr in current_atr.items():
            if not self.is_atr_normal(sym, atr):
                self._anomalies.append(f"MARKET:ATR_SPIKE={sym}")


# ============================================================
# システム状態コントローラー
# ============================================================

class SystemStateController:
    """NORMAL → WARNING → DEFENSE → STOP のステートマシン"""

    def __init__(self, performance_stop_enabled: bool = PERFORMANCE_STOP_ENABLED):
        self.state: str             = "NORMAL"
        self._peak_equity: float    = 0.0
        self._trade_history: Deque[dict] = deque(maxlen=200)
        self.performance_stop_enabled = performance_stop_enabled

    def update(
        self,
        equity:         float,
        open_positions: List[dict],
        anomalies:      List[str],
    ) -> str:
        if equity > self._peak_equity:
            self._peak_equity = equity

        dd       = self._drawdown(equity)
        pf, wr, trade_count = self._performance_metrics()
        prev     = self.state
        performance_stop = (
            self.performance_stop_enabled
            and trade_count >= PERFORMANCE_STOP_MIN_TRADES
            and pf < PF_MIN_STOP
            and wr < WINRATE_MIN_STOP
        )

        if dd >= DD_STOP or performance_stop:
            self.state = "STOP"
        elif dd >= DD_DEFENSE or "TECH:MT5_DISCONNECTED" in anomalies:
            self.state = "DEFENSE"
        elif dd >= DD_WARNING:
            self.state = "WARNING"
        else:
            if self.state in ("WARNING", "DEFENSE") and dd < DD_WARNING * 0.7:
                self.state = "NORMAL"

        if self.state != prev:
            logger.warning(
                f"System state: {prev} → {self.state} "
                f"(DD={dd:.1%} PF={pf:.2f} WR={wr:.1%} N={trade_count})"
            )
        return self.state

    def record_trade_result(self, trade: dict):
        self._trade_history.append(trade)

    def reset_stop(self):
        if self.state == "STOP":
            self.state = "NORMAL"
            logger.info("System state reset to NORMAL")

    def _drawdown(self, equity: float) -> float:
        if self._peak_equity <= 0:
            return 0.0
        return max(0.0, (self._peak_equity - equity) / self._peak_equity)

    def _performance_metrics(self) -> Tuple[float, float, int]:
        recent  = list(self._trade_history)[-ADAPTIVE_EVAL_TRADES:]
        if not recent:
            return 1.5, 0.5, 0
        profits = [t.get("profit", 0.0) for t in recent]
        wins    = [p for p in profits if p > 0]
        losses  = [abs(p) for p in profits if p < 0]
        pf      = sum(wins) / sum(losses) if losses else 99.0
        wr      = len(wins) / len(profits)
        return pf, wr, len(profits)


# ============================================================
# アダプティブ制御
# ============================================================

class AdaptiveController:
    """直近20トレードの成績に基づいてエントリー閾値とロット係数を週次調整"""

    def __init__(self, base_threshold: float = 0.5):
        self.threshold:   float            = base_threshold
        self.lot_factor:  float            = 1.0
        self._trade_history: Deque[dict]   = deque(maxlen=100)
        self._last_updated: Optional[datetime] = None

    def record(self, trade: dict):
        self._trade_history.append(trade)

    def update(self, force: bool = False):
        if not force and not self._needs_update():
            return
        recent = list(self._trade_history)[-ADAPTIVE_EVAL_TRADES:]
        if len(recent) < 5:
            return

        profits = [t.get("profit", 0.0) for t in recent]
        wins    = [p for p in profits if p > 0]
        losses  = [abs(p) for p in profits if p < 0]
        wr      = len(wins) / len(profits)
        pf      = sum(wins) / sum(losses) if losses else 99.0

        if wr > 0.55 and pf > 1.5:
            self.threshold  = max(0.2, self.threshold  * (1 - ADAPTIVE_THRESHOLD_STEP))
            self.lot_factor = min(1.4, self.lot_factor * (1 + ADAPTIVE_LOT_STEP))
        elif wr < 0.40 or pf < 1.0:
            self.threshold  = min(1.0, self.threshold  * (1 + ADAPTIVE_THRESHOLD_STEP))
            self.lot_factor = max(0.6, self.lot_factor * (1 - ADAPTIVE_LOT_STEP))

        self._last_updated = _now()
        logger.info(
            f"Adaptive update: threshold={self.threshold:.3f} "
            f"lot_factor={self.lot_factor:.2f} WR={wr:.1%} PF={pf:.2f}"
        )

    def _needs_update(self) -> bool:
        if self._last_updated is None:
            return True
        return (_now() - self._last_updated).days >= 7
