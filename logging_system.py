"""
logging_system.py - ロギングシステム

【変更履歴】
v1.1 (2026-05-26):
  - datetime.utcnow() → datetime.now(timezone.utc) に統一
"""

import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from config import LOG_DIR, LOG_LEVEL


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _ts() -> str:
    return _now().strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]


# ============================================================
# ロガー初期化
# ============================================================

def setup_logging(log_dir: str = LOG_DIR, level: str = LOG_LEVEL) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)

    log_level = getattr(logging, level.upper(), logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    today = _now().strftime("%Y%m%d")
    log_path = os.path.join(log_dir, f"system_{today}.log")

    # Idempotent logging setup:
    # - Avoid duplicate StreamHandlers/FileHandlers when setup_logging() is called multiple times.
    has_stream = any(isinstance(h, logging.StreamHandler) for h in root_logger.handlers)
    if not has_stream:
        ch = logging.StreamHandler()
        ch.setLevel(log_level)
        ch.setFormatter(formatter)
        root_logger.addHandler(ch)

    def is_same_file_handler(h: logging.Handler) -> bool:
        if not isinstance(h, logging.FileHandler):
            return False
        try:
            return os.path.abspath(getattr(h, "baseFilename", "")) == os.path.abspath(log_path)
        except Exception:
            return False

    has_file = any(is_same_file_handler(h) for h in root_logger.handlers)
    if not has_file:
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(log_level)
        fh.setFormatter(formatter)
        root_logger.addHandler(fh)

    return logging.getLogger("trading_system")


# ============================================================
# 構造化ロガー
# ============================================================

class TradingLogger:
    """JSON Lines 形式で構造化ログを出力"""

    def __init__(self, log_dir: str = LOG_DIR):
        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir
        self._logger = logging.getLogger("TradingLogger")

    def log_trade_open(
        self,
        ticket:      int,
        symbol:      str,
        direction:   str,
        lot:         float,
        price:       float,
        sl:          float,
        tp:          float,
        regime:      str,
        group:       str,
        entry_score: float,
        comment:     str = "",
        range_position: Optional[float] = None,
        range_edge_score: Optional[float] = None,
        range_entry_zone: str = "",
        range_width_atr: Optional[float] = None,
        planned_rr: Optional[float] = None,
    ):
        record = {
            "event":       "TRADE_OPEN",
            "timestamp":   _ts(),
            "ticket":      ticket,
            "symbol":      symbol,
            "direction":   direction,
            "lot":         round(lot, 2),
            "price":       price,
            "sl":          sl,
            "tp":          tp,
            "regime":      regime,
            "group":       group,
            "entry_score": round(entry_score, 4),
            "comment":     comment,
        }
        if str(regime).upper() == "RANGE":
            record.update(
                {
                    "range_position": range_position,
                    "range_edge_score": range_edge_score,
                    "range_entry_zone": range_entry_zone,
                    "range_width_atr": range_width_atr,
                    "planned_rr": planned_rr,
                }
            )
        self._write("trades.jsonl", record)
        tp_msg = f"{tp:.5f}" if tp > 0 else "stealth"
        range_msg = ""
        if str(regime).upper() == "RANGE" and range_position is not None:
            range_msg = (
                f" range_pos={range_position:.3f} "
                f"edge={float(range_edge_score or 0.0):.3f} "
                f"zone={range_entry_zone} rr={float(planned_rr or 0.0):.2f}"
            )
        self._logger.info(
            f"OPEN  {symbol:12s} {direction:4s} lot={lot:.2f} "
            f"sl={sl:.5f} tp={tp_msg} "
            f"regime={regime} score={entry_score:.3f}{range_msg}"
        )

    def log_trade_close(
        self,
        ticket: int,
        symbol: str,
        profit: float,
        reason: str = "",
        regime: str = "",
        group: str = "",
        range_position: Optional[float] = None,
        range_edge_score: Optional[float] = None,
        range_entry_zone: str = "",
    ):
        record = {
            "event":     "TRADE_CLOSE",
            "timestamp": _ts(),
            "ticket":    ticket,
            "symbol":    symbol,
            "profit":    round(profit, 2),
            "reason":    reason,
            "regime":    regime,
            "group":     group,
        }
        if str(regime).upper() == "RANGE":
            record.update(
                {
                    "range_position": range_position,
                    "range_edge_score": range_edge_score,
                    "range_entry_zone": range_entry_zone,
                }
            )
        self._write("trades.jsonl", record)
        range_msg = ""
        if str(regime).upper() == "RANGE" and range_position is not None:
            range_msg = (
                f" range_pos={range_position:.3f} "
                f"zone={range_entry_zone}"
            )
        self._logger.info(
            f"CLOSE {symbol:12s} profit={profit:+.2f} "
            f"reason={reason}{range_msg}"
        )

    def log_group_scores(self, scores: Dict[str, float], selected: List[str]):
        record = {
            "event":     "GROUP_SCORES",
            "timestamp": _ts(),
            "scores":    {g: round(s, 4) for g, s in scores.items()},
            "selected":  selected,
        }
        self._write("scores.jsonl", record)

    def log_system_state(
        self,
        state:      str,
        equity:     float,
        drawdown:   float,
        open_count: int,
        threshold:  float,
        lot_factor: float,
    ):
        record = {
            "event":      "SYSTEM_STATE",
            "timestamp":  _ts(),
            "state":      state,
            "equity":     round(equity, 2),
            "drawdown":   round(drawdown, 4),
            "open_count": open_count,
            "threshold":  round(threshold, 4),
            "lot_factor": round(lot_factor, 4),
        }
        self._write("states.jsonl", record)
        self._logger.info(
            f"STATE={state:8s} equity={equity:.2f} "
            f"DD={drawdown:.1%} positions={open_count}"
        )

    def log_anomaly(self, anomalies: List[str], context: dict = None):
        record = {
            "event":     "ANOMALY",
            "timestamp": _ts(),
            "anomalies": anomalies,
            "context":   context or {},
        }
        self._write("anomalies.jsonl", record)
        self._logger.warning(f"ANOMALY: {anomalies}")

    def log_regime(self, symbol: str, regime: str, probabilities: dict):
        record = {
            "event":         "REGIME",
            "timestamp":     _ts(),
            "symbol":        symbol,
            "regime":        regime,
            "probabilities": probabilities,
        }
        self._write("regimes.jsonl", record)

    def _write(self, filename: str, record: dict):
        path = os.path.join(self.log_dir, filename)
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            self._logger.error(f"Log write error ({filename}): {e}")

    def print_daily_summary(self):
        path = os.path.join(self.log_dir, "trades.jsonl")
        if not os.path.exists(path):
            return
        today  = _now().strftime("%Y-%m-%d")
        trades = []
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("timestamp", "").startswith(today):
                        trades.append(r)
        except Exception:
            return

        closes  = [t for t in trades if t.get("event") == "TRADE_CLOSE"]
        if not closes:
            return

        profits = [t["profit"] for t in closes]
        wins    = [p for p in profits if p > 0]
        losses  = [p for p in profits if p < 0]
        total   = sum(profits)
        wr      = len(wins) / len(profits) if profits else 0
        pf      = sum(wins) / abs(sum(losses)) if losses else 99.0

        print(
            f"\n{'='*50}\n"
            f"  Daily Summary ({today})\n"
            f"  Trades: {len(profits)} | WR: {wr:.1%} | PF: {pf:.2f}\n"
            f"  Total P&L: {total:+.2f}\n"
            f"{'='*50}\n"
        )
