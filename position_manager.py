"""
position_manager.py - ポジション管理モジュール

【変更履歴】
v1.0 (2026-06-02): main.pyからポジション管理機能を分離
"""

import logging
from datetime import datetime, timezone
from typing import Dict, List

from config import ASSET_GROUPS

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class PositionManager:
    """ポジションの追跡・管理を担当"""

    def __init__(self):
        self._active_positions: Dict[int, dict] = {}  # ticket -> {symbol, direction, lot, group, regime, entry_score, time_open}

    def sync_positions(self, open_positions: List[dict]) -> List[int]:
        """
        MT5のオープンポジションと同期し、決済されたポジションを検出する。
        
        Returns:
            closed_tickets: 決済されたチケット番号のリスト
        """
        current_tickets = {p["ticket"] for p in open_positions}
        
        # 初回同期または起動中の同期漏れ対策
        for p in open_positions:
            if p["ticket"] not in self._active_positions:
                meta = self._parse_position_comment(p.get("comment", ""))
                self._active_positions[p["ticket"]] = {
                    "symbol": p["symbol"],
                    "direction": p["type"],
                    "lot": p["volume"],
                    "group": meta["group"],
                    "regime": meta["regime"],
                    "entry_score": meta["entry_score"],
                    "time_open": p["time_open"]
                }
        
        # 決済されたチケットの抽出
        closed_tickets = []
        for ticket in list(self._active_positions.keys()):
            if ticket not in current_tickets:
                closed_tickets.append(ticket)
        
        return closed_tickets

    def remove_position(self, ticket: int):
        """アクティブポジションから削除"""
        self._active_positions.pop(ticket, None)

    def get_position_info(self, ticket: int) -> dict:
        """指定チケットのポジション情報を取得"""
        return self._active_positions.get(ticket, {})

    def register_position(
        self,
        ticket: int,
        symbol: str,
        direction: str,
        lot: float,
        group: str,
        regime: str,
        entry_score: float,
        entry_metadata: dict = None,
    ):
        """新規ポジションを登録"""
        self._active_positions[ticket] = {
            "symbol": symbol,
            "direction": direction,
            "lot": lot,
            "group": group,
            "regime": regime,
            "entry_score": entry_score,
            "time_open": _now(),
            **(entry_metadata or {}),
        }

    def group_has_position(self, group: str, open_positions: List[dict]) -> bool:
        """指定グループにオープンポジションがあるか判定"""
        symbols = set(ASSET_GROUPS[group]["symbols"])
        return any(p["symbol"] in symbols for p in open_positions)

    @staticmethod
    def _parse_position_comment(comment: str) -> dict:
        """ポジションコメントからメタデータを解析"""
        parts = (comment or "").split("|")
        start = 0
        if parts and parts[0].upper().startswith("TS"):
            start = 1
        meta = {
            "group": "Unknown",
            "regime": "RANGE",
            "entry_score": 0.5,
        }
        if len(parts) > start and parts[start] in ASSET_GROUPS:
            meta["group"] = parts[start]
        if len(parts) > start + 1 and parts[start + 1]:
            meta["regime"] = parts[start + 1]
        if len(parts) > start + 2:
            try:
                meta["entry_score"] = float(parts[start + 2])
            except (TypeError, ValueError):
                pass
        return meta
