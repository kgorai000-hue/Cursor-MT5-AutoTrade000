"""
mt5_execution.py - MT5注文執行インターフェース

【変更履歴】
v1.1 (2026-05-26):
  - datetime.utcnow() → datetime.now(timezone.utc) に統一

v1.2 (2026-05-27):
  - close_position(): retcode=10018（市場クローズ）の場合に
    60秒待機してリトライするよう変更
    （週末・祝日・市場閉鎖時間帯での全決済失敗に対処）
  - close_all_positions(): クローズ失敗ポジションのチケット番号を
    戻り値に含めるよう変更（呼び出し元での追跡を容易にする）
"""

import time
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterator, Optional, List, Tuple

from mt5_runtime import MT5_AVAILABLE, mt5

from config import (
    EXECUTION_SLIPPAGE_MAX, EXECUTION_RETRY_MAX, EXECUTION_RETRY_WAIT,
    EXECUTION_MAGIC_NUMBER, MAX_POSITIONS,
    CLOSE_ALL_MAGIC_ONLY,
    RETCODE_MARKET_CLOSED, RETCODE_TOO_MANY_REQUESTS,
    RETCODE_NO_CHANGES,
    STOP_LEVEL_BUFFER_POINTS,
)

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


@dataclass
class CloseAllResult:
    closed_tickets: List[int]
    failed_tickets: List[int]

    @property
    def closed_count(self) -> int:
        return len(self.closed_tickets)

    def __iter__(self) -> Iterator:
        # Preserve the historical ``closed_count, failed = result`` API.
        yield self.closed_count
        yield self.failed_tickets


class MT5Executor:
    """
    MT5 への注文送信を担当。
    - スプレッドフィルター
    - スリッページ制御
    - リトライロジック
    - ポジション上限チェック
    """

    def __init__(self, anomaly_detector=None):
        self._anomaly_detector = anomaly_detector
        self.last_order_error = None
        self.close_errors_by_ticket = {}

    # ----------------------------------------------------------
    # 新規注文
    # ----------------------------------------------------------

    def open_position(
        self,
        symbol:            str,
        direction:         str,
        lot:               float,
        sl:                float,
        tp:                float,
        comment:           str   = "",
        max_spread_points: float = 50.0,
    ) -> Optional[int]:
        """
        新規ポジションを開く。
        Returns: ticket番号 or None（失敗）
        """
        self.last_order_error = None

        if not self._check_spread(symbol, max_spread_points):
            logger.warning(f"Spread too wide for {symbol}, skipping")
            return None

        if not self._check_position_limit():
            logger.warning("Max positions reached, cannot open new position")
            return None

        if not MT5_AVAILABLE:
            return self._mock_open(symbol, direction, lot)

        if not self._ensure_symbol_tradeable(symbol):
            # Explicit skip for non-tradeable / non-selectable symbols.
            return None

        order_type = mt5.ORDER_TYPE_BUY if direction == "buy" else mt5.ORDER_TYPE_SELL

        for attempt in range(EXECUTION_RETRY_MAX):
            try:
                tick  = mt5.symbol_info_tick(symbol)
                if tick is None:
                    logger.warning(
                        f"No tick for {symbol}; retrying open "
                        f"(attempt {attempt + 1}/{EXECUTION_RETRY_MAX})"
                    )
                    time.sleep(EXECUTION_RETRY_WAIT)
                    continue

                price = tick.ask if direction == "buy" else tick.bid
                sl, tp = self._adjust_stops_for_broker(
                    symbol, direction, price, sl, tp
                )

                request = {
                    "action":       mt5.TRADE_ACTION_DEAL,
                    "symbol":       symbol,
                    "volume":       lot,
                    "type":         order_type,
                    "price":        price,
                    "sl":           sl,
                    "tp":           tp,
                    "deviation":    EXECUTION_SLIPPAGE_MAX,
                    "magic":        EXECUTION_MAGIC_NUMBER,
                    "comment":      comment[:31],
                    "type_time":    mt5.ORDER_TIME_GTC,
                    "type_filling": mt5.ORDER_FILLING_IOC,
                }

                result = mt5.order_send(request)

                if result is None:
                    self.last_order_error = {
                        "symbol": symbol,
                        "retcode": None,
                        "comment": "None result",
                        "last_error": mt5.last_error(),
                    }
                    logger.error(f"order_send returned None: {mt5.last_error()}")
                    if self._anomaly_detector:
                        self._anomaly_detector.record_order_failure("None result")
                    time.sleep(EXECUTION_RETRY_WAIT)
                    continue

                if result.retcode == mt5.TRADE_RETCODE_DONE:
                    self.last_order_error = None
                    ticket = self._resolve_open_position_ticket(
                        result, symbol, direction, comment
                    )
                    logger.info(
                        f"Order DONE: {symbol} {direction} lot={lot:.2f} "
                        f"ticket={ticket} order={result.order} "
                        f"price={result.price:.5f}"
                    )
                    return ticket

                retryable = {
                    mt5.TRADE_RETCODE_REQUOTE,
                    mt5.TRADE_RETCODE_PRICE_CHANGED,
                    mt5.TRADE_RETCODE_PRICE_OFF,
                    mt5.TRADE_RETCODE_TIMEOUT,
                }
                if result.retcode in retryable:
                    self.last_order_error = {
                        "symbol": symbol,
                        "retcode": result.retcode,
                        "comment": result.comment,
                    }
                    logger.warning(
                        f"Order retryable error {result.retcode} for {symbol}, "
                        f"attempt {attempt + 1}"
                    )
                    time.sleep(EXECUTION_RETRY_WAIT)
                    continue

                self.last_order_error = {
                    "symbol": symbol,
                    "retcode": result.retcode,
                    "comment": result.comment,
                }
                log_func = (
                    logger.warning
                    if result.retcode in {RETCODE_MARKET_CLOSED, RETCODE_TOO_MANY_REQUESTS}
                    else logger.error
                )
                log_func(
                    f"Order failed: {symbol} retcode={result.retcode} "
                    f"comment={result.comment}"
                )
                if (
                    self._anomaly_detector
                    and result.retcode not in {RETCODE_MARKET_CLOSED, RETCODE_TOO_MANY_REQUESTS}
                ):
                    self._anomaly_detector.record_order_failure(
                        f"retcode={result.retcode}"
                    )
                return None

            except Exception as e:
                self.last_order_error = {
                    "symbol": symbol,
                    "retcode": None,
                    "comment": str(e),
                }
                logger.error(f"open_position exception: {e}", exc_info=True)
                time.sleep(EXECUTION_RETRY_WAIT)

        return None

    def _ensure_symbol_tradeable(self, symbol: str) -> bool:
        """
        Ensure the symbol is selected/visible and allows opening new positions.
        If not, emit an explicit log and skip sending an order.
        """
        try:
            info = mt5.symbol_info(symbol)
            if info is None:
                logger.error(
                    f"Skip {symbol}: symbol_info not found (symbol may be unknown)."
                )
                return False

            # Ensure the symbol is selected/visible in Market Watch.
            if not getattr(info, "visible", True):
                ok = mt5.symbol_select(symbol, True)
                if not ok:
                    logger.error(
                        f"Skip {symbol}: symbol not visible and symbol_select() failed."
                    )
                    return False
                # Refresh info after selecting.
                info = mt5.symbol_info(symbol) or info

            trade_mode = getattr(info, "trade_mode", None)
            # Prefer MT5 constants when available; fall back to numeric checks.
            disabled = getattr(mt5, "SYMBOL_TRADE_MODE_DISABLED", None)
            closeonly = getattr(mt5, "SYMBOL_TRADE_MODE_CLOSEONLY", None)

            if disabled is not None and trade_mode == disabled:
                logger.error(f"Skip {symbol}: trade_mode=DISABLED (no trading allowed).")
                return False

            # Close-only means new opens are not allowed (closing existing is allowed).
            if closeonly is not None and trade_mode == closeonly:
                logger.error(f"Skip {symbol}: trade_mode=CLOSEONLY (new entries not allowed).")
                return False

            # Conservative fallback: trade_mode==0 is typically disabled in MT5.
            if disabled is None and isinstance(trade_mode, int) and trade_mode == 0:
                logger.error(f"Skip {symbol}: trade_mode={trade_mode} (treated as non-tradeable).")
                return False

            return True
        except Exception as ex:
            logger.error(f"Skip {symbol}: tradeable check failed: {ex}", exc_info=True)
            return False

    # ----------------------------------------------------------
    # ポジションクローズ
    # ----------------------------------------------------------

    def close_position(self, ticket: int) -> bool:
        """
        指定 ticket のポジションをクローズ。

        retcode=10018（市場クローズ）はここでは再試行せず、
        STANDBY側の長時間間隔リトライへ引き継ぐ。
        """
        self.close_errors_by_ticket.pop(ticket, None)

        if not MT5_AVAILABLE:
            logger.info(f"[MOCK] Close position ticket={ticket}")
            return True

        for attempt in range(EXECUTION_RETRY_MAX):
            try:
                pos = mt5.positions_get(ticket=ticket)
                if not pos:
                    logger.warning(
                        f"Position {ticket} not found – already closed or invalid."
                    )
                    return True  # 既にクローズ済みとみなす

                p          = pos[0]
                order_type = (
                    mt5.ORDER_TYPE_SELL if p.type == 0 else mt5.ORDER_TYPE_BUY
                )
                tick  = mt5.symbol_info_tick(p.symbol)
                if tick is None:
                    logger.warning(
                        f"No tick for {p.symbol}; retrying close "
                        f"ticket={ticket} "
                        f"(attempt {attempt + 1}/{EXECUTION_RETRY_MAX})"
                    )
                    time.sleep(EXECUTION_RETRY_WAIT)
                    continue

                price = tick.bid if p.type == 0 else tick.ask

                request = {
                    "action":       mt5.TRADE_ACTION_DEAL,
                    "symbol":       p.symbol,
                    "volume":       p.volume,
                    "type":         order_type,
                    "position":     ticket,
                    "price":        price,
                    "deviation":    EXECUTION_SLIPPAGE_MAX,
                    "magic":        EXECUTION_MAGIC_NUMBER,
                    "comment":      "close",
                    "type_time":    mt5.ORDER_TIME_GTC,
                    "type_filling": mt5.ORDER_FILLING_IOC,
                }

                result = mt5.order_send(request)

                if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                    logger.info(f"Position {ticket} ({p.symbol}) closed successfully.")
                    self.close_errors_by_ticket.pop(ticket, None)
                    return True

                retcode = result.retcode if result else None
                comment = getattr(result, "comment", "") if result else ""
                self.close_errors_by_ticket[ticket] = {
                    "retcode": retcode,
                    "comment": comment,
                    "symbol": p.symbol,
                }

                # A closed market needs a long standby delay, not rapid retries.
                if retcode == RETCODE_MARKET_CLOSED:
                    logger.warning(
                        f"Market closed (retcode=10018) for {p.symbol} "
                        f"ticket={ticket}. "
                        "Deferring the next close attempt to standby mode."
                    )
                    return False
                else:
                    logger.warning(
                        f"Close attempt {attempt + 1}/{EXECUTION_RETRY_MAX} failed: "
                        f"ticket={ticket} symbol={p.symbol} retcode={retcode}"
                    )
                    time.sleep(EXECUTION_RETRY_WAIT)

            except Exception as e:
                self.close_errors_by_ticket[ticket] = {
                    "retcode": None,
                    "comment": str(e),
                    "symbol": "",
                }
                logger.error(f"close_position exception ticket={ticket}: {e}")
                time.sleep(EXECUTION_RETRY_WAIT)

        logger.error(
            f"Failed to close position {ticket} after {EXECUTION_RETRY_MAX} attempts."
        )
        return False

    def close_all_positions(
        self, magic_only: Optional[bool] = None
    ) -> CloseAllResult:
        """
        全ポジションをクローズする。

        CloseAllResult は成功・失敗チケットを保持しつつ、
        従来どおり (クローズ成功数, 失敗チケットリスト) に展開できる。

        Returns:
            CloseAllResult: 成功・失敗したチケット番号
        """
        if not MT5_AVAILABLE:
            logger.info("[MOCK] Close all positions")
            return CloseAllResult([], [])

        positions = mt5.positions_get()
        if not positions:
            logger.info("No open positions to close.")
            return CloseAllResult([], [])

        positions = list(positions)
        if magic_only is None:
            magic_only = CLOSE_ALL_MAGIC_ONLY

        if magic_only:
            before_count = len(positions)
            positions = [
                p for p in positions
                if getattr(p, "magic", None) == EXECUTION_MAGIC_NUMBER
            ]
            skipped = before_count - len(positions)
            if skipped:
                logger.info(
                    f"close_all_positions: skipped {skipped} non-managed positions "
                    f"(magic != {EXECUTION_MAGIC_NUMBER})"
                )
            if not positions:
                logger.info("No managed open positions to close.")
                return CloseAllResult([], [])

        closed_tickets: List[int] = []
        failed_tickets: List[int] = []

        for p in positions:
            if self.close_position(p.ticket):
                closed_tickets.append(p.ticket)
            else:
                failed_tickets.append(p.ticket)
                logger.error(
                    f"Failed to close position {p.ticket} ({p.symbol}). "
                    "Will retry in standby mode."
                )

        logger.info(
            f"close_all_positions: closed={len(closed_tickets)}/{len(positions)} "
            f"closed_tickets={closed_tickets} "
            f"failed_tickets={failed_tickets}"
        )
        return CloseAllResult(closed_tickets, failed_tickets)

    def modify_sl_tp(self, ticket: int, sl: float, tp: float) -> bool:
        """SL/TP を変更する"""
        if not MT5_AVAILABLE:
            return True
        for attempt in range(EXECUTION_RETRY_MAX):
            try:
                pos = mt5.positions_get(ticket=ticket)
                if not pos:
                    logger.warning(
                        f"modify_sl_tp skipped: position {ticket} not found."
                    )
                    return False

                p = pos[0]
                request = {
                    "action":   mt5.TRADE_ACTION_SLTP,
                    "symbol":   p.symbol,
                    "position": ticket,
                    "sl":       sl,
                    "tp":       tp,
                    "magic":    EXECUTION_MAGIC_NUMBER,
                }
                result = mt5.order_send(request)
                if result is not None and result.retcode == mt5.TRADE_RETCODE_DONE:
                    logger.debug(
                        f"modify_sl_tp done: ticket={ticket} symbol={p.symbol} "
                        f"sl={sl:.5f} tp={tp:.5f}"
                    )
                    return True

                retcode = getattr(result, "retcode", None) if result else None
                comment = getattr(result, "comment", "") if result else ""
                if retcode == RETCODE_NO_CHANGES:
                    logger.debug(
                        f"modify_sl_tp no changes: ticket={ticket} symbol={p.symbol} "
                        f"sl={sl:.5f} tp={tp:.5f}"
                    )
                    return True

                logger.warning(
                    f"modify_sl_tp attempt {attempt + 1}/{EXECUTION_RETRY_MAX} failed: "
                    f"ticket={ticket} symbol={p.symbol} sl={sl:.5f} tp={tp:.5f} "
                    f"retcode={retcode} comment={comment} last_error={mt5.last_error()}"
                )
                time.sleep(EXECUTION_RETRY_WAIT)
            except Exception as e:
                logger.error(f"modify_sl_tp error ticket={ticket}: {e}", exc_info=True)
                time.sleep(EXECUTION_RETRY_WAIT)

        return False

    def get_position_protection(self, ticket: int) -> Optional[dict]:
        """Return current SL/TP state for a live position."""
        if not MT5_AVAILABLE:
            return None
        try:
            pos = mt5.positions_get(ticket=ticket)
            if not pos:
                return None
            p = pos[0]
            return {
                "ticket": ticket,
                "symbol": p.symbol,
                "sl": float(getattr(p, "sl", 0.0) or 0.0),
                "tp": float(getattr(p, "tp", 0.0) or 0.0),
                "price_open": float(getattr(p, "price_open", 0.0) or 0.0),
            }
        except Exception as e:
            logger.warning(f"get_position_protection error ticket={ticket}: {e}")
            return None

    def get_position_open_price(self, ticket: int) -> Optional[float]:
        """Fetch the live MT5 position open price (filled price)."""
        if not MT5_AVAILABLE:
            return None
        try:
            pos = mt5.positions_get(ticket=ticket)
            if not pos:
                return None
            p = pos[0]
            return float(getattr(p, "price_open", 0.0) or 0.0) or None
        except Exception as e:
            logger.warning(f"get_position_open_price error ticket={ticket}: {e}")
            return None

    # ----------------------------------------------------------
    # 内部実装
    # ----------------------------------------------------------

    def _check_spread(self, symbol: str, max_spread_points: float) -> bool:
        if not MT5_AVAILABLE:
            return True
        try:
            tick = mt5.symbol_info_tick(symbol)
            info = mt5.symbol_info(symbol)
            if tick is None or info is None:
                return False
            spread = (tick.ask - tick.bid) / info.point
            ok = spread <= max_spread_points
            if not ok:
                logger.warning(
                    f"{symbol} spread={spread:.1f} > max={max_spread_points}"
                )
            return ok
        except Exception:
            return True

    def _adjust_stops_for_broker(
        self,
        symbol: str,
        direction: str,
        price: float,
        sl: float,
        tp: float,
    ) -> Tuple[float, float]:
        if not MT5_AVAILABLE or price <= 0:
            return sl, tp

        try:
            info = mt5.symbol_info(symbol)
            if info is None:
                return sl, tp

            point = float(getattr(info, "point", 0.0) or 0.0)
            if point <= 0:
                return sl, tp

            stops_level = float(getattr(info, "trade_stops_level", 0) or 0)
            freeze_level = float(getattr(info, "trade_freeze_level", 0) or 0)
            min_points = max(stops_level, freeze_level)
            if min_points <= 0:
                return sl, tp

            min_dist = (min_points + STOP_LEVEL_BUFFER_POINTS) * point
            old_sl, old_tp = sl, tp

            if direction == "buy":
                sl = min(sl, price - min_dist) if sl > 0 else 0.0
                tp = max(tp, price + min_dist) if tp > 0 else 0.0
            else:
                sl = max(sl, price + min_dist) if sl > 0 else 0.0
                tp = min(tp, price - min_dist) if tp > 0 else 0.0

            digits = int(getattr(info, "digits", 0) or 0)
            if digits <= 0:
                digits = max(0, int(round(-1 * math.log10(point))))

            sl = round(sl, digits) if sl > 0 else sl
            tp = round(tp, digits) if tp > 0 else tp

            if abs(sl - old_sl) > point / 2 or abs(tp - old_tp) > point / 2:
                logger.warning(
                    f"{symbol} SL/TP adjusted to broker stop level: "
                    f"sl {old_sl:.5f}->{sl:.5f}, tp {old_tp:.5f}->{tp:.5f}, "
                    f"min_points={min_points}+{STOP_LEVEL_BUFFER_POINTS}"
                )

            return sl, tp
        except Exception as e:
            logger.warning(f"{symbol} stop-level adjustment failed: {e}")
            return sl, tp

    def _check_position_limit(self) -> bool:
        if not MT5_AVAILABLE:
            return True
        positions = mt5.positions_get()
        count = len(positions) if positions else 0
        return count < MAX_POSITIONS

    def _resolve_open_position_ticket(
        self,
        result,
        symbol: str,
        direction: str,
        comment: str,
    ) -> Optional[int]:
        """Resolve order/deal result to the live MT5 position ticket."""
        order_ticket = getattr(result, "order", None)
        deal_ticket = getattr(result, "deal", None)

        for candidate in (order_ticket, deal_ticket):
            if not candidate:
                continue
            positions = mt5.positions_get(ticket=candidate)
            if positions:
                return int(positions[0].ticket)

        positions = mt5.positions_get(symbol=symbol)
        if not positions:
            logger.warning(
                f"Order completed for {symbol}, but live position ticket could "
                f"not be resolved. Falling back to order={order_ticket}."
            )
            return int(order_ticket) if order_ticket else None

        expected_type = 0 if direction == "buy" else 1
        expected_comment = comment[:31]

        def is_matching_position(p) -> bool:
            if getattr(p, "type", None) != expected_type:
                return False
            if getattr(p, "magic", None) != EXECUTION_MAGIC_NUMBER:
                return False
            pos_comment = getattr(p, "comment", "")
            return not expected_comment or pos_comment == expected_comment

        matches = [p for p in positions if is_matching_position(p)]
        if not matches:
            matches = [
                p for p in positions
                if getattr(p, "type", None) == expected_type
                and getattr(p, "magic", None) == EXECUTION_MAGIC_NUMBER
            ]
        if not matches:
            matches = list(positions)

        latest = max(matches, key=lambda p: getattr(p, "time", 0))
        return int(latest.ticket)

    def _mock_open(self, symbol: str, direction: str, lot: float) -> int:
        import random
        ticket = random.randint(100000, 999999)
        logger.info(
            f"[MOCK] Open {symbol} {direction} lot={lot:.2f} ticket={ticket}"
        )
        return ticket
