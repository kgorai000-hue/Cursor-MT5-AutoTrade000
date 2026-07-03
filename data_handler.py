"""
data_handler.py - MT5データ取得・管理モジュール

【変更履歴】
v1.1 (2026-05-26):
  - get_account_info(): margin_level が 0 の場合に 99999.0 を返すよう修正
    （ポジションなし時に MT5 が 0 を返す仕様への対処）
  - datetime.utcnow() → datetime.now(timezone.utc) に統一（DeprecationWarning 対策）
"""

import os
import time
import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional

import zlib
import numpy as np
import pandas as pd

from mt5_runtime import MT5_AVAILABLE, mt5

from config import (
    TF_MAP, ASSET_GROUPS, TF_REGIME, TF_DECISION, TF_EXECUTION,
    EXECUTION_RETRY_MAX, EXECUTION_RETRY_WAIT,
)
from error_handler import ErrorHandler

logger = logging.getLogger(__name__)


def _now() -> datetime:
    """タイムゾーン情報なしの現在UTC時刻（後方互換用）"""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class MT5Connection:
    """MT5接続管理"""

    def __init__(
        self,
        login: int = 0,
        password: str = "",
        server: str = "",
        terminal_path: str = "",
    ):
        self.login         = login
        self.password      = password
        self.server        = server
        self.terminal_path = terminal_path or os.getenv("MT5_PATH", "")
        self.connected     = False

    def connect(self) -> bool:
        if not MT5_AVAILABLE:
            logger.warning("MT5 not available – simulation mode")
            self.connected = True
            return True

        if self.terminal_path:
            logger.info(f"Initializing MT5 terminal: {self.terminal_path}")
            initialized = mt5.initialize(self.terminal_path)
        else:
            initialized = mt5.initialize()

        if not initialized:
            logger.error(f"MT5 initialize failed: {mt5.last_error()}")
            return False
        if self.login:
            ok = mt5.login(self.login, password=self.password, server=self.server)
            if not ok:
                logger.error(f"MT5 login failed: {mt5.last_error()}")
                return False
        self.connected = True
        info = mt5.account_info()
        logger.info(f"MT5 connected | account={info.login} balance={info.balance}")
        return True

    def disconnect(self):
        if MT5_AVAILABLE and self.connected:
            mt5.shutdown()
        self.connected = False
        logger.info("MT5 disconnected")

    def is_connected(self) -> bool:
        if not MT5_AVAILABLE:
            return self.connected
        return mt5.terminal_info() is not None

    def reconnect(self) -> bool:
        logger.warning("Attempting MT5 reconnect...")
        self.disconnect()
        time.sleep(3)
        return self.connect()


class DataHandler:
    """OHLCV データ取得・キャッシュ管理"""

    def __init__(self, connection: MT5Connection):
        self.conn  = connection
        self._cache: Dict[str, pd.DataFrame] = {}
        self._cache_ts: Dict[str, datetime]  = {}
        self.cache_ttl_sec = 60
        self.error_handler = ErrorHandler()

    # ----------------------------------------------------------
    # 公開 API
    # ----------------------------------------------------------

    def get_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        n_bars: int = 500,
        force_refresh: bool = False,
        start_pos: int = 0,
    ) -> Optional[pd.DataFrame]:
        start_pos = max(0, int(start_pos))
        key = f"{symbol}_{timeframe}_{int(n_bars)}_{start_pos}"
        now = _now()

        if (
            not force_refresh
            and key in self._cache
            and (now - self._cache_ts[key]).total_seconds() < self.cache_ttl_sec
        ):
            return self._cache[key]

        df = self._fetch_ohlcv(symbol, timeframe, n_bars, start_pos=start_pos)
        if df is not None:
            self._cache[key]    = df
            self._cache_ts[key] = now
        return df

    def get_all_symbols_ohlcv(
        self, timeframe: str, n_bars: int = 500
    ) -> Dict[str, pd.DataFrame]:
        """全シンボルのOHLCVデータを並列取得"""
        import concurrent.futures
        
        result: Dict[str, pd.DataFrame] = {}
        symbols = []
        for group, info in ASSET_GROUPS.items():
            symbols.extend(info["symbols"])
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            future_to_symbol = {
                executor.submit(self.get_ohlcv, sym, timeframe, n_bars): sym
                for sym in symbols
            }
            
            for future in concurrent.futures.as_completed(future_to_symbol):
                symbol = future_to_symbol[future]
                try:
                    df = future.result()
                    if df is not None:
                        result[symbol] = df
                    else:
                        logger.warning(f"No data for {symbol} {timeframe}")
                except Exception as e:
                    logger.error(f"Error fetching data for {symbol}: {e}")
        
        return result

    def get_account_info(self) -> Optional[dict]:
        """
        口座情報を取得。
        【修正】margin_level が 0 の場合は 99999.0 を返す。
        MT5 はポジションがないとき margin_level = 0 を返す仕様があり、
        そのまま使うとマージン危険域の誤判定が起きるため。
        """
        if not MT5_AVAILABLE:
            return self._mock_account_info()

        info = mt5.account_info()
        if info is None:
            logger.error("Failed to get account info")
            return None

        # ポジションなし時は 0 が返る → 安全な大きな値に置き換え
        raw_margin_level = info.margin_level
        margin_level = raw_margin_level if raw_margin_level > 0 else 99999.0

        if raw_margin_level == 0:
            positions = mt5.positions_get()
            n_pos = len(positions) if positions else 0
            if n_pos > 0:
                # ポジションがあるのに0は本当に危険
                logger.warning(
                    f"margin_level=0 with {n_pos} open positions! "
                    "Treating as critical."
                )
                margin_level = 0.0
            else:
                logger.debug(
                    "margin_level=0 but no open positions – using 99999.0"
                )

        return {
            "login":        info.login,
            "balance":      info.balance,
            "equity":       info.equity,
            "margin":       info.margin,
            "free_margin":  info.margin_free,
            "margin_level": margin_level,
            "profit":       info.profit,
            "leverage":     info.leverage,
            "currency":     info.currency,
        }

    def get_symbol_info(self, symbol: str) -> Optional[dict]:
        if not MT5_AVAILABLE:
            return self._mock_symbol_info(symbol)
        info = mt5.symbol_info(symbol)
        if info is None:
            logger.warning(f"Symbol info not found: {symbol}")
            return None
        tick = mt5.symbol_info_tick(symbol)
        spread = (tick.ask - tick.bid) / info.point if tick else 0
        margin_per_lot = self._margin_per_lot(symbol, info, tick)
        return {
            "symbol":          symbol,
            "bid":             tick.bid if tick else 0,
            "ask":             tick.ask if tick else 0,
            "spread_points":   spread,
            "point":           info.point,
            "digits":          info.digits,
            "lot_min":         info.volume_min,
            "lot_max":         info.volume_max,
            "lot_step":        info.volume_step,
            "contract_size":   info.trade_contract_size,
            "margin_initial":  info.margin_initial,
            "margin_per_lot":  margin_per_lot,
            # For robust sizing/PnL across CFDs/indices/commodities.
            # These fields may be 0 depending on broker/symbol settings.
            "tick_size":       getattr(info, "trade_tick_size", 0.0),
            "tick_value":      getattr(info, "trade_tick_value", 0.0),
            "stops_level":     getattr(info, "trade_stops_level", 0),
            "freeze_level":    getattr(info, "trade_freeze_level", 0),
            "currency_profit": info.currency_profit,
            "profit_to_account_rate": self._profit_to_account_rate(info.currency_profit),
        }

    @staticmethod
    def _margin_per_lot(symbol: str, info, tick) -> float:
        if not MT5_AVAILABLE:
            return 0.0

        fallback = float(getattr(info, "margin_initial", 0.0) or 0.0)
        price = float(getattr(tick, "ask", 0.0) or getattr(tick, "bid", 0.0) or 0.0)
        try:
            calc = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, symbol, 1.0, price)
            if calc is not None and calc > 0:
                return float(calc)
        except Exception as ex:
            logger.debug(f"order_calc_margin failed for {symbol}: {ex}")
        return fallback

    def _profit_to_account_rate(self, profit_currency: str) -> float:
        if not MT5_AVAILABLE:
            return 1.0
        try:
            account = mt5.account_info()
            account_currency = getattr(account, "currency", "") if account else ""
            return self._currency_conversion_rate(profit_currency, account_currency)
        except Exception as ex:
            logger.warning(
                f"Could not resolve profit currency conversion for {profit_currency}: {ex}"
            )
            return 1.0

    def _currency_conversion_rate(self, from_currency: str, to_currency: str) -> float:
        from_currency = str(from_currency or "").upper()
        to_currency = str(to_currency or "").upper()
        if not from_currency or not to_currency or from_currency == to_currency:
            return 1.0

        direct = self._direct_currency_rate(from_currency, to_currency)
        if direct is not None:
            return direct

        inverse = self._direct_currency_rate(to_currency, from_currency)
        if inverse is not None and inverse > 0:
            return 1.0 / inverse

        if from_currency != "USD" and to_currency != "USD":
            to_usd = self._currency_conversion_rate(from_currency, "USD")
            usd_to_target = self._currency_conversion_rate("USD", to_currency)
            cross = to_usd * usd_to_target
            if cross > 0:
                return cross

        logger.warning(
            f"Currency conversion not found: {from_currency}->{to_currency}. "
            "Using 1.0; lot risk may be mis-estimated."
        )
        return 1.0

    def _direct_currency_rate(self, base: str, quote: str) -> Optional[float]:
        pair = f"{base}{quote}"
        candidates = [pair]
        try:
            symbols = mt5.symbols_get()
            if symbols:
                candidates.extend(
                    s.name for s in symbols
                    if str(getattr(s, "name", "")).upper().startswith(pair)
                    and s.name not in candidates
                )
        except Exception:
            pass

        for symbol in candidates:
            info = mt5.symbol_info(symbol)
            if info is None:
                continue
            if not getattr(info, "visible", True):
                mt5.symbol_select(symbol, True)
            tick = mt5.symbol_info_tick(symbol)
            bid = float(getattr(tick, "bid", 0.0) or 0.0) if tick else 0.0
            ask = float(getattr(tick, "ask", 0.0) or 0.0) if tick else 0.0
            if bid > 0 and ask > 0:
                return (bid + ask) / 2.0
        return None

    def get_open_positions(self) -> List[dict]:
        if not MT5_AVAILABLE:
            return []
        positions = mt5.positions_get()
        if positions is None:
            return []
        result = []
        for p in positions:
            result.append({
                "ticket":     p.ticket,
                "symbol":     p.symbol,
                "type":       "buy" if p.type == 0 else "sell",
                "volume":     p.volume,
                "price_open": p.price_open,
                "sl":         p.sl,
                "tp":         p.tp,
                "profit":     p.profit,
                # Use naive UTC to match the rest of the system's _now() convention.
                "time_open":  datetime.fromtimestamp(p.time, tz=timezone.utc).replace(tzinfo=None),
                "magic":      p.magic,
                "comment":    getattr(p, "comment", ""),
            })
        return result

    def get_closed_position_result(self, ticket: int) -> dict:
        """Return realized PnL and close reason for a closed MT5 position."""
        if not MT5_AVAILABLE:
            return {
                "profit": 10.0,
                "reason": "MOCK_CLOSE",
                "history_found": True,
            }

        try:
            deals = mt5.history_deals_get(position=ticket)
            if deals is None:
                logger.warning(
                    f"Could not retrieve trade history for ticket {ticket}: "
                    f"{mt5.last_error()}"
                )
                return {
                    "profit": 0.0,
                    "reason": "no_history",
                    "history_found": False,
                }

            deals = list(deals)
            if not deals:
                logger.warning(
                    f"Trade history is empty for closed position ticket {ticket}."
                )
                return {
                    "profit": 0.0,
                    "reason": "no_history",
                    "history_found": False,
                }

            profit = sum(
                float(getattr(d, "profit", 0.0))
                + float(getattr(d, "swap", 0.0))
                + float(getattr(d, "commission", 0.0))
                for d in deals
            )
            close_deals = [
                d for d in deals
                if getattr(d, "entry", None) == mt5.DEAL_ENTRY_OUT
            ]
            reason = "history_closed"
            if close_deals:
                reason_code = getattr(close_deals[-1], "reason", None)
                reason = self._deal_reason_label(reason_code)

            return {
                "profit": profit,
                "reason": reason,
                "history_found": True,
            }
        except Exception as ex:
            logger.error(
                f"Error querying MT5 history for ticket {ticket}: {ex}",
                exc_info=True,
            )
            return {
                "profit": 0.0,
                "reason": "history_error",
                "history_found": False,
            }

    @staticmethod
    def _deal_reason_label(reason_code) -> str:
        reason_map = {
            getattr(mt5, "DEAL_REASON_SL", 3): "SL",
            getattr(mt5, "DEAL_REASON_TP", 4): "TP",
            getattr(mt5, "DEAL_REASON_CLIENT", 0): "CLIENT",
            getattr(mt5, "DEAL_REASON_MOBILE", 1): "MOBILE",
            getattr(mt5, "DEAL_REASON_WEB", 2): "WEB",
            getattr(mt5, "DEAL_REASON_EXPERT", 3): "EXPERT",
        }
        return reason_map.get(reason_code, f"OUT(reason={reason_code})")

    def get_spread(self, symbol: str) -> float:
        info = self.get_symbol_info(symbol)
        return info["spread_points"] if info else 999.0

    def get_profit_value_per_price_unit(
        self,
        symbol: str,
        reference_price: float = 0.0,
    ) -> Optional[float]:
        """Return 1-lot PnL per 1.0 price move in the account currency."""
        if not MT5_AVAILABLE:
            return None
        try:
            info = mt5.symbol_info(symbol)
            if info is None:
                return None
            point = float(getattr(info, "point", 0.0) or 0.0)
            tick_size = float(getattr(info, "trade_tick_size", 0.0) or 0.0)
            step = tick_size if tick_size > 0 else point
            if step <= 0:
                return None

            price = float(reference_price or 0.0)
            if price <= 0:
                tick = mt5.symbol_info_tick(symbol)
                bid = float(getattr(tick, "bid", 0.0) or 0.0) if tick else 0.0
                ask = float(getattr(tick, "ask", 0.0) or 0.0) if tick else 0.0
                price = (
                    (bid + ask) / 2.0
                    if bid > 0 and ask > 0
                    else max(bid, ask)
                )
            if price <= 0:
                return None

            values = []
            scenarios = (
                (mt5.ORDER_TYPE_BUY, price + step),
                (mt5.ORDER_TYPE_SELL, price - step),
            )
            for order_type, close_price in scenarios:
                profit = mt5.order_calc_profit(
                    order_type,
                    symbol,
                    1.0,
                    price,
                    close_price,
                )
                if profit is None:
                    continue
                value = abs(float(profit)) / step
                if np.isfinite(value) and value > 0:
                    values.append(value)
            return float(sum(values) / len(values)) if values else None
        except Exception as ex:
            logger.warning(
                "order_calc_profit valuation failed for %s at %.8f: %s",
                symbol,
                reference_price,
                ex,
            )
            return None

    def get_normal_spread(self, symbol: str, lookback_bars: int = 100) -> float:
        df = self.get_ohlcv(symbol, TF_DECISION, lookback_bars)
        if df is None or df.empty:
            return 5.0
        avg_range = (df["high"] - df["low"]).mean()
        info = self.get_symbol_info(symbol)
        point = info["point"] if info else 0.0001
        return avg_range / point * 0.05

    # ----------------------------------------------------------
    # 内部実装
    # ----------------------------------------------------------

    def _fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        n_bars: int,
        start_pos: int = 0,
    ) -> Optional[pd.DataFrame]:
        tf_const = self._resolve_tf(timeframe)
        for attempt in range(EXECUTION_RETRY_MAX):
            try:
                if not MT5_AVAILABLE:
                    total_bars = n_bars + max(0, int(start_pos))
                    df = self._generate_mock_data(symbol, total_bars)
                    end = len(df) - max(0, int(start_pos))
                    start = max(0, end - n_bars)
                    return df.iloc[start:end].copy()
                rates = mt5.copy_rates_from_pos(
                    symbol,
                    tf_const,
                    max(0, int(start_pos)),
                    n_bars,
                )
                if rates is None or len(rates) == 0:
                    logger.warning(
                        f"No rates for {symbol} {timeframe} "
                        f"(attempt {attempt+1}): {mt5.last_error()}"
                    )
                    time.sleep(EXECUTION_RETRY_WAIT)
                    continue
                df = pd.DataFrame(rates)
                df["time"] = pd.to_datetime(df["time"], unit="s")
                df.set_index("time", inplace=True)
                df.rename(
                    columns={"tick_volume": "volume"},
                    inplace=True,
                )
                columns = ["open", "high", "low", "close", "volume"]
                if "spread" in df.columns:
                    columns.append("spread")
                df = df[columns].astype(float)
                df.sort_index(inplace=True)
                return df
            except Exception as e:
                logger.error(f"_fetch_ohlcv error {symbol}: {e}")
                time.sleep(EXECUTION_RETRY_WAIT)
        return None

    def _resolve_tf(self, timeframe: str):
        if not MT5_AVAILABLE:
            return TF_MAP.get(timeframe, 15)
        tf_dict = {
            "M1":  mt5.TIMEFRAME_M1,
            "M5":  mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "M30": mt5.TIMEFRAME_M30,
            "H1":  mt5.TIMEFRAME_H1,
            "H4":  mt5.TIMEFRAME_H4,
            "D1":  mt5.TIMEFRAME_D1,
        }
        return tf_dict.get(timeframe, mt5.TIMEFRAME_M15)

    # ----------------------------------------------------------
    # モックデータ
    # ----------------------------------------------------------

    def _generate_mock_data(
        self,
        symbol: str,
        n_bars: int,
        end_time: Optional[datetime] = None,
    ) -> pd.DataFrame:
        # Stable seed across processes/runs for reproducible backtests.
        # (Built-in hash() is salted per-process and would break reproducibility.)
        np.random.seed(zlib.crc32(symbol.encode("utf-8")) & 0x7FFFFFFF)
        price = 100.0
        prices = [price]
        for _ in range(n_bars - 1):
            price *= np.exp(np.random.normal(0, 0.001))
            prices.append(price)
        prices = np.array(prices)
        highs  = prices * (1 + np.abs(np.random.normal(0, 0.002, n_bars)))
        lows   = prices * (1 - np.abs(np.random.normal(0, 0.002, n_bars)))
        idx = pd.date_range(end=end_time or _now(), periods=n_bars, freq="15min")
        return pd.DataFrame(
            {"open": prices, "high": highs, "low": lows,
             "close": prices,
             "volume": np.random.randint(100, 10000, n_bars).astype(float),
             "spread": np.ones(n_bars, dtype=float)},
            index=idx,
        )

    def _mock_account_info(self) -> dict:
        return {
            "login": self.conn.login,
            "balance": 10000.0, "equity": 10000.0, "margin": 0.0,
            "free_margin": 10000.0, "margin_level": 99999.0,
            "profit": 0.0, "leverage": 100, "currency": "USD",
        }

    def _mock_symbol_info(self, symbol: str) -> dict:
        return {
            "symbol": symbol, "bid": 1.1000, "ask": 1.1001,
            "spread_points": 1.0, "point": 0.00001, "digits": 5,
            "lot_min": 0.01, "lot_max": 100.0, "lot_step": 0.01,
            "contract_size": 100000.0, "margin_initial": 1000.0,
            "margin_per_lot": 1000.0,
            "tick_size": 0.0, "tick_value": 0.0,
            "stops_level": 0, "freeze_level": 0,
            "currency_profit": "USD",
            "profit_to_account_rate": 1.0,
        }
