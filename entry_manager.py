"""
entry_manager.py - エントリー判断モジュール

【変更履歴】
v1.0 (2026-06-02): main.pyからエントリー判断機能を分離
"""

import logging
from datetime import datetime, timezone
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

from config import (
    ASSET_GROUPS, FORWARD_LOT, LOT_SAFETY_MAX,
    FORWARD_CYCLE_RISK_PCT, FORWARD_LOT_MODE,
    FORWARD_HIGH_VOL_LOT_FACTOR, FORWARD_HIGH_VOL_MAX_LOT,
    FORWARD_LOT_SAFETY_MAX, FORWARD_MARGIN_UTILIZATION,
    FORWARD_NON_RANGE_LOT_FACTOR, FORWARD_RANGE_LOT_FACTOR,
    FORWARD_RANGE_MAX_LOT,
    FORWARD_RISK_UTILIZATION,
    FORWARD_RISK_PER_TRADE_PCT,
    RANGE_DISABLED_SYMBOLS,
    RANGE_MIN_EDGE_SCORE, RANGE_UNFAVORABLE_ENTRY_FILTER_ENABLED,
    REGIME_DISABLED_SYMBOLS,
    LOT_STEP, LOT_MIN, LOT_MAX,
    MARKET_MON_OPEN_HOUR, MARKET_FRI_CLOSE_HOUR,
    SL_ATR_MULT, TP_ATR_MULT,
    STOP_LEVEL_BUFFER_POINTS,
)

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class EntryManager:
    """エントリー判断を担当"""

    def __init__(self, strategy_engine, sl_calculator, position_sizer, data_handler=None):
        self.strategy_eng = strategy_engine
        self.sl_calc = sl_calculator
        self.pos_sizer = position_sizer
        self.data_handler = data_handler
        self.range_filter_skips = 0
        self.range_symbol_filter_skips = 0
        self.regime_symbol_filter_skips = 0
        self.regime_symbol_filter_skips_by_pair = {}

    def is_market_hours(self) -> bool:
        """
        主要市場が開いている時間帯かを判定（UTC 基準）。

        除外する時間帯:
          - 土曜・日曜（終日）
          - 月曜 UTC 00:00 〜 MARKET_MON_OPEN_HOUR（市場閑散）
          - 金曜 MARKET_FRI_CLOSE_HOUR 〜 23:59（スプレッド拡大）

        FX は 24 時間取引だが、指数・コモディティは
        夜間・週末にスプレッドが異常拡大するため共通フィルターとする。
        """
        now = _now()
        weekday = now.weekday()   # 0=月, 1=火, ... 6=日

        if weekday == 6:   # 日曜
            return False
        if weekday == 5:   # 土曜
            return False

        hour = now.hour
        if weekday == 0 and hour < MARKET_MON_OPEN_HOUR:   # 月曜早朝
            return False
        if weekday == 4 and hour >= MARKET_FRI_CLOSE_HOUR:  # 金曜深夜
            return False

        return True

    def select_best_entry(
        self,
        group: str,
        features: Dict,
        regimes: Dict,
        account: Dict,
        erc_weights: Dict,
        state: str,
        adaptive_ctrl,
        forward_test: bool,
        *,
        candidate_symbols: Optional[Iterable[str]] = None,
        ignore_entry_filters: bool = False,
        ignore_regime_restrictions: bool = False,
        fx_trend_following: bool = False,
    ) -> Optional[Tuple]:
        """
        グループ内で最適なエントリー候補を選択。

        Returns:
            (symbol, direction, lot, sl, tp, score, regime) or None
        """
        symbols = (
            tuple(candidate_symbols)
            if candidate_symbols is not None
            else ASSET_GROUPS[group]["symbols"]
        )
        best = None
        best_score = -np.inf

        for sym in symbols:
            feat = features.get(sym)
            if feat is None:
                continue
            regime = regimes.get(sym, "RANGE")
            regime_key = str(regime).upper()
            if (
                not ignore_entry_filters
                and sym in REGIME_DISABLED_SYMBOLS.get(regime_key, ())
            ):
                self.regime_symbol_filter_skips += 1
                pair = f"{regime_key}:{sym}"
                self.regime_symbol_filter_skips_by_pair[pair] = (
                    self.regime_symbol_filter_skips_by_pair.get(pair, 0) + 1
                )
                logger.debug(
                    "[%s] %s entry skipped: symbol disabled for regime",
                    sym,
                    regime_key,
                )
                continue
            if (
                not ignore_entry_filters
                and
                regime_key == "RANGE"
                and sym in RANGE_DISABLED_SYMBOLS
            ):
                self.range_symbol_filter_skips += 1
                logger.debug(
                    "[%s] RANGE entry skipped: symbol disabled for RANGE",
                    sym,
                )
                continue

            if ignore_regime_restrictions:
                kwargs = {"ignore_regime_restrictions": True}
                if fx_trend_following:
                    kwargs["fx_trend_following"] = True
                result = self.strategy_eng.evaluate(
                    group,
                    sym,
                    feat,
                    regime,
                    adaptive_ctrl.threshold,
                    **kwargs,
                )
            else:
                if fx_trend_following:
                    result = self.strategy_eng.evaluate(
                        group,
                        sym,
                        feat,
                        regime,
                        adaptive_ctrl.threshold,
                        fx_trend_following=True,
                    )
                else:
                    result = self.strategy_eng.evaluate(
                        group,
                        sym,
                        feat,
                        regime,
                        adaptive_ctrl.threshold,
                    )
            if result is None:
                continue

            direction, score = result
            if score <= best_score:
                continue

            price = feat.get("close", 0.0)
            atr = feat.get("atr_raw", price * 0.001)
            si = self._get_symbol_info(sym)
            point = si["point"] if si else 0.00001
            min_stop_points = self._min_stop_points(si)
            sl, tp = self.sl_calc.calculate(
                direction, price, atr, point, min_stop_points=min_stop_points
            )
            sl_dist = abs(price - sl)
            if (
                not ignore_entry_filters
                and
                regime_key == "RANGE"
                and RANGE_UNFAVORABLE_ENTRY_FILTER_ENABLED
            ):
                range_metrics = self.range_entry_metrics(
                    direction, feat, price, sl, tp
                )
                if range_metrics["range_edge_score"] < RANGE_MIN_EDGE_SCORE:
                    self.range_filter_skips += 1
                    logger.debug(
                        "[%s] RANGE entry skipped: direction=%s "
                        "range_position=%.3f edge_score=%.3f minimum=%.3f",
                        sym,
                        direction,
                        range_metrics["range_position"],
                        range_metrics["range_edge_score"],
                        RANGE_MIN_EDGE_SCORE,
                    )
                    continue

            lot_mult = ASSET_GROUPS[group].get("lot_multiplier", 1.0)
            lot = self.pos_sizer.calculate(
                account_info=account,
                symbol_info=si or {},
                atr_price=atr,
                erc_weight=erc_weights.get(sym, 0.20),
                sl_distance=sl_dist,
                system_state=state,
            ) * lot_mult

            if forward_test:
                if FORWARD_LOT_MODE == "fixed":
                    lot = FORWARD_LOT
                else:
                    lot = self._apply_forward_dynamic_caps(
                        symbol=sym,
                        lot=lot,
                        sl_distance=sl_dist,
                        symbol_info=si,
                        account=account,
                        regime=regime,
                    )
                    if lot <= 0:
                        continue

            safety_max = (
                FORWARD_LOT_SAFETY_MAX
                if forward_test and FORWARD_LOT_MODE != "fixed"
                else LOT_SAFETY_MAX
            )
            lot = self._normalize_lot(
                sym,
                lot,
                si,
                round_down=(forward_test and FORWARD_LOT_MODE != "fixed"),
                safety_max=safety_max,
            )

            best = (sym, direction, lot, sl, tp, score, regime, atr, point)
            best_score = score

        return best

    def _get_symbol_info(self, symbol: str) -> Optional[dict]:
        """シンボル情報を取得"""
        if self.data_handler:
            return self.data_handler.get_symbol_info(symbol)
        return None

    @staticmethod
    def _min_stop_points(symbol_info: Optional[dict]) -> float:
        si = symbol_info or {}
        stops_level = float(si.get("stops_level", 0) or 0)
        freeze_level = float(si.get("freeze_level", 0) or 0)
        base = max(stops_level, freeze_level)
        return base + STOP_LEVEL_BUFFER_POINTS if base > 0 else 0.0

    @staticmethod
    def range_entry_metrics(
        direction: str,
        features: Optional[dict],
        entry_price: float,
        sl: float,
        tp: float,
    ) -> dict:
        feat = features or {}
        try:
            position = float(feat.get("range_position"))
        except (TypeError, ValueError):
            position = 0.5
        if not np.isfinite(position):
            position = 0.5
        position = float(np.clip(position, 0.0, 1.0))

        edge_score = 1.0 - position if direction == "buy" else position
        if edge_score >= 2.0 / 3.0:
            zone = "FAVORABLE_EDGE"
        elif edge_score >= 1.0 / 3.0:
            zone = "MIDDLE"
        else:
            zone = "UNFAVORABLE_EDGE"

        sl_distance = abs(float(entry_price) - float(sl))
        tp_distance = abs(float(tp) - float(entry_price))
        planned_rr = tp_distance / sl_distance if sl_distance > 0 else 0.0
        try:
            range_width_atr = float(feat.get("range_width_atr", 0.0) or 0.0)
        except (TypeError, ValueError):
            range_width_atr = 0.0
        if not np.isfinite(range_width_atr):
            range_width_atr = 0.0
        if not np.isfinite(planned_rr):
            planned_rr = 0.0
        return {
            "range_position": position,
            "range_edge_score": float(edge_score),
            "range_entry_zone": zone,
            "range_width_atr": range_width_atr,
            "planned_rr": float(planned_rr),
        }

    def _apply_forward_dynamic_caps(
        self,
        symbol: str,
        lot: float,
        sl_distance: float,
        symbol_info: Optional[dict],
        account: dict,
        regime: str,
    ) -> float:
        si = symbol_info or {}
        reference_equity = float(
            account.get("cycle_reference_equity")
            or account.get("equity")
            or account.get("balance")
            or 0.0
        )
        open_positions_risk = float(account.get("open_positions_risk", 0.0) or 0.0)
        if reference_equity <= 0 or sl_distance <= 0:
            return 0.0

        per_trade_limit = reference_equity * FORWARD_RISK_PER_TRADE_PCT
        cycle_limit = reference_equity * FORWARD_CYCLE_RISK_PCT
        remaining_cycle_risk = max(0.0, cycle_limit - open_positions_risk)
        regime_key = str(regime).upper()
        if regime_key == "RANGE":
            lot_factor = FORWARD_RANGE_LOT_FACTOR
        elif regime_key == "HIGH_VOL":
            lot_factor = FORWARD_HIGH_VOL_LOT_FACTOR
        else:
            lot_factor = FORWARD_NON_RANGE_LOT_FACTOR
        max_loss_amount = min(per_trade_limit, remaining_cycle_risk)
        target_loss_amount = max_loss_amount * FORWARD_RISK_UTILIZATION * lot_factor
        max_lot_by_loss = self.pos_sizer.lot_for_loss_amount(
            max_loss_amount, sl_distance, si
        )
        target_lot_by_loss = self.pos_sizer.lot_for_loss_amount(
            target_loss_amount, sl_distance, si
        )

        free_margin = float(account.get("free_margin", reference_equity) or 0.0)
        used_margin = float(account.get("margin", 0.0) or 0.0)
        margin_per_lot = float(
            si.get("margin_per_lot") or si.get("margin_initial") or 0.0
        )
        margin_budget = reference_equity * FORWARD_MARGIN_UTILIZATION
        remaining_margin_budget = max(0.0, margin_budget - used_margin)
        available_margin_budget = (
            min(free_margin, remaining_margin_budget)
            if free_margin > 0 else remaining_margin_budget
        )
        margin_lot = (
            available_margin_budget / margin_per_lot
            if margin_per_lot > 0 else FORWARD_LOT_SAFETY_MAX
        )
        lot_max = float(si.get("lot_max", LOT_MAX) or LOT_MAX)
        safety_max = min(FORWARD_LOT_SAFETY_MAX, LOT_MAX)
        max_allowed_lot = min(max_lot_by_loss, margin_lot, lot_max, LOT_MAX, safety_max)
        if regime_key == "RANGE" and FORWARD_RANGE_MAX_LOT > 0:
            max_allowed_lot = min(max_allowed_lot, FORWARD_RANGE_MAX_LOT)
        elif regime_key == "HIGH_VOL" and FORWARD_HIGH_VOL_MAX_LOT > 0:
            max_allowed_lot = min(max_allowed_lot, FORWARD_HIGH_VOL_MAX_LOT)
        min_lot = float(si.get("lot_min", LOT_MIN) or LOT_MIN)

        if max_allowed_lot < min_lot:
            logger.warning(
                f"[{symbol}] Dynamic forward lot skipped: min_lot={min_lot:.4f} "
                f"would exceed risk cap. max_allowed_lot={max_allowed_lot:.4f} "
                f"max_lot_by_loss={max_lot_by_loss:.4f} "
                f"margin_lot={margin_lot:.4f} max_loss={max_loss_amount:.2f} "
                f"open_risk={open_positions_risk:.2f} "
                f"margin_budget_remaining={remaining_margin_budget:.2f}"
            )
            return 0.0

        capped_lot = min(target_lot_by_loss, max_allowed_lot)
        estimated_loss = self.pos_sizer.estimate_sl_loss(
            capped_lot, sl_distance, si
        )
        logger.info(
            f"[{symbol}] Dynamic forward lot: calc={lot:.4f} "
            f"factor={lot_factor:.2f} target={target_lot_by_loss:.4f} "
            f"capped={capped_lot:.4f} max_allowed={max_allowed_lot:.4f} "
            f"est_sl_loss={estimated_loss:.2f} "
            f"per_trade_cap={per_trade_limit:.2f} "
            f"cycle_remaining={remaining_cycle_risk:.2f} "
            f"margin_lot={margin_lot:.4f} "
            f"margin_budget_remaining={remaining_margin_budget:.2f}"
        )
        return capped_lot

    @staticmethod
    def _normalize_lot(
        symbol: str,
        lot: float,
        symbol_info: Optional[dict],
        round_down: bool = False,
        safety_max: Optional[float] = None,
    ) -> float:
        si = symbol_info or {}
        lot_step = float(si.get("lot_step", LOT_STEP) or LOT_STEP)
        lot_min = float(si.get("lot_min", LOT_MIN) or LOT_MIN)
        lot_max = float(si.get("lot_max", LOT_MAX) or LOT_MAX)

        if lot_step <= 0:
            lot_step = LOT_STEP

        if round_down:
            normalized = np.floor((float(lot) + lot_step * 1e-9) / lot_step) * lot_step
        else:
            normalized = round(float(lot) / lot_step) * lot_step
        configured_safety_max = LOT_SAFETY_MAX if safety_max is None else safety_max
        effective_max = min(lot_max, LOT_MAX, configured_safety_max)
        adjusted = max(lot_min, min(normalized, effective_max))

        if abs(adjusted - lot) > 1e-12:
            logger.warning(
                f"[{symbol}] Lot adjusted from {lot:.4f} to {adjusted:.4f} "
                f"(step={lot_step}, min={lot_min}, max={effective_max})"
            )

        decimals = max(0, min(8, len(f"{lot_step:.8f}".rstrip("0").split(".")[-1])))
        return round(adjusted, decimals)
