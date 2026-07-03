"""
erc_allocator.py - ERC ポートフォリオ配分 & ポジションサイジング

【変更履歴】
v1.1 (2026-05-26): utcnow 修正
v1.3 (2026-05-28):
  - 問題①: calculate() に LOT_SAFETY_MAX による絶対上限ガードを追加
  - 問題⑤: WEIGHT_BOUND_HIGH が config で 0.30 に変更されたことで
            ERC の偏りが自動的に抑制される（allocator 側の変更なし）
"""

import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

try:
    from scipy.optimize import minimize
    SCIPY_AVAILABLE = True
except ImportError:
    minimize = None
    SCIPY_AVAILABLE = False
    logging.warning("scipy not installed. ERC will use inverse-vol fallback.")

from config import (
    WEIGHT_BOUND_LOW, WEIGHT_BOUND_HIGH,
    ERC_SMOOTH_OLD, ERC_SMOOTH_NEW,
    INITIAL_LOT, MAX_RISK_PER_TRADE,
    LOT_STEP, LOT_MIN, LOT_MAX,
    LOT_SAFETY_MAX,   # v1.3 追加
)

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ============================================================
# ERC アロケーター
# ============================================================

class ERCAllocator:
    """Equal Risk Contribution による資産配分（週次更新・平滑化付き）"""

    def __init__(self):
        self._weights: Dict[str, float]        = {}
        self._last_updated: Optional[datetime]  = None

    def update(
        self,
        returns_dict: Dict[str, pd.Series],
        force: bool = False,
    ) -> Dict[str, float]:
        if not force and not self._needs_update():
            return self._weights

        symbols = [s for s, r in returns_dict.items() if len(r.dropna()) >= 20]
        if len(symbols) < 2:
            logger.warning("Insufficient symbols for ERC. Using equal weights.")
            n = max(len(returns_dict), 1)
            return {s: 1.0 / n for s in returns_dict}

        ret_df = pd.DataFrame({s: returns_dict[s] for s in symbols}).dropna()
        if len(ret_df) < 20:
            n = len(symbols)
            return {s: 1.0 / n for s in symbols}

        cov = ret_df.cov().values
        new_weights = self._solve_erc(cov, symbols)

        if self._weights:
            smoothed = {}
            for s in symbols:
                old_w = self._weights.get(s, new_weights.get(s, 1.0 / len(symbols)))
                new_w = new_weights.get(s, 1.0 / len(symbols))
                smoothed[s] = ERC_SMOOTH_OLD * old_w + ERC_SMOOTH_NEW * new_w
            total = sum(smoothed.values())
            self._weights = {s: w / total for s, w in smoothed.items()}
        else:
            self._weights = new_weights

        self._last_updated = _now()
        logger.info(f"ERC weights updated: {self._weights}")
        return self._weights

    def get_weight(self, symbol: str) -> float:
        if not self._weights:
            return 0.20
        return self._weights.get(symbol, 0.0)

    def _solve_erc(
        self, cov: np.ndarray, symbols: List[str]
    ) -> Dict[str, float]:
        n  = len(symbols)
        w0 = np.ones(n) / n

        def risk_contribution(w):
            pv  = float(w @ cov @ w)
            mrc = cov @ w
            rc  = w * mrc
            return rc / (np.sqrt(pv) + 1e-10)

        def objective(w):
            rc     = risk_contribution(w)
            target = 1.0 / n
            return float(np.sum((rc - target) ** 2))

        # WEIGHT_BOUND_HIGH が config 側で 0.30 に変更されているため
        # 自動的に1銘柄への集中が抑制される
        bounds      = [(WEIGHT_BOUND_LOW, WEIGHT_BOUND_HIGH)] * n
        low_bound = min(WEIGHT_BOUND_LOW, 1.0 / n)
        high_bound = max(WEIGHT_BOUND_HIGH, 1.0 / n)
        bounds = [(low_bound, high_bound)] * n
        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

        if not SCIPY_AVAILABLE:
            return self._fallback_weights(cov, symbols)

        try:
            result = minimize(
                objective, w0, method="SLSQP",
                bounds=bounds, constraints=constraints,
                options={"maxiter": 1000, "ftol": 1e-9},
            )
            weights = result.x if result.success else w0
        except Exception as e:
            logger.error(f"ERC optimization error: {e}")
            weights = w0

        weights = np.clip(weights, low_bound, high_bound)
        weights /= weights.sum()
        return {s: float(w) for s, w in zip(symbols, weights)}

    def _fallback_weights(
        self,
        cov: np.ndarray,
        symbols: List[str],
    ) -> Dict[str, float]:
        vols = np.sqrt(np.maximum(np.diag(cov), 1e-12))
        inv_vol = 1.0 / vols
        weights = inv_vol / inv_vol.sum()
        n = len(symbols)
        low_bound = min(WEIGHT_BOUND_LOW, 1.0 / n)
        high_bound = max(WEIGHT_BOUND_HIGH, 1.0 / n)
        weights = np.clip(weights, low_bound, high_bound)
        weights /= weights.sum()
        logged = {s: float(w) for s, w in zip(symbols, weights)}
        logger.warning(
            f"Using inverse-vol fallback weights: {logged}"
        )
        return logged

    def _needs_update(self) -> bool:
        if self._last_updated is None:
            return True
        return (_now() - self._last_updated).days >= 7


# ============================================================
# ポジションサイジング
# ============================================================

class PositionSizer:
    """
    最終ロットを決定する。
    Final lot = MIN(risk_based, volatility_adjusted, margin_constrained, LOT_SAFETY_MAX)

    v1.3: LOT_SAFETY_MAX による絶対上限ガードを追加（問題①）
    """

    def __init__(self):
        self._adaptive_lot_factor = 1.0
        self._logged_tick_fallback: set = set()

    def calculate(
        self,
        account_info:  dict,
        symbol_info:   dict,
        atr_price:     float,
        erc_weight:    float,
        sl_distance:   float,
        system_state:  str = "NORMAL",
    ) -> float:
        balance       = account_info.get("balance", 10000.0)
        equity        = account_info.get("equity", balance)
        free_margin   = account_info.get("free_margin", balance)
        contract_size = symbol_info.get("contract_size", 100000.0)
        tick_size     = float(symbol_info.get("tick_size", 0.0) or 0.0)
        tick_value    = float(symbol_info.get("tick_value", 0.0) or 0.0)
        lot_min       = symbol_info.get("lot_min", LOT_MIN)
        lot_max_sym   = symbol_info.get("lot_max", LOT_MAX)
        margin_init   = symbol_info.get("margin_initial", 1000.0)

        # Value per 1.0 price unit move for 1.0 lot.
        # Prefer tick_value/tick_size when available (robust across CFDs/indices/commodities).
        # Fallback to contract_size (FX-like assumption).
        symbol = str(symbol_info.get("symbol", "") or "")
        using_tick_valuation = bool(tick_size > 0 and tick_value > 0)
        if using_tick_valuation:
            value_per_price_unit = self.value_per_price_unit(symbol_info)
        else:
            value_per_price_unit = self.value_per_price_unit(symbol_info)
            # Log fallback once per symbol to avoid noisy logs.
            if symbol and symbol not in self._logged_tick_fallback:
                self._logged_tick_fallback.add(symbol)
                logger.warning(
                    f"[{symbol}] tick_value/tick_size unavailable (tick_value={tick_value}, "
                    f"tick_size={tick_size}). Falling back to contract_size={contract_size} "
                    "for lot sizing. Risk may be mis-estimated on CFDs/indices/commodities."
                )

        # 1. リスクベース
        risk_amount = equity * MAX_RISK_PER_TRADE * erc_weight
        lot_risk = (
            risk_amount / (sl_distance * value_per_price_unit)
            if sl_distance > 0 else INITIAL_LOT
        )

        # 2. ボラティリティ調整
        target_risk_per_lot = atr_price * value_per_price_unit
        lot_vol = (
            (equity * 0.01) / target_risk_per_lot
            if target_risk_per_lot > 0 else INITIAL_LOT
        )

        # 3. マージン制約
        lot_margin = (
            free_margin * 0.2 / margin_init
            if margin_init > 0 else LOT_MAX
        )

        # システム状態係数
        state_factor = {
            "NORMAL":  1.0,
            "WARNING": 0.8,
            "DEFENSE": 0.5,
            "STOP":    0.0,
        }.get(system_state, 1.0)

        raw_lot = min(lot_risk, lot_vol, lot_margin)
        raw_lot = max(raw_lot, INITIAL_LOT)
        raw_lot *= state_factor * self._adaptive_lot_factor

        # ロットステップに丸める
        lot = round(raw_lot / LOT_STEP) * LOT_STEP
        lot = max(lot_min, min(lot, lot_max_sym, LOT_MAX))

        logger.debug(
            f"[{symbol or 'UNKNOWN'}] Lot inputs: equity={equity:.2f} free_margin={free_margin:.2f} "
            f"erc_weight={erc_weight:.3f} sl_distance={sl_distance:.6g} atr_price={atr_price:.6g} "
            f"value_per_price_unit={value_per_price_unit:.6g} "
            f"(source={'tick_value/tick_size' if using_tick_valuation else 'contract_size'})"
        )

        # v1.3: 問題① 絶対ロット上限ガード
        # ポジションサイジングの計算ミスや異常値によるロット爆発を防ぐ
        if lot > LOT_SAFETY_MAX:
            logger.warning(
                f"Lot {lot:.2f} exceeds LOT_SAFETY_MAX={LOT_SAFETY_MAX}. "
                f"Capped to {LOT_SAFETY_MAX}."
            )
            lot = LOT_SAFETY_MAX

        logger.debug(
            f"[{symbol or 'UNKNOWN'}] Lot calc: risk={lot_risk:.6g} vol={lot_vol:.6g} "
            f"margin={lot_margin:.6g} state_factor={state_factor:.3g} "
            f"adaptive_factor={self._adaptive_lot_factor:.3g} final={lot:.2f}"
        )
        return lot

    @staticmethod
    def value_per_price_unit(symbol_info: dict) -> float:
        """Return PnL value for a 1.0 price move at 1.0 lot."""
        resolved_value = float(
            symbol_info.get("profit_value_per_price_unit", 0.0) or 0.0
        )
        if resolved_value > 0:
            return resolved_value
        tick_size = float(symbol_info.get("tick_size", 0.0) or 0.0)
        tick_value = float(symbol_info.get("tick_value", 0.0) or 0.0)
        profit_to_account_rate = float(
            symbol_info.get("profit_to_account_rate", 1.0) or 1.0
        )
        if tick_size > 0 and tick_value > 0:
            return (tick_value / tick_size) * profit_to_account_rate
        return (
            float(symbol_info.get("contract_size", 100000.0) or 100000.0)
            * profit_to_account_rate
        )

    @classmethod
    def estimate_sl_loss(
        cls,
        lot: float,
        sl_distance: float,
        symbol_info: dict,
    ) -> float:
        if lot <= 0 or sl_distance <= 0:
            return 0.0
        return lot * sl_distance * cls.value_per_price_unit(symbol_info)

    @classmethod
    def lot_for_loss_amount(
        cls,
        max_loss_amount: float,
        sl_distance: float,
        symbol_info: dict,
    ) -> float:
        value_per_price_unit = cls.value_per_price_unit(symbol_info)
        if max_loss_amount <= 0 or sl_distance <= 0 or value_per_price_unit <= 0:
            return 0.0
        return max_loss_amount / (sl_distance * value_per_price_unit)

    def update_adaptive_factor(self, factor: float):
        self._adaptive_lot_factor = np.clip(factor, 0.6, 1.4)
        logger.info(
            f"PositionSizer adaptive factor → {self._adaptive_lot_factor:.2f}"
        )
