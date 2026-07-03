"""
strategy_engine.py - 戦略エンジン＆グループスコアリング

【変更履歴】
v1.1 (2026-05-26): utcnow 修正
v1.2 (2026-05-27): tradeable フラグ対応
v1.3 (2026-05-28):
  - 問題③ エントリー方向一貫性チェックを追加
    _breakout() / _momentum_breakout() にて
    ma_slope と z_score が矛盾する場合はスコアを減点し、
    閾値未満なら見送る
"""

import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import (
    ASSET_GROUPS,
    SCORE_TREND_W, SCORE_VOL_W, SCORE_OPPORTUNITY_W,
    ENTRY_SCORE_TREND_W, ENTRY_SCORE_ADX_W, ENTRY_SCORE_AUTOCORR_W,
    MAX_GROUPS_ACTIVE,
)

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ============================================================
# グループスコアリング
# ============================================================

class GroupScorer:
    """
    全グループをスコアリング（監視）し、
    tradeable=True のグループのみエントリー候補として返す。
    """

    def score_group(
        self,
        group_name: str,
        features_by_symbol: Dict[str, dict],
        regimes_by_symbol: Dict[str, str],
    ) -> float:
        symbols = ASSET_GROUPS[group_name]["symbols"]
        scores = []
        for sym in symbols:
            feat = features_by_symbol.get(sym)
            if feat is None:
                continue
            s = self._symbol_score(feat, regimes_by_symbol.get(sym, "RANGE"))
            scores.append(s)
        return float(np.mean(scores)) if scores else 0.0

    def score_all_groups(
        self,
        features_by_symbol: Dict[str, dict],
        regimes_by_symbol:  Dict[str, str],
    ) -> Dict[str, float]:
        return {
            group: self.score_group(group, features_by_symbol, regimes_by_symbol)
            for group in ASSET_GROUPS
        }

    def select_top_groups(
        self,
        features_by_symbol: Dict[str, dict],
        regimes_by_symbol:  Dict[str, str],
        n: int = MAX_GROUPS_ACTIVE,
    ) -> List[str]:
        all_scores = self.score_all_groups(features_by_symbol, regimes_by_symbol)
        logger.info(f"Group scores (ALL / monitoring): {all_scores}")

        tradeable_groups = [
            g for g in ASSET_GROUPS
            if ASSET_GROUPS[g].get("tradeable", True)
        ]
        non_tradeable = [g for g in ASSET_GROUPS if g not in tradeable_groups]
        if non_tradeable:
            logger.info(f"Non-tradeable groups (monitor only): {non_tradeable}")

        sorted_tradeable = sorted(
            tradeable_groups,
            key=lambda g: all_scores[g],
            reverse=True,
        )
        top = sorted_tradeable[:n]
        logger.info(f"Selected tradeable groups (entry candidates): {top}")
        return top

    def _symbol_score(self, feat: dict, regime: str) -> float:
        ma_slope = feat.get("ma_slope", 0.0)
        adx      = feat.get("adx", 0.0)
        atr      = feat.get("atr", 0.0)
        z_score  = feat.get("z_score", 0.0)
        autocorr = feat.get("autocorr_lag1", 0.0)
        price    = feat.get("close", 1.0) or 1.0

        trend_score = abs(ma_slope) * adx * 100
        vol_score   = atr / (price + 1e-10) * 1000
        opp_score   = abs(z_score) + abs(autocorr)

        score = (
            SCORE_TREND_W       * trend_score +
            SCORE_VOL_W         * vol_score   +
            SCORE_OPPORTUNITY_W * opp_score
        )
        return max(0.0, float(score))


# ============================================================
# エントリー判定
# ============================================================

class StrategyEngine:
    """グループ×レジームに応じたエントリー方向・スコアを計算"""

    def evaluate(
        self,
        group_name: str,
        symbol:     str,
        features:   dict,
        regime:     str,
        threshold:  float = 0.5,
        ignore_regime_restrictions: bool = False,
        fx_trend_following: bool = False,
    ) -> Optional[Tuple[str, float]]:
        if group_name == "Group1":
            return self._momentum_breakout(
                features,
                regime,
                threshold,
                ignore_regime_restrictions,
            )
        elif group_name == "Group2":
            return self._hybrid(
                features,
                regime,
                threshold,
                ignore_regime_restrictions,
            )
        elif group_name == "Group3":
            if regime != "HIGH_VOL" and not ignore_regime_restrictions:
                return None
            return self._breakout(
                features,
                regime,
                threshold,
                ignore_regime_restrictions,
            )
        elif group_name == "Group4":
            if regime == "HIGH_VOL" and not ignore_regime_restrictions:
                return None
            if fx_trend_following and str(regime).upper() == "TREND":
                return self._fx_trend_following(
                    features,
                    regime,
                    threshold,
                    ignore_regime_restrictions,
                )
            return self._mean_reversion(
                features,
                regime,
                threshold,
                ignore_regime_restrictions,
            )
        elif group_name == "Group5":
            return self._breakout(
                features,
                regime,
                threshold * 1.2,
                ignore_regime_restrictions,
            )
        return None

    # ----------------------------------------------------------
    # 各戦略ロジック
    # ----------------------------------------------------------

    def _momentum_breakout(
        self,
        feat: dict,
        regime: str,
        threshold: float,
        ignore_regime_restrictions: bool = False,
        direction_override: Optional[str] = None,
    ) -> Optional[Tuple[str, float]]:
        ma_slope = feat.get("ma_slope", 0.0)
        adx      = feat.get("adx", 0.0)
        autocorr = feat.get("autocorr_lag1", 0.0)

        score = (
            ENTRY_SCORE_TREND_W    * abs(ma_slope) +
            ENTRY_SCORE_ADX_W      * adx +
            ENTRY_SCORE_AUTOCORR_W * abs(autocorr)
        )
        if (
            regime not in ("TREND", "HIGH_VOL")
            and not ignore_regime_restrictions
        ):
            score *= 0.5

        # --- v1.4 修正: エントリー方向の決定には正規化されていない生の ma_slope_raw を使用 ---
        ma_slope_raw = feat.get("ma_slope_raw", ma_slope)
        direction = (
            str(direction_override).lower()
            if direction_override
            else ("buy" if ma_slope_raw > 0 else "sell")
        )

        # --- v1.4 修正: 方向一貫性チェックには本来のZスコア（z_score_raw）を使用 ---
        z_score_raw = feat.get("z_score_raw", feat.get("z_score", 0.0))
        score = self._apply_direction_consistency(score, direction, z_score_raw)

        if score < threshold:
            return None
        return direction, score

    def _fx_trend_following(
        self,
        feat: dict,
        regime: str,
        threshold: float,
        ignore_regime_restrictions: bool = False,
    ) -> Optional[Tuple[str, float]]:
        try:
            h1_slope = float(feat.get("h1_ma_slope_raw"))
        except (TypeError, ValueError):
            return None
        if not np.isfinite(h1_slope) or abs(h1_slope) < 1e-12:
            return None

        direction = "buy" if h1_slope > 0 else "sell"
        return self._momentum_breakout(
            feat,
            regime,
            threshold,
            ignore_regime_restrictions,
            direction_override=direction,
        )

    def _mean_reversion(
        self,
        feat: dict,
        regime: str,
        threshold: float,
        ignore_regime_restrictions: bool = False,
    ) -> Optional[Tuple[str, float]]:
        z_score = feat.get("z_score", 0.0)
        score   = abs(z_score)
        if regime == "TREND" and not ignore_regime_restrictions:
            score *= 0.3
        if score < threshold:
            return None
        
        # --- v1.4 修正: 逆張りの方向決定には生の z_score_raw を使用 ---
        z_score_raw = feat.get("z_score_raw", z_score)
        return ("buy" if z_score_raw < 0 else "sell"), score

    def _breakout(
        self,
        feat: dict,
        regime: str,
        threshold: float,
        ignore_regime_restrictions: bool = False,
    ) -> Optional[Tuple[str, float]]:
        atr      = feat.get("atr", 0.0)
        ma_slope = feat.get("ma_slope", 0.0)
        z_score  = feat.get("z_score", 0.0)

        score = atr * 100 + abs(z_score) * 0.3
        if regime == "RANGE" and not ignore_regime_restrictions:
            return None

        # --- v1.4 修正: エントリー方向の決定には生の ma_slope_raw を使用 ---
        ma_slope_raw = feat.get("ma_slope_raw", ma_slope)
        direction = "buy" if ma_slope_raw > 0 else "sell"

        # --- v1.4 修正: 方向一貫性チェックには本来のZスコア（z_score_raw）を使用 ---
        z_score_raw = feat.get("z_score_raw", z_score)
        score = self._apply_direction_consistency(score, direction, z_score_raw)

        if score < threshold:
            return None
        return direction, score

    def _hybrid(
        self,
        feat: dict,
        regime: str,
        threshold: float,
        ignore_regime_restrictions: bool = False,
    ) -> Optional[Tuple[str, float]]:
        if regime in ("TREND", "HIGH_VOL"):
            return self._momentum_breakout(
                feat,
                regime,
                threshold,
                ignore_regime_restrictions,
            )
        return self._mean_reversion(
            feat,
            regime,
            threshold,
            ignore_regime_restrictions,
        )

    # ----------------------------------------------------------
    # 問題③: 方向一貫性チェック（共通ヘルパー）
    # ----------------------------------------------------------

    @staticmethod
    def _apply_direction_consistency(
        score: float, direction: str, z_score: float,
        penalty_threshold: float = 2.0,
        penalty_factor: float = 0.3,
    ) -> float:
        """
        エントリー方向と Z スコアが矛盾する場合にスコアを大幅減点する。

        買いシグナルなのに z_score > +2.0 → 上方に乖離しすぎ（高値掴みリスク）
        売りシグナルなのに z_score < -2.0 → 下方に乖離しすぎ（底値売りリスク）

        どちらも「方向に対してすでに出来上がっている」状態で追いかけるのはリスクが高い。
        penalty_factor（デフォルト 0.3）を掛けて閾値未満にさせ、見送りを促す。
        """
        if direction == "buy" and z_score > penalty_threshold:
            new_score = score * penalty_factor
            logger.debug(
                f"Direction consistency penalty: buy but z_score={z_score:.2f} "
                f"score {score:.3f} → {new_score:.3f}"
            )
            return new_score
        if direction == "sell" and z_score < -penalty_threshold:
            new_score = score * penalty_factor
            logger.debug(
                f"Direction consistency penalty: sell but z_score={z_score:.2f} "
                f"score {score:.3f} → {new_score:.3f}"
            )
            return new_score
        return score


# ============================================================
# SL / TP 計算
# ============================================================

class StopLossCalculator:
    """ATRベースの SL/TP 計算"""

    def calculate(
        self,
        direction:    str,
        entry_price:  float,
        atr:          float,
        symbol_point: float,
        sl_atr_mult:  float = 2.0,
        tp_atr_mult:  float = 3.0,
        min_stop_points: float = 0.0,
    ) -> Tuple[float, float]:
        if atr <= 0 or entry_price <= 0:
            sl_dist = 50  * symbol_point
            tp_dist = 100 * symbol_point
        else:
            sl_dist = atr * sl_atr_mult
            tp_dist = atr * tp_atr_mult

        min_stop_dist = max(0.0, float(min_stop_points or 0.0)) * symbol_point
        if min_stop_dist > 0:
            sl_dist = max(sl_dist, min_stop_dist)
            tp_dist = max(tp_dist, min_stop_dist)

        if direction == "buy":
            sl = entry_price - sl_dist
            tp = entry_price + tp_dist
        else:
            sl = entry_price + sl_dist
            tp = entry_price - tp_dist

        digits = max(0, int(round(-np.log10(symbol_point)))) if symbol_point > 0 else 5
        return round(sl, digits), round(tp, digits)
