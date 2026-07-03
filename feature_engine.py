"""
feature_engine.py - フィーチャーエンジニアリングモジュール

【変更履歴】
v1.1 (2026-05-26):
  - datetime.utcnow() → datetime.now(timezone.utc) に統一
"""

import logging
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from config import (
    FEATURE_ATR_PERIOD, FEATURE_ADX_PERIOD, FEATURE_MA_PERIOD,
    FEATURE_ZSCORE_WIN, FEATURE_AUTOCORR_LAG, FEATURE_ROLLSTD_WIN,
)

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class FeatureEngine:
    """OHLCV → フィーチャー DataFrame への変換"""

    def compute(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """
        全フィーチャーを計算して返す。
        列: log_return, atr, adx, ma_slope, z_score, autocorr_lag1, rolling_std
        """
        if df is None or len(df) < max(
            FEATURE_ATR_PERIOD, FEATURE_ADX_PERIOD,
            FEATURE_MA_PERIOD, FEATURE_ZSCORE_WIN
        ) + 10:
            logger.warning("Insufficient bars for feature computation")
            return None

        feat = pd.DataFrame(index=df.index)

        try:
            feat["log_return"]    = self._log_return(df)
            feat["atr"]           = self._atr(df)
            feat["adx"]           = self._adx(df)
            feat["ma_slope"]      = self._ma_slope(df)
            feat["z_score"]       = self._z_score(df)
            feat["autocorr_lag1"] = self._autocorr(feat["log_return"])
            feat["rolling_std"]   = feat["log_return"].rolling(FEATURE_ROLLSTD_WIN).std()

            # --- v1.4: 方向決定と乖離チェック用に正規化前の生値を退避 ---
            feat["ma_slope_raw"]  = feat["ma_slope"]
            feat["z_score_raw"]   = feat["z_score"]
            range_low = df["low"].rolling(FEATURE_ZSCORE_WIN).min()
            range_high = df["high"].rolling(FEATURE_ZSCORE_WIN).max()
            range_width = (range_high - range_low).replace(0, np.nan)
            feat["range_position"] = (
                (df["close"] - range_low) / range_width
            ).clip(0.0, 1.0).fillna(0.5)
            feat["range_width_atr"] = (
                range_width / feat["atr"].replace(0, np.nan)
            ).fillna(0.0)

            feat = self._normalize(feat)
            feat.dropna(inplace=True)
            return feat

        except Exception as e:
            logger.error(f"Feature computation error: {e}", exc_info=True)
            return None

    def get_latest(self, df: pd.DataFrame) -> Optional[dict]:
        """最新バーのフィーチャーを dict で返す"""
        feat = self.compute(df)
        if feat is None or feat.empty:
            return None
        return feat.iloc[-1].to_dict()

    # ----------------------------------------------------------
    # 個別フィーチャー計算
    # ----------------------------------------------------------

    def _log_return(self, df: pd.DataFrame) -> pd.Series:
        return np.log(df["close"] / df["close"].shift(1))

    def _atr(self, df: pd.DataFrame, period: int = FEATURE_ATR_PERIOD) -> pd.Series:
        hl  = df["high"] - df["low"]
        hc  = (df["high"] - df["close"].shift(1)).abs()
        lc  = (df["low"]  - df["close"].shift(1)).abs()
        tr  = pd.concat([hl, hc, lc], axis=1).max(axis=1)
        return tr.ewm(span=period, adjust=False).mean()

    def _adx(self, df: pd.DataFrame, period: int = FEATURE_ADX_PERIOD) -> pd.Series:
        up   = df["high"].diff()
        down = -df["low"].diff()

        plus_dm  = np.where((up > down) & (up > 0), up, 0.0)
        minus_dm = np.where((down > up) & (down > 0), down, 0.0)

        atr_s = self._atr(df, period)

        plus_di  = (
            pd.Series(plus_dm,  index=df.index).ewm(span=period, adjust=False).mean()
            / atr_s * 100
        )
        minus_di = (
            pd.Series(minus_dm, index=df.index).ewm(span=period, adjust=False).mean()
            / atr_s * 100
        )

        dx  = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)) * 100
        adx = dx.ewm(span=period, adjust=False).mean()
        return adx.fillna(0)

    def _ma_slope(
        self, df: pd.DataFrame, period: int = FEATURE_MA_PERIOD
    ) -> pd.Series:
        ma    = df["close"].rolling(period).mean()
        slope = ma.diff(5) / ma
        return slope.fillna(0)

    def _z_score(
        self, df: pd.DataFrame, window: int = FEATURE_ZSCORE_WIN
    ) -> pd.Series:
        mean = df["close"].rolling(window).mean()
        std  = df["close"].rolling(window).std().replace(0, np.nan)
        return ((df["close"] - mean) / std).fillna(0)

    def _autocorr(
        self, returns: pd.Series,
        lag: int = FEATURE_AUTOCORR_LAG,
        window: int = 30,
    ) -> pd.Series:
        def rolling_autocorr(x):
            if len(x) < lag + 2:
                return 0.0
            try:
                return float(pd.Series(x).autocorr(lag=lag))
            except Exception:
                return 0.0
        return returns.rolling(window).apply(rolling_autocorr, raw=True).fillna(0)

    def _normalize(self, feat: pd.DataFrame) -> pd.DataFrame:
        cols_to_norm = ["log_return", "ma_slope", "z_score",
                        "autocorr_lag1", "rolling_std"]
        for col in cols_to_norm:
            if col in feat.columns:
                roll_mean = feat[col].rolling(100).mean()
                roll_std  = feat[col].rolling(100).std().replace(0, np.nan)
                feat[col] = ((feat[col] - roll_mean) / roll_std).fillna(0)
        if "adx" in feat.columns:
            feat["adx"] = feat["adx"].clip(0, 100) / 100.0
        return feat


# ----------------------------------------------------------
# ユーティリティ
# ----------------------------------------------------------

def compute_features_for_all(
    ohlcv_dict: dict,
    engine: Optional[FeatureEngine] = None,
) -> dict:
    if engine is None:
        engine = FeatureEngine()
    result = {}
    for symbol, df in ohlcv_dict.items():
        feat = engine.get_latest(df)
        if feat is not None:
            result[symbol] = feat
        else:
            logger.warning(f"Feature computation failed for {symbol}")
    return result
