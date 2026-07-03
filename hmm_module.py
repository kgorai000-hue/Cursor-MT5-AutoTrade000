"""
hmm_module.py - Gaussian HMM レジーム検出モジュール

【変更履歴】
v1.1 (2026-05-26):
  - covariance_type を config の HMM_COVARIANCE_TYPE ("diag") に変更
    → "full" で発生していた LinAlgError / ValueError を解消
  - fit() 前に StandardScaler で標準化を追加（数値安定性向上）
  - predict() / predict_proba() でも同じ scaler を適用
  - scaler を pickle に保存・読込するよう対応
  - min_covar を config の HMM_MIN_COVAR から取得
  - datetime.utcnow() → datetime.now(timezone.utc) に統一
"""

import logging
import pickle
import os
from datetime import datetime, timezone
from typing import Dict, Optional

import numpy as np
import pandas as pd

try:
    from hmmlearn.hmm import GaussianHMM
    HMM_AVAILABLE = True
except ImportError:
    HMM_AVAILABLE = False
    logging.warning("hmmlearn not installed. Using fallback regime detection.")

try:
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logging.warning("scikit-learn not installed. HMM will run without scaling.")

from config import (
    HMM_N_STATES, HMM_STATES, HMM_RETRAIN_DAYS,
    HMM_LOOKBACK_BARS, HMM_COVARIANCE_TYPE, HMM_MIN_COVAR,
    LOG_DIR,
)

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class RegimeDetector:
    """
    Gaussian HMM による市場レジーム検出。
    状態 0/1/2 を TREND / RANGE / HIGH_VOL に自動マッピング。
    """

    def __init__(self, symbol: str, persist_model: bool = True):
        self.symbol       = symbol
        self._persist_model = persist_model
        self.model        = None
        self._scaler      = None          # v1.1: StandardScaler
        self.last_trained = None
        self.last_failed_training = None  # v1.4: クールダウン用
        self.state_map: Dict[int, str] = {}
        self._model_path  = os.path.join(LOG_DIR, f"hmm_{symbol}.pkl")
        if self._persist_model:
            self._load_model()

    # ----------------------------------------------------------
    # 公開 API
    # ----------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> bool:
        """HMMを学習する"""
        if not HMM_AVAILABLE:
            logger.warning(f"[{self.symbol}] hmmlearn unavailable, skip HMM fit")
            return False

        feat_seq = self._build_feature_sequence(df)
        if feat_seq is None:
            return False

        try:
            # --- v1.1: StandardScaler で標準化 ---
            if SKLEARN_AVAILABLE:
                scaler = StandardScaler()
                feat_seq_scaled = scaler.fit_transform(feat_seq)
            else:
                scaler = None
                feat_seq_scaled = feat_seq

            # --- v1.1: covariance_type="diag", min_covar を設定 ---
            model = GaussianHMM(
                n_components=HMM_N_STATES,
                covariance_type=HMM_COVARIANCE_TYPE,  # "diag"
                n_iter=200,
                random_state=42,
                tol=1e-4,
                min_covar=HMM_MIN_COVAR,               # 1e-3
            )
            model.fit(feat_seq_scaled)

            self.model        = model
            self._scaler      = scaler
            self.last_trained = _now()
            self.last_failed_training = None  # 成功したため失敗記録をクリア
            self.state_map    = self._build_state_map(model, feat_seq)
            if self._persist_model:
                self._save_model()
            logger.info(
                f"[{self.symbol}] HMM trained "
                f"(cov_type={HMM_COVARIANCE_TYPE}). "
                f"state_map={self.state_map}"
            )
            return True

        except Exception as e:
            logger.error(f"[{self.symbol}] HMM fit error: {e}", exc_info=True)
            self.last_failed_training = _now()  # 失敗日時を記録して再学習を抑制
            return False

    def predict(self, df: pd.DataFrame) -> str:
        """最新バーのレジームを返す（"TREND" / "RANGE" / "HIGH_VOL"）"""
        if not HMM_AVAILABLE or self.model is None:
            return self._fallback_regime(df)

        feat_seq = self._build_feature_sequence(df)
        if feat_seq is None:
            return "RANGE"

        try:
            # --- v1.1: fit 時と同じ scaler を適用 ---
            if self._scaler is not None:
                feat_seq = self._scaler.transform(feat_seq)

            hidden_states = self.model.predict(feat_seq)
            raw_state = int(hidden_states[-1])
            return self.state_map.get(raw_state, "RANGE")

        except Exception as e:
            logger.error(f"[{self.symbol}] HMM predict error: {e}")
            return self._fallback_regime(df)

    def predict_proba(self, df: pd.DataFrame) -> Dict[str, float]:
        """各レジームの確率を返す"""
        if not HMM_AVAILABLE or self.model is None:
            regime = self._fallback_regime(df)
            return {r: (1.0 if r == regime else 0.0) for r in HMM_STATES.values()}

        feat_seq = self._build_feature_sequence(df)
        if feat_seq is None:
            return {r: 1.0 / HMM_N_STATES for r in HMM_STATES.values()}

        try:
            # --- v1.1: fit 時と同じ scaler を適用 ---
            if self._scaler is not None:
                feat_seq = self._scaler.transform(feat_seq)

            _, posteriors = self.model.score_samples(feat_seq)
            last_posterior = posteriors[-1]
            result = {}
            for raw_state, regime in self.state_map.items():
                result[regime] = float(last_posterior[raw_state])
            return result

        except Exception as e:
            logger.error(f"[{self.symbol}] HMM predict_proba error: {e}")
            return {r: 1.0 / HMM_N_STATES for r in HMM_STATES.values()}

    def needs_retraining(self) -> bool:
        now = _now()
        # 学習失敗時のクールダウンチェック（24時間は再学習を行わない）
        if self.last_failed_training is not None:
            if (now - self.last_failed_training).days < 1:
                return False

        if self.last_trained is None:
            return True
        return (now - self.last_trained).days >= HMM_RETRAIN_DAYS

    # ----------------------------------------------------------
    # 内部実装
    # ----------------------------------------------------------

    def _build_feature_sequence(self, df: pd.DataFrame) -> Optional[np.ndarray]:
        """HMM 入力フィーチャー列を構築（スケーリング前の生値）"""
        if df is None or len(df) < 50:
            return None
        try:
            close = df["close"].values
            high  = df["high"].values
            low   = df["low"].values

            log_ret = np.log(close[1:] / close[:-1])
            hl  = high[1:] - low[1:]
            hc  = np.abs(high[1:] - close[:-1])
            lc  = np.abs(low[1:]  - close[:-1])
            tr  = np.maximum(hl, np.maximum(hc, lc))
            atr = pd.Series(tr).ewm(span=14).mean().values

            roll_std = pd.Series(log_ret).rolling(20).std().fillna(0).values

            seq = np.column_stack([log_ret, atr / (close[1:] + 1e-10), roll_std])

            # NaN / Inf を除去
            mask = np.isfinite(seq).all(axis=1)
            seq  = seq[mask]

            if len(seq) < 30:
                logger.warning(
                    f"[{self.symbol}] Feature sequence too short after cleaning: {len(seq)}"
                )
                return None
            return seq

        except Exception as e:
            logger.error(f"[{self.symbol}] Feature sequence build error: {e}")
            return None

    def _build_state_map(
        self, model: "GaussianHMM", feat_seq: np.ndarray
    ) -> Dict[int, str]:
        """
        HMM の各状態を経済的意味にマッピング。
        - |log_return| 最大 → TREND
        - atr/price 最大    → HIGH_VOL
        - 残り               → RANGE
        """
        means = model.means_   # shape: (n_states, n_features)
        abs_return = np.abs(means[:, 0])
        volatility = means[:, 1]

        states = list(range(HMM_N_STATES))
        trend_state    = int(np.argmax(abs_return))
        high_vol_state = int(np.argmax(volatility))

        if trend_state == high_vol_state:
            remaining      = [s for s in states if s != trend_state]
            high_vol_state = int(remaining[np.argmax(volatility[remaining])])

        range_states = [s for s in states if s not in (trend_state, high_vol_state)]
        range_state  = range_states[0] if range_states else next(
            s for s in states if s != trend_state
        )

        return {
            trend_state:    "TREND",
            high_vol_state: "HIGH_VOL",
            range_state:    "RANGE",
        }

    def _fallback_regime(self, df: pd.DataFrame) -> str:
        """hmmlearn 未使用時のルールベース代替レジーム検出"""
        if df is None or len(df) < 30:
            return "RANGE"
        close   = df["close"].values
        log_ret = np.log(close[1:] / close[:-1])
        std_20  = np.std(log_ret[-20:])
        std_60  = np.std(log_ret[-60:]) if len(log_ret) >= 60 else std_20

        if std_20 > std_60 * 2.0:
            return "HIGH_VOL"
        ma20  = np.mean(close[-20:])
        ma5   = np.mean(close[-5:])
        slope = (ma5 - ma20) / ma20
        if abs(slope) > 0.005:
            return "TREND"
        return "RANGE"

    def _save_model(self):
        os.makedirs(LOG_DIR, exist_ok=True)
        try:
            with open(self._model_path, "wb") as f:
                pickle.dump({
                    "model":      self.model,
                    "scaler":     self._scaler,    # v1.1: scaler も保存
                    "state_map":  self.state_map,
                    "trained_at": self.last_trained,
                }, f)
        except Exception as e:
            logger.warning(f"[{self.symbol}] HMM model save failed: {e}")

    def _load_model(self):
        if not os.path.exists(self._model_path):
            return
        try:
            with open(self._model_path, "rb") as f:
                data = pickle.load(f)
            self.model        = data["model"]
            self._scaler      = data.get("scaler", None)   # v1.1
            self.state_map    = data["state_map"]
            self.last_trained = data["trained_at"]
            logger.info(f"[{self.symbol}] HMM model loaded from {self._model_path}")
        except Exception as e:
            logger.warning(f"[{self.symbol}] HMM model load failed: {e}")


class RegimeManager:
    """全シンボルのレジームを一元管理"""

    def __init__(self):
        self._detectors: Dict[str, RegimeDetector] = {}

    def get_detector(self, symbol: str) -> RegimeDetector:
        if symbol not in self._detectors:
            self._detectors[symbol] = RegimeDetector(symbol)
        return self._detectors[symbol]

    def update_regimes(
        self, ohlcv_dict: Dict[str, pd.DataFrame]
    ) -> Dict[str, str]:
        regimes: Dict[str, str] = {}
        for symbol, df in ohlcv_dict.items():
            det = self.get_detector(symbol)
            if det.needs_retraining():
                logger.info(f"Retraining HMM for {symbol}...")
                det.fit(df)
            regimes[symbol] = det.predict(df)
        return regimes

    def get_regime_probabilities(
        self, symbol: str, df: pd.DataFrame
    ) -> Dict[str, float]:
        return self.get_detector(symbol).predict_proba(df)
