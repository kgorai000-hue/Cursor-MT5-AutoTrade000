"""
cycle_manager.py - cycle-level equity target and stop management.
"""

import json
import logging
import os
from dataclasses import dataclass
from typing import Optional

from config import (
    CYCLE_STOP_LOSS_PCT,
    CYCLE_TARGET_PCT,
    CYCLE_TRAILING_ACTIVATION_PCT,
    CYCLE_TRAILING_DRAWDOWN_PCT,
    CYCLE_TRAILING_STOP_ENABLED,
    EARLY_STEALTH_TP_ENABLED,
    EARLY_STEALTH_TP_EQUITY_PCT,
    STEALTH_TP_ATR_MULT,
)

logger = logging.getLogger(__name__)


@dataclass
class CycleLevels:
    reference_equity: float
    target_equity: float
    stop_reference_equity: float
    stop_loss_equity: float
    peak_equity: float
    trailing_activation_equity: float
    trailing_stop_equity: float
    trailing_active: bool


class CycleManager:
    """Track the flat-to-flat equity cycle."""

    def __init__(
        self,
        target_pct: float = CYCLE_TARGET_PCT,
        stop_loss_pct: float = CYCLE_STOP_LOSS_PCT,
        stealth_tp_atr_mult: float = STEALTH_TP_ATR_MULT,
        early_stealth_tp_enabled: bool = EARLY_STEALTH_TP_ENABLED,
        early_stealth_tp_equity_pct: float = EARLY_STEALTH_TP_EQUITY_PCT,
        trailing_stop_enabled: bool = CYCLE_TRAILING_STOP_ENABLED,
        trailing_activation_pct: float = CYCLE_TRAILING_ACTIVATION_PCT,
        trailing_drawdown_pct: float = CYCLE_TRAILING_DRAWDOWN_PCT,
        state_path: Optional[str] = None,
    ):
        self.target_pct = target_pct
        self.stop_loss_pct = stop_loss_pct
        self.stealth_tp_atr_mult = stealth_tp_atr_mult
        self.early_stealth_tp_enabled = early_stealth_tp_enabled
        self.early_stealth_tp_equity_pct = early_stealth_tp_equity_pct
        self.trailing_stop_enabled = trailing_stop_enabled
        self.trailing_activation_pct = trailing_activation_pct
        self.trailing_drawdown_pct = trailing_drawdown_pct
        self.state_path = state_path
        self.reference_equity: Optional[float] = None
        self.stop_reference_equity: Optional[float] = None
        self.cycle_peak_equity: Optional[float] = None
        self.cycle_id = 0
        self._had_positions = False
        self._load_state()

    @property
    def levels(self) -> Optional[CycleLevels]:
        if self.reference_equity is None:
            return None
        stop_reference = self.stop_reference_equity or self.reference_equity
        peak_equity = self.cycle_peak_equity or self.reference_equity
        trailing_activation_equity = (
            self.reference_equity * (1.0 + self.trailing_activation_pct)
        )
        trailing_active = (
            self.trailing_stop_enabled
            and peak_equity >= trailing_activation_equity
        )
        return CycleLevels(
            reference_equity=self.reference_equity,
            target_equity=self.reference_equity * (1.0 + self.target_pct),
            stop_reference_equity=stop_reference,
            stop_loss_equity=stop_reference * (1.0 - self.stop_loss_pct),
            peak_equity=peak_equity,
            trailing_activation_equity=trailing_activation_equity,
            trailing_stop_equity=peak_equity * (1.0 - self.trailing_drawdown_pct),
            trailing_active=trailing_active,
        )

    def bind_state_path(self, state_path: Optional[str]):
        """Bind persistence after the actual MT5 account is known."""
        if state_path == self.state_path:
            return
        self.state_path = state_path
        self.reference_equity = None
        self.stop_reference_equity = None
        self.cycle_peak_equity = None
        self.cycle_id = 0
        self._had_positions = False
        self._load_state()

    def sync_reference(self, current_equity: float, managed_position_count: int):
        """Set or refresh reference equity at the start of a cycle."""
        if current_equity <= 0:
            return

        if managed_position_count == 0:
            should_set_reference = self.reference_equity is None or self._had_positions
            self._had_positions = False
            if should_set_reference:
                self._set_reference(current_equity, "flat")
            else:
                self._save_state()
            return

        self._had_positions = True
        if self.reference_equity is None:
            self._set_reference(current_equity, "existing_positions")
        else:
            self.update_peak(current_equity)
            self._save_state()

    def update_peak(self, current_equity: float):
        if self.reference_equity is None or current_equity <= 0:
            return
        if self.cycle_peak_equity is None:
            self.cycle_peak_equity = self.reference_equity
        if current_equity > self.cycle_peak_equity:
            self.cycle_peak_equity = float(current_equity)
            self._save_state()

    def target_reached(self, current_equity: float) -> bool:
        levels = self.levels
        return levels is not None and current_equity > levels.target_equity

    def stop_reached(self, current_equity: float) -> bool:
        levels = self.levels
        return levels is not None and current_equity <= levels.stop_loss_equity

    def trailing_stop_reached(self, current_equity: float) -> bool:
        levels = self.levels
        return (
            levels is not None
            and levels.trailing_active
            and current_equity <= levels.trailing_stop_equity
        )

    def target_deficit(self, current_equity: float) -> float:
        levels = self.levels
        if levels is None:
            return 0.0
        return max(0.0, levels.target_equity - current_equity)

    def stealth_profit_share(
        self, current_equity: float, non_range_position_count: int
    ) -> float:
        if non_range_position_count <= 0:
            return 0.0

        target_deficit = self.target_deficit(current_equity)
        if target_deficit <= 0:
            return 0.0

        cycle_share = target_deficit / non_range_position_count
        if (
            not self.early_stealth_tp_enabled
            or self.early_stealth_tp_equity_pct <= 0
            or self.reference_equity is None
        ):
            return cycle_share

        early_share = self.reference_equity * self.early_stealth_tp_equity_pct
        if early_share <= 0:
            return cycle_share
        return min(cycle_share, early_share)

    def mark_cycle_closed(self):
        self.reference_equity = None
        self.cycle_peak_equity = None
        self._had_positions = False
        self._save_state()

    def _set_reference(self, equity: float, reason: str):
        self.reference_equity = float(equity)
        if self.stop_reference_equity is None:
            self.stop_reference_equity = float(equity)
        else:
            self.stop_reference_equity = max(
                self.stop_reference_equity, float(equity)
            )
        self.cycle_peak_equity = float(equity)
        self.cycle_id += 1
        self._save_state()
        levels = self.levels
        if levels is None:
            return
        logger.info(
            f"Cycle {self.cycle_id} reference set ({reason}): "
            f"reference={levels.reference_equity:.2f} "
            f"target={levels.target_equity:.2f} "
            f"stop_reference={levels.stop_reference_equity:.2f} "
            f"stop={levels.stop_loss_equity:.2f} "
            f"trailing_activation={levels.trailing_activation_equity:.2f}"
        )

    def _load_state(self):
        if not self.state_path:
            return
        try:
            if not os.path.exists(self.state_path):
                return
            with open(self.state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            reference = data.get("reference_equity")
            stop_reference = data.get("stop_reference_equity", reference)
            if reference is None and stop_reference is None:
                return
            self.reference_equity = (
                float(reference) if reference is not None else None
            )
            self.stop_reference_equity = float(stop_reference)
            peak = data.get("cycle_peak_equity")
            self.cycle_peak_equity = (
                float(peak) if peak is not None else self.reference_equity
            )
            self.cycle_id = int(data.get("cycle_id", 0) or 0)
            self._had_positions = bool(data.get("had_positions", False))
            levels = self.levels
            if levels:
                logger.info(
                    f"Cycle {self.cycle_id} reference restored: "
                    f"reference={levels.reference_equity:.2f} "
                    f"peak={levels.peak_equity:.2f} "
                    f"target={levels.target_equity:.2f} "
                    f"stop_reference={levels.stop_reference_equity:.2f} "
                    f"stop={levels.stop_loss_equity:.2f} "
                    f"trailing_stop={levels.trailing_stop_equity:.2f} "
                    f"trailing_active={levels.trailing_active}"
                )
            else:
                logger.info(
                    "Cycle stop reference restored: "
                    f"stop_reference={self.stop_reference_equity:.2f} "
                    f"stop={self.stop_reference_equity * (1.0 - self.stop_loss_pct):.2f}"
                )
        except Exception as ex:
            logger.warning(f"Could not load cycle state {self.state_path}: {ex}")

    def _save_state(self):
        if not self.state_path or self.stop_reference_equity is None:
            return
        try:
            os.makedirs(os.path.dirname(self.state_path) or ".", exist_ok=True)
            data = {
                "cycle_id": self.cycle_id,
                "reference_equity": self.reference_equity,
                "stop_reference_equity": self.stop_reference_equity,
                "cycle_peak_equity": self.cycle_peak_equity,
                "had_positions": self._had_positions,
            }
            with open(self.state_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
        except Exception as ex:
            logger.warning(f"Could not save cycle state {self.state_path}: {ex}")

    def _delete_state(self):
        if not self.state_path:
            return
        try:
            if os.path.exists(self.state_path):
                os.remove(self.state_path)
        except Exception as ex:
            logger.warning(f"Could not delete cycle state {self.state_path}: {ex}")
