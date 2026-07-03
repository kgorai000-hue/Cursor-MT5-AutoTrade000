"""
test_risk_manager.py - RiskManagerのユニットテスト
"""

import unittest
from datetime import datetime, timezone

from risk_manager import RiskManager


class TestRiskManager(unittest.TestCase):
    def setUp(self):
        self.risk_mgr = RiskManager()

    def test_daily_loss_limit(self):
        """日次損失制限のテスト"""
        # 初期状態では取引可能
        self.assertTrue(self.risk_mgr.check_daily_loss_limit(10000.0, 10000.0))
        
        # 損失が制限内
        self.assertTrue(self.risk_mgr.check_daily_loss_limit(9500.0, 10000.0))
        
        # 損失が制限超過（5%以上）
        self.assertFalse(self.risk_mgr.check_daily_loss_limit(9400.0, 10000.0))

    def test_consecutive_losses(self):
        """連続敗北数のテスト"""
        # 連続敗北が制限内
        for _ in range(4):
            self.assertTrue(self.risk_mgr.check_consecutive_losses(-10.0))
        
        # 連続敗北が制限超過（5回）
        self.assertFalse(self.risk_mgr.check_consecutive_losses(-10.0))
        
        # 勝利でリセット
        self.assertTrue(self.risk_mgr.check_consecutive_losses(10.0))
        self.assertEqual(self.risk_mgr._consecutive_losses, 0)

    def test_drawdown_limit(self):
        """ドローダウン制限のテスト"""
        # ドローダウンが制限内
        self.assertTrue(self.risk_mgr.check_drawdown_limit(9500.0, 10000.0))
        
        # ドローダウンが制限超過（35%以上）
        self.assertFalse(self.risk_mgr.check_drawdown_limit(6400.0, 10000.0))

    def test_position_count_limit(self):
        """ポジション数制限のテスト"""
        from config import MAX_POSITIONS
        
        # 制限内
        self.assertTrue(self.risk_mgr.check_position_count_limit(MAX_POSITIONS - 1))
        
        # 制限超過
        self.assertFalse(self.risk_mgr.check_position_count_limit(MAX_POSITIONS))

    def test_equity_risk_limit(self):
        """残高リスク制限のテスト"""
        # リスクが制限内
        self.assertTrue(self.risk_mgr.check_equity_risk_limit(10000.0, 500.0))
        
        # リスクが制限超過（10%以上）
        self.assertFalse(self.risk_mgr.check_equity_risk_limit(10000.0, 1100.0))

    def test_reset_daily(self):
        """日次リセットのテスト"""
        self.risk_mgr._consecutive_losses = 3
        self.risk_mgr._daily_start_equity = 10000.0
        
        self.risk_mgr.reset_daily()
        
        self.assertEqual(self.risk_mgr._consecutive_losses, 0)
        self.assertIsNone(self.risk_mgr._daily_start_equity)


if __name__ == "__main__":
    unittest.main()
