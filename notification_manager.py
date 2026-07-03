"""
notification_manager.py - 通知機能モジュール

【変更履歴】
v1.0 (2026-06-02): 通知機能の追加
"""

import logging
import smtplib
from email.mime.text import MIMEText
from datetime import datetime, timezone
from typing import Optional, List
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class NotificationChannel(ABC):
    """通知チャネルの抽象基底クラス"""

    @abstractmethod
    def send(self, subject: str, message: str) -> bool:
        """通知を送信"""
        pass


class EmailNotification(NotificationChannel):
    """メール通知"""

    def __init__(
        self,
        smtp_server: str,
        smtp_port: int,
        smtp_username: str,
        smtp_password: str,
        from_email: str,
        to_emails: List[str],
    ):
        self.smtp_server = smtp_server
        self.smtp_port = smtp_port
        self.smtp_username = smtp_username
        self.smtp_password = smtp_password
        self.from_email = from_email
        self.to_emails = to_emails

    def send(self, subject: str, message: str) -> bool:
        try:
            msg = MIMEText(message)
            msg["Subject"] = subject
            msg["From"] = self.from_email
            msg["To"] = ", ".join(self.to_emails)

            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.smtp_username, self.smtp_password)
                server.sendmail(self.from_email, self.to_emails, msg.as_string())

            logger.info(f"Email notification sent: {subject}")
            return True
        except Exception as e:
            logger.error(f"Failed to send email notification: {e}")
            return False


class LogNotification(NotificationChannel):
    """ログ通知（フォールバック用）"""

    def send(self, subject: str, message: str) -> bool:
        logger.warning(f"[NOTIFICATION] {subject}: {message}")
        return True


class NotificationManager:
    """通知管理を担当"""

    def __init__(self):
        self.channels: List[NotificationChannel] = []
        self._notification_counts: dict = {}
        self._last_notification_time: dict = {}

    def add_channel(self, channel: NotificationChannel):
        """通知チャネルを追加"""
        self.channels.append(channel)

    def send_notification(
        self,
        subject: str,
        message: str,
        notification_type: str = "general",
        throttle_minutes: int = 5,
    ) -> bool:
        """
        通知を送信
        
        Args:
            subject: 件名
            message: メッセージ本文
            notification_type: 通知種別（スロットリング用）
            throttle_minutes: 同一種別の通知間隔（分）
        
        Returns:
            送信成功ならTrue
        """
        # スロットリングチェック
        if self._should_throttle(notification_type, throttle_minutes):
            logger.debug(f"Notification throttled: {notification_type}")
            return False

        # すべてのチャネルに送信
        success = False
        for channel in self.channels:
            if channel.send(subject, message):
                success = True

        # 送信記録
        self._record_notification(notification_type)

        return success

    def _should_throttle(self, notification_type: str, throttle_minutes: int) -> bool:
        """スロットリング判定"""
        if notification_type not in self._last_notification_time:
            return False

        elapsed = (_now() - self._last_notification_time[notification_type]).total_seconds()
        return elapsed < throttle_minutes * 60

    def _record_notification(self, notification_type: str):
        """通知を記録"""
        self._notification_counts[notification_type] = (
            self._notification_counts.get(notification_type, 0) + 1
        )
        self._last_notification_time[notification_type] = _now()

    def send_critical_alert(self, message: str):
        """重大なアラートを送信（スロットリングなし）"""
        subject = f"[CRITICAL] Trading System Alert - {_now().strftime('%Y-%m-%d %H:%M:%S')}"
        self.send_notification(subject, message, "critical", throttle_minutes=0)

    def send_warning_alert(self, message: str):
        """警告アラートを送信"""
        subject = f"[WARNING] Trading System Warning - {_now().strftime('%Y-%m-%d %H:%M:%S')}"
        self.send_notification(subject, message, "warning", throttle_minutes=10)

    def send_info_notification(self, message: str):
        """情報通知を送信"""
        subject = f"[INFO] Trading System Update - {_now().strftime('%Y-%m-%d %H:%M:%S')}"
        self.send_notification(subject, message, "info", throttle_minutes=30)
