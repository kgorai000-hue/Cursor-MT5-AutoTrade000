"""
error_handler.py - エラーハンドリングモジュール

【変更履歴】
v1.0 (2026-06-02): エラーハンドリング機能の追加
"""

import logging
import traceback
from datetime import datetime, timezone
from typing import Optional, Callable, Any
from functools import wraps

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class ErrorHandler:
    """エラーハンドリングを担当"""

    def __init__(self):
        self._error_counts: dict = {}
        self._last_error_time: dict = {}

    def record_error(self, error_type: str, context: str = ""):
        """エラーを記録"""
        self._error_counts[error_type] = self._error_counts.get(error_type, 0) + 1
        self._last_error_time[error_type] = _now()
        logger.error(
            f"Error recorded: {error_type} (count={self._error_counts[error_type]}) "
            f"context={context}"
        )

    def get_error_count(self, error_type: str) -> int:
        """エラー回数を取得"""
        return self._error_counts.get(error_type, 0)

    def should_suppress(self, error_type: str, max_count: int = 3) -> bool:
        """
        エラーを抑制すべきか判定
        
        Returns:
            True: 抑制すべき（ログ出力しない）, False: 抑制しない
        """
        return self.get_error_count(error_type) >= max_count

    def reset_errors(self, error_type: Optional[str] = None):
        """エラー記録をリセット"""
        if error_type:
            self._error_counts.pop(error_type, None)
            self._last_error_time.pop(error_type, None)
        else:
            self._error_counts.clear()
            self._last_error_time.clear()


def safe_execute(
    error_handler: ErrorHandler,
    error_type: str,
    default_return: Any = None,
    log_traceback: bool = True,
):
    """
    関数の安全な実行を保証するデコレータ
    
    Args:
        error_handler: ErrorHandlerインスタンス
        error_type: エラー種別
        default_return: エラー時の戻り値
        log_traceback: トレースバックをログに出力するか
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            try:
                return func(*args, **kwargs)
            except Exception as e:
                error_handler.record_error(error_type, f"{func.__name__}")
                
                if log_traceback:
                    logger.error(
                        f"Error in {func.__name__}: {e}",
                        exc_info=True
                    )
                else:
                    logger.error(f"Error in {func.__name__}: {e}")
                
                return default_return
        return wrapper
    return decorator


def retry_on_failure(
    max_attempts: int = 3,
    delay: float = 1.0,
    exceptions: tuple = (Exception,),
    error_handler: Optional[ErrorHandler] = None,
    error_type: Optional[str] = None,
):
    """
    失敗時にリトライするデコレータ
    
    Args:
        max_attempts: 最大リトライ回数
        delay: リトライ間隔（秒）
        exceptions: キャッチする例外クラス
        error_handler: ErrorHandlerインスタンス
        error_type: エラー種別
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            import time
            
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    if attempt == max_attempts - 1:
                        if error_handler and error_type:
                            error_handler.record_error(error_type, f"{func.__name__} (final failure)")
                        logger.error(
                            f"{func.__name__} failed after {max_attempts} attempts: {e}"
                        )
                        raise
                    
                    logger.warning(
                        f"{func.__name__} attempt {attempt + 1}/{max_attempts} failed: {e}. "
                        f"Retrying in {delay}s..."
                    )
                    time.sleep(delay)
            
            return None
        return wrapper
    return decorator


class CircuitBreaker:
    """サーキットブレーカーパターン実装"""
    
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failure_count = 0
        self.last_failure_time: Optional[datetime] = None
        self.state = "CLOSED"  # CLOSED, OPEN, HALF_OPEN
    
    def call(self, func: Callable, *args, **kwargs) -> Any:
        """関数をサーキットブレーカー経由で実行"""
        if self.state == "OPEN":
            if self._should_attempt_reset():
                self.state = "HALF_OPEN"
                logger.info("Circuit breaker entering HALF_OPEN state")
            else:
                logger.warning("Circuit breaker is OPEN, call blocked")
                raise Exception("Circuit breaker is OPEN")
        
        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except Exception as e:
            self._on_failure()
            raise
    
    def _should_attempt_reset(self) -> bool:
        if self.last_failure_time is None:
            return True
        return (_now() - self.last_failure_time).total_seconds() >= self.recovery_timeout
    
    def _on_success(self):
        if self.state == "HALF_OPEN":
            self.state = "CLOSED"
            self.failure_count = 0
            logger.info("Circuit breaker reset to CLOSED state")
    
    def _on_failure(self):
        self.failure_count += 1
        self.last_failure_time = _now()
        
        if self.failure_count >= self.failure_threshold:
            self.state = "OPEN"
            logger.critical(
                f"Circuit breaker opened after {self.failure_count} failures"
            )
