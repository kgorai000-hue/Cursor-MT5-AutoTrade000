"""
Shared MetaTrader5 import state.

Keeping this in one place prevents modules from drifting on whether MT5 is
available, and avoids NameError-style failures in higher-level orchestration.
"""

import logging

logger = logging.getLogger(__name__)

try:
    import MetaTrader5 as mt5

    MT5_AVAILABLE = True
except ImportError:
    mt5 = None
    MT5_AVAILABLE = False
    logger.warning("MetaTrader5 not installed. Running in simulation mode.")
