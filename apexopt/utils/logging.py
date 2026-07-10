"""
Logging setup for ApexOpt.

Design Decision: We configure a root 'apexopt' logger with both console
and rotating file handlers. Console uses a compact format for readability;
the file handler uses a detailed format including module name for debugging.

The file handler uses RotatingFileHandler to prevent unbounded log growth
during long experiments (max 10 MB, 3 backups).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from logging.handlers import RotatingFileHandler


CONSOLE_FORMAT = "%(asctime)s | %(levelname)-8s | %(message)s"
FILE_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: str = "INFO",
    log_dir: str | Path | None = None,
    log_file: str = "apexopt.log",
) -> logging.Logger:
    """Configure the apexopt logging hierarchy.

    Args:
        level: Root log level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        log_dir: Directory for log files. None disables file logging.
        log_file: Name of the log file.

    Returns:
        The configured root 'apexopt' logger.
    """
    root_logger = logging.getLogger("apexopt")
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Avoid duplicate handlers on repeated calls
    if root_logger.handlers:
        return root_logger

    # Console handler — compact, colored-friendly format
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(
        logging.Formatter(CONSOLE_FORMAT, datefmt=DATE_FORMAT)
    )
    root_logger.addHandler(console_handler)

    # File handler — detailed format with rotation
    if log_dir is not None:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_path / log_file,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter(FILE_FORMAT, datefmt=DATE_FORMAT)
        )
        root_logger.addHandler(file_handler)

    return root_logger
