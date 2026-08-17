"""
Logging configuration for Adaptive-RAG.

Usage:
    from src.core.logger import get_logger
    logger = get_logger(__name__)

Call configure_logging() once at application startup (main.py does this).
"""

import logging
import sys


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger with a consistent format on stdout."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    """Return a named logger. Inherits root configuration."""
    return logging.getLogger(name)
