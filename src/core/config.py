"""
Backward-compatible re-export shim.

All configuration now lives in src.config.settings.
Import from there directly; this module exists only for any tooling
that references src.core.config.
"""

from src.config.settings import settings  # noqa: F401 – re-export
