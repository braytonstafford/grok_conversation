"""Import MockConfigEntry from whichever HA pytest plugin is installed.

The latest CI leg uses official ``pytest-homeassistant``; the ha-2026.7 leg
uses ``pytest-homeassistant-custom-component``. The two packages must never be
installed together, so tests import helpers through this module.

Kept as a plain module under ``tests/`` (no ``tests/__init__.py``) so existing
sibling imports like ``from test_conversation import ...`` keep working.
"""

from __future__ import annotations

try:
    from pytest_homeassistant_custom_component.common import MockConfigEntry
except ImportError:  # pragma: no cover - exercised on the latest CI leg
    from pytest_homeassistant.common import MockConfigEntry

__all__ = ["MockConfigEntry"]
