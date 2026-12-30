"""Import MockConfigEntry from whichever HA pytest plugin is installed.

The latest CI leg uses official ``pytest-homeassistant``; the ha-2026.7 leg
uses ``pytest-homeassistant-custom-component``. The two packages must never be
installed together, so tests import helpers through this module.

Kept as a plain module under ``tests/`` (no ``tests/__init__.py``) so existing
sibling imports like ``from test_conversation import ...`` keep working.
"""

from __future__ import annotations

from importlib import metadata
from importlib.util import find_spec

_PHACC = "pytest-homeassistant-custom-component"
_OFFICIAL = "pytest-homeassistant"


def _distribution_installed(name: str) -> bool:
    """Return whether a packaging distribution is installed."""
    try:
        metadata.version(name)
    except metadata.PackageNotFoundError:
        return False
    return True


def _plugin_present(distribution: str, module: str) -> bool:
    """Return whether a pytest plugin is available as a dist or importable module."""
    return _distribution_installed(distribution) or find_spec(module) is not None


HAS_PHACC = _plugin_present(_PHACC, "pytest_homeassistant_custom_component")
HAS_OFFICIAL = _plugin_present(_OFFICIAL, "pytest_homeassistant")

if HAS_PHACC and HAS_OFFICIAL:
    raise RuntimeError(
        f"Both {_PHACC} and {_OFFICIAL} are installed; uninstall one. "
        "They supply overlapping fixtures and must not be used together."
    )

if HAS_PHACC:
    from pytest_homeassistant_custom_component.common import MockConfigEntry
elif HAS_OFFICIAL:
    from pytest_homeassistant.common import MockConfigEntry
else:
    raise RuntimeError(
        f"Install either {_PHACC} (ha-2026.7 leg) or {_OFFICIAL} (latest leg)."
    )

__all__ = ["HAS_OFFICIAL", "HAS_PHACC", "MockConfigEntry"]
