"""Connectome dataset discovery, public GCS downloader, and multi-tier table compiler."""
from __future__ import annotations

from typing import Any

__all__ = [
    "LEG_NAMES_6",
    "MALECNS_FILES",
    "MALECNS_URLS",
    "MN_POOL_NAMES",
    "SENSORY_CHANNELS_10",
    "VALID_PRESETS",
    "build_all_presets",
    "download_malecns_v1",
    "has_malecns_feathers",
    "load_preset_tables",
    "preset_cache_paths",
    "resolve_data_dir",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from flynet.data import loader

        return getattr(loader, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
