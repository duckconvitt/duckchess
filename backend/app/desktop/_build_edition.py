"""Compile-time desktop edition contract.

`scripts/build-desktop.ps1` sets `FORCE_FAIR_PLAY_EDITION = True` while building
`duckchessanti` so Fair-Play enforcement is compiled directly into frozen PYZ
bytecode and cannot be bypassed by renaming the executable or setting
environment variables.
"""

from __future__ import annotations

FORCE_FAIR_PLAY_EDITION: bool = False