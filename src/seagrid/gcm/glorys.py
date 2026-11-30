"""GLORYS12 daily reanalysis: the 2.x location of :mod:`seagrid.glorys`.

``from seagrid.gcm import glorys`` and ``from seagrid import glorys`` are
the same source.
"""

from __future__ import annotations

from seagrid.glorys import (  # noqa: F401
    AuthError,
    __dir__,
    __getattr__,
    basedir,
    calc_e3t,
    retrieve,
    source,
)

__all__ = ["basedir", "retrieve", "source"]
