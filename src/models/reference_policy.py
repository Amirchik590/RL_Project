from __future__ import annotations

from contextlib import contextmanager, nullcontext
from typing import Iterator


@contextmanager
def adapters_disabled(model) -> Iterator[None]:
    if hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            yield
    else:
        with nullcontext():
            yield
