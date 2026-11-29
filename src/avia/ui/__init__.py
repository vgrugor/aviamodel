"""Локальний вебінтерфейс для параметрів моделі (``avia serve``, задачі ui/02–06)."""

from .server import make_server, serve

__all__ = ["make_server", "serve"]
