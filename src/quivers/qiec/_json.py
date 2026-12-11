"""The type of a JSON document, shared by the modules that read or write one."""

from __future__ import annotations

type JsonValue = (
    None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]
)
"""A JSON document as ``json.loads`` returns it and ``json.dumps`` accepts it."""

__all__ = ["JsonValue"]
