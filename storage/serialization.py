"""Turning arbitrary Python results into JSON that SQLite can store.

``ExperimentResult.algorithm_output`` is ``Dict[str, Any]`` and will realistically contain
NumPy arrays/scalars, tuples, NaN/inf and sometimes huge lists (centroids, PageRank scores).
Plain ``json.dumps`` fails on those, so everything goes through ``to_jsonable`` first.

Known, deliberate limits (documented in the integration notes):
* tuples/sets come back as lists, non-string dict keys come back as strings;
* NaN/inf become ``null``;
* sequences longer than ``max_sequence_len`` are replaced by a small summary dict
  ``{"__truncated__": true, "original_length": n, "head": [...]}`` to keep the database small.
"""
from __future__ import annotations

import dataclasses
import json
from typing import Any

DEFAULT_MAX_SEQUENCE_LEN = 10_000
_HEAD_LEN = 100
_MAX_DEPTH = 20


def to_jsonable(value: Any, max_sequence_len: int = DEFAULT_MAX_SEQUENCE_LEN, _depth: int = 0) -> Any:
    if _depth > _MAX_DEPTH:
        return repr(value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), float("-inf")) else None
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(dataclasses.asdict(value), max_sequence_len, _depth + 1)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v, max_sequence_len, _depth + 1) for k, v in value.items()}
    if hasattr(value, "tolist"):  # NumPy arrays and NumPy scalars (duck-typed: no numpy import)
        return _array_like(value, max_sequence_len, _depth)
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        if len(items) > max_sequence_len:
            return _truncated(len(items), items[:_HEAD_LEN], max_sequence_len, _depth)
        return [to_jsonable(v, max_sequence_len, _depth + 1) for v in items]
    return str(value)


def _array_like(value: Any, max_len: int, depth: int) -> Any:
    size = getattr(value, "size", None)
    if isinstance(size, int) and size > max_len and hasattr(value, "reshape"):
        head = value.reshape(-1)[:_HEAD_LEN]
        return _truncated(size, head, max_len, depth)
    return to_jsonable(value.tolist(), max_len, depth + 1)


def _truncated(original_length: int, head: Any, max_len: int, depth: int) -> dict:
    head_list = head.tolist() if hasattr(head, "tolist") else list(head)
    return {
        "__truncated__": True,
        "original_length": original_length,
        "head": to_jsonable(head_list, max_len, depth + 1),
    }


def dumps(value: Any, max_sequence_len: int = DEFAULT_MAX_SEQUENCE_LEN) -> str:
    return json.dumps(to_jsonable(value, max_sequence_len), separators=(",", ":"), allow_nan=False)


def loads(text: str) -> Any:
    return json.loads(text)
