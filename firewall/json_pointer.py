"""
Safe RFC 6901 JSON Pointer Extraction & Replacement (Stage 3).

Supports strict traversal of dicts and lists (including '-1' for the last list element)
without executing arbitrary expressions or user-supplied code.
"""

from typing import Any, List


def validate_json_pointer(pointer: str) -> List[str]:
    """Validates and parses a safe RFC 6901 JSON Pointer without code execution."""
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ValueError(f"Invalid JSON Pointer '{pointer}'; must start with '/'")
    raw_tokens = pointer.lstrip("/").split("/")
    return [tok.replace("~1", "/").replace("~0", "~") for tok in raw_tokens]


def _parse_pointer(pointer: str) -> List[str]:
    return validate_json_pointer(pointer)


def get_by_pointer(data: Any, pointer: str) -> Any:
    """Safely extracts a value from nested dicts/lists using a JSON Pointer."""
    tokens = _parse_pointer(pointer)
    cur = data
    for tok in tokens:
        if isinstance(cur, dict):
            if tok not in cur:
                raise KeyError(f"JSON Pointer key '{tok}' not found")
            cur = cur[tok]
        elif isinstance(cur, list):
            try:
                idx = int(tok)
            except ValueError as exc:
                raise ValueError(f"Invalid list index '{tok}' in JSON Pointer") from exc
            if idx < -len(cur) or idx >= len(cur):
                raise IndexError(f"List index {idx} out of bounds")
            cur = cur[idx]
        else:
            raise TypeError(f"Cannot traverse non-container type {type(cur).__name__}")
    return cur


def set_by_pointer(data: Any, pointer: str, value: Any) -> Any:
    """Safely updates an existing target leaf in nested dicts/lists via JSON Pointer."""
    tokens = _parse_pointer(pointer)
    if not tokens:
        raise ValueError("Cannot replace root document via pointer")
    cur = data
    for tok in tokens[:-1]:
        if isinstance(cur, dict):
            cur = cur[tok]
        elif isinstance(cur, list):
            cur = cur[int(tok)]
        else:
            raise TypeError(f"Cannot traverse non-container type {type(cur).__name__}")

    leaf = tokens[-1]
    if isinstance(cur, dict):
        if leaf not in cur:
            raise KeyError(f"JSON Pointer key '{leaf}' not found")
        cur[leaf] = value
    elif isinstance(cur, list):
        idx = int(leaf)
        cur[idx] = value
    else:
        raise TypeError(f"Cannot set on non-container type {type(cur).__name__}")
    return data
