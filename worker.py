#!/usr/bin/env python3
"""JSON worker for dsh-rigid."""
from __future__ import annotations

import json
import math
import sys
import time
from typing import Any

SENTINEL = "@@DSH_RIGID@@"

try:
    from rigid_core import (
        RigidFailure,
        analyze_from_args,
        core_from_args,
        error_response,
        solve_from_args,
        HELP,
    )
    CORE_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover
    CORE_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    HELP = ""


def _short(value: Any, limit: int = 500) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _json_safe(value: Any) -> Any:
    """Normalize numpy scalars and -0.0 (DSH requires lossless JSON numbers).

    Non-finite floats are rejected with ValueError so main() can turn them into
    a clean NUMERIC_OVERFLOW error response instead of crashing json.dumps.
    """
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite float in worker response")
        return 0.0 if value == 0 else value
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            return value
    return value


def process(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return error_response("INVALID_ARGUMENT", "request must be an object")
    op = payload.get("op")
    args = payload.get("args")
    if args is None:
        args = {}
    if not isinstance(op, str) or not op:
        return error_response("INVALID_ARGUMENT", "op is required", "Try op:'help'.")
    if not isinstance(args, dict):
        return error_response("INVALID_ARGUMENT", "args must be an object")
    if op == "help":
        return {"ok": True, "op": "help", "text": HELP}
    handlers = {"analyze": analyze_from_args, "solve": solve_from_args, "core": core_from_args}
    handler = handlers.get(op)
    if handler is None:
        return error_response("UNKNOWN_OP", f"unknown op {op!r}", "Known ops: analyze, solve, core, help.")
    try:
        # Allow args to omit an empty object but not to be null.
        return handler(args)
    except RigidFailure as exc:
        return error_response(exc.code, exc.message, exc.fix)
    except Exception as exc:
        return error_response("INTERNAL_ERROR", f"{type(exc).__name__}: {_short(exc)}",
                              "Check the model shape with op:'help'; report persistent failures as a worker bug.")


def main() -> int:
    started = time.monotonic()
    try:
        payload = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    except Exception as exc:
        response = error_response("INVALID_JSON", f"could not read request: {_short(exc)}")
    else:
        if CORE_IMPORT_ERROR is not None:
            response = error_response("BACKEND_UNAVAILABLE",
                                      f"rigid_core/numpy/scipy is not importable: {CORE_IMPORT_ERROR}",
                                      "Check that the Python used by DSH has numpy and scipy installed.")
        else:
            response = process(payload)
    response["elapsed_ms"] = round((time.monotonic() - started) * 1000, 1)
    try:
        encoded = json.dumps(_json_safe(response), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        # Last-resort guard: a non-finite value must never kill the worker with
        # an empty stdout (the runner would report BACKEND_FAILED instead).
        fallback = error_response(
            "NUMERIC_OVERFLOW",
            f"worker response was not representable as finite JSON: {_short(exc)}",
            "Rescale the model so coordinates and values are within +/-1e100.",
        )
        fallback["elapsed_ms"] = response.get("elapsed_ms")
        encoded = json.dumps(fallback, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    sys.stdout.write(SENTINEL + encoded + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
