#!/usr/bin/env python3
"""First-order rigidity / constraint kernel for small 3D bar-joint skeletons.

Model: points (R^3 coordinates), optional fixed point names, and equality
constraints.  The analytic constraint Jacobian J (linearized at the given
configuration) gives:

    dof             = variables - rank(J)
    left_null_dim   = equations - rank(J)
    zero_rows       = rows that are structurally zero (every point they touch
                      is fixed, so the row is identically 0 for all x)
    degenerate_rows = rows that involve free variables but whose gradient
                      vanishes at this configuration
    self_stress_dim = equations - zero_rows - degenerate_rows - rank(J)

    dof is the dimension of the infinitesimal feasible tangent space at the
    given point; it assumes a regular configuration.  At a singular point
    (degenerate_rows > 0, or an exactly collinear angle) rank/dof are only a
    numerical convention and are flagged as such.

Feasibility uses scipy.optimize.least_squares with the analytic Jacobian
(finite differences only as a fallback at degenerate trial points) and
deterministic multi-starts.  core runs a single-pass deletion filter over that
numerical oracle.  Its output is a *candidate* conflict core: not a proof of
infeasibility and not a proof of minimality.  The fields filter_completed,
minimality_checked and minimality_verified state exactly what was attempted.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.optimize import least_squares

MAX_POINTS = 80
MAX_CONSTRAINTS = 240
MAX_ROWS = 1200
MAX_ABS_INPUT = 1e100  # finite inputs beyond this magnitude are rejected as NUMERIC_OVERFLOW
DEFAULT_TOLERANCE = 1e-6
DEFAULT_RESTARTS = 6
DEFAULT_MAX_NFEV = 2000
DEFAULT_MAX_MODES = 6
DEFAULT_VERIFY_RESTARTS = 12
DEFAULT_VERIFY_MAX_NFEV = 3000
MAX_SINGULAR_VALUES = 10
MIN_RAY = 1e-12
COLLINEAR_SIN = 1e-12
COPLANAR_COS_MIN = 1e-12  # |cos(theta)| below this: coplanar row is at its extremum -> degenerate row
COPLANAR_BASE_SIN_MIN = 1e-12  # base triangle nearly collinear -> plane normal unreliable -> degenerate row
RANK_PROBE_STEPS = 2
RANK_PROBE_REL_STEP = 1e-4
RANK_PROBE_SEED = 20261216
MODE_DECIMALS = 10


class RigidFailure(Exception):
    def __init__(self, code: str, message: str, fix: str | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.fix = fix


def _fail(code: str, message: str, fix: str | None = None) -> None:
    raise RigidFailure(code, message, fix)


def error_response(code: str, message: str, fix: str | None = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if fix:
        error["fix"] = fix
    return {"ok": False, "error": error}


def _short(value: Any, limit: int = 500) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        _fail("INVALID_MODEL", f"{field} must be a finite number")
    return float(value)


def _argument_number(value: Any, field: str) -> float:
    """Like _finite_number, but for op arguments (wrong value -> INVALID_ARGUMENT)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        _fail("INVALID_ARGUMENT", f"{field} must be a finite number")
    return float(value)


def _model_number(value: Any, field: str) -> float:
    """A finite model number that is small enough not to overflow float64 arithmetic."""
    number = _finite_number(value, field)
    if abs(number) > MAX_ABS_INPUT:
        _fail("NUMERIC_OVERFLOW",
              f"{field} = {number:.6g} exceeds the supported input magnitude limit {MAX_ABS_INPUT:g}",
              "Rescale the model (coordinates, plane origin/normal, position target and distance values must be within +/-1e100).")
    return number


def _vector(value: Any, length: int, field: str, limit: float | None = None) -> np.ndarray:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        _fail("INVALID_MODEL", f"{field} must be an array of {length} numbers")
    parts = []
    for item in value:
        number = _finite_number(item, field)
        if limit is not None and abs(number) > limit:
            _fail("NUMERIC_OVERFLOW",
                  f"{field} = {number:.6g} exceeds the supported input magnitude limit {limit:g}",
                  "Rescale the model so coordinates and values are within +/-1e100.")
        parts.append(number)
    return np.array(parts, dtype=float)


def _fmt(value: float) -> str:
    if value is None or not math.isfinite(float(value)):
        return "?"
    if abs(value) < 1e-10:
        return "0"
    return f"{value:.6g}"


def _ptext(points: np.ndarray) -> str:
    return "[" + ", ".join(_fmt(v) for v in points) + "]"


@dataclass
class Constraint:
    id: str
    kind: str
    summary: str
    nrows: int
    unit: str
    row_support: list[tuple[str, ...]]
    data: dict[str, Any]


@dataclass
class Model:
    names: list[str]
    points: dict[str, np.ndarray]
    fixed: set[str]
    free: list[str]
    col: dict[str, int]
    constraints: list[Constraint]
    scale: float  # initial bounding-box diagonal; only used to spread restart points
    nvars: int
    nrows: int

    def with_constraints(self, constraints: list[Constraint]) -> "Model":
        nrows = sum(c.nrows for c in constraints)
        return replace(self, constraints=list(constraints), nrows=nrows)


def _coplanar_residual(pa: np.ndarray, pb: np.ndarray, pc: np.ndarray, pd: np.ndarray):
    """Signed out-of-plane (elevation) angle of pd over the plane (pa, pb, pc), in RADIANS.

    w = pd - (pa + pb + pc)/3  (vector from the base triangle centroid to pd)
    n = (pb - pa) x (pc - pa)   (base plane normal, not normalised)
    theta = atan2(w . n, |n| * |w - (w . n / |n|^2) n|)   in [-pi/2, pi/2]

    theta == 0 iff the four points are coplanar.  The quantity is homogeneous of
    degree 0 (invariant under translation and uniform scaling) and depends only
    on these four points.  Using the CENTROID-based w (rather than pd - pa) and
    theta itself (rather than sin(theta)) keeps the ordinary unit tetrahedron
    D=(0,0,1) a regular point (theta ~= 1.13 rad): pd - pa would be exactly
    perpendicular to the base there (sin theta extremum, zero gradient), and
    sin(theta) itself has zero gradient at |theta| = pi/2.

    Degenerate configurations return theta with a ZERO gradient row (picked up as
    degenerate_rows by analyze_model): the base triangle is collapsed/collinear,
    pd sits exactly on the base centroid (|w|=0), or |cos(theta)| ~ 0 (w is
    (nearly) perpendicular to the base, theta = +-pi/2, non-differentiable).
    """
    u = pb - pa
    v = pc - pa
    n = np.cross(u, v)
    s = float(np.linalg.norm(n))
    ru = float(np.linalg.norm(u))
    rv = float(np.linalg.norm(v))
    w = pd - (pa + pb + pc) / 3.0
    rw = float(np.linalg.norm(w))
    zero = np.zeros(3, dtype=float)
    if ru == 0.0 or rv == 0.0 or rw == 0.0 or s <= COPLANAR_BASE_SIN_MIN * ru * rv:
        return 0.0, zero, zero, zero, zero
    det = float(np.dot(w, n))
    w_perp = w - (det / (s * s)) * n
    wp = float(np.linalg.norm(w_perp))
    theta = math.atan2(det, s * wp)
    cos_theta = wp / rw
    if cos_theta <= COPLANAR_COS_MIN:
        return theta, zero, zero, zero, zero

    inv = 1.0 / (s * rw)
    q = det * inv
    # gradient of det = w . (u x v) in the centroid-based parameterisation
    gd_det = n
    gb_det = np.cross(v, w) - n / 3.0
    gc_det = np.cross(w, u) - n / 3.0
    ga_det = -(gb_det + gc_det + gd_det)
    s2 = s * s
    rw2 = rw * rw
    vn = np.cross(v, n)
    nu = np.cross(n, u)
    # q = det / (s * rw); theta = asin(q) -> grad(theta) = grad(q) / cos(theta)
    gq_a = ga_det * inv + q * (vn + nu) / s2 + q * w / (3.0 * rw2)
    gq_b = gb_det * inv - q * vn / s2 + q * w / (3.0 * rw2)
    gq_c = gc_det * inv - q * nu / s2 + q * w / (3.0 * rw2)
    gq_d = gd_det * inv - q * w / rw2
    scale = 1.0 / cos_theta
    return theta, gq_a * scale, gq_b * scale, gq_c * scale, gq_d * scale


def parse_model(raw: Any) -> Model:
    if not isinstance(raw, dict):
        _fail("INVALID_MODEL", "model must be an object", "Pass args.model as in the examples from op:'help'.")
    raw_points = raw.get("points")
    if not isinstance(raw_points, dict) or not raw_points:
        _fail("INVALID_MODEL", "model.points must be a non-empty object mapping names to [x,y,z]")
    if len(raw_points) > MAX_POINTS:
        _fail("TOO_LARGE", f"model has {len(raw_points)} points; limit is {MAX_POINTS}")
    names: list[str] = []
    points: dict[str, np.ndarray] = {}
    for name, coord in raw_points.items():
        if not isinstance(name, str) or not name.strip():
            _fail("INVALID_MODEL", "point names must be non-empty strings")
        names.append(name)
        points[name] = _vector(coord, 3, f"points.{name}", limit=MAX_ABS_INPUT)

    fixed: set[str] = set()
    raw_fixed = raw.get("fixed", [])
    if isinstance(raw_fixed, dict):
        for name, coord in raw_fixed.items():
            if name not in points:
                _fail("INVALID_MODEL", f"fixed point {name!r} is not in model.points")
            points[name] = _vector(coord, 3, f"fixed.{name}", limit=MAX_ABS_INPUT)
            fixed.add(name)
    elif isinstance(raw_fixed, list):
        for name in raw_fixed:
            if not isinstance(name, str) or name not in points:
                _fail("INVALID_MODEL", f"fixed point {name!r} is not in model.points")
            fixed.add(name)
    elif raw_fixed is not None:
        _fail("INVALID_MODEL", "fixed must be an array of point names (or an object mapping names to [x,y,z])")

    free = [name for name in names if name not in fixed]
    col = {name: 3 * i for i, name in enumerate(free)}
    nvars = 3 * len(free)
    all_coords = np.array([points[name] for name in names], dtype=float)
    diag = float(np.linalg.norm(all_coords.max(axis=0) - all_coords.min(axis=0))) if names else 0.0
    scale = diag if math.isfinite(diag) else 0.0

    raw_constraints = raw.get("constraints", [])
    if raw_constraints is None:
        raw_constraints = []
    if not isinstance(raw_constraints, list):
        _fail("INVALID_MODEL", "model.constraints must be an array")
    if len(raw_constraints) > MAX_CONSTRAINTS:
        _fail("TOO_LARGE", f"model has {len(raw_constraints)} constraints; limit is {MAX_CONSTRAINTS}")
    constraints: list[Constraint] = []
    seen_ids: set[str] = set()
    for index, entry in enumerate(raw_constraints):
        constraint = _parse_constraint(entry, index, points)
        if constraint.id in seen_ids:
            _fail("INVALID_MODEL", f"duplicate constraint id {constraint.id!r}")
        seen_ids.add(constraint.id)
        constraints.append(constraint)
    nrows = sum(c.nrows for c in constraints)
    if nrows > MAX_ROWS:
        _fail("TOO_LARGE", f"model expands to {nrows} scalar equations; limit is {MAX_ROWS}")
    return Model(names=names, points=points, fixed=fixed, free=free, col=col,
                 constraints=constraints, scale=scale, nvars=nvars, nrows=nrows)


def _require_point(points: dict[str, np.ndarray], name: Any, field: str) -> str:
    if not isinstance(name, str) or name not in points:
        _fail("INVALID_MODEL", f"{field} refers to unknown point {name!r}", f"Known points: {', '.join(points)}.")
    return name


def _parse_constraint(entry: Any, index: int, points: dict[str, np.ndarray]) -> Constraint:
    if not isinstance(entry, dict):
        _fail("INVALID_MODEL", f"constraint #{index + 1} must be an object")
    kind = entry.get("type")
    if not isinstance(kind, str):
        _fail("INVALID_MODEL", f"constraint #{index + 1} needs a string type")
    if kind == "rigid_body":
        kind = "rigid"
    cid = entry.get("id", f"c{index + 1}")
    cid = str(cid)
    if not cid.strip():
        _fail("INVALID_MODEL", f"constraint #{index + 1} has an empty id")

    def allowed(*keys: str) -> set[str]:
        return {"type", "id", "note", "comment", *keys}

    def reject_unknown(keys: set[str]) -> None:
        unknown = sorted(set(entry) - keys)
        if unknown:
            _fail("INVALID_MODEL", f"constraint {cid} ({kind}) has unknown field(s): {', '.join(unknown)}", f"Allowed fields: {', '.join(sorted(keys))}.")

    if kind == "distance":
        reject_unknown(allowed("a", "b", "value"))
        a = _require_point(points, entry.get("a"), f"{cid}.a")
        b = _require_point(points, entry.get("b"), f"{cid}.b")
        if a == b:
            _fail("INVALID_MODEL", f"constraint {cid}: distance needs two different points")
        value = _model_number(entry.get("value"), f"{cid}.value")
        if value <= 0:
            _fail("INVALID_MODEL",
                  f"constraint {cid}: distance value must be > 0 (value=0 is not a usable distance residual: its gradient is zero at the solution)",
                  f"For two coincident points use {{\"id\":\"{cid}\",\"type\":\"coincident\",\"a\":\"{a}\",\"b\":\"{b}\"}} (3 equations p_a - p_b = 0).")
        return Constraint(cid, "distance", f"distance({a},{b})={_fmt(value)}", 1, "length",
                          [(a, b)], {"a": a, "b": b, "value": value})

    if kind == "coincident":
        reject_unknown(allowed("a", "b"))
        a = _require_point(points, entry.get("a"), f"{cid}.a")
        b = _require_point(points, entry.get("b"), f"{cid}.b")
        if a == b:
            _fail("INVALID_MODEL", f"constraint {cid}: coincident needs two different points")
        return Constraint(cid, "coincident", f"coincident({a},{b})", 3, "length",
                          [(a, b), (a, b), (a, b)], {"a": a, "b": b})

    if kind == "angle":
        reject_unknown(allowed("a", "b", "c", "value"))
        a = _require_point(points, entry.get("a"), f"{cid}.a")
        b = _require_point(points, entry.get("b"), f"{cid}.b")
        c = _require_point(points, entry.get("c"), f"{cid}.c")
        if len({a, b, c}) < 3:
            _fail("INVALID_MODEL", f"constraint {cid}: angle needs three distinct points (vertex is b)")
        value = _finite_number(entry.get("value"), f"{cid}.value")
        if not 0 < value < 180:
            _fail("INVALID_MODEL", f"constraint {cid}: angle value must be strictly between 0 and 180 degrees")
        return Constraint(cid, "angle", f"angle({a},{b},{c})={_fmt(value)}deg", 1, "radian",
                          [(a, b, c)],
                          {"a": a, "b": b, "c": c, "value": value, "theta0": math.radians(value)})

    if kind == "coplanar":
        reject_unknown(allowed("points"))
        names = entry.get("points")
        if not isinstance(names, list) or len(names) != 4:
            _fail("INVALID_MODEL", f"constraint {cid}: coplanar needs exactly four point names in points:[a,b,c,d]")
        names = [_require_point(points, name, f"{cid}.points") for name in names]
        if len(set(names)) != 4:
            _fail("INVALID_MODEL", f"constraint {cid}: coplanar needs four distinct points")
        return Constraint(cid, "coplanar", "coplanar(" + ",".join(names) + ")", 1, "radian",
                          [tuple(names)], {"points": names})

    if kind == "plane":
        reject_unknown(allowed("point", "origin", "normal"))
        point = _require_point(points, entry.get("point"), f"{cid}.point")
        origin = _vector(entry.get("origin"), 3, f"{cid}.origin", limit=MAX_ABS_INPUT)
        normal = _vector(entry.get("normal"), 3, f"{cid}.normal", limit=MAX_ABS_INPUT)
        with np.errstate(over="ignore", invalid="ignore"):
            length = float(np.linalg.norm(normal))
        if not math.isfinite(length):
            _fail("NUMERIC_OVERFLOW", f"constraint {cid}: plane normal norm is not finite",
                  "Rescale the plane normal so its components are within +/-1e100.")
        if length < 1e-15:
            _fail("INVALID_MODEL", f"constraint {cid}: plane normal must be nonzero")
        unit = normal / length
        return Constraint(cid, "plane", f"plane({point}; n={_ptext(unit)}, o={_ptext(origin)})", 1, "length",
                          [(point,)], {"point": point, "origin": origin, "unit": unit})

    if kind == "position":
        reject_unknown(allowed("point", "value"))
        point = _require_point(points, entry.get("point"), f"{cid}.point")
        target = _vector(entry.get("value"), 3, f"{cid}.value", limit=MAX_ABS_INPUT)
        return Constraint(cid, "position", f"position({point})={_ptext(target)}", 3, "length",
                          [(point,), (point,), (point,)], {"point": point, "value": target})

    if kind == "rigid":
        reject_unknown(allowed("points"))
        names = entry.get("points")
        if not isinstance(names, list) or len(names) < 2:
            _fail("INVALID_MODEL", f"constraint {cid}: rigid needs points:[name,...] with at least two points")
        names = [_require_point(points, name, f"{cid}.points") for name in names]
        if len(set(names)) != len(names):
            _fail("INVALID_MODEL", f"constraint {cid}: rigid point names must be distinct")
        pairs = []
        support = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                with np.errstate(over="ignore", invalid="ignore"):
                    length = float(np.linalg.norm(points[a] - points[b]))
                if not math.isfinite(length):
                    _fail("NUMERIC_OVERFLOW", f"constraint {cid}: initial distance of rigid pair ({a},{b}) overflowed",
                          "Rescale the model so coordinates are within +/-1e100.")
                pairs.append({"a": a, "b": b, "value": length})
                support.append((a, b))
        return Constraint(cid, "rigid", "rigid(" + ",".join(names) + f"; {len(pairs)} distances)", len(pairs), "length",
                          support, {"points": names, "pairs": pairs})

    _fail("INVALID_MODEL", f"unknown constraint type {kind!r}",
          "Supported: distance, coincident, angle, coplanar, plane, position, rigid.")
    raise AssertionError("unreachable")


def flatten_initial(model: Model) -> np.ndarray:
    if not model.free:
        return np.zeros(0, dtype=float)
    return np.concatenate([model.points[name] for name in model.free])


def build_points(model: Model, x: np.ndarray) -> dict[str, np.ndarray]:
    points = {name: model.points[name] for name in model.names}
    for i, name in enumerate(model.free):
        points[name] = np.asarray(x[3 * i:3 * i + 3], dtype=float)
    return points


def _unit_perp(e: np.ndarray) -> np.ndarray:
    """Deterministic unit vector perpendicular to a unit vector e."""
    index = int(np.argmin(np.abs(e)))
    axis = np.zeros(3, dtype=float)
    axis[index] = 1.0
    vector = np.cross(e, axis)
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 0.0:  # pragma: no cover - unreachable for a unit e
        vector = np.cross(e, np.array([1.0, 1.0, 1.0]))
        norm = float(np.linalg.norm(vector))
    return vector / norm


def evaluate(model: Model, x: np.ndarray, with_jac: bool = True):
    """Return (residual vector, Jacobian) or just the residual when with_jac=False.

    Residual units: length for distance/plane/position/coincident/rigid,
    radians for angle and for coplanar (signed out-of-plane elevation angle).
    """
    x = np.asarray(x, dtype=float)
    if x.size != model.nvars:
        _fail("INTERNAL_ERROR", f"x has size {x.size}, expected {model.nvars}")
    if not np.all(np.isfinite(x)):
        _fail("NUMERIC_OVERFLOW", "configuration contains non-finite coordinates",
              "Rescale the model / retry with a finite initial configuration.")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        res, jac = _evaluate_raw(model, x, with_jac)
    if not np.all(np.isfinite(res)):
        _fail("NUMERIC_OVERFLOW",
              "constraint residual is not finite (floating-point overflow at this configuration)",
              "Rescale the model so coordinates/values stay within +/-1e100, or avoid huge trial coordinates.")
    if jac is not None and not np.all(np.isfinite(jac)):
        _fail("NUMERIC_OVERFLOW",
              "constraint Jacobian has non-finite entries (floating-point overflow at this configuration)",
              "Rescale the model so coordinates/values stay within +/-1e100, or avoid huge trial coordinates.")
    return (res, jac) if with_jac else res


def _evaluate_raw(model: Model, x: np.ndarray, with_jac: bool):
    points = build_points(model, x)
    res = np.zeros(model.nrows, dtype=float)
    jac = np.zeros((model.nrows, model.nvars), dtype=float) if with_jac else None
    row = 0

    def add_grad(target_row: int, name: str, grad: np.ndarray) -> None:
        if jac is None:
            return
        start = model.col.get(name)
        if start is not None:
            jac[target_row, start:start + 3] += grad

    for c in model.constraints:
        if c.kind == "distance":
            a, b, value = c.data["a"], c.data["b"], c.data["value"]
            delta = points[a] - points[b]
            length = float(np.linalg.norm(delta))
            res[row] = length - value
            if length > MIN_RAY:
                g = delta / length
                add_grad(row, a, g)
                add_grad(row, b, -g)
            row += 1
        elif c.kind == "coincident":
            a, b = c.data["a"], c.data["b"]
            delta = points[a] - points[b]
            for k in range(3):
                res[row + k] = delta[k]
            if jac is not None:
                sa = model.col.get(a)
                sb = model.col.get(b)
                if sa is not None:
                    for k in range(3):
                        jac[row + k, sa + k] += 1.0
                if sb is not None:
                    for k in range(3):
                        jac[row + k, sb + k] -= 1.0
            row += 3
        elif c.kind == "rigid":
            for pair in c.data["pairs"]:
                a, b, value = pair["a"], pair["b"], pair["value"]
                delta = points[a] - points[b]
                length = float(np.linalg.norm(delta))
                res[row] = length - value
                if length > MIN_RAY:
                    g = delta / length
                    add_grad(row, a, g)
                    add_grad(row, b, -g)
                row += 1
        elif c.kind == "angle":
            # Residual is theta - theta0 in RADIANS, theta = atan2(|u x v|, u.v).
            # Unlike cos(theta)-cos(theta0) this does not flatten at collinear
            # rays; for 0<theta<pi the analytic gradient is
            #   d theta / d p_a = -(n_hat x u_hat)/ru,  d theta / d p_c = -(v_hat x n_hat)/rv.
            # At theta exactly 0 or pi the residual is non-differentiable; we
            # return a deterministic non-zero subgradient (and flag the
            # configuration as singular in analyze_model).
            a, b, cname = c.data["a"], c.data["b"], c.data["c"]
            u0 = points[a] - points[b]
            v0 = points[cname] - points[b]
            ru, rv = float(np.linalg.norm(u0)), float(np.linalg.norm(v0))
            if ru < MIN_RAY or rv < MIN_RAY:
                _fail("DEGENERATE_ANGLE", f"constraint {c.id}: angle {a}-{b}-{cname} has a zero-length ray at this configuration",
                      "Move the initial point(s) so all three points are distinct and all rays have nonzero length.")
            u, v = u0 / ru, v0 / rv
            dot = float(np.dot(u, v))
            dot = 1.0 if dot > 1.0 else (-1.0 if dot < -1.0 else dot)
            normal = np.cross(u, v)
            sin_theta = float(np.linalg.norm(normal))
            theta = math.atan2(sin_theta, dot)
            res[row] = theta - c.data["theta0"]
            if jac is not None:
                if sin_theta > COLLINEAR_SIN:
                    nhat = normal / sin_theta
                    gu = -np.cross(nhat, u) / ru
                    gv = -np.cross(v, nhat) / rv
                else:  # exactly collinear: choose a consistent unit normal
                    e = u if dot >= 0 else v
                    nhat = np.cross(e, _unit_perp(e))
                    if dot < 0:
                        nhat = -nhat
                    gu = -np.cross(nhat, u) / ru
                    gv = -np.cross(v, nhat) / rv
                gb = -(gu + gv)
                add_grad(row, a, gu)
                add_grad(row, b, gb)
                add_grad(row, cname, gv)
            row += 1
        elif c.kind == "coplanar":
            a, b, cname, d = c.data["points"]
            theta, ga, gb, gc, gd = _coplanar_residual(points[a], points[b], points[cname], points[d])
            res[row] = theta
            if jac is not None:
                add_grad(row, a, ga)
                add_grad(row, b, gb)
                add_grad(row, cname, gc)
                add_grad(row, d, gd)
            row += 1
        elif c.kind == "plane":
            p = points[c.data["point"]]
            n = c.data["unit"]
            res[row] = float(np.dot(n, p - c.data["origin"]))
            add_grad(row, c.data["point"], n)
            row += 1
        elif c.kind == "position":
            p = points[c.data["point"]]
            target = c.data["value"]
            start = model.col.get(c.data["point"])
            for k in range(3):
                res[row + k] = p[k] - target[k]
                if jac is not None and start is not None:
                    jac[row + k, start + k] = 1.0
            row += 3
        else:  # pragma: no cover
            _fail("INTERNAL_ERROR", f"unhandled constraint kind {c.kind}")
    if row != model.nrows:  # pragma: no cover
        _fail("INTERNAL_ERROR", "row count mismatch")
    return res, jac


def _residual_stats(res: np.ndarray) -> dict[str, float]:
    if res.size == 0:
        return {"max_abs": 0.0, "rms": 0.0, "norm": 0.0}
    return {
        "max_abs": float(np.max(np.abs(res))),
        "rms": float(np.sqrt(np.mean(res * res))),
        "norm": float(np.linalg.norm(res)),
    }


def _constraint_residuals(model: Model, res: np.ndarray, tolerance: float) -> list[dict[str, Any]]:
    out = []
    row = 0
    for c in model.constraints:
        part = res[row:row + c.nrows]
        out.append({
            "id": c.id,
            "type": c.kind,
            "summary": c.summary,
            "unit": c.unit,
            "max_abs": float(np.max(np.abs(part))) if part.size else 0.0,
            "norm": float(np.linalg.norm(part)),
            "ok": bool(part.size == 0 or np.max(np.abs(part)) <= tolerance),
        })
        row += c.nrows
    return out


def _mode_dicts(model: Model, vectors: list[np.ndarray]) -> list[dict[str, Any]]:
    out = []
    for index, vector in enumerate(vectors, start=1):
        peak = float(np.max(np.abs(vector))) if vector.size else 0.0
        if peak > 0:
            vector = vector / peak
        first = next((v for v in vector if abs(v) > 1e-12), 0.0)
        if first < 0:
            vector = -vector
        displacement: dict[str, list[float]] = {}
        for i, name in enumerate(model.free):
            part = vector[3 * i:3 * i + 3]
            displacement[name] = [round(float(v), MODE_DECIMALS) + 0.0 for v in part]
        out.append({"mode": index, "displacement": displacement})
    return out


def _rows_by_constraint(model: Model, mask: np.ndarray) -> list[str]:
    ids: list[str] = []
    row = 0
    for c in model.constraints:
        if bool(mask[row:row + c.nrows].any()):
            ids.append(c.id)
        row += c.nrows
    return ids


def _collinear_angle_ids(model: Model, x: np.ndarray) -> list[str]:
    """Angle constraints whose rays are exactly collinear at x (non-differentiable residual)."""
    points = build_points(model, x)
    out: list[str] = []
    for c in model.constraints:
        if c.kind != "angle":
            continue
        u0 = points[c.data["a"]] - points[c.data["b"]]
        v0 = points[c.data["c"]] - points[c.data["b"]]
        ru = float(np.linalg.norm(u0))
        rv = float(np.linalg.norm(v0))
        if ru <= MIN_RAY or rv <= MIN_RAY:
            continue  # evaluate() would have raised DEGENERATE_ANGLE already
        s = float(np.linalg.norm(np.cross(u0 / ru, v0 / rv)))
        if s <= COLLINEAR_SIN:
            out.append(c.id)
    return out


def _rank_drop_probe(model: Model, x: np.ndarray, rank: int, rank_tol: float,
                     explicit_tol: bool) -> dict[str, Any]:
    """Rank-stability probe: perturb the free coordinates slightly and re-measure the rank.

    If a nearby (generic-looking) perturbation has a HIGHER rank, the current
    configuration is likely special / rank-deficient (e.g. a planar or collinear
    K4 `rigid`: rank 5/3 at the special point vs 6 generically).  A positive
    result is a warning about a rank drop; a negative result is NOT a proof of
    regularity (the probe is only two deterministic perturbations).
    """
    base: dict[str, Any] = {"performed": False, "step": None, "perturbed_ranks": [],
                            "max_rank": None, "rank_drop_suspected": False}
    m, n = model.nrows, model.nvars
    if m == 0 or n == 0:
        return base
    x = np.asarray(x, dtype=float)
    step = RANK_PROBE_REL_STEP * max(1.0, float(np.max(np.abs(x))) if x.size else 1.0)
    rng = np.random.default_rng(RANK_PROBE_SEED)
    ranks: list[int] = []
    for _ in range(RANK_PROBE_STEPS):
        xp = x + rng.normal(0.0, step, size=n)
        try:
            _, jp = evaluate(model, xp, with_jac=True)
        except RigidFailure:
            continue
        sp = np.linalg.svd(jp, compute_uv=False)
        s0 = float(sp[0]) if sp.size else 0.0
        tol = rank_tol if explicit_tol else max(m, n, 1) * float(np.finfo(float).eps) * s0
        ranks.append(int(np.sum(sp > tol)) if sp.size else 0)
    if not ranks:
        return base
    max_rank = max(ranks)
    return {"performed": True, "step": float(step), "perturbed_ranks": ranks,
            "max_rank": int(max_rank), "rank_drop_suspected": bool(max_rank > rank)}


def analyze_model(model: Model, x: np.ndarray | None = None, tolerance: float = DEFAULT_TOLERANCE,
                  include_modes: bool = False, max_modes: int = DEFAULT_MAX_MODES,
                  rank_tolerance: float | None = None) -> dict[str, Any]:
    if x is None:
        x = flatten_initial(model)
    x = np.asarray(x, dtype=float)
    res, jac = evaluate(model, x, with_jac=True)
    stats = _residual_stats(res)
    consistent = stats["max_abs"] <= tolerance
    m, n = jac.shape

    if m > 0 and n > 0:
        _, singular, vt = np.linalg.svd(jac, full_matrices=True)
    elif m == 0:
        singular = np.zeros(0)
        vt = np.eye(n) if n > 0 else np.zeros((0, 0))
    else:  # n == 0 and m > 0
        singular = np.zeros(0)
        vt = np.zeros((0, 0))

    if rank_tolerance is not None:
        rank_tol = float(rank_tolerance)
        rank_source = "explicit"
    else:
        s0 = float(singular[0]) if singular.size else 0.0
        # scale-relative threshold (no absolute floor): at large coordinate scales
        # an angle gradient is ~1/ray_length and must not be called "degenerate".
        rank_tol = max(m, n, 1) * float(np.finfo(float).eps) * s0
        rank_source = "default"
    rank = int(np.sum(singular > rank_tol)) if singular.size else 0
    dof = n - rank
    left_null_dim = m - rank

    # Structural zero rows: every point the row touches is fixed.  Numeric zero
    # rows: rows whose gradient is below the effective rank tolerance.
    row_support = [support for c in model.constraints for support in c.row_support]
    if m > 0:
        structural_mask = np.array([all(name in model.fixed for name in support) for support in row_support],
                                   dtype=bool)
        row_inf = np.max(np.abs(jac), axis=1) if n > 0 else np.zeros(m, dtype=float)
        numeric_zero_mask = row_inf <= rank_tol
    else:
        structural_mask = np.zeros(0, dtype=bool)
        numeric_zero_mask = np.zeros(0, dtype=bool)
    degenerate_mask = (~structural_mask) & numeric_zero_mask
    zero_rows = int(structural_mask.sum())
    degenerate_rows = int(degenerate_mask.sum())
    self_stress_dim = max(0, m - zero_rows - degenerate_rows - rank)
    collinear_ids = _collinear_angle_ids(model, x)
    rank_probe = _rank_drop_probe(model, x, rank, rank_tol, explicit_tol=rank_source == "explicit")
    rank_drop_suspected = bool(rank_probe.get("rank_drop_suspected"))
    singular_configuration = bool(degenerate_rows > 0 or collinear_ids or rank_drop_suspected)

    warnings: list[str] = []
    if degenerate_rows > 0:
        warnings.append(
            f"{degenerate_rows} constraint row(s) have a numerically zero Jacobian at this configuration "
            "(degenerate geometry, e.g. coincident distance endpoints, or a coplanar row at an ill-defined "
            "base / D at the base centroid / D vertically above it); "
            "rank, dof, self_stress_dim and the verdict are only a linearization convention here and are NOT trustworthy.")
    if collinear_ids:
        warnings.append(
            "angle constraint(s) " + ", ".join(collinear_ids) + " are exactly collinear at this configuration "
            "(theta = 0 or 180 deg): the angle residual is non-differentiable there and the returned Jacobian row "
            "is a chosen non-zero subgradient, not a true derivative; rank/dof are heuristic at this point.")
    if rank_drop_suspected:
        warnings.append(
            f"rank-drop probe: rank at this configuration is {rank}, but a nearby perturbed configuration gives "
            f"rank {rank_probe.get('max_rank')} (step {rank_probe.get('step'):.3g}). This configuration is likely "
            "special / non-generic; dof, verdict and self_stress_dim here may be linearization artifacts.")

    zero_ids = _rows_by_constraint(model, structural_mask) if m else []
    deg_ids = _rows_by_constraint(model, degenerate_mask) if m else []
    zero_row_indices = [int(i) for i in np.nonzero(structural_mask)[0]] if m else []
    degenerate_row_indices = [int(i) for i in np.nonzero(degenerate_mask)[0]] if m else []

    if not consistent:
        verdict = "unsatisfied"
    elif dof == 0:
        verdict = "infinitesimally_rigid"
    else:
        verdict = "mechanism"

    out: dict[str, Any] = {
        "consistent": bool(consistent),
        "tolerance": float(tolerance),
        "variables": n,
        "fixed_point_count": len(model.fixed),
        "free_point_count": len(model.free),
        "fixed_points": [name for name in model.names if name in model.fixed],
        "free_points": list(model.free),
        "equations": m,
        "rank": rank,
        "dof": dof,
        "left_null_dim": left_null_dim,
        "zero_rows": zero_rows,
        "zero_row_indices": zero_row_indices,
        "zero_row_constraint_ids": zero_ids,
        "zero_row_ids": zero_ids,  # 0.2.0 name: constraint ids, NOT row numbers
        "degenerate_rows": degenerate_rows,
        "degenerate_row_indices": degenerate_row_indices,
        "degenerate_row_constraint_ids": deg_ids,
        "degenerate_row_ids": deg_ids,  # 0.2.0 name: constraint ids, NOT row numbers
        "self_stress_dim": self_stress_dim,
        "verdict": verdict,
        "residual": stats,
        "rank_tolerance": float(rank_tol),
        "rank_tolerance_source": rank_source,
        "rank_gap_ratio": (float(singular[rank - 1] / singular[rank])
                           if 0 < rank < singular.size and singular[rank] > 0 else None),
        "singular_values": [float(v) for v in singular[:MAX_SINGULAR_VALUES]],
        "singular_values_truncated": bool(singular.size > MAX_SINGULAR_VALUES),
        "rank_probe": rank_probe,
        "rank_drop_suspected": rank_drop_suspected,
        "singular_configuration": singular_configuration,
        "warnings": warnings,
        "constraints": _constraint_residuals(model, res, tolerance),
    }
    if include_modes:
        if not consistent:
            out["modes"] = []
            out["modes_note"] = ("modes omitted: the configuration is not consistent "
                                 "(residual > tolerance), so the nullspace at this point has no mechanism meaning; solve first")
        else:
            modes_total = dof
            take = min(max(0, int(max_modes)), modes_total)
            vectors = [vt[rank + i] for i in range(take)] if take > 0 else []
            out["modes"] = _mode_dicts(model, vectors)
            out["modes_truncated"] = modes_total - take if modes_total > take else None
    return out


# ---------------------------------------------------------------------------
# Numerical feasibility: multi-start trust-region least squares with the
# analytic Jacobian.  Finite differences are used only at trial points where
# the analytic evaluation is undefined (e.g. an angle with a zero-length ray).
# ---------------------------------------------------------------------------

class _SolveTimeout(Exception):
    pass


def _safe_residual(model: Model, x: np.ndarray) -> np.ndarray:
    """Residual for the optimizer; a failed/degenerate evaluation becomes a large finite plateau.

    NUMERIC_OVERFLOW is deliberately re-raised: an overflowing configuration is
    reported as a clean error instead of being silently treated as infeasible.
    """
    try:
        res = evaluate(model, x, with_jac=False)
    except RigidFailure as exc:
        if exc.code == "NUMERIC_OVERFLOW":
            raise
        return np.full(model.nrows, 1e3, dtype=float)
    if not np.all(np.isfinite(res)):
        _fail("NUMERIC_OVERFLOW", "residual is not finite during solve",
              "Rescale the model so coordinates/values stay within +/-1e100.")
    return res


def _finite_difference_jacobian(model: Model, x: np.ndarray, fun) -> np.ndarray:
    """Central-difference fallback, used only where the analytic Jacobian is undefined."""
    x = np.asarray(x, dtype=float)
    jac = np.zeros((model.nrows, x.size), dtype=float)
    for j in range(x.size):
        h = 1e-6 * max(1.0, abs(float(x[j])))
        xp = x.copy()
        xp[j] += h
        xm = x.copy()
        xm[j] -= h
        jac[:, j] = (fun(xp) - fun(xm)) / (2.0 * h)
    return jac


def _least_squares_problem(model: Model, deadline: float | None = None,
                           counters: dict[str, int] | None = None):
    if counters is None:
        counters = {}

    def check_deadline() -> None:
        if deadline is not None and time.monotonic() >= deadline:
            raise _SolveTimeout()

    def fun(x: np.ndarray) -> np.ndarray:
        check_deadline()
        return _safe_residual(model, x)

    def jac(x: np.ndarray) -> np.ndarray:
        check_deadline()
        try:
            res, jacobian = evaluate(model, x, with_jac=True)
        except RigidFailure as exc:
            if exc.code == "NUMERIC_OVERFLOW":
                raise
            counters["fd_fallbacks"] = counters.get("fd_fallbacks", 0) + 1
            return _finite_difference_jacobian(model, x, fun)
        if np.all(np.isfinite(res)) and np.all(np.isfinite(jacobian)):
            return jacobian
        counters["fd_fallbacks"] = counters.get("fd_fallbacks", 0) + 1
        return _finite_difference_jacobian(model, x, fun)

    return fun, jac


def _run_least_squares(model: Model, x0: np.ndarray, max_nfev: int = DEFAULT_MAX_NFEV,
                       deadline: float | None = None,
                       counters: dict[str, int] | None = None) -> dict[str, Any]:
    if model.nvars == 0:
        stats = _residual_stats(_safe_residual(model, x0))
        return {"x": x0.copy(), "nfev": 0, "njev": 0, "fd_fallbacks": 0,
                "success": bool(stats["max_abs"] <= DEFAULT_TOLERANCE)}
    fun, jac = _least_squares_problem(model, deadline, counters)
    result = least_squares(
        fun,
        x0,
        jac=jac,
        method="trf",
        max_nfev=max_nfev,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    return {
        "x": np.asarray(result.x, dtype=float),
        "nfev": int(result.nfev),
        "njev": int(getattr(result, "njev", 0)),
        "fd_fallbacks": int((counters or {}).get("fd_fallbacks", 0)),
        "status": int(result.status),
        "message": str(result.message),
    }


def solve_model(model: Model, x0: np.ndarray | None = None, restarts: int = DEFAULT_RESTARTS,
                tolerance: float = DEFAULT_TOLERANCE, max_nfev: int = DEFAULT_MAX_NFEV,
                deadline: float | None = None) -> dict[str, Any]:
    """Numerically seek a configuration satisfying all equality constraints."""
    start_x = flatten_initial(model) if x0 is None else np.asarray(x0, dtype=float).copy()
    if start_x.size != model.nvars:
        _fail("INTERNAL_ERROR", "x0 size mismatch")
    initial_res = _safe_residual(model, start_x)
    initial_stats = _residual_stats(initial_res)
    best_x = start_x.copy()
    best_stats = initial_stats
    starts_tried = 0
    total_nfev = 0
    total_njev = 0
    counters: dict[str, int] = {"fd_fallbacks": 0}
    attempt_errors = 0
    timed_out = False
    success = initial_stats["max_abs"] <= tolerance
    if not success:
        rng = np.random.default_rng(20261215)
        for attempt in range(max(1, int(restarts))):
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                break
            if attempt == 0:
                candidate = start_x.copy()
            else:
                spread = max(model.scale * 0.35, 0.1)
                candidate = start_x + rng.normal(0.0, spread, size=model.nvars)
            starts_tried += 1
            try:
                result = _run_least_squares(model, candidate, max_nfev=max_nfev, deadline=deadline,
                                            counters=counters)
            except _SolveTimeout:
                timed_out = True
                break
            except RigidFailure as exc:
                if exc.code == "NUMERIC_OVERFLOW":
                    raise
                attempt_errors += 1
                continue
            except Exception:
                attempt_errors += 1
                continue
            total_nfev += int(result.get("nfev", 0))
            total_njev += int(result.get("njev", 0))
            res = _safe_residual(model, result["x"])
            stats = _residual_stats(res)
            if stats["max_abs"] < best_stats["max_abs"]:
                best_x = np.asarray(result["x"], dtype=float).copy()
                best_stats = stats
            if stats["max_abs"] <= tolerance:
                best_x = np.asarray(result["x"], dtype=float).copy()
                best_stats = stats
                success = True
                break
    if not np.all(np.isfinite(best_x)):
        _fail("NUMERIC_OVERFLOW", "solver produced a non-finite configuration",
              "Rescale the model; keep coordinates/values within +/-1e100.")
    return {
        "success": bool(success),
        "x": best_x,
        "residual": best_stats,
        "starts_tried": starts_tried,
        "nfev": total_nfev,
        "njev": total_njev,
        "fd_fallbacks": int(counters.get("fd_fallbacks", 0)),
        "attempt_errors": attempt_errors,
        "timed_out": bool(timed_out),
        "tolerance": tolerance,
        "initial_residual": initial_stats,
    }


CORE_CAVEAT = (
    "numerical result, not a proof: feasibility is decided by multi-start least_squares within the budget; "
    "an infeasible verdict means no satisfying configuration was found. `core` is a candidate conflict core "
    "from a single-pass deletion filter over that numerical oracle. filter_completed / minimality_checked / "
    "minimality_verified say what was actually checked; none of it is a formal certificate."
)


def _x_list(x: np.ndarray) -> list[float]:
    return [float(v) for v in np.asarray(x, dtype=float).ravel()]


def _points_dict(model: Model, x: np.ndarray) -> dict[str, list[float]]:
    points = build_points(model, x)
    return {name: [float(v) for v in points[name]] for name in model.names}


def _core_payload(model: Model, best_x: np.ndarray, *, feasible: bool, core: list[dict[str, Any]],
                  removed: list[str], residual: dict[str, float], core_residual: dict[str, float],
                  tolerance: float, restarts: int, max_nfev: int,
                  starts_tried: int, nfev: int, njev: int,
                  filter_completed: bool, minimality_checked: bool, minimality_verified: bool | None,
                  warnings: list[str], verification: dict[str, Any] | None,
                  found_by: str | None = None) -> dict[str, Any]:
    return {
        "feasible": bool(feasible),
        "found_by": found_by,
        "caveat": CORE_CAVEAT,
        "tolerance": float(tolerance),
        "restarts": int(restarts),
        "max_nfev": int(max_nfev),
        "total": len(model.constraints),
        "core": [dict(item) for item in core],
        "core_size": len(core),
        "candidate_core_ids": [item["id"] for item in core],
        "removed": list(removed),
        "candidate_core": bool(not feasible),
        "filter_completed": bool(filter_completed),
        "minimality_checked": bool(minimality_checked),
        "minimality_verified": minimality_verified,
        "warnings": list(warnings),
        "residual": residual,
        "core_residual": core_residual,
        "best_residual": core_residual,  # 0.1.x name; now always equals core_residual
        "points": _points_dict(model, best_x),
        "free_points": list(model.free),
        "x": _x_list(best_x),
        "starts_tried": int(starts_tried),
        "nfev": int(nfev),
        "njev": int(njev),
        "verification": verification,
    }


def _solution_usage(result: dict[str, Any]) -> tuple[int, int, int]:
    return (int(result.get("starts_tried", 0)), int(result.get("nfev", 0)), int(result.get("njev", 0)))


def _empty_stats() -> dict[str, float]:
    return _residual_stats(np.zeros(0, dtype=float))


def core_model(model: Model, restarts: int = DEFAULT_RESTARTS, tolerance: float = DEFAULT_TOLERANCE,
               max_nfev: int = DEFAULT_MAX_NFEV, deadline: float | None = None,
               verify: bool = True) -> dict[str, Any]:
    """Deletion filter over numerical feasibility -> candidate conflict core (NOT a proof).

    verify=True re-tests the candidate core at a higher budget (restarts >= 12,
    max_nfev >= 3000): (a) try to satisfy the candidate core itself, (b) try
    dropping each single constraint.  A witness refutes the infeasible/minimal
    claim and is reported in `verification.witness`; otherwise
    minimality_verified is only numerical evidence, never a proof.
    """
    total = len(model.constraints)
    solved = solve_model(model, restarts=restarts, tolerance=tolerance, max_nfev=max_nfev, deadline=deadline)
    total_starts, total_nfev, total_njev = _solution_usage(solved)
    warnings: list[str] = []

    if solved["success"]:
        residual = _residual_stats(_safe_residual(model, solved["x"]))
        return _core_payload(
            model, solved["x"], feasible=True, core=[], removed=[], residual=residual,
            core_residual=_empty_stats(), tolerance=tolerance, restarts=restarts, max_nfev=max_nfev,
            starts_tried=total_starts, nfev=total_nfev, njev=total_njev,
            filter_completed=True, minimality_checked=False, minimality_verified=None,
            warnings=warnings, verification=None, found_by="initial_solve")

    core = list(model.constraints)
    removed: list[str] = []
    best_x = np.asarray(solved["x"], dtype=float).copy()
    best_score = float(solved["residual"]["max_abs"])
    complete = not solved["timed_out"]
    if solved["timed_out"]:
        warnings.append("initial solve hit the time budget (timed_out); no deletion-filter pass was run.")

    trial_starts = 0
    trial_nfev = 0
    trial_njev = 0
    if complete:
        for candidate in list(core):
            if deadline is not None and time.monotonic() >= deadline:
                complete = False
                break
            trial = [c for c in core if c is not candidate]
            trial_model = model.with_constraints(trial)
            if trial_model.nrows == 0:
                is_feasible = True
                trial_solved = None
            else:
                trial_solved = solve_model(trial_model, x0=best_x, restarts=restarts, tolerance=tolerance,
                                           max_nfev=max_nfev, deadline=deadline)
                s, f, j = _solution_usage(trial_solved)
                trial_starts += s
                trial_nfev += f
                trial_njev += j
                if trial_solved["timed_out"]:
                    # Do NOT treat a deadline-limited trial as an infeasibility proof.
                    complete = False
                    break
                is_feasible = bool(trial_solved["success"])
            if not is_feasible:
                core = trial
                removed.append(candidate.id)
                if trial_solved is not None and trial_solved["residual"]["max_abs"] < best_score:
                    best_score = float(trial_solved["residual"]["max_abs"])
                    best_x = np.asarray(trial_solved["x"], dtype=float).copy()

    core_payload = [{"id": c.id, "type": c.kind, "summary": c.summary, "nrows": c.nrows} for c in core]
    core_model_only = model.with_constraints(core) if core else model.with_constraints([])
    core_residual = _residual_stats(_safe_residual(core_model_only, best_x)) if core else _empty_stats()
    residual = _residual_stats(_safe_residual(model, best_x))

    if restarts < DEFAULT_RESTARTS:
        warnings.append(
            f"restarts={restarts} is below the default {DEFAULT_RESTARTS}: a 'no solution found' verdict — and any "
            "candidate core derived from it — is weak evidence; raise restarts (or supply a better initial configuration).")
    if not complete:
        warnings.append("deletion filter stopped early (time budget); `core` is not a completed candidate core.")

    verification: dict[str, Any] | None = None
    minimality_checked = False
    minimality_verified: bool | None = None

    if verify and complete and core:
        vr = max(int(restarts), DEFAULT_VERIFY_RESTARTS)
        vm = max(int(max_nfev), DEFAULT_VERIFY_MAX_NFEV)
        v_starts = 0
        v_nfev = 0
        v_njev = 0

        def usage(result: dict[str, Any]) -> None:
            nonlocal v_starts, v_nfev, v_njev
            s, f, j = _solution_usage(result)
            v_starts += s
            v_nfev += f
            v_njev += j

        record: dict[str, Any] = {
            "performed": True,
            "budget": {"restarts": vr, "max_nfev": vm},
            "candidate_core_solve": None,
            "candidate_core_satisfiable": None,
            "drops": [],
            "minimality_refuted_by": None,
            "smaller_infeasible_candidate_ids": None,
            "witness": None,
            "full_from_witness": None,
            "starts_tried": 0,
            "nfev": 0,
            "njev": 0,
            "completed": False,
        }
        stopped = False

        def out_of_time() -> bool:
            return deadline is not None and time.monotonic() >= deadline

        # (a) Is the candidate core itself satisfiable at the higher budget?
        if out_of_time():
            stopped = True
        else:
            vc = solve_model(core_model_only, restarts=vr, tolerance=tolerance, max_nfev=vm, deadline=deadline)
            usage(vc)
            record["candidate_core_solve"] = {
                "success": bool(vc["success"]), "starts_tried": vc["starts_tried"],
                "nfev": vc["nfev"], "njev": vc["njev"], "residual": vc["residual"],
            }
            if vc["timed_out"]:
                stopped = True
            else:
                record["candidate_core_satisfiable"] = bool(vc["success"])
                if vc["success"]:
                    record["witness"] = {
                        "kind": "candidate_core", "dropped": None,
                        "points": _points_dict(model, vc["x"]), "x": _x_list(vc["x"]),
                        "residual": _residual_stats(_safe_residual(core_model_only, vc["x"])),
                    }
                    # Try to turn that witness into a full-model solution.
                    if not out_of_time():
                        vf = solve_model(model, x0=vc["x"], restarts=vr, tolerance=tolerance,
                                         max_nfev=vm, deadline=deadline)
                        usage(vf)
                        record["full_from_witness"] = {
                            "success": bool(vf["success"]), "starts_tried": vf["starts_tried"],
                            "nfev": vf["nfev"], "njev": vf["njev"], "residual": vf["residual"],
                            "points": _points_dict(model, vf["x"]) if vf["success"] else None,
                            "x": _x_list(vf["x"]) if vf["success"] else None,
                        }
                        if vf["timed_out"]:
                            stopped = True
                        if vf["success"]:
                            record["starts_tried"] = v_starts
                            record["nfev"] = v_nfev
                            record["njev"] = v_njev
                            record["completed"] = True
                            full_residual = _residual_stats(_safe_residual(model, vf["x"]))
                            found_warnings = [
                                "original budget found no solution, but the higher-budget verification "
                                "found a full-model witness; `feasible:true` is based on that witness."
                            ]
                            if restarts < DEFAULT_RESTARTS:
                                found_warnings.append(
                                    f"restarts={restarts} is below the default {DEFAULT_RESTARTS}: the initial solve "
                                    f"used that small budget; feasible:true comes from the verification budget "
                                    f"restarts={vr}.")
                            return _core_payload(
                                model, vf["x"], feasible=True, core=[], removed=[],
                                residual=full_residual, core_residual=_empty_stats(),
                                tolerance=tolerance, restarts=restarts, max_nfev=max_nfev,
                                starts_tried=total_starts + trial_starts + v_starts,
                                nfev=total_nfev + trial_nfev + v_nfev,
                                njev=total_njev + trial_njev + v_njev,
                                filter_completed=True, minimality_checked=True, minimality_verified=False,
                                warnings=found_warnings, verification=record,
                                found_by="verification")

        # (b) Minimality of a conflict core means: the core is infeasible AND
        # every single-constraint deletion is FEASIBLE (a smaller subset is
        # satisfiable).  So a feasible drop is expected; a drop that is still
        # infeasible at the higher budget refutes minimality (a smaller
        # candidate conflict exists).
        if not stopped and record["candidate_core_satisfiable"] is not True:
            for candidate in core:
                if out_of_time():
                    stopped = True
                    break
                sub_model = model.with_constraints([c for c in core if c.id != candidate.id])
                if sub_model.nrows == 0:
                    trial_info = {"id": candidate.id, "satisfiable": True, "starts_tried": 0,
                                  "nfev": 0, "njev": 0, "residual": _empty_stats(),
                                  "witness": {"points": _points_dict(model, best_x),
                                              "x": _x_list(best_x)}}
                    record["drops"].append(trial_info)
                    continue
                s1 = solve_model(sub_model, restarts=vr, tolerance=tolerance, max_nfev=vm, deadline=deadline)
                usage(s1)
                chosen = s1
                ok = bool(s1["success"])
                timed = bool(s1["timed_out"])
                if not ok and not timed:
                    s2 = solve_model(sub_model, x0=best_x, restarts=vr, tolerance=tolerance,
                                     max_nfev=vm, deadline=deadline)
                    usage(s2)
                    if s2["success"]:
                        ok = True
                        chosen = s2
                    elif s2["timed_out"]:
                        timed = True
                if timed and not ok:
                    stopped = True
                    break
                info = {"id": candidate.id, "satisfiable": bool(ok),
                        "starts_tried": chosen["starts_tried"], "nfev": chosen["nfev"],
                        "njev": chosen["njev"], "residual": chosen["residual"]}
                if ok:
                    info["witness"] = {"points": _points_dict(model, chosen["x"]),
                                       "x": _x_list(chosen["x"])}
                record["drops"].append(info)
                if not ok:
                    # Removing this constraint still leaves an infeasible subset:
                    # the candidate core is not minimal.
                    record["minimality_refuted_by"] = candidate.id
                    record["smaller_infeasible_candidate_ids"] = [c.id for c in core if c.id != candidate.id]
                    break

        record["starts_tried"] = v_starts
        record["nfev"] = v_nfev
        record["njev"] = v_njev
        record["completed"] = not stopped
        verification = record
        total_starts += v_starts
        total_nfev += v_nfev
        total_njev += v_njev

        if not stopped:
            minimality_checked = True
            if record["candidate_core_satisfiable"] is True:
                minimality_verified = False
                warnings.append(
                    "minimality review: the candidate core itself is satisfiable at the higher verification budget "
                    "— the infeasible verdict is unreliable; raise restarts / change the initial configuration.")
            elif record["minimality_refuted_by"] is not None:
                minimality_verified = False
                warnings.append(
                    f"minimality review: dropping {record['minimality_refuted_by']} from the candidate core still "
                    "left an infeasible subset at the verification budget — the candidate core is NOT minimal "
                    "(a smaller conflict exists); raise restarts and recompute.")
            else:
                minimality_verified = True  # numerical evidence only; the caveat states that
        else:
            warnings.append("minimality review stopped before finishing (time budget); minimality is unverified.")
    elif verify and complete and not core:
        warnings.append("candidate core is empty while no solution was found; result is inconclusive.")

    if not verify and complete:
        warnings.append("minimality review skipped (verify=false): `core` is only the completed deletion-filter candidate.")

    return _core_payload(
        model, best_x, feasible=False, core=core_payload, removed=removed, residual=residual,
        core_residual=core_residual, tolerance=tolerance, restarts=restarts, max_nfev=max_nfev,
        starts_tried=total_starts + trial_starts, nfev=total_nfev + trial_nfev,
        njev=total_njev + trial_njev, filter_completed=complete,
        minimality_checked=minimality_checked, minimality_verified=minimality_verified,
        warnings=warnings, verification=verification, found_by=None)


HELP = """rigid model (first-order constraint/Jacobian kernel):
{
  "points": {"A": [0,0,0], "B": [3,0,0], "C": [0,1,0], ...},
  "fixed": ["A","B"],                          // optional: fixed point names (initial coords); or {name:[x,y,z]}
  "constraints": [
    {"id":"c1", "type":"distance", "a":"A", "b":"B", "value":3},        // value must be > 0
    {"id":"c2", "type":"coincident", "a":"A", "b":"B"},                  // p_a = p_b (3 rows)
    {"id":"c3", "type":"angle", "a":"A", "b":"B", "c":"C", "value":90},  // degrees at b; residual in RADIANS
    {"id":"c4", "type":"coplanar", "points":["A","B","C","D"]},          // signed out-of-plane angle of D, RADIANS
    {"id":"c5", "type":"plane", "point":"D", "origin":[0,0,0], "normal":[0,0,1]},
    {"id":"c6", "type":"position", "point":"D", "value":[0,0,1]},        // 3 rows
    {"id":"c7", "type":"rigid", "points":["A","B","C","D"]}              // all mutual distances = initial
  ]
}
residual units per constraint: distance/coincident/plane/position/rigid = length; angle = radians; coplanar = radians.
coplanar: with n=(B-A)x(C-A), w=p_D-(p_A+p_B+p_C)/3:
  theta = atan2(w.n, |n|*|w_perp|) in [-pi/2, pi/2];  theta=0 iff A,B,C,D are coplanar.
  It is homogeneous of degree 0: independent of translation, uniform scaling and unrelated points, and depends only
  on these four points. tolerance=1e-6 is an angular threshold: 1e-6 rad ~= 5.7e-5 deg.
  Degenerate coplanar rows (collinear/collapsed base, D at the base centroid, or w perpendicular to the plane)
  have a zero gradient row and are reported as degenerate_rows / singular_configuration.
`tolerance` is an absolute threshold in these mixed units, not a single geometric error bound.

ops:
  analyze {model, tolerance?:1e-6, modes?:false, max_modes?:6, rank_tolerance?:number}
     -> consistent, residual, variables, equations, rank, dof, left_null_dim, zero_rows (structural fixed-only rows),
        zero_row_indices / zero_row_constraint_ids (row numbers vs constraint ids), degenerate_rows,
        self_stress_dim, effective rank_tolerance + singular values, rank_probe + rank_drop_suspected,
        warnings, free_points/fixed_points (name arrays) + *_point_count, optional infinitesimal mechanism modes.
        self_stress_dim = equations - zero_rows - degenerate_rows - rank; left_null_dim = equations - rank.
        default rank_tolerance = max(m,n,1)*eps*sigma1 (scale-relative; no absolute floor).
        singular_configuration=false only means NO degenerate row, collinear angle or rank drop was detected;
        it does NOT prove the configuration is regular (do not read rank/dof as a mechanism certificate).
        modes are returned only when consistent=true.
  solve {model, tolerance?:1e-6, restarts?:6, max_nfev?:2000, modes?:false, max_modes?:6, rank_tolerance?:number}
     -> multi-start least_squares with the ANALYTIC Jacobian (finite differences only as a degenerate-point fallback);
        returns full-precision points, x (nvars, in free_points order) + the analysis at those points.
        jacobian is "analytic" only if every Jacobian evaluation was analytic, "mixed" if any FD fallback ran,
        "not_used" if least_squares was not needed (jacobian counts are in njev / fd_fallbacks).
        restarts counts all starts (incl. the initial one).
  core {model, tolerance?:1e-6, restarts?:6, max_nfev?:2000, verify?:true}
     -> candidate conflict core from a single-pass deletion filter (NOT a proof). Reports filter_completed,
        minimality_checked, minimality_verified, found_by; the higher-budget minimality review is on by default.
  help {}

Notes: dof = variables - rank(J) is the infinitesimal tangent-space dimension at this configuration (it includes
rigid-body motions unless fixed points remove them) and assumes a regular point; at singular configurations
(degenerate_rows>0, exactly collinear angle, or a rank drop found by rank_probe) rank/dof are heuristic.
Every constraint is equality-only.
solve is local/numerical; core is a heuristic over that numerical oracle, not a formal certificate."""


def analyze_from_args(args: dict[str, Any]) -> dict[str, Any]:
    model = parse_model(args.get("model"))
    tolerance = _argument_number(args.get("tolerance", DEFAULT_TOLERANCE), "tolerance")
    if tolerance <= 0:
        _fail("INVALID_ARGUMENT", "tolerance must be > 0")
    modes = bool(args.get("modes", False))
    max_modes = args.get("max_modes", DEFAULT_MAX_MODES)
    if isinstance(max_modes, bool) or not isinstance(max_modes, int) or max_modes < 0 or max_modes > 100:
        _fail("INVALID_ARGUMENT", "max_modes must be an integer from 0 to 100")
    rank_tol = args.get("rank_tolerance")
    if rank_tol is not None:
        rank_tol = _argument_number(rank_tol, "rank_tolerance")
        if rank_tol <= 0:
            _fail("INVALID_ARGUMENT", "rank_tolerance must be > 0")
    analysis = analyze_model(model, tolerance=tolerance, include_modes=modes, max_modes=max_modes, rank_tolerance=rank_tol)
    return {"ok": True, "op": "analyze", **analysis}


def _validate_solver_args(args: dict[str, Any]) -> tuple[float, int, int, bool, int, float | None]:
    tolerance = _argument_number(args.get("tolerance", DEFAULT_TOLERANCE), "tolerance")
    restarts = args.get("restarts", DEFAULT_RESTARTS)
    max_nfev = args.get("max_nfev", DEFAULT_MAX_NFEV)
    modes = bool(args.get("modes", False))
    max_modes = args.get("max_modes", DEFAULT_MAX_MODES)
    if tolerance <= 0:
        _fail("INVALID_ARGUMENT", "tolerance must be > 0")
    if isinstance(restarts, bool) or not isinstance(restarts, int) or restarts < 1 or restarts > 100:
        _fail("INVALID_ARGUMENT", "restarts must be an integer from 1 to 100")
    if isinstance(max_nfev, bool) or not isinstance(max_nfev, int) or max_nfev < 10 or max_nfev > 200000:
        _fail("INVALID_ARGUMENT", "max_nfev must be an integer from 10 to 200000")
    if isinstance(max_modes, bool) or not isinstance(max_modes, int) or max_modes < 0 or max_modes > 100:
        _fail("INVALID_ARGUMENT", "max_modes must be an integer from 0 to 100")
    rank_tol = args.get("rank_tolerance")
    if rank_tol is not None:
        rank_tol = _argument_number(rank_tol, "rank_tolerance")
        if rank_tol <= 0:
            _fail("INVALID_ARGUMENT", "rank_tolerance must be > 0")
    return tolerance, restarts, max_nfev, modes, max_modes, rank_tol


def solve_from_args(args: dict[str, Any]) -> dict[str, Any]:
    model = parse_model(args.get("model"))
    tolerance, restarts, max_nfev, modes, max_modes, rank_tol = _validate_solver_args(args)
    deadline = time.monotonic() + 70.0
    solved = solve_model(model, restarts=restarts, tolerance=tolerance, max_nfev=max_nfev, deadline=deadline)
    analysis = analyze_model(model, x=solved["x"], tolerance=tolerance, include_modes=modes,
                             max_modes=max_modes, rank_tolerance=rank_tol)
    warnings = list(analysis.get("warnings", []))
    if restarts < DEFAULT_RESTARTS and not solved["success"]:
        warnings.append(
            f"restarts={restarts} is below the default {DEFAULT_RESTARTS}: a failed solve is weak evidence; "
            "raise restarts or improve the initial configuration before concluding infeasibility.")
    if solved["timed_out"]:
        warnings.append("solve hit the time budget (timed_out); this is not an infeasibility verdict.")
    if solved["njev"] == 0:
        jacobian_mode = "not_used"
    elif solved["fd_fallbacks"] > 0:
        jacobian_mode = "mixed"
    else:
        jacobian_mode = "analytic"
    return {
        "ok": True,
        "op": "solve",
        "success": bool(solved["success"]),
        "points": _points_dict(model, solved["x"]),
        "starts_tried": solved["starts_tried"],
        "nfev": solved["nfev"],
        "njev": solved["njev"],
        "jacobian": jacobian_mode,
        "fd_fallbacks": int(solved["fd_fallbacks"]),
        "timed_out": solved["timed_out"],
        "attempt_errors": solved["attempt_errors"],
        "initial_residual": solved["initial_residual"],
        **analysis,
        "x": _x_list(solved["x"]),
        "warnings": warnings,
    }


def core_from_args(args: dict[str, Any]) -> dict[str, Any]:
    model = parse_model(args.get("model"))
    tolerance, restarts, max_nfev, _modes, _max_modes, _rank_tol = _validate_solver_args(args)
    verify = args.get("verify", True)
    if not isinstance(verify, bool):
        _fail("INVALID_ARGUMENT", "verify must be a boolean (default true)")
    deadline = time.monotonic() + 70.0
    result = core_model(model, restarts=restarts, tolerance=tolerance, max_nfev=max_nfev,
                        deadline=deadline, verify=verify)
    result["ok"] = True
    result["op"] = "core"
    return result
