#!/usr/bin/env python3
"""Numerical checks for dsh-rigid 0.2.0 (run by test/rigid.test.mjs).

Validates that the analytic constraint Jacobian matches central finite
differences for every constraint kind (including near-collinear angle rows),
that the collinear angle subgradient is non-zero, and that the angle residual
is the radian angle difference.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

PLUGIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN))
import numpy as np  # noqa: E402
import rigid_core as rc  # noqa: E402


def _fd_jacobian(model, x, h=1e-6):
    x = np.asarray(x, dtype=float)
    Jn = np.zeros((model.nrows, x.size), dtype=float)
    for j in range(x.size):
        step = h * max(1.0, abs(float(x[j])))
        xp = x.copy()
        xp[j] += step
        xm = x.copy()
        xm[j] -= step
        rp = rc.evaluate(model, xp, with_jac=False)
        rm = rc.evaluate(model, xm, with_jac=False)
        Jn[:, j] = (rp - rm) / (2.0 * step)
    return Jn


def _mixed_models():
    return {
        "distance": {
            "points": {"A": [0.3, -0.2, 0.7], "B": [1.1, 0.5, -0.4]},
            "constraints": [{"id": "d", "type": "distance", "a": "A", "b": "B", "value": 1.3}],
        },
        "coincident": {
            "points": {"A": [0.3, -0.2, 0.7], "B": [1.1, 0.5, -0.4]},
            "constraints": [{"id": "c", "type": "coincident", "a": "A", "b": "B"}],
        },
        "angle": {
            "points": {"A": [1.2, 0.1, -0.3], "B": [0.2, -0.4, 0.1], "C": [-0.3, 0.9, 0.4]},
            "constraints": [{"id": "a", "type": "angle", "a": "A", "b": "B", "c": "C", "value": 60}],
        },
        "coplanar": {
            "points": {"A": [0.1, 0.2, 0.0], "B": [1.2, 0.0, 0.2], "C": [0.2, 1.1, -0.1], "D": [0.3, 0.2, 1.1]},
            "constraints": [{"id": "co", "type": "coplanar", "points": ["A", "B", "C", "D"]}],
        },
        "plane": {
            "points": {"A": [0.3, -0.2, 0.7]},
            "constraints": [{"id": "p", "type": "plane", "point": "A", "origin": [0.1, 0.2, 0.3],
                             "normal": [1, 2, -1]}],
        },
        "position": {
            "points": {"A": [0.3, -0.2, 0.7]},
            "constraints": [{"id": "p", "type": "position", "point": "A", "value": [0.1, 0.2, 0.3]}],
        },
        "rigid": {
            "points": {"A": [0.0, 0.0, 0.0], "B": [1.0, 0.0, 0.0], "C": [0.0, 1.0, 0.0], "D": [0.0, 0.0, 1.0]},
            "constraints": [{"id": "r", "type": "rigid", "points": ["A", "B", "C", "D"]}],
        },
        "mixed": {
            "points": {"A": [0.1, 0.2, 0.3], "B": [1.3, 0.1, -0.2], "C": [0.4, 1.2, 0.5],
                       "D": [0.2, 0.3, 1.1], "E": [-0.4, 0.6, 0.2]},
            "fixed": ["E"],
            "constraints": [
                {"id": "d", "type": "distance", "a": "A", "b": "B", "value": 1.0},
                {"id": "ci", "type": "coincident", "a": "D", "b": "E"},
                {"id": "an", "type": "angle", "a": "A", "b": "B", "c": "C", "value": 80},
                {"id": "co", "type": "coplanar", "points": ["A", "B", "C", "D"]},
                {"id": "pl", "type": "plane", "point": "C", "origin": [0.1, 0.2, 0.3], "normal": [1, 2, -1]},
                {"id": "pos", "type": "position", "point": "D", "value": [0.1, 0.1, 0.1]},
                {"id": "ri", "type": "rigid", "points": ["A", "B", "C"]},
            ],
        },
    }


def check_all_kinds() -> int:
    checks = 0
    for name, raw in _mixed_models().items():
        model = rc.parse_model(raw)
        x = rc.flatten_initial(model)
        res, J = rc.evaluate(model, x, with_jac=True)
        Jn = _fd_jacobian(model, x)
        max_abs = float(np.max(np.abs(J - Jn)))
        scale = max(1.0, float(np.linalg.norm(Jn)))
        assert max_abs / scale < 1e-6, (name, max_abs, scale)
        # and the unperturbed residual itself must be finite / the right length
        assert res.shape == (model.nrows,) and np.all(np.isfinite(res)), name
        checks += 1
    print(f"FD jacobian: all {checks} constraint kinds + mixed model match central differences (max_abs/norm < 1e-6)")
    return checks


def check_near_collinear_angle() -> int:
    checks = 0
    for theta in [math.pi / 2, 1e-2, 1e-3, 1e-4, 1e-5,
                  math.pi - 1e-2, math.pi - 1e-3, math.pi - 1e-4]:
        raw = {
            "points": {"A": [math.cos(theta), math.sin(theta), 0.0], "B": [0.0, 0.0, 0.0], "C": [1.0, 0.0, 0.0]},
            "constraints": [{"id": "a", "type": "angle", "a": "A", "b": "B", "c": "C", "value": 90}],
        }
        model = rc.parse_model(raw)
        x = rc.flatten_initial(model)
        res, J = rc.evaluate(model, x, with_jac=True)
        # The residual is the radian angle difference.
        assert abs(float(res[0]) - (theta - math.pi / 2)) < 1e-9, (theta, res[0])
        row_norm = float(np.linalg.norm(J))
        assert row_norm > 0.5, (theta, row_norm)  # gradient does NOT vanish near collinear
        h = min(1e-6, 0.01 * abs(math.sin(theta)))
        Jn = _fd_jacobian(model, x, h=h)
        # Compare against the row scale: the exactly-collinear limit is non-smooth,
        # so the tiny component's relative error is not meaningful there.
        max_abs = float(np.max(np.abs(J - Jn)))
        scale = max(1.0, float(np.linalg.norm(Jn)))
        assert max_abs / scale < 1e-4, (theta, max_abs, scale)
        checks += 1
    print(f"near-collinear angles: {checks} rows (theta = 90, 1e-2..1e-5, pi-1e-2..pi-1e-4 rad) match FD and keep a non-zero gradient")
    return checks


def check_collinear_subgradient() -> int:
    for pA in ([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]):
        raw = {
            "points": {"A": pA, "B": [0.0, 0.0, 0.0], "C": [1.0, 0.0, 0.0]},
            "constraints": [{"id": "a", "type": "angle", "a": "A", "b": "B", "c": "C", "value": 90}],
        }
        model = rc.parse_model(raw)
        res, J = rc.evaluate(model, rc.flatten_initial(model), with_jac=True)
        assert abs(abs(float(res[0])) - math.pi / 2) < 1e-12
        assert float(np.linalg.norm(J)) > 0.5, "collinear angle row must not be a zero row"
        a = rc.analyze_model(model)
        assert a["rank"] == 1 and a["dof"] == 8 and a["self_stress_dim"] == 0, a
        assert a["singular_configuration"] is True
        assert any("collinear" in w for w in a["warnings"]), a["warnings"]
    print("exactly collinear angle rows: non-zero subgradient, rank=1, flagged singular (not a zero row / fake self-stress)")
    return 2


def check_coplanar_elevation_angle() -> int:
    """The coplanar residual is a signed elevation angle (radians) from the base centroid.

    Verify the documented formula independently and FD-check the analytic gradient
    for the unit tetrahedron (regular point), the sneaky far-D case, and a
    genuinely coplanar configuration.
    """

    def own_theta(p):
        a, b, c, d = (np.asarray(x, float) for x in p)
        u = b - a
        v = c - a
        n = np.cross(u, v)
        s = float(np.linalg.norm(n))
        w = d - (a + b + c) / 3.0
        det = float(np.dot(w, n))
        w_perp = w - (det / (s * s)) * n
        return math.atan2(det, s * float(np.linalg.norm(w_perp)))

    cases = {
        "unit tetra": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "sneaky D=(900,0,90)": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [900, 0, 90]],
        "sneaky D=(1e6,0,1e5)": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1e6, 0, 1e5]],
        "coplanar D=(900,0,0)": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [900, 0, 0]],
        "tilted generic": [[0, 0, 0], [1, 0, 0], [0.5, 0.8, 0.3], [0.3, 0.4, 1.2]],
    }
    for name, p in cases.items():
        raw = {"points": {n: p[i] for i, n in enumerate("ABCD")},
               "constraints": [{"id": "co", "type": "coplanar", "points": ["A", "B", "C", "D"]}]}
        model = rc.parse_model(raw)
        x = rc.flatten_initial(model)
        res, J = rc.evaluate(model, x, with_jac=True)
        assert abs(float(res[0]) - own_theta(p)) < 1e-12, (name, res[0], own_theta(p))
        Jn = _fd_jacobian(model, x)
        max_abs = float(np.max(np.abs(J - Jn)))
        scale = max(1.0, float(np.linalg.norm(Jn)))
        assert max_abs / scale < 1e-6, (name, max_abs, scale)
        if name == "sneaky D=(900,0,90)":
            assert abs(float(res[0])) > 0.09, "D=(900,0,90) must be clearly non-coplanar"
            assert abs(own_theta(p)) > 0.09
        if name == "coplanar D=(900,0,0)":
            assert float(res[0]) == 0.0
    print("coplanar elevation angle: formula matches independently; FD gradient ok for unit tetra, far-D, coplanar and tilted cases")
    return len(cases)


def main() -> int:
    total = (check_all_kinds() + check_near_collinear_angle() + check_collinear_subgradient()
             + check_coplanar_elevation_angle())
    print(f"numeric checks passed ({total} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
