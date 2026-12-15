import test from 'node:test'
import assert from 'node:assert/strict'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { execFileSync } from 'node:child_process'

import { createRigidTool, executeRigid, render } from '../lib/tool.js'

const exec = { signal: new AbortController().signal }
const PLUGIN_DIR = path.dirname(path.dirname(fileURLToPath(import.meta.url)))
const PYTHON = process.env.DSH_RIGID_PYTHON || process.env.DSH_MATH_PYTHON || 'python'

async function call(op, args) {
  const value = await executeRigid({ op, args }, exec)
  return { value, text: render(null, value).map((block) => block.text).join('\n') }
}

const triangle = {
  points: { A: [0, 0, 0], B: [1, 0, 0], C: [0, 1, 0] },
  fixed: ['A', 'B'],
  constraints: [
    { id: 'ab', type: 'distance', a: 'A', b: 'B', value: 1 },
    { id: 'ac', type: 'distance', a: 'A', b: 'C', value: 1 },
    { id: 'bc', type: 'distance', a: 'B', b: 'C', value: Math.SQRT2 },
  ],
}

const tetra = {
  points: { A: [0, 0, 0], B: [1, 0, 0], C: [0, 1, 0], D: [0, 0, 1] },
  constraints: [{ id: 'body', type: 'rigid', points: ['A', 'B', 'C', 'D'] }],
}

// Recorded during the early prototype evaluation: 0.1.0 solved this to residual
// 4.7e-13 then emitted 6-decimal-rounded points that re-analyzed to 1.01e-6.
const roundtripBad = {
  points: {
    A: [2.5817624934784673, 0.5897810699430108, -2.0750549823434628],
    B: [1.5427897520113092, -0.7825998588805261, 0.5931039828977949],
    C: [-0.7203903949269739, 0.8312751186057814, 1.0916222254416361],
  },
  fixed: ['A'],
  constraints: [
    { id: 'd0', type: 'distance', a: 'A', b: 'B', value: 0.8231645318274134 },
    { id: 'd1', type: 'distance', a: 'B', b: 'C', value: 0.6653050282964849 },
    { id: 'd2', type: 'distance', a: 'A', b: 'C', value: 1.102259559960309 },
  ],
}

// Recorded during the early prototype evaluation: solve(restarts=1) failed with
// residual 0.0454 while restarts=2 succeeded; 0.1.0 core(restarts=1) then called
// all six constraints a minimal conflict core.
const falseUnsat = {
  points: {
    A: [3.7901666532934826, -1.9024682565891586, 1.9486286532893509],
    B: [3.010885832077423, 2.0016765920799786, 2.9898121322734754],
    C: [-3.816625294340791, -1.6909416482954605, 3.3207932784187486],
    D: [-2.0672899004408958, 1.2114461403330532, -2.1654125976725043],
  },
  constraints: [
    { id: 'a0', type: 'angle', a: 'A', b: 'B', c: 'D', value: 107.920738 },
    { id: 'a1', type: 'angle', a: 'C', b: 'D', c: 'A', value: 2.309032 },
    { id: 'd0', type: 'distance', a: 'A', b: 'B', value: 1.505621 },
    { id: 'd1', type: 'distance', a: 'A', b: 'D', value: 2.844668 },
    { id: 'd2', type: 'distance', a: 'B', b: 'C', value: 0.964635 },
    { id: 'd3', type: 'distance', a: 'A', b: 'C', value: 0.864957 },
  ],
}

// Independent re-implementation of the 0.2.0 coplanar residual:
// signed elevation angle of D over the base plane, measured from the base centroid.
function coplanarAngle(pts) {
  const sub = (x, y) => [x[0] - y[0], x[1] - y[1], x[2] - y[2]]
  const dot = (x, y) => x[0] * y[0] + x[1] * y[1] + x[2] * y[2]
  const cross = (x, y) => [
    x[1] * y[2] - x[2] * y[1],
    x[2] * y[0] - x[0] * y[2],
    x[0] * y[1] - x[1] * y[0],
  ]
  const a = pts.A
  const b = pts.B
  const c = pts.C
  const d = pts.D
  const n = cross(sub(b, a), sub(c, a))
  const s = Math.hypot(...n)
  const centroid = [0, 1, 2].map((i) => (a[i] + b[i] + c[i]) / 3)
  const w = sub(d, centroid)
  const det = dot(w, n)
  const wPerp = [0, 1, 2].map((i) => w[i] - (det / (s * s)) * n[i])
  return Math.atan2(det, s * Math.hypot(...wPerp))
}

test('the tool is one rigidity door: op + args, with a renderer', () => {
  const tool = createRigidTool()
  assert.equal(tool.name, 'rigid')
  assert.deepEqual(tool.parameters.required, ['op'])
  assert.deepEqual(tool.parameters.properties.op.enum, ['analyze', 'solve', 'core', 'help'])
  assert.equal(typeof tool.output.render, 'function')
  assert.ok(tool.description.includes('Jacobian rank'))
  assert.ok(tool.description.includes('not a proof'))
})

test('anchored triangle: rank 2, dof 1, structural zero row; self-stress honestly 0', async () => {
  const { value, text } = await call('analyze', { model: triangle, modes: true })
  assert.equal(value.ok, true, text)
  assert.equal(value.consistent, true)
  assert.equal(value.variables, 3)
  assert.equal(value.equations, 3)
  assert.equal(value.rank, 2)
  assert.equal(value.dof, 1)
  // the extra `ab` constraint touches two FIXED points -> an identically zero row.
  // It is left nullity, NOT a physical self-stress.
  assert.equal(value.left_null_dim, 1)
  assert.equal(value.zero_rows, 1)
  assert.deepEqual(value.zero_row_indices, [0])
  assert.deepEqual(value.zero_row_constraint_ids, ['ab'])
  assert.deepEqual(value.zero_row_ids, ['ab'])
  assert.equal(value.degenerate_rows, 0)
  assert.equal(value.self_stress_dim, 0)
  assert.equal(value.verdict, 'mechanism')
  assert.equal(value.singular_configuration, false)
  assert.deepEqual(value.warnings, [])
  assert.equal(typeof value.rank_tolerance, 'number')
  assert.ok(value.rank_tolerance > 0)
  assert.equal(value.rank_tolerance_source, 'default')
  assert.equal(value.singular_values.length, 3)
  assert.equal(value.modes.length, 1)
  assert.deepEqual(value.modes[0].displacement, { C: [0, 0, 1] })
  assert.ok(text.includes('dof=1'))
  assert.ok(text.includes('zero_rows=1'))
  assert.ok(text.includes('mode 1'))
})

test('solve reaches the manifold with the analytic Jacobian and full-precision points', async () => {
  const model = { ...triangle, points: { A: [0, 0, 0], B: [1, 0, 0], C: [10, 10, 10] } }
  const { value, text } = await call('solve', { model })
  assert.equal(value.ok, true, text)
  assert.equal(value.success, true)
  assert.equal(value.consistent, true)
  assert.ok(value.residual.max_abs < 1e-6)
  assert.ok(value.starts_tried >= 1)
  assert.equal(value.jacobian, 'analytic')
  assert.ok(value.njev > 0, 'least_squares must have called the analytic Jacobian')
  const c = value.points.C
  assert.ok(Math.abs(Math.hypot(...c) - 1) < 1e-6)
  assert.ok(Math.abs(Math.hypot(c[0] - 1, c[1], c[2]) - Math.SQRT2) < 1e-6)
  assert.equal(Object.is(c[0], -0), false, 'lossless JSON: no negative zero in output')
  assert.ok(text.startsWith('solved: yes'))
  assert.ok(text.includes('dof=1'))
  assert.ok(text.includes('analytic'))

  // Full precision: the emitted coordinates have more than 6 decimal digits.
  const raw = JSON.stringify(value.points.C)
  assert.ok(raw.split('.')[1].replace(/[^0-9]/g, '').length > 8, `points look rounded: ${raw}`)
})

test('solve round-trips: re-analyzing the emitted points keeps consistent=true (B4)', async () => {
  // far initial configuration
  const far = { ...triangle, points: { A: [0, 0, 0], B: [1, 0, 0], C: [10, 10, 10] } }
  const solved = await call('solve', { model: far })
  assert.equal(solved.value.success, true, solved.text)
  const again = await call('analyze', {
    model: { points: solved.value.points, constraints: far.constraints },
  })
  assert.equal(again.value.ok, true, again.text)
  assert.equal(again.value.consistent, true)
  assert.ok(Math.abs(again.value.residual.max_abs - solved.value.residual.max_abs) <= 1e-15)

  // the recorded 0.1.0 failure case
  const bad = await call('solve', { model: roundtripBad })
  assert.equal(bad.value.success, true, bad.text)
  assert.equal(bad.value.consistent, true)
  assert.ok(bad.value.residual.max_abs < 1e-6)
  const re = await call('analyze', { model: { points: bad.value.points, constraints: roundtripBad.constraints } })
  assert.equal(re.value.consistent, true, re.text)
  assert.ok(re.value.residual.max_abs < 1e-9, `round trip residual ${re.value.residual.max_abs}`)
})

test('solve exposes x and a free_points NAME array (no longer overwritten by the analysis count)', async () => {
  const solved = await call('solve', { model: roundtripBad })
  assert.equal(solved.value.success, true, solved.text)
  assert.deepEqual(solved.value.free_points, ['B', 'C'], 'solve.free_points is a list of names, not an int')
  assert.equal(solved.value.free_point_count, 2)
  assert.deepEqual(solved.value.fixed_points, ['A'])
  assert.equal(solved.value.fixed_point_count, 1)
  assert.ok(Array.isArray(solved.value.x), 'solve must carry the full-precision variable vector x')
  assert.equal(solved.value.x.length, 6)
  for (let i = 0; i < solved.value.free_points.length; i += 1) {
    const name = solved.value.free_points[i]
    for (let k = 0; k < 3; k += 1) {
      assert.equal(solved.value.x[3 * i + k], solved.value.points[name][k], `x follows free_points order (${name}[${k}])`)
    }
  }

  const an = await call('analyze', { model: triangle })
  assert.deepEqual(an.value.free_points, ['C'])
  assert.equal(an.value.free_point_count, 1)
  assert.deepEqual(an.value.fixed_points, ['A', 'B'])
  assert.equal(an.value.fixed_point_count, 2)
})

test('jacobian label is factual: analytic vs mixed (FD fallback) vs not_used', async () => {
  const far = { ...triangle, points: { A: [0, 0, 0], B: [1, 0, 0], C: [10, 10, 10] } }
  const solved = await call('solve', { model: far })
  assert.equal(solved.value.jacobian, 'analytic')
  assert.equal(solved.value.fd_fallbacks, 0)
  assert.ok(solved.value.njev > 0)

  // initial configuration already satisfies every constraint: least_squares never runs
  const already = await call('solve', { model: triangle })
  assert.equal(already.value.success, true)
  assert.equal(already.value.starts_tried, 0)
  assert.equal(already.value.njev, 0)
  assert.equal(already.value.jacobian, 'not_used')
  assert.equal(already.value.fd_fallbacks, 0)

  // zero-length angle ray: analytic evaluation fails at the initial point and the FD fallback runs
  const deg = await call('solve', {
    model: {
      points: { A: [0, 0, 0], B: [0, 0, 0], C: [1, 0, 0] },
      constraints: [{ id: 'a', type: 'angle', a: 'A', b: 'B', c: 'C', value: 90 }],
    },
  })
  assert.equal(deg.value.ok, true, deg.text)
  assert.equal(deg.value.success, true)
  assert.ok(deg.value.fd_fallbacks > 0, 'the degenerate trial point must have used the finite-difference fallback')
  assert.equal(deg.value.jacobian, 'mixed', 'a solve that used any FD fallback must not be called fully analytic')
})

test('rank-drop probe flags special configurations instead of calling them regular', async () => {
  // coplanar rigid K4: generic rank 6, at this configuration rank 5 / dof 7 / self-stress 1
  const planar = await call('analyze', {
    model: {
      points: { A: [0, 0, 0], B: [1, 0, 0], C: [0, 1, 0], D: [1, 1, 0] },
      constraints: [{ id: 'body', type: 'rigid', points: ['A', 'B', 'C', 'D'] }],
    },
  })
  assert.equal(planar.value.rank, 5)
  assert.equal(planar.value.dof, 7)
  assert.equal(planar.value.self_stress_dim, 1)
  assert.equal(planar.value.singular_configuration, true)
  assert.equal(planar.value.rank_drop_suspected, true)
  assert.equal(planar.value.rank_probe.performed, true)
  assert.equal(planar.value.rank_probe.max_rank, 6)
  assert.ok(planar.value.rank_probe.perturbed_ranks.every((r) => r > planar.value.rank))
  assert.ok(planar.value.warnings.some((w) => w.includes('rank-drop probe')))
  assert.ok(planar.text.includes('SINGULAR'))

  // collinear rigid K4: generic rank 6, here rank 3
  const collinear = await call('analyze', {
    model: {
      points: { A: [0, 0, 0], B: [1, 0, 0], C: [2, 0, 0], D: [3, 0, 0] },
      constraints: [{ id: 'body', type: 'rigid', points: ['A', 'B', 'C', 'D'] }],
    },
  })
  assert.equal(collinear.value.rank, 3)
  assert.equal(collinear.value.rank_drop_suspected, true)
  assert.equal(collinear.value.singular_configuration, true)

  // a generic rigid K4 is NOT flagged
  const generic = await call('analyze', {
    model: {
      points: { A: [0, 0, 0], B: [1, 0, 0], C: [0, 1, 0], D: [0.2, 0.3, 1] },
      constraints: [{ id: 'body', type: 'rigid', points: ['A', 'B', 'C', 'D'] }],
    },
  })
  assert.equal(generic.value.rank, 6)
  assert.equal(generic.value.rank_drop_suspected, false)
  assert.equal(generic.value.singular_configuration, false)
  assert.deepEqual(generic.value.warnings, [])

  // consistent 1-1-2 triangle: rank 2 at the collinear config vs 3 generically
  const flat112 = await call('analyze', {
    model: {
      points: { A: [0, 0, 0], B: [1, 0, 0], C: [2, 0, 0] },
      constraints: [
        { id: 'ab', type: 'distance', a: 'A', b: 'B', value: 1 },
        { id: 'bc', type: 'distance', a: 'B', b: 'C', value: 1 },
        { id: 'ac', type: 'distance', a: 'A', b: 'C', value: 2 },
      ],
    },
  })
  assert.equal(flat112.value.consistent, true)
  assert.equal(flat112.value.rank, 2)
  assert.equal(flat112.value.rank_drop_suspected, true)
  assert.equal(flat112.value.singular_configuration, true)
  assert.ok(flat112.value.warnings.some((w) => w.includes('rank-drop probe')))
})

test('default rank_tolerance is scale-relative: a regular angle at 1e15 scale is not mislabelled degenerate', async () => {
  for (const s of [1e12, 1e15, 1e16]) {
    const a = await call('analyze', {
      model: {
        points: { A: [0, 0, 0], B: [s, 0, 0], C: [0, s, 0] },
        constraints: [{ id: 'a', type: 'angle', a: 'A', b: 'B', c: 'C', value: 45 }],
      },
    })
    assert.equal(a.value.ok, true, a.text)
    assert.equal(a.value.consistent, true, `scale ${s}`)
    assert.equal(a.value.rank, 1, `scale ${s}: the angle row must not be swallowed`)
    assert.equal(a.value.dof, 8)
    assert.equal(a.value.degenerate_rows, 0)
    assert.equal(a.value.singular_configuration, false)
    assert.equal(a.value.rank_tolerance_source, 'default')
    assert.ok(a.value.rank_tolerance > 0 && a.value.rank_tolerance < a.value.singular_values[0])
  }
})

test('a free rigid tetrahedron is an SE(3) body: rank 6, dof 6, self-stress 0', async () => {
  const { value, text } = await call('analyze', { model: tetra, modes: true, max_modes: 2 })
  assert.equal(value.ok, true, text)
  assert.equal(value.consistent, true)
  assert.equal(value.variables, 12)
  assert.equal(value.equations, 6)
  assert.equal(value.rank, 6)
  assert.equal(value.dof, 6)
  assert.equal(value.left_null_dim, 0)
  assert.equal(value.zero_rows, 0)
  assert.equal(value.degenerate_rows, 0)
  assert.equal(value.self_stress_dim, 0)
  assert.equal(value.modes.length, 2)
  assert.equal(value.modes_truncated, 4)
  assert.ok(text.includes('no fixed points'))
  assert.ok(text.includes('SE(3)'))
})

test('fixing three points removes the SE(3) motion: dof 0; anchored rows are structural zero rows', async () => {
  const model = { ...tetra, fixed: ['A', 'B', 'C'] }
  const { value, text } = await call('analyze', { model })
  assert.equal(value.ok, true, text)
  assert.equal(value.variables, 3)
  assert.equal(value.rank, 3)
  assert.equal(value.dof, 0)
  assert.equal(value.verdict, 'infinitesimally_rigid')
  // 3 of the 6 rigid rows connect fixed points only -> structurally zero
  assert.equal(value.zero_rows, 3)
  assert.deepEqual(value.zero_row_indices, [0, 1, 3])
  assert.deepEqual(value.zero_row_constraint_ids, ['body'])
  assert.deepEqual(value.zero_row_ids, ['body'])
  assert.equal(value.left_null_dim, 3)
  assert.equal(value.self_stress_dim, 0)
  assert.ok(text.includes('infinitesimally rigid'))
})

test('3-4-5 triangle + redundant 90 degree angle: genuine self-stress 1, no zero rows', async () => {
  const model = {
    points: { A: [0, 0, 0], B: [3, 0, 0], C: [0, 4, 0] },
    constraints: [
      { id: 'ab', type: 'distance', a: 'A', b: 'B', value: 3 },
      { id: 'ac', type: 'distance', a: 'A', b: 'C', value: 4 },
      { id: 'bc', type: 'distance', a: 'B', b: 'C', value: 5 },
      { id: 'ang', type: 'angle', a: 'B', b: 'A', c: 'C', value: 90 },
    ],
  }
  const { value } = await call('analyze', { model })
  assert.equal(value.ok, true)
  assert.equal(value.consistent, true)
  assert.equal(value.rank, 3)
  assert.equal(value.dof, 6)
  assert.equal(value.zero_rows, 0)
  assert.equal(value.left_null_dim, 1)
  assert.equal(value.self_stress_dim, 1)
})

test('angle residual is in radians; collinear angle rows stay non-zero (subgradient, flagged singular)', async () => {
  const angleBad = await call('analyze', {
    model: {
      points: { A: [1, 0, 0], B: [0, 0, 0], C: [0, 1, 0] },
      constraints: [{ id: 'a', type: 'angle', a: 'A', b: 'B', c: 'C', value: 60 }],
    },
  })
  assert.equal(angleBad.value.consistent, false)
  assert.ok(Math.abs(angleBad.value.residual.max_abs - Math.PI / 6) < 1e-12, '90-60 deg = pi/6 rad')
  assert.equal(angleBad.value.constraints[0].unit, 'radian')
  assert.ok(angleBad.text.includes('unsatisfied'))

  const collinear = {
    points: { A: [-1, 0, 0], B: [0, 0, 0], C: [1, 0, 0] },
    constraints: [{ id: 'ang', type: 'angle', a: 'A', b: 'B', c: 'C', value: 90 }],
  }
  const col = await call('analyze', { model: collinear })
  assert.equal(col.value.consistent, false)
  assert.equal(col.value.rank, 1, 'collinear angle row must not collapse to a zero row')
  assert.equal(col.value.dof, 8)
  assert.equal(col.value.self_stress_dim, 0)
  assert.equal(col.value.degenerate_rows, 0)
  assert.equal(col.value.singular_configuration, true)
  assert.ok(col.value.warnings.some((w) => w.includes('collinear')))
  assert.ok(col.text.includes('SINGULAR'))

  const anchored = await call('analyze', {
    model: {
      ...collinear,
      fixed: ['A'],
      constraints: [...collinear.constraints, { id: 'ab', type: 'distance', a: 'A', b: 'B', value: 1 }],
    },
  })
  assert.equal(anchored.value.variables, 6)
  assert.equal(anchored.value.equations, 2)
  assert.equal(anchored.value.rank, 2)
  assert.equal(anchored.value.dof, 4)
  assert.equal(anchored.value.self_stress_dim, 0)
})

test('coplanar is a scale-free out-of-plane elevation angle: unrelated far points, tiny scale, and a far 4th point cannot wash it out', async () => {
  const cop = [{ id: 'co', type: 'coplanar', points: ['A', 'B', 'C', 'D'] }]
  const unit = { A: [0, 0, 0], B: [1, 0, 0], C: [0, 1, 0], D: [0, 0, 1] }
  const thetaUnit = coplanarAngle(unit)
  assert.ok(Math.abs(thetaUnit - 1.1302856637901981) < 1e-12)

  const control = await call('analyze', { model: { points: unit, constraints: cop } })
  assert.equal(control.value.consistent, false)
  assert.equal(control.value.rank, 1)
  assert.equal(control.value.dof, 11)
  assert.equal(control.value.degenerate_rows, 0)
  assert.equal(control.value.singular_configuration, false)
  assert.equal(control.value.constraints[0].unit, 'radian')
  assert.ok(Math.abs(control.value.residual.max_abs - thetaUnit) < 1e-12, 'residual = elevation angle in radians')

  const far = await call('analyze', { model: { points: { ...unit, E: [10000, 0, 0] }, constraints: cop } })
  assert.equal(far.value.consistent, false, 'an unrelated far point must not make non-coplanar points consistent')
  assert.equal(far.value.rank, 1)
  assert.equal(far.value.dof, 14)
  assert.equal(far.value.self_stress_dim, 0)
  assert.ok(Math.abs(far.value.residual.max_abs - control.value.residual.max_abs) < 1e-12)

  const farther = await call('analyze', { model: { points: { ...unit, E: [1e6, 0, 0] }, constraints: cop } })
  assert.equal(farther.value.consistent, false)
  assert.equal(farther.value.rank, 1, 'rank must not be swallowed at E=1e6')
  assert.equal(farther.value.dof, 14)
  assert.equal(farther.value.self_stress_dim, 0)

  const micro = await call('analyze', {
    model: {
      points: { A: [0, 0, 0], B: [1e-4, 0, 0], C: [0, 1e-4, 0], D: [0, 0, 1e-4] },
      constraints: cop,
    },
  })
  assert.equal(micro.value.consistent, false, 'same shape at 1e-4 scale is still non-coplanar')
  assert.equal(micro.value.rank, 1)
  assert.equal(micro.value.dof, 11)
  assert.ok(Math.abs(micro.value.residual.max_abs - thetaUnit) < 1e-12, 'angle residual is scale invariant')

  const macro = await call('analyze', {
    model: {
      points: { A: [0, 0, 0], B: [1e4, 0, 0], C: [0, 1e4, 0], D: [0, 0, 1e4] },
      constraints: cop,
    },
  })
  assert.equal(macro.value.consistent, false)
  assert.ok(Math.abs(macro.value.residual.max_abs - thetaUnit) < 1e-12)

  // B1 residual: the far point now IS the 4th coplanar point (D is 900x away, 5.7 deg off plane).
  // The old det/median^3 gave 9.72e-7 -> consistent=true.  The elevation angle is ~0.0997 rad.
  const sneaky = { A: [0, 0, 0], B: [1, 0, 0], C: [0, 1, 0], D: [900, 0, 90] }
  const thetaSneaky = coplanarAngle(sneaky)
  assert.ok(thetaSneaky > 0.099 && thetaSneaky < 0.101)
  const s = await call('analyze', { model: { points: sneaky, constraints: cop } })
  assert.equal(s.value.consistent, false, 'D=(900,0,90) is 5.71 deg out of plane, not coplanar')
  assert.equal(s.value.rank, 1)
  assert.equal(s.value.dof, 11)
  assert.equal(s.value.degenerate_rows, 0)
  assert.equal(s.value.singular_configuration, false)
  assert.ok(Math.abs(s.value.residual.max_abs - thetaSneaky) < 1e-12)
  assert.ok(s.value.residual.max_abs > 1e-2)

  for (const D of [[1000, 0, 100], [1e6, 0, 1e5]]) {
    const a = await call('analyze', { model: { points: { ...sneaky, D }, constraints: cop } })
    assert.equal(a.value.consistent, false, `D=${D} is far out of plane`)
    assert.equal(a.value.rank, 1)
    assert.ok(Math.abs(a.value.residual.max_abs - Math.atan2(0.1, 1)) < 2e-3)
  }

  // ... while a genuinely coplanar (even very far) D stays 0 / consistent.
  const inPlane = await call('analyze', { model: { points: { ...sneaky, D: [900, 0, 0] }, constraints: cop } })
  assert.equal(inPlane.value.consistent, true)
  assert.equal(inPlane.value.rank, 1)
  assert.ok(inPlane.value.residual.max_abs < 1e-12)

  // uniform scaling of the sneaky configuration leaves the residual invariant
  const scaled = await call('analyze', {
    model: {
      points: { A: [0, 0, 0], B: [1e-4, 0, 0], C: [0, 1e-4, 0], D: [0.09, 0, 0.009] },
      constraints: cop,
    },
  })
  assert.equal(scaled.value.consistent, false)
  assert.ok(Math.abs(scaled.value.residual.max_abs - thetaSneaky) < 1e-12)
})

test('degenerate coplanar rows (collapsed base / D at the base centroid) are flagged, not divided by zero', async () => {
  // D exactly at the centroid of ABC -> w = 0, theta = 0 but the row gradient is undefined
  const atCentroid = await call('analyze', {
    model: {
      points: { A: [0, 0, 0], B: [1, 0, 0], C: [0, 1, 0], D: [1 / 3, 1 / 3, 0] },
      constraints: [{ id: 'co', type: 'coplanar', points: ['A', 'B', 'C', 'D'] }],
    },
  })
  assert.equal(atCentroid.value.ok, true, atCentroid.text)
  assert.equal(atCentroid.value.degenerate_rows, 1)
  assert.deepEqual(atCentroid.value.degenerate_row_constraint_ids, ['co'])
  assert.equal(atCentroid.value.singular_configuration, true)
  assert.ok(atCentroid.value.warnings.some((w) => w.includes('numerically zero Jacobian')))

  // collinear base triangle -> the plane normal is undefined -> flagged
  const collinearBase = await call('analyze', {
    model: {
      points: { A: [0, 0, 0], B: [1, 0, 0], C: [2, 0, 0], D: [0, 1, 0] },
      constraints: [{ id: 'co', type: 'coplanar', points: ['A', 'B', 'C', 'D'] }],
    },
  })
  assert.equal(collinearBase.value.degenerate_rows, 1)
  assert.equal(collinearBase.value.singular_configuration, true)
})

test('distance=0 is rejected; coincident is a 3-row constraint that solves to dof 0', async () => {
  const zeroDistance = await call('analyze', {
    model: {
      points: { A: [0, 0, 0], B: [1, 0, 0] },
      fixed: ['A'],
      constraints: [{ id: 'z', type: 'distance', a: 'A', b: 'B', value: 0 }],
    },
  })
  assert.equal(zeroDistance.value.ok, false)
  assert.equal(zeroDistance.value.error.code, 'INVALID_MODEL')
  assert.ok(zeroDistance.value.error.message.includes('value must be > 0'))
  assert.ok(zeroDistance.value.error.fix.includes('coincident'))

  const coincidentModel = {
    points: { A: [0, 0, 0], B: [1, 0, 0] },
    fixed: ['A'],
    constraints: [{ id: 'ci', type: 'coincident', a: 'A', b: 'B' }],
  }
  const before = await call('analyze', { model: coincidentModel, modes: true })
  assert.equal(before.value.ok, true, before.text)
  assert.equal(before.value.consistent, false)
  assert.equal(before.value.variables, 3)
  assert.equal(before.value.equations, 3)
  assert.equal(before.value.rank, 3)
  assert.equal(before.value.dof, 0)
  assert.equal(before.value.self_stress_dim, 0)
  assert.ok(Math.abs(before.value.residual.max_abs - 1) < 1e-12)
  assert.deepEqual(before.value.modes, [])
  assert.ok(before.value.modes_note.includes('omitted'))
  assert.ok(before.text.includes('modes omitted'))

  const solved = await call('solve', { model: coincidentModel })
  assert.equal(solved.value.success, true, solved.text)
  assert.equal(solved.value.consistent, true)
  assert.equal(solved.value.rank, 3)
  assert.equal(solved.value.dof, 0)
  assert.equal(solved.value.self_stress_dim, 0)
  assert.ok(solved.value.residual.max_abs < 1e-9)
  assert.ok(Math.abs(solved.value.points.B[0]) < 1e-9)

  const bothFree = await call('analyze', {
    model: { points: { A: [0, 0, 0], B: [1, 0, 0] }, constraints: [{ id: 'ci', type: 'coincident', a: 'A', b: 'B' }] },
  })
  assert.equal(bothFree.value.rank, 3)
  assert.equal(bothFree.value.dof, 3)
})

test('self-stress accounting: anchored self-stress is 0 and left_null_dim = zero_rows + self_stress_dim', async () => {
  const base = {
    points: { A: [0, 0, 0], B: [1, 0, 0], C: [0, 1, 0] },
    fixed: ['A', 'B'],
    constraints: [
      { id: 'ac', type: 'distance', a: 'A', b: 'C', value: 1 },
      { id: 'bc', type: 'distance', a: 'B', b: 'C', value: Math.SQRT2 },
    ],
  }
  const plain = await call('analyze', { model: base })
  assert.equal(plain.value.equations, 2)
  assert.equal(plain.value.rank, 2)
  assert.equal(plain.value.zero_rows, 0)
  assert.equal(plain.value.left_null_dim, 0)
  assert.equal(plain.value.self_stress_dim, 0)

  const withFixedFixed = {
    ...base,
    constraints: [{ id: 'ab_fixed', type: 'distance', a: 'A', b: 'B', value: 1 }, ...base.constraints],
  }
  const anchored = await call('analyze', { model: withFixedFixed })
  assert.equal(anchored.value.equations, 3)
  assert.equal(anchored.value.rank, 2)
  assert.equal(anchored.value.left_null_dim, 1)
  assert.equal(anchored.value.zero_rows, 1)
  assert.deepEqual(anchored.value.zero_row_ids, ['ab_fixed'])
  assert.equal(anchored.value.self_stress_dim, 0)
  assert.equal(anchored.value.left_null_dim, anchored.value.zero_rows + anchored.value.degenerate_rows + anchored.value.self_stress_dim)

  const anchoredTetra = await call('analyze', { model: { ...tetra, fixed: ['A', 'B', 'C'] } })
  assert.equal(anchoredTetra.value.equations, 6)
  assert.equal(anchoredTetra.value.rank, 3)
  assert.equal(anchoredTetra.value.zero_rows, 3)
  assert.equal(anchoredTetra.value.left_null_dim, 3)
  assert.equal(anchoredTetra.value.self_stress_dim, 0)

  const allFixed = await call('analyze', {
    model: {
      points: { A: [0, 0, 0], B: [1, 0, 0], C: [0, 1, 0] },
      fixed: ['A', 'B', 'C'],
      constraints: [{ id: 'body', type: 'rigid', points: ['A', 'B', 'C'] }],
    },
  })
  assert.equal(allFixed.value.variables, 0)
  assert.equal(allFixed.value.equations, 3)
  assert.equal(allFixed.value.rank, 0)
  assert.equal(allFixed.value.zero_rows, 3)
  assert.equal(allFixed.value.left_null_dim, 3)
  assert.equal(allFixed.value.self_stress_dim, 0)
})

test('degenerate initial geometry is flagged, not counted as self-stress', async () => {
  const collapsed = await call('analyze', {
    model: {
      points: { A: [0, 0, 0], B: [0, 0, 0] },
      constraints: [{ id: 'd', type: 'distance', a: 'A', b: 'B', value: 1 }],
    },
  })
  assert.equal(collapsed.value.ok, true, collapsed.text)
  assert.equal(collapsed.value.consistent, false)
  assert.equal(collapsed.value.rank, 0)
  assert.equal(collapsed.value.equations, 1)
  assert.equal(collapsed.value.degenerate_rows, 1)
  assert.deepEqual(collapsed.value.degenerate_row_ids, ['d'])
  assert.equal(collapsed.value.zero_rows, 0)
  assert.equal(collapsed.value.left_null_dim, 1)
  assert.equal(collapsed.value.self_stress_dim, 0)
  assert.equal(collapsed.value.singular_configuration, true)
  assert.ok(collapsed.value.warnings.length > 0)
  assert.ok(collapsed.text.includes('SINGULAR'))

  const coincidentRigid = await call('analyze', {
    model: {
      points: { A: [0, 0, 0], B: [0, 0, 0], C: [1, 0, 0], D: [0, 1, 0] },
      constraints: [{ id: 'body', type: 'rigid', points: ['A', 'B', 'C', 'D'] }],
    },
  })
  assert.equal(coincidentRigid.value.degenerate_rows, 1)
  assert.equal(coincidentRigid.value.rank, 5)
  assert.equal(coincidentRigid.value.self_stress_dim, 0)
  assert.equal(coincidentRigid.value.singular_configuration, true)
})

test('rank_tolerance is always reported as the effective threshold; explicit values are echoed and applied', async () => {
  const auto = await call('analyze', { model: triangle })
  assert.equal(auto.value.rank_tolerance_source, 'default')
  assert.equal(typeof auto.value.rank_tolerance, 'number')
  assert.equal(auto.value.rank, 2)

  const explicit = await call('analyze', { model: triangle, rank_tolerance: 0.6 })
  assert.equal(explicit.value.rank_tolerance, 0.6)
  assert.equal(explicit.value.rank_tolerance_source, 'explicit')
  assert.equal(explicit.value.rank, 1)
  assert.equal(explicit.value.dof, 2)
  assert.ok(Math.abs(explicit.value.rank_gap_ratio - explicit.value.singular_values[0] / explicit.value.singular_values[1]) < 1e-12)
})

test('angle, coplanar, plane and position constraints have the right residuals', async () => {
  const coplanarBad = await call('analyze', {
    model: {
      points: { A: [0, 0, 0], B: [1, 0, 0], C: [0, 1, 0], D: [0, 0, 1] },
      constraints: [{ id: 'co', type: 'coplanar', points: ['A', 'B', 'C', 'D'] }],
    },
  })
  assert.equal(coplanarBad.value.consistent, false)
  assert.ok(coplanarBad.value.residual.max_abs > 0.1)
  assert.equal(coplanarBad.value.constraints[0].unit, 'radian')

  const coplanarFixed = await call('solve', {
    model: {
      points: { A: [0, 0, 0], B: [1, 0, 0], C: [0, 1, 0], D: [0, 0, 1] },
      constraints: [{ id: 'co', type: 'coplanar', points: ['A', 'B', 'C', 'D'] }],
    },
  })
  assert.equal(coplanarFixed.value.success, true)
  assert.equal(coplanarFixed.value.consistent, true)
  assert.equal(coplanarFixed.value.equations, 1)
  assert.equal(coplanarFixed.value.dof, 11)

  const linear = {
    points: { A: [1, 2, 3], B: [0, 0, 1] },
    constraints: [
      { id: 'p', type: 'position', point: 'A', value: [4, 5, 6] },
      { id: 'pl', type: 'plane', point: 'B', origin: [0, 0, 0], normal: [0, 0, 1] },
    ],
  }
  const unsolved = await call('analyze', { model: linear })
  assert.equal(unsolved.value.variables, 6)
  assert.equal(unsolved.value.equations, 4)
  assert.equal(unsolved.value.consistent, false)
  assert.equal(unsolved.value.residual.max_abs, 3)
  const solved = await call('solve', { model: linear })
  assert.equal(solved.value.success, true)
  for (let i = 0; i < 3; i += 1) assert.ok(Math.abs(solved.value.points.A[i] - [4, 5, 6][i]) < 1e-8)
  assert.ok(Math.abs(solved.value.points.B[2]) < 1e-6)
  assert.equal(solved.value.dof, 2)
})

test('core returns the correct 2-2-5 candidate core with honest minimality flags', async () => {
  const model = {
    points: { A: [0, 0, 0], B: [1, 0, 0], C: [0, 1, 0], D: [0, 0, 1] },
    constraints: [
      { id: 'c1', type: 'distance', a: 'A', b: 'B', value: 2 },
      { id: 'c2', type: 'distance', a: 'B', b: 'C', value: 2 },
      { id: 'c3', type: 'distance', a: 'A', b: 'C', value: 5 },
      { id: 'c4', type: 'distance', a: 'C', b: 'D', value: 1 },
    ],
  }
  const solved = await call('solve', { model, restarts: 4 })
  assert.equal(solved.value.success, false)
  assert.ok(solved.value.residual.max_abs > 0.1)
  assert.ok(solved.text.includes('try op:"core"'))
  assert.ok(solved.value.warnings.some((w) => w.includes('restarts=4 is below the default 6')))

  const { value, text } = await call('core', { model, restarts: 4 })
  assert.equal(value.ok, true, text)
  assert.equal(value.feasible, false)
  assert.equal(value.core_size, 3)
  assert.deepEqual(value.core.map((c) => c.id), ['c1', 'c2', 'c3'])
  assert.deepEqual(value.removed, ['c4'])
  assert.equal(value.minimal, undefined, '0.1.x `minimal` claim must be gone')
  assert.equal(value.candidate_core, true)
  assert.deepEqual(value.candidate_core_ids, ['c1', 'c2', 'c3'])
  assert.equal(value.filter_completed, true)
  assert.equal(value.minimality_checked, true)
  assert.equal(value.minimality_verified, true)
  assert.equal(value.verification.candidate_core_satisfiable, false)
  assert.equal(value.verification.minimality_refuted_by, null)
  // minimality = every single-constraint deletion is satisfiable (NOT the other way round)
  assert.equal(value.verification.drops.length, 3)
  assert.ok(value.verification.drops.every((d) => d.satisfiable === true))
  assert.ok(value.warnings.some((w) => w.includes('restarts=4 is below the default 6')))
  assert.ok(value.best_residual.max_abs > 0.1)
  assert.equal(value.best_residual.max_abs, value.core_residual.max_abs)
  assert.ok(text.startsWith('numerically infeasible'))
  assert.ok(text.includes('c1: distance(A,B)=2'))
  assert.ok(text.includes('not a formal proof'))
  assert.ok(text.includes('minimality_verified=true'))
  // caveat + repro-relevant fields are present
  assert.equal(typeof value.caveat, 'string')
  assert.ok(value.points && typeof value.points === 'object')
  assert.deepEqual(value.free_points, ['A', 'B', 'C', 'D'])
  assert.ok(Array.isArray(value.x))
  assert.ok(value.residual && value.core_residual)
})

test('core feasible branch uses the same schema: caveat, points, residual, x, free_points', async () => {
  const ok = await call('core', { model: triangle, restarts: 2 })
  assert.equal(ok.value.ok, true, ok.text)
  assert.equal(ok.value.feasible, true)
  assert.deepEqual(ok.value.core, [])
  assert.equal(ok.value.core_size, 0)
  assert.deepEqual(ok.value.removed, [])
  assert.equal(ok.value.candidate_core, false)
  assert.equal(ok.value.filter_completed, true)
  assert.equal(ok.value.minimality_checked, false)
  assert.equal(ok.value.minimality_verified, null)
  assert.equal(typeof ok.value.caveat, 'string')
  assert.ok(ok.value.caveat.includes('not a proof'))
  assert.equal(typeof ok.value.points, 'object')
  assert.ok(ok.value.residual.max_abs < 1e-6)
  assert.deepEqual(ok.value.free_points, ['C'])
  assert.equal(ok.value.x.length, 3)
  assert.ok(ok.value.best_residual.max_abs < 1e-6)
  assert.ok(Array.isArray(ok.value.warnings))
  assert.ok(ok.text.startsWith('feasible'))
  assert.ok(ok.text.includes('caveat'))
  assert.ok(ok.text.includes('points:'))
})

test('core with restarts=1 no longer reports a false infeasible: higher-budget review finds a witness', async () => {
  const { value, text } = await call('core', { model: falseUnsat, restarts: 1 })
  assert.equal(value.ok, true, text)
  assert.equal(value.feasible, true, 'the higher-budget verification witness must turn the false infeasible into feasible')
  assert.deepEqual(value.core, [])
  assert.equal(value.verification.performed, true)
  assert.equal(value.verification.witness.kind, 'candidate_core')
  assert.equal(value.verification.full_from_witness.success, true)
  assert.ok(value.residual.max_abs <= value.tolerance)
  assert.ok(value.warnings.some((w) => w.includes('higher-budget verification found a full-model witness')))
  assert.ok(value.verification.budget.restarts >= 12)
})

test('small restarts are warned about; an impossible fixed-only pair still gives a 1-constraint core', async () => {
  const bad = await call('core', {
    model: {
      points: { A: [0, 0, 0], B: [1, 0, 0] },
      fixed: ['A', 'B'],
      constraints: [{ id: 'bad', type: 'distance', a: 'A', b: 'B', value: 2 }],
    },
    restarts: 2,
  })
  assert.equal(bad.value.feasible, false)
  assert.equal(bad.value.core_size, 1)
  assert.equal(bad.value.core[0].id, 'bad')
  assert.ok(bad.value.warnings.some((w) => w.includes('below the default')))
  assert.equal(bad.value.minimality_checked, true)
  assert.equal(bad.value.minimality_verified, true)
})

test('extreme finite numeric inputs return a clean NUMERIC_OVERFLOW instead of killing the worker', async () => {
  const hugeDistance = await call('analyze', {
    model: {
      points: { A: [0, 0, 0], B: [1e308, 0, 0] },
      constraints: [{ id: 'd', type: 'distance', a: 'A', b: 'B', value: 1e308 }],
    },
  })
  assert.equal(hugeDistance.value.ok, false)
  assert.equal(hugeDistance.value.error.code, 'NUMERIC_OVERFLOW')
  assert.ok(hugeDistance.text.includes('NUMERIC_OVERFLOW'))

  const hugeCoplanar = await call('analyze', {
    model: {
      points: { A: [0, 0, 0], B: [1e308, 0, 0], C: [0, 1e308, 0], D: [0, 0, 1e308] },
      constraints: [{ id: 'co', type: 'coplanar', points: ['A', 'B', 'C', 'D'] }],
    },
  })
  assert.equal(hugeCoplanar.value.ok, false)
  assert.equal(hugeCoplanar.value.error.code, 'NUMERIC_OVERFLOW')

  const hugeTarget = await call('solve', {
    model: {
      points: { A: [0, 0, 0] },
      constraints: [{ id: 'p', type: 'position', point: 'A', value: [1e308, 0, 0] }],
    },
  })
  assert.equal(hugeTarget.value.ok, false)
  assert.equal(hugeTarget.value.error.code, 'NUMERIC_OVERFLOW')
})

test('invalid models are rejected with useful codes', async () => {
  const unknownPoint = await call('analyze', {
    model: { points: { A: [0, 0, 0] }, constraints: [{ type: 'distance', a: 'A', b: 'Z', value: 1 }] },
  })
  assert.equal(unknownPoint.value.ok, false)
  assert.equal(unknownPoint.value.error.code, 'INVALID_MODEL')
  assert.ok(unknownPoint.text.includes('unknown point'))

  const zeroAngle = await call('analyze', {
    model: { points: { A: [1, 0, 0], B: [0, 0, 0], C: [0, 1, 0] }, constraints: [{ type: 'angle', a: 'A', b: 'B', c: 'C', value: 0 }] },
  })
  assert.equal(zeroAngle.value.ok, false)
  assert.equal(zeroAngle.value.error.code, 'INVALID_MODEL')

  const unknownOp = await call('explode', {})
  assert.equal(unknownOp.value.ok, false)
  assert.equal(unknownOp.value.error.code, 'UNKNOWN_OP')

  const noModel = await call('analyze', {})
  assert.equal(noModel.value.ok, false)
  assert.equal(noModel.value.error.code, 'INVALID_MODEL')
})

test('analytic Jacobian matches finite differences for every constraint kind, incl. near-collinear angles', () => {
  const output = execFileSync(PYTHON, [path.join(PLUGIN_DIR, 'test', 'numeric_checks.py')], {
    encoding: 'utf8',
    env: { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' },
  })
  assert.ok(output.includes('numeric checks passed'), output)
  assert.ok(output.includes('near-collinear angles'))
  assert.ok(output.includes('exactly collinear'))
})

test('help describes the model, all ops and the honest limits', async () => {
  const { value, text } = await call('help')
  assert.equal(value.ok, true)
  for (const word of ['analyze', 'solve', 'core', 'distance', 'coincident', 'angle', 'coplanar', 'rigid']) {
    assert.ok(text.includes(word), word)
  }
  assert.ok(value.text.includes('dof = variables - rank(J)'))
  assert.ok(value.text.includes('radians'))
  assert.ok(value.text.includes('candidate conflict core'))
  assert.ok(value.text.includes('not a formal certificate'))
  assert.ok(value.text.includes('minimality_checked'))
})
