/**
 * The `rigid` tool: 3D bar-joint / rigid-body constraint and rigidity kernel.
 */
import { runRigidWorker, RigidBackendError } from './runner.js'

export const TOOL_NAME = 'rigid'

export const DESCRIPTION =
  'First-order 3D constraint/Jacobian kernel for bar-joint skeletons: residual, analytic Jacobian rank, DOF, '
  + 'self-stress dimension (structural zero rows separated), infinitesimal mechanism modes; analytic-Jacobian '
  + 'least-squares solve; numerical candidate conflict core (not a proof). '
  + 'Model: {points:{A:[x,y,z],...}, fixed?:["A"], constraints:[{type:"distance",a,b,value>0}, '
  + '{type:"coincident",a,b}, {type:"angle",a,b,c,value(deg at b)}, {type:"coplanar",points:[4]}, '
  + '{type:"plane",point,origin,normal}, {type:"position",point,value}, {type:"rigid",points:[...]}]}. '
  + 'Call op:"help" for examples.'

const ARGS_HINT =
  'args: {model, tolerance?:1e-6, modes?:false, max_modes?:6, rank_tolerance?}; '
  + 'solve/core also take restarts?:6, max_nfev?:2000; core also verify?:true. '
  + 'distance: {a,b,value>0}; coincident: {a,b} (p_a=p_b, 3 rows); angle: {a,b,c,value} (at b, degrees; residual in radians); '
  + 'coplanar: {points:[a,b,c,d]} (signed out-of-plane elevation angle of d over plane abc, radians); '
  + 'plane: {point,origin,normal}; position: {point,value:[x,y,z]}; rigid: {points:[...]} freezes all mutual distances. '
  + 'fixed point names use their initial coords. DOF includes rigid-body motion unless anchors remove it. '
  + 'tolerance is an absolute threshold in mixed residual units (length / radian / normalized det). '
  + 'ops: analyze (linearize at given coords), solve (analytic-Jacobian least_squares), '
  + 'core (candidate conflict core from a deletion filter — not a proof).'

export const PARAMETERS = {
  type: 'object',
  required: ['op'],
  properties: {
    op: {
      type: 'string',
      enum: ['analyze', 'solve', 'core', 'help'],
      description: 'Rigidity kernel operation.',
    },
    args: {
      type: 'object',
      description: ARGS_HINT,
    },
  },
}

export const OUTPUT_SCHEMA = {
  type: 'object',
  properties: {
    ok: { type: 'boolean' },
    op: { type: 'string' },
    error: { type: 'object' },
    dof: { type: 'number' },
    rank: { type: 'number' },
  },
  required: ['ok'],
}

function normalizeRequest(args) {
  if (args === null || typeof args !== 'object' || Array.isArray(args)) {
    return { error: { code: 'INVALID_ARGUMENT', message: 'arguments must be an object', fix: 'Use {"op":"help"} or {"op":"analyze","args":{"model":{...}}}.' } }
  }
  const op = typeof args.op === 'string' ? args.op.trim() : ''
  if (!op) return { error: { code: 'INVALID_ARGUMENT', message: 'op is required', fix: 'Try {"op":"help"}.' } }
  const topKeys = Object.keys(args).filter((key) => key !== 'op' && key !== 'args')
  let opArgs = args.args
  if (opArgs !== undefined && (opArgs === null || typeof opArgs !== 'object' || Array.isArray(opArgs))) {
    return { error: { code: 'INVALID_ARGUMENT', message: 'args must be an object', fix: 'Put model/options in {"op":"...", "args":{...}}.' } }
  }
  if (topKeys.length > 0) {
    if (opArgs !== undefined && Object.keys(opArgs).length > 0) {
      return { error: { code: 'INVALID_ARGUMENT', message: 'send operation fields inside args only, not at the top level' } }
    }
    opArgs = Object.fromEntries(topKeys.map((key) => [key, args[key]]))
  }
  return { op, args: opArgs ?? {} }
}

export async function executeRigid(args, exec) {
  const request = normalizeRequest(args)
  if (request.error) return { ok: false, error: request.error }
  try {
    const response = await runRigidWorker({ op: request.op, args: request.args }, { signal: exec?.signal })
    if (response === null || typeof response !== 'object' || typeof response.ok !== 'boolean') {
      return { ok: false, error: { code: 'BACKEND_BAD_OUTPUT', message: 'rigid worker returned an unexpected payload' } }
    }
    return response
  } catch (error) {
    if (error instanceof RigidBackendError) {
      return { ok: false, error: { code: error.code, message: error.message, ...(error.fix ? { fix: error.fix } : {}) } }
    }
    return { ok: false, error: { code: 'INTERNAL_ERROR', message: String(error?.message ?? error) } }
  }
}

function failureLine(error) {
  if (error === null || typeof error !== 'object') return 'rigid: ERROR — no detail.'
  const code = typeof error.code === 'string' ? error.code : 'ERROR'
  const message = String(error.message ?? '').replace(/\.$/, '')
  const fix = String(error.fix ?? '').replace(/\.$/, '')
  return `rigid: ${code} — ${message}${fix === '' ? '.' : `. ${fix}.`}`
}

function fmt(value) {
  if (value === null || value === undefined) return 'n/a'
  if (typeof value !== 'number' || !Number.isFinite(value)) return String(value)
  if (value === 0) return '0'
  if (Math.abs(value) >= 1e6 || Math.abs(value) < 1e-3) return Number(value.toPrecision(3)).toExponential()
  return String(Number(value.toPrecision(5)))
}

function vec(values) {
  return `[${(values ?? []).map(fmt).join(', ')}]`
}

function analysisLines(value) {
  const lines = [
    `consistent=${value.consistent}; variables=${value.variables}; equations=${value.equations}; `
    + `Jacobian rank=${value.rank}; dof=${value.dof}; self_stress_dim=${value.self_stress_dim}; `
    + `residual max=${fmt(value.residual?.max_abs)} rms=${fmt(value.residual?.rms)}`,
  ]
  if (value.left_null_dim !== undefined) {
    lines.push(
      `nullity: left_null_dim=${value.left_null_dim}; zero_rows=${value.zero_rows} (structural, all touched points fixed); `
      + `degenerate_rows=${value.degenerate_rows}; rank_tolerance=${fmt(value.rank_tolerance)} (${value.rank_tolerance_source ?? 'default'})`,
    )
  }
  if (value.consistent === false) {
    lines.push(`verdict: unsatisfied — the current points do not meet all constraints (rank is linearized at these non-solution points)`)
  } else if (value.dof === 0) {
    lines.push('verdict: infinitesimally rigid at this configuration (dof=0)')
  } else {
    lines.push(`verdict: mechanism — ${value.dof} infinitesimal DOF at this configuration`)
  }
  if (value.singular_configuration === true) {
    lines.push('verdict is a linearization convention at a SINGULAR configuration: see warnings; rank/dof/self_stress_dim are not trustworthy here')
  }
  if ((value.fixed_point_count ?? (Array.isArray(value.fixed_points) ? value.fixed_points.length : value.fixed_points)) === 0) {
    lines.push('note: no fixed points; dof includes rigid-body motions (SE(3)) for a connected free framework — anchor points to remove them')
  }
  const violations = Array.isArray(value.constraints) ? value.constraints.filter((c) => !c.ok) : []
  if (violations.length > 0) {
    for (const c of violations) lines.push(`  violates ${c.id}: ${c.summary} — residual max=${fmt(c.max_abs)}`)
  } else if (Array.isArray(value.constraints) && value.constraints.length > 0) {
    lines.push(`all ${value.constraints.length} constraints satisfied`)
  }
  for (const warning of value.warnings ?? []) lines.push(`warning: ${warning}`)
  if (Array.isArray(value.modes)) {
    for (const mode of value.modes) {
      const displacement = mode.displacement ?? {}
      const parts = Object.entries(displacement).map(([name, v]) => `${name}=${vec(v)}`)
      lines.push(`mode ${mode.mode}: ${parts.join('  ')}`)
    }
    if (value.modes_truncated) lines.push(`… ${value.modes_truncated} more modes (raise max_modes to see them)`)
  }
  if (value.modes_note) lines.push(`modes: ${value.modes_note}`)
  return lines
}

function fmtPoint(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return String(value)
  if (value === 0) return '0'
  return String(Number(value.toPrecision(12)))
}

function pointsLine(points) {
  return Object.entries(points ?? {}).map(([name, coords]) => `${name}=[${(coords ?? []).map(fmtPoint).join(', ')}]`).join('  ')
}

function successText(value) {
  if (value.op === 'help') return String(value.text ?? '')
  if (value.op === 'analyze') {
    return ['rigid analyze: ' + analysisLines(value)[0], ...analysisLines(value).slice(1)].join('\n')
  }
  if (value.op === 'solve') {
    const lines = []
    if (value.success) {
      lines.push(`solved: yes — residual max=${fmt(value.residual?.max_abs)} after ${value.starts_tried} start(s), ${value.nfev} nfev, ${value.njev} jac evals (${value.jacobian ?? 'analytic'})`)
    } else {
      lines.push(`solved: no — best residual max=${fmt(value.residual?.max_abs)} after ${value.starts_tried} start(s), ${value.nfev} nfev, ${value.njev} jac evals (${value.jacobian ?? 'analytic'})`)
      lines.push('try op:"core" to see a numerical candidate conflict core (not a proof)')
    }
    lines.push(...analysisLines(value))
    lines.push(`points: ${pointsLine(value.points)}`)
    return lines.join('\n')
  }
  if (value.op === 'core') {
    const lines = []
    if (value.feasible) {
      lines.push(`feasible — found a witness (${value.total} constraints): residual max=${fmt(value.residual?.max_abs)}`)
      if (value.warnings?.length) for (const warning of value.warnings) lines.push(`warning: ${warning}`)
      lines.push('caveat: numerical witness at the stated tolerance — not a global statement')
    } else {
      lines.push(`numerically infeasible (no solution found within budget) — candidate conflict core (${value.core_size} of ${value.total}):`)
      for (const c of value.core ?? []) lines.push(`  ${c.id}: ${c.summary}`)
      if (Array.isArray(value.removed) && value.removed.length > 0) lines.push(`removed by deletion filter: ${value.removed.join(', ')}`)
      lines.push(`candidate core residual max=${fmt(value.core_residual?.max_abs)}; filter_completed=${value.filter_completed}; minimality_checked=${value.minimality_checked}; minimality_verified=${value.minimality_verified}`)
      if (value.minimality_verified === true) {
        lines.push('minimality review: the candidate core stayed unsolved at the higher verification budget and every single deletion was satisfiable — numerical evidence only, not a proof')
      }
      if (value.verification?.witness?.kind === 'candidate_core') {
        lines.push(`refuting witness: the candidate core itself is satisfiable (residual max=${fmt(value.verification.witness.residual?.max_abs)})`)
      }
      if (value.verification?.minimality_refuted_by) {
        lines.push(`minimality refuted: dropping ${value.verification.minimality_refuted_by} still left an infeasible subset (${(value.verification.smaller_infeasible_candidate_ids ?? []).join(', ')})`)
      }
      for (const warning of value.warnings ?? []) lines.push(`warning: ${warning}`)
      lines.push('caveat: least_squares multi-start + deletion filter — a numerical candidate conflict core, not a formal proof')
    }
    lines.push(`points: ${pointsLine(value.points)}`)
    return lines.join('\n')
  }
  return JSON.stringify(value)
}

export function render(_args, value) {
  if (value === null || typeof value !== 'object') return [{ type: 'text', text: 'rigid: ERROR — no result.' }]
  if (value.ok === false || value.error) return [{ type: 'text', text: failureLine(value.error) }]
  if (value.ok !== true) return [{ type: 'text', text: 'rigid: ERROR — unexpected result.' }]
  return [{ type: 'text', text: successText(value) }]
}

export function createRigidTool() {
  return {
    name: TOOL_NAME,
    description: DESCRIPTION,
    parameters: PARAMETERS,
    output: { schema: OUTPUT_SCHEMA, render },
    timeoutMs: 120_000,
    isConcurrencySafe: () => true,
    execute: executeRigid,
  }
}
