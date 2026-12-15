/**
 * Registers the 3D constraint/rigidity kernel.
 */
import { createRigidTool } from './lib/tool.js'

export const inject = ['tools']

export function apply(ctx) {
  ctx.effect(() => ctx.tools.register(createRigidTool()))
}
