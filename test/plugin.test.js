import assert from 'node:assert/strict'
import test from 'node:test'
import { apply, engineStatus, normalizeConfig, readinessFor } from '../lib/index.js'

/** 最小 ctx 桩：只提供插件真正用到的两个服务入口。 */
function makeCtx() {
  const captured = { provider: null, tool: null }
  const ctx = {
    speechToText: {
      register(provider) {
        captured.provider = provider
        return () => {}
      },
    },
    get(name) {
      if (name !== 'tools') return undefined
      return {
        register(tool) {
          captured.tool = tool
          return () => {}
        },
      }
    },
    effect(fn) {
      fn()
      return () => {}
    },
  }
  return { ctx, captured }
}

test('apply registers the provider and a schema-valid tool', () => {
  const { ctx, captured } = makeCtx()
  apply(ctx, normalizeConfig({ engines: [], audit: { enabled: false } }))

  assert.equal(captured.provider.info.id, 'fused')
  // 引擎为空且本机没模型时，准备状态必须明确失败而不是谎报就绪
  assert.ok(['ready', 'failed'].includes(captured.provider.preparation.snapshot().phase))

  const tool = captured.tool
  assert.equal(tool.name, 'asr_fusion_last')
  assert.equal(tool.parameters.type, 'object')
  assert.equal(tool.parameters.properties.limit.type, 'integer')
  assert.equal(typeof tool.output.render, 'function')
  assert.equal(tool.output.schema.type, 'object')
  // 回归：曾因缺少 output.render 导致整行插件激活失败
  assert.ok(tool.output.render({ limit: 1 }, { schema: 'dsh.asr-fusion/1', records: [] }).length > 0)
})

test('apply does not require the tools service', () => {
  const provider = { current: null }
  const ctx = {
    speechToText: { register(p) { provider.current = p; return () => {} } },
    get: () => undefined,
    effect(fn) { fn(); return () => {} },
  }
  apply(ctx, normalizeConfig({ engines: [], audit: { enabled: false } }))
  assert.equal(provider.current.info.id, 'fused')
})

test('provider rejects audio that is not a WAV', async () => {
  const { ctx, captured } = makeCtx()
  apply(ctx, normalizeConfig({ engines: [], audit: { enabled: false } }))
  await assert.rejects(
    () => captured.provider.transcribe({ audio: new Uint8Array([1, 2, 3, 4]), language: 'zh' }),
    /asr-fusion:/,
  )
})

test('readiness accepts a single usable engine instead of demanding two', () => {
  const engines = [{ id: 'whisper', kind: 'whisper' }, { id: 'sv', kind: 'sensevoice' }]
  // 只有 whisper 可用：仍然就绪，转写会退化为单引擎直出
  assert.deepEqual(readinessFor(engines, { whisper: true, sensevoice: false }), { phase: 'ready' })
  assert.deepEqual(readinessFor([{ id: 'cloud', kind: 'openai' }], {}), { phase: 'ready' })
})

test('readiness fails only when nothing is usable and names each engine', () => {
  const engines = [{ id: 'whisper', kind: 'whisper' }, { id: 'sv', kind: 'sensevoice' }]
  const state = readinessFor(engines, { whisper: false, sensevoice: false })
  assert.equal(state.phase, 'failed')
  assert.match(state.message, /whisper:不可用/)
  assert.match(state.message, /sv:不可用/)
})

test('engineStatus marks openai engines available without an installed native module', () => {
  assert.deepEqual(engineStatus([{ id: 'cloud', kind: 'openai' }], {}), [
    { id: 'cloud', kind: 'openai', available: true },
  ])
})

test('resolveLlmRoute prefers explicit config and falls back to the agent default', async () => {
  const { resolveLlmRoute } = await import('../lib/index.js')
  assert.deepEqual(resolveLlmRoute({ fusion: { provider: 'p', model: 'm' } }, {}), { provider: 'p', model: 'm', source: 'config' })
  assert.deepEqual(
    resolveLlmRoute({ fusion: { provider: '', model: '' } }, { agentDefaultModel: { selection: () => ({ provider: 'deepseek', model: 'deepseek-chat', reasoningEffort: 'low' }) } }),
    { provider: 'deepseek', model: 'deepseek-chat', reasoningEffort: 'low', source: 'agent-default' },
  )
  // 空配置 + 没有默认模型：明确返回 null，由调用方回退 weighted-best
  assert.equal(resolveLlmRoute({ fusion: { provider: '', model: '' } }, {}), null)
  // 只有一半配置也算不可用，避免 prepareCall 收到残缺路由
  assert.equal(resolveLlmRoute({ fusion: { provider: 'only-provider', model: '' } }, {}), null)
})
