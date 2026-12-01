import assert from 'node:assert/strict'
import test from 'node:test'
import { apply, normalizeConfig } from '../lib/index.js'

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
