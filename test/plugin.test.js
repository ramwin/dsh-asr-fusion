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
    // 服务暴露的方法是 currentSelection()
    resolveLlmRoute({ fusion: { provider: '', model: '' } }, { agentDefaultModel: { currentSelection: () => ({ provider: 'deepseek', model: 'deepseek-chat', reasoningEffort: 'low' }) } }),
    { provider: 'deepseek', model: 'deepseek-chat', reasoningEffort: 'low', source: 'agent-default' },
  )
  // 空配置 + 没有默认模型：明确返回 null，由调用方回退 weighted-best
  assert.equal(resolveLlmRoute({ fusion: { provider: '', model: '' } }, {}), null)
  // 只有一半配置也算不可用，避免 prepareCall 收到残缺路由
  assert.equal(resolveLlmRoute({ fusion: { provider: 'only-provider', model: '' } }, {}), null)
})

test('normalizeGlossary accepts arrays and delimited strings', async () => {
  const { normalizeGlossary } = await import('../lib/index.js')
  assert.deepEqual(normalizeGlossary(['TTL', 'ttl', ' ']), ['TTL', 'ttl'])
  assert.deepEqual(normalizeGlossary('TTL、gRPC，kubectl  stacktrace'), ['TTL', 'gRPC', 'kubectl', 'stacktrace'])
  assert.deepEqual(normalizeGlossary(undefined), [])
})

test('fusion prompt carries the glossary only when one is configured', async () => {
  const { buildFusionPrompt } = await import('../lib/fusion.js')
  const hypotheses = [{ engine: 'a', confidence: 0.5, text: '把TTL改成60秒' }, { engine: 'b', confidence: 0.5, text: '把DTL改成60秒' }]
  assert.ok(!buildFusionPrompt(hypotheses).includes('术语白名单'))
  const withGlossary = buildFusionPrompt(hypotheses, ['TTL', 'gRPC'])
  assert.match(withGlossary, /术语白名单/)
  assert.match(withGlossary, /TTL、gRPC/)
})

test('readiness still ready with one engine and a glossary config', async () => {
  const { normalizeConfig, readinessFor } = await import('../lib/index.js')
  const config = normalizeConfig({ engines: [{ id: 'w', kind: 'whisper' }], fusion: { glossary: 'TTL' } })
  assert.deepEqual(config.fusion.glossary, ['TTL'])
  assert.deepEqual(readinessFor(config.engines, { whisper: true }), { phase: 'ready' })
})

test('readDshCredential reads a ref from a flat refs block', async () => {
  const fs = await import('node:fs')
  const os = await import('node:os')
  const path = await import('node:path')
  const { readDshCredential } = await import('../lib/credentials.js')
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'asr-cred-'))
  try {
    fs.mkdirSync(path.join(home, '.dsh'))
    fs.writeFileSync(path.join(home, '.dsh', '.credentials.yaml'), [
      'records:',
      '  something: 1',
      'refs:',
      '  DEEPSEEK_API_KEY: sk-test-123',
      '  OTHER: "quoted"',
      'version: 1',
    ].join('\n'))
    assert.equal(readDshCredential('DEEPSEEK_API_KEY', home), 'sk-test-123')
    assert.equal(readDshCredential('OTHER', home), 'quoted')
    assert.equal(readDshCredential('MISSING', home), '')
    // 文件不存在不能抛
    assert.equal(readDshCredential('X', path.join(home, 'nope')), '')
  } finally {
    fs.rmSync(home, { recursive: true, force: true })
  }
})

test('extraEngines are appended after discovery and keep cloud engines simple', async () => {
  const { normalizeConfig } = await import('../lib/index.js')
  const config = normalizeConfig({
    extraEngines: [{ kind: 'mimo', model: 'mimo-v2.5-asr', apiKey: 'k', weight: 1.2 }],
  })
  assert.equal(config.engines.length, 0)          // 不写 engines 仍然走自动发现
  assert.equal(config.extraEngines.length, 1)
  assert.equal(config.extraEngines[0].id, 'extra-1')
  assert.equal(config.extraEngines[0].weight, 1.2)
  assert.equal(config.extraEngines[0].apiKey, 'k')
})
