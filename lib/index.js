/**
 * dsh-asr-fusion — 多引擎语音识别融合，输出带置信度的转写。
 *
 * 注册成一个 speech-to-text Provider，于是现有语音输入界面（麦克风按钮、语言选择、
 * 准备状态）直接可用；融合与置信度在 Provider 内部完成。
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { readDshCredential } from './credentials.js'
import { randomUUID } from 'node:crypto'
import { createRuntime, discoverEngines, readWav } from './engines.js'
import {
  buildFusionPrompt,
  buildRecord,
  fusionPlan,
  isPlausibleCandidate,
  fusedConfidence,
  parseFusionResponse,
  pickWeightedBest,
  scoreHypotheses,
} from './fusion.js'
import { SCHEMA_ID } from './schema.js'
import { defineTool } from '@deepseek-ai/dsh-tools'

export const name = 'asr-fusion'
export const inject = ['speechToText']

const DEFAULTS = Object.freeze({
  providerId: 'fused',
  providerName: 'Fused ASR',
  language: 'zh',
  engineTimeoutMs: 30000,
  fusion: Object.freeze({
    strategy: 'llm-merge',
    provider: '',
    model: '',
    // 模型融合上限：超过就回退启发式，别让一次转写卡十几秒
    timeoutMs: 4000,
    // 可选的直连端点：DSH 的 LLM 路由实测比直连慢一个数量级（8s vs 0.5s），
    // 配上 endpoint 就绕开 ctx.llm 自己发请求。apiKey 留空则读 ~/.dsh 凭据。
    endpoint: '',
    apiKey: '',
    maxPromptChars: 12000,
    // 两个引擎本来就一致时直接取共识文本，跳过模型调用（省时省钱）
    skipWhenAgreementAtLeast: 0.9,
  }),
  audit: Object.freeze({ enabled: true, keep: 50 }),
})

/** 术语白名单：接受数组或逗号/顿号分隔的字符串，去重去空。 */
export function normalizeGlossary(raw) {
  const list = Array.isArray(raw) ? raw : typeof raw === 'string' ? raw.split(/[,\uFF0C\u3001\s]+/u) : []
  return [...new Set(list.map((item) => String(item).trim()).filter((item) => item !== ''))]
}

/** 合并用户配置与默认值；引擎列表为空时走本地发现。 */
export function normalizeConfig(raw) {
  const config = raw ?? {}
  const fusion = { ...DEFAULTS.fusion, ...(config.fusion ?? {}) }
  fusion.glossary = normalizeGlossary(config.fusion?.glossary)
  const audit = { ...DEFAULTS.audit, ...(config.audit ?? {}) }
  const engines = Array.isArray(config.engines) ? config.engines : []
  // extraEngines 追加在自动发现之后：云引擎（MiMo 等）不需要显式写全本地模型路径
  const extraEngines = Array.isArray(config.extraEngines) ? config.extraEngines : []
  return {
    providerId: typeof config.providerId === 'string' && config.providerId !== '' ? config.providerId : DEFAULTS.providerId,
    providerName: typeof config.providerName === 'string' && config.providerName !== '' ? config.providerName : DEFAULTS.providerName,
    language: typeof config.language === 'string' && config.language !== '' ? config.language : DEFAULTS.language,
    engineTimeoutMs: Number.isFinite(config.engineTimeoutMs) ? config.engineTimeoutMs : DEFAULTS.engineTimeoutMs,
    fusion,
    audit,
    ...(typeof config.auditFile === 'string' && config.auditFile !== '' ? { auditFile: config.auditFile } : {}),
    engines: engines.map((engine, index) => ({
      id: typeof engine.id === 'string' && engine.id !== '' ? engine.id : `engine-${index + 1}`,
      kind: engine.kind,
      weight: Number.isFinite(engine.weight) ? engine.weight : 1,
      ...engine,
    })),
    extraEngines: extraEngines.map((engine, index) => ({
      id: typeof engine.id === 'string' && engine.id !== '' ? engine.id : `extra-${index + 1}`,
      kind: engine.kind,
      weight: Number.isFinite(engine.weight) ? engine.weight : 1,
      ...engine,
    })),
  }
}

/** 给每个引擎套一层超时；超时只让这一票缺失，不影响别的引擎。 */
async function runWithTimeout(runtime, engine, audio, language, signal, timeoutMs) {
  const started = performance.now()
  const controller = new AbortController()
  const forward = () => controller.abort(new Error('transcription aborted'))
  signal?.addEventListener('abort', forward, { once: true })
  const timer = setTimeout(() => controller.abort(new Error(`engine ${engine.id} timed out after ${timeoutMs} ms`)), timeoutMs)
  try {
    const result = await runtime.run(engine, audio, language, controller.signal)
    return {
      engine: engine.id,
      kind: engine.kind,
      weight: engine.weight,
      text: result.text,
      latencyMs: Math.round(performance.now() - started),
      error: null,
    }
  } catch (error) {
    return {
      engine: engine.id,
      kind: engine.kind,
      weight: engine.weight,
      text: '',
      latencyMs: Math.round(performance.now() - started),
      error: String(error?.message ?? error),
    }
  } finally {
    clearTimeout(timer)
    signal?.removeEventListener('abort', forward)
  }
}

/** 每个配置引擎的可用性快照；openai 引擎只要能连端点就算可用。 */
export function engineStatus(engines, availability, env = process.env) {
  return engines.map((engine) => {
    if (engine.kind === 'openai') return { id: engine.id, kind: engine.kind, available: true }
    if (engine.kind === 'mimo') {
      const key = String(engine.apiKey ?? '').trim() || String(env.MIMO_API_KEY ?? '').trim()
      return { id: engine.id, kind: engine.kind, available: key !== '' }
    }
    return { id: engine.id, kind: engine.kind, available: Boolean(availability[engine.kind]) }
  })
}

/**
 * 准备状态。**单引擎也算就绪**：融合会退化成直出，但语音输入不该因此不可用。
 * 全部引擎都不可用时才报失败，并在消息里写清每个引擎的状态。
 */
export function readinessFor(engines, availability) {
  const status = engineStatus(engines, availability)
  if (status.some((entry) => entry.available)) return { phase: 'ready' }
  const detail = status.length === 0
    ? '没有发现任何本地模型'
    : status.map((entry) => `${entry.id}:${entry.available ? 'ok' : '不可用'}`).join('，')
  return {
    phase: 'failed',
    message: `没有可用的识别引擎（${detail}）。装 @fugood/whisper.node 或 sherpa-onnx-node 并准备模型，或在配置里加 openai 兼容端点 / MiMo（需要 apiKey）。`,
  }
}

/**
 * 解析融合用的 LLM 路由。
 * 配置里写全 provider+model 就用配置；否则退回 dsh 的默认 Agent 模型
 * （`agentDefaultModel.selection()`）——`prepareCall({})` 空对象**不会**自动回退，
 * 必须显式给出 provider 与 model。
 */
export function resolveLlmRoute(config, services) {
  const provider = String(config?.fusion?.provider ?? '').trim()
  const model = String(config?.fusion?.model ?? '').trim()
  if (provider !== '' && model !== '') {
    return { provider, model, source: 'config' }
  }
  // 服务暴露的是 currentSelection()；selection() 只是该包的内部辅助函数，服务上并不存在。
  const service = services?.agentDefaultModel
  const selection = service?.currentSelection?.() ?? service?.selection?.()
  const fallbackProvider = String(selection?.provider ?? '').trim()
  const fallbackModel = String(selection?.model ?? '').trim()
  if (fallbackProvider === '' || fallbackModel === '') return null
  const effort = String(selection?.reasoningEffort ?? '').trim()
  return {
    provider: fallbackProvider,
    model: fallbackModel,
    ...(effort === '' ? {} : { reasoningEffort: effort }),
    source: 'agent-default',
  }
}

function collectText(stream, maxCharacters) {
  let text = ''
  let sawDelta = false
  return (async () => {
    for await (const chunk of stream) {
      if (chunk.type === 'text-delta') {
        text += chunk.text
        sawDelta = true
      } else if (!sawDelta && chunk.type === 'block-end' && chunk.block?.type === 'text') {
        text += chunk.block.text
      }
      if (text.length > maxCharacters) throw new Error('fusion response is too large')
    }
    return text.trim()
  })()
}

/** 审计日志：只留最近 N 条，写入失败不影响转写结果。 */
function appendAudit(file, record, keep) {
  try {
    fs.mkdirSync(path.dirname(file), { recursive: true })
    const line = `${JSON.stringify(record)}\n`
    fs.appendFileSync(file, line)
    const lines = fs.readFileSync(file, 'utf8').trim().split('\n')
    if (lines.length > keep) fs.writeFileSync(file, `${lines.slice(-keep).join('\n')}\n`)
  } catch {
    /* 审计是可选的：磁盘满/权限问题不应让语音输入失败 */
  }
}

export function apply(ctx, rawConfig) {
  const config = normalizeConfig(rawConfig)
  const runtime = createRuntime()
  const engines = [
    ...(config.engines.length > 0 ? config.engines : discoverEngines()),
    ...config.extraEngines,
  ]
  const auditFile = path.join(os.homedir(), '.dsh', 'asr-fusion', 'fusions.jsonl')
  const listeners = new Set()
  let lastRecord = null
  let lastRawFusion = null
  const status = engineStatus(engines, runtime.available)
  ctx.logger?.info?.(
    'asr-fusion: %d engine(s) configured, usable=%d (%s)',
    engines.length,
    status.filter((entry) => entry.available).length,
    status.map((entry) => `${entry.id}:${entry.available ? 'ok' : 'unavailable'}`).join(', ') || 'none',
  )

  const preparation = {
    snapshot: () => readinessFor(engines, runtime.available),
    subscribe: (listener) => {
      listeners.add(listener)
      return () => listeners.delete(listener)
    },
    prepare: () => {
      for (const listener of listeners) listener()
    },
    cancel: async () => {},
  }

  /** 直连 OpenAI 兼容端点做融合（快路径）；未配置 endpoint 时返回 undefined 表示不适配。 */
  async function directFuse(prompt, signal) {
    const endpoint = String(config.fusion.endpoint ?? '').trim()
    if (endpoint === '') return undefined
    const model = String(config.fusion.model ?? '').trim()
    if (model === '') throw new Error('fusion.endpoint requires fusion.model')
    const apiKey = String(config.fusion.apiKey ?? '').trim() || readDshCredential('DEEPSEEK_API_KEY')
    if (!apiKey) throw new Error('no API key for the configured fusion endpoint')
    const response = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${apiKey}` },
      body: JSON.stringify({ model, temperature: 0, max_tokens: 200, messages: [{ role: 'user', content: prompt }] }),
      signal,
    })
    if (!response.ok) throw new Error(`fusion endpoint HTTP ${response.status}: ${(await response.text()).slice(0, 160)}`)
    const body = await response.json()
    const text = String(body?.choices?.[0]?.message?.content ?? '').trim()
    lastRawFusion = text.slice(0, 300)
    return parseFusionResponse(text)
  }

  /** 用 dsh 的默认 Agent 模型做融合；失败返回 null 由启发式兜底。 */
  async function llmFuse(hypotheses, signal) {
    const llm = ctx.get('llm')
    if (llm === undefined || llm === null) return null
    const prompt = buildFusionPrompt(hypotheses, config.fusion.glossary ?? [])
    if (prompt.length > config.fusion.maxPromptChars) return null
    const direct = await directFuse(prompt, signal)
    if (direct !== undefined) return direct
    const route = resolveLlmRoute(config, { agentDefaultModel: ctx.get('agentDefaultModel') })
    if (route === null) throw new Error('no default agent model to merge with')
    const { createUserMessage } = await import('@deepseek-ai/dsh-llm')
    const prepared = await llm.prepareCall({
      provider: route.provider,
      model: route.model,
      ...(route.reasoningEffort === undefined ? {} : { reasoningEffort: route.reasoningEffort }),
    }, signal)
    const message = createUserMessage({ content: [{ type: 'text', text: prompt }], source: { kind: 'user' } })
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(new Error('fusion timeout')), config.fusion.timeoutMs)
    try {
      const text = await collectText(prepared.stream({
        ...prepared.config,
        messages: [message],
        signal: controller.signal,
      }), 4000)
      lastRawFusion = text.slice(0, 300)
      return parseFusionResponse(text)
    } finally {
      clearTimeout(timer)
    }
  }

  ctx.effect(() => ctx.speechToText.register({
    info: {
      id: config.providerId,
      name: config.providerName,
      location: engines.some((engine) => engine.kind === 'openai') ? 'cloud' : 'host-local',
      languages: ['auto', 'zh', 'en', 'yue', 'ja', 'ko'],
    },
    preparation,
    transcribe: async (input, signal) => {
      const started = performance.now()
      let parsed
      try {
        parsed = readWav(input.audio)
      } catch (error) {
        throw new Error(`asr-fusion: ${error.message}`)
      }
      const language = input.language || config.language
      const settled = await Promise.all(engines.map((engine) =>
        runWithTimeout(runtime, engine, input.audio, language, signal, config.engineTimeoutMs)))
      signal?.throwIfAborted()
      // 语言不匹配的整句幻觉（whisper 会输出外语）先剔除，别让它参与融合
      const plausible = settled.map((h) => {
        if (h.error !== null || h.text.trim() === '') return h
        return isPlausibleCandidate(h.text, language)
          ? h
          : { ...h, error: 'language mismatch (dropped before fusion)' }
      })
      const usable = plausible.filter((h) => h.error === null)
      const { hypotheses, agreement } = scoreHypotheses(usable, usable.map((h) => h.weight))
      let fused = null
      const plan = fusionPlan({
        hypothesisCount: hypotheses.length,
        agreement,
        configured: config.fusion.strategy,
        skipWhenAgreementAtLeast: config.fusion.skipWhenAgreementAtLeast,
      })
      let strategy = plan
      let fallbackReason = null
      let llmMs = null
      if (plan === 'single-engine') {
        fused = { text: hypotheses[0].text, confidence: hypotheses[0].confidence, pickedFrom: hypotheses[0].engine }
      } else if (plan === 'consensus') {
        // 引擎们已经一致：直接取支持度最高的那条，不再花一次模型调用
        const best = pickWeightedBest(hypotheses, config.fusion.glossary ?? [])
        fused = { text: best.text, confidence: fusedConfidence(hypotheses, agreement), pickedFrom: best.engine }
      } else if (plan !== 'none') {
        if (config.fusion.strategy === 'llm-merge') {
          const llmStarted = performance.now()
          try {
            const llm = await llmFuse(hypotheses, signal)
            if (llm === null) {
              fallbackReason = lastRawFusion === null
                ? 'model produced no output'
                : 'model output was not parsable JSON'
            }
            if (llm !== null) {
              strategy = 'llm-merge'
              fused = {
                text: llm.text,
                confidence: fusedConfidence(hypotheses, agreement),
                pickedFrom: llm.pickedFrom,
              }
            }
          } catch (error) {
            fused = null
            fallbackReason = String(error?.message ?? error)
            ctx.logger?.warn?.('asr-fusion: llm merge failed, falling back to weighted-best: %s', fallbackReason)
          } finally {
            llmMs = Math.round(performance.now() - llmStarted)
          }
        }
        if (fused === null) {
          const best = pickWeightedBest(hypotheses, config.fusion.glossary ?? [])
          strategy = 'weighted-best'
          fused = { text: best.text, confidence: fusedConfidence(hypotheses, agreement), pickedFrom: best.engine }
        }
      }
      const record = buildRecord({
        id: randomUUID(),
        createdAt: new Date().toISOString(),
        input: {
          language,
          audioSeconds: Number(parsed.seconds.toFixed(2)),
          sampleRate: parsed.sampleRate,
          channelCount: parsed.channelCount,
          bytes: parsed.bytes,
          engineCount: engines.length,
        },
        engines: engines.map((engine, index) => ({
          ...engineStatus(engines, runtime.available)[index],
          weight: engine.weight,
        })),
        hypotheses,
        fusion: {
          strategy,
          text: fused?.text ?? '',
          confidence: Number((fused?.confidence ?? 0).toFixed(4)),
          agreement: Number(agreement.toFixed(4)),
          pickedFrom: fused?.pickedFrom ?? null,
          ...(fallbackReason === null ? {} : { fallbackReason }),
          ...(lastRawFusion === null || fallbackReason === null ? {} : { llmRawPreview: lastRawFusion }),
          ...(llmMs === null ? {} : { llmMs }),
          latencyMs: Math.round(performance.now() - started),
          failedEngines: plausible.filter((h) => h.error !== null).map((h) => ({ engine: h.engine, error: h.error })),
        },
      })
      lastRecord = record
      if (config.audit.enabled) appendAudit(config.auditFile ?? auditFile, record, config.audit.keep)
      if (record.fusion.text === '') return { text: '', audioSeconds: parsed.seconds, inferenceSeconds: (performance.now() - started) / 1000 }
      return {
        text: record.fusion.text,
        audioSeconds: parsed.seconds,
        inferenceSeconds: (performance.now() - started) / 1000,
      }
    },
  }))

  // 置信度不进 Transcript 契约（Transcript 只有 text/audioSeconds/inferenceSeconds），
  // 所以补一个只读工具，让 Agent 能查最近几次融合的完整记录。
  const tools = ctx.get('tools')
  if (tools !== undefined && tools !== null && typeof tools.register === 'function') {
    ctx.effect(() => tools.register(defineTool({
      name: 'asr_fusion_last',
      description: 'Read the most recent multi-engine ASR fusion records: each engine hypothesis with its confidence and support, the agreement score, the chosen strategy, and any failed engines. Use it to explain why a voice transcription came out the way it did.',
      parameters: {
        limit: { type: 'integer', description: 'How many records to return, newest first (1-20, default 3).' },
      },
      output: {
        schema: {
          type: 'object',
          additionalProperties: false,
          properties: {
            schema: { type: 'string', required: true },
            records: { type: 'array', required: true, items: { type: 'object', properties: {}, additionalProperties: true } },
          },
        },
        render: (_args, value) => {
          const lines = value.records.map((record) => {
            const fusion = record.fusion ?? {}
            const engines = (record.hypotheses ?? [])
              .map((h) => `${h.engine}=${Number(h.confidence ?? 0).toFixed(2)}`)
              .join(' ')
            return `${fusion.strategy ?? '?'} conf=${Number(fusion.confidence ?? 0).toFixed(2)} agreement=${Number(fusion.agreement ?? 0).toFixed(2)} [${engines}] ${fusion.text ?? ''}`
          })
          return [{ type: 'text', text: lines.length === 0 ? 'No ASR fusion records yet.' : lines.join('\n') }]
        },
      },
      execute: (args) => {
        const limit = Math.min(20, Math.max(1, Number(args?.limit) || 3))
        let records = []
        try {
          records = fs.readFileSync(auditFile, 'utf8').trim().split('\n').filter(Boolean).slice(-limit).reverse().map((line) => JSON.parse(line))
        } catch {
          records = lastRecord === null ? [] : [lastRecord]
        }
        return Promise.resolve({ schema: SCHEMA_ID, records })
      },
      presentCall: (args) => ({ card: 'generic', title: 'Read ASR fusion records', kind: 'other', rawInput: args }),
    })))
  }

  ctx.effect(() => () => runtime.dispose())
}
