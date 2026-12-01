/**
 * 引擎层：每个引擎都是「WAV bytes + 语言 → {text, latencyMs}」。
 * 只做一件事：跑一个 ASR，并把失败当作「这一票缺失」上报，不拖垮整次转写。
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { randomUUID } from 'node:crypto'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'

/** 16-bit PCM WAV → 16k 单声道 Float32 采样；非 PPM/非 16bit 直接拒绝。 */
export function readWav(input) {
  const buf = Buffer.from(input)
  if (buf.length < 44 || buf.toString('ascii', 0, 4) !== 'RIFF' || buf.toString('ascii', 8, 12) !== 'WAVE') {
    throw new Error('input is not a RIFF/WAVE file')
  }
  let offset = 12
  let fmt = null
  let data = null
  while (offset + 8 <= buf.length) {
    const id = buf.toString('ascii', offset, offset + 4)
    const size = buf.readUInt32LE(offset + 4)
    const body = offset + 8
    if (id === 'fmt ') {
      fmt = {
        format: buf.readUInt16LE(body),
        channels: buf.readUInt16LE(body + 2),
        sampleRate: buf.readUInt32LE(body + 4),
        bits: buf.readUInt16LE(body + 14),
      }
    } else if (id === 'data') {
      data = buf.subarray(body, Math.min(body + size, buf.length))
    }
    offset = body + size + (size % 2)
  }
  if (!fmt || !data) throw new Error('WAV is missing fmt or data chunk')
  if (fmt.format !== 1 || fmt.bits !== 16) throw new Error(`only 16-bit PCM is supported (format=${fmt.format} bits=${fmt.bits})`)
  const frames = Math.floor(data.length / 2 / fmt.channels)
  const samples = new Float32Array(frames)
  for (let i = 0; i < frames; i += 1) samples[i] = data.readInt16LE(i * 2 * fmt.channels) / 32768
  const seconds = frames / fmt.sampleRate
  return { sampleRate: fmt.sampleRate, channelCount: fmt.channels, samples, seconds, bytes: buf.length }
}

function resample16k({ sampleRate, samples }) {
  if (sampleRate === 16000) return samples
  const ratio = sampleRate / 16000
  const out = new Float32Array(Math.max(1, Math.floor(samples.length / ratio)))
  for (let i = 0; i < out.length; i += 1) {
    const pos = i * ratio
    const base = Math.floor(pos)
    const frac = pos - base
    const a = samples[base] ?? 0
    const b = samples[base + 1] ?? a
    out[i] = a + (b - a) * frac
  }
  return out
}

/** 本包自己的位置：<profile>/node_modules/dsh-asr-fusion/lib/engines.js */
const PACKAGE_LIB_DIR = path.dirname(fileURLToPath(import.meta.url))

/**
 * 依赖搜索路径。宿主以 launchd 守护进程启动时通常**没有** DSH_PROFILE_DIR，
 * 所以不能只靠环境变量：本包装在 profile 的 node_modules 里，往上两级就是
 * 同一棵依赖树，这样 @fugood/whisper.node 这类随其它插件装进来的引擎包才找得到。
 */
export function moduleBases() {
  const bases = []
  if (process.env.DSH_PROFILE_DIR) bases.push(process.env.DSH_PROFILE_DIR)
  if (process.env.DSH_PROFILE) bases.push(path.join(os.homedir(), '.dsh', 'profiles', process.env.DSH_PROFILE))
  bases.push(path.resolve(PACKAGE_LIB_DIR, '..', '..'))       // <profile>/node_modules
  bases.push(path.resolve(PACKAGE_LIB_DIR, '..', '..', '..')) // <profile>
  bases.push(os.homedir())                                    // dsh 安装根
  bases.push(process.cwd())
  return [...new Set(bases)]
}

function tryRequire(spec, bases) {
  for (const base of bases) {
    try {
      return createRequire(path.join(base, 'package.json'))(spec)
    } catch {
      continue
    }
  }
  return null
}

/** 三个引擎共用的运行时状态（懒加载、可释放）。 */
export function createRuntime() {
  const bases = moduleBases()
  const whisperModule = tryRequire('@fugood/whisper.node', bases)
  const sherpa = tryRequire('sherpa-onnx-node', bases)
  const caches = { whisper: new Map(), sensevoice: new Map() }

  async function runWhisper(engine, audio, language, signal) {
    if (whisperModule === null) throw new Error('@fugood/whisper.node is not installed in this profile')
    let ctx = caches.whisper.get(engine.modelPath)
    if (ctx === undefined) {
      ctx = await whisperModule.initWhisper({ filePath: engine.modelPath, useGpu: engine.useGpu !== false })
      caches.whisper.set(engine.modelPath, ctx)
    }
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'asr-fusion-'))
    const file = path.join(dir, 'clip.wav')
    try {
      fs.writeFileSync(file, Buffer.from(audio))
      const { promise } = ctx.transcribeFile(file, {
        language: language === 'auto' ? undefined : language,
        temperature: 0,
        ...(engine.prompt ? { prompt: engine.prompt } : {}),
      })
      const result = await promise
      if (signal?.aborted) throw new Error('aborted')
      return { text: String(result?.result ?? '').trim() }
    } finally {
      fs.rmSync(dir, { recursive: true, force: true })
    }
  }

  function runSenseVoice(engine, audio, language) {
    if (sherpa === null) throw new Error('sherpa-onnx-node is not installed in this profile')
    const hint = language === 'auto' ? 'auto' : language
    const key = `${engine.modelPath}|${engine.tokensPath}|${engine.threads}|${hint}`
    let recognizer = caches.sensevoice.get(key)
    if (recognizer === undefined) {
      recognizer = new sherpa.OfflineRecognizer({
        featConfig: { sampleRate: 16000, featureDim: 80 },
        modelConfig: {
          senseVoice: { model: engine.modelPath, language: hint, useInverseTextNormalization: 1 },
          tokens: engine.tokensPath,
          numThreads: engine.threads,
          provider: 'cpu',
          debug: 0,
        },
      })
      caches.sensevoice.set(key, recognizer)
    }
    const samples = resample16k(readWav(audio))
    const stream = recognizer.createStream()
    stream.acceptWaveform({ sampleRate: 16000, samples })
    recognizer.decode(stream)
    return { text: String(recognizer.getResult(stream).text ?? '').trim() }
  }

  /** 小米 MiMo ASR：OpenAI 兼容的 chat/completions，音频以 base64 data URI 传入。 */
  async function runMimo(engine, audio, language, signal) {
    const key = String(engine.apiKey ?? '').trim() || String(process.env.MIMO_API_KEY ?? '').trim()
    if (key === '') throw new Error('mimo engine needs apiKey (or MIMO_API_KEY)')
    const base64 = Buffer.from(audio).toString('base64')
    if (base64.length > 13_900_000) throw new Error('mimo audio exceeds the 10 MB base64 limit')
    const mapped = ['zh', 'en'].includes(String(language).toLowerCase()) ? String(language).toLowerCase() : 'auto'
    const response = await fetch(engine.endpoint || 'https://api.xiaomimimo.com/v1/chat/completions', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        // 官方 curl 用 api-key，SDK 用 Bearer；两个都带，互不冲突
        Authorization: `Bearer ${key}`,
        'api-key': key,
      },
      body: JSON.stringify({
        model: engine.model || 'mimo-v2.5-asr',
        messages: [{ role: 'user', content: [{ type: 'input_audio', input_audio: { data: `data:audio/wav;base64,${base64}` } }] }],
        asr_options: { language: mapped },
      }),
      signal,
    })
    if (!response.ok) throw new Error(`MiMo HTTP ${response.status}: ${(await response.text()).slice(0, 200)}`)
    const body = await response.json()
    const content = body?.choices?.[0]?.message?.content
    const text = typeof content === 'string'
      ? content
      : Array.isArray(content) ? content.map((part) => (typeof part?.text === 'string' ? part.text : '')).join('') : ''
    return { text: text.trim() }
  }

  async function runOpenAI(engine, audio, language, signal) {
    const form = new FormData()
    form.append('file', new Blob([Buffer.from(audio)], { type: 'audio/wav' }), 'clip.wav')
    form.append('model', engine.model)
    if (language !== 'auto') form.append('language', language)
    const response = await fetch(engine.endpoint, {
      method: 'POST',
      headers: { Authorization: `Bearer ${engine.apiKey ?? ''}` },
      body: form,
      signal,
    })
    if (!response.ok) throw new Error(`HTTP ${response.status}: ${(await response.text()).slice(0, 200)}`)
    const body = await response.json()
    return { text: String(body?.text ?? '').trim() }
  }

  async function dispose() {
    for (const ctx of caches.whisper.values()) {
      try {
        await ctx.release?.()
      } catch {
        /* 释放失败不影响退出 */
      }
    }
    caches.whisper.clear()
    caches.sensevoice.clear()
  }

  return {
    available: {
      whisper: whisperModule !== null,
      sensevoice: sherpa !== null,
      openai: true,
      // MiMo 是云服务：有 key 就可用（key 从配置或 MIMO_API_KEY 取）
      mimo: true,
    },
    run(engine, audio, language, signal) {
      if (engine.kind === 'whisper') return runWhisper(engine, audio, language, signal)
      if (engine.kind === 'sensevoice') return Promise.resolve().then(() => runSenseVoice(engine, audio, language))
      if (engine.kind === 'openai') return runOpenAI(engine, audio, language, signal)
      if (engine.kind === 'mimo') return runMimo(engine, audio, language, signal)
      return Promise.reject(new Error(`unknown engine kind: ${engine.kind}`))
    },
    dispose,
  }
}

/** 默认引擎发现：只认本机真实存在的模型，找不到就返回空数组，交给配置。 */
export function discoverEngines(env = process.env, home = os.homedir()) {
  const engines = []
  const whisperModel = path.join(home, 'Library', 'Caches', 'dsh-ears', 'whisper', 'ggml-large-v3-turbo.bin')
  const linuxWhisperModel = path.join(env.XDG_CACHE_HOME ?? path.join(home, '.cache'), 'dsh-ears', 'whisper', 'ggml-large-v3-turbo.bin')
  const whisperPath = fs.existsSync(whisperModel) ? whisperModel : fs.existsSync(linuxWhisperModel) ? linuxWhisperModel : null
  if (whisperPath !== null) engines.push({ id: 'whisper', kind: 'whisper', weight: 1, modelPath: whisperPath, prompt: '' })

  const svDir = path.join(home, '.dsh', 'speech-to-text', 'sensevoice', 'models', 'sensevoice-onnx')
  const svModel = path.join(svDir, 'model.onnx')
  const svTokens = path.join(svDir, 'tokens.txt')
  const mimoKey = String(env.MIMO_API_KEY ?? '').trim()
  if (mimoKey !== '') {
    engines.push({ id: 'mimo', kind: 'mimo', weight: 1, model: 'mimo-v2.5-asr', apiKey: mimoKey })
  }

  if (fs.existsSync(svModel) && fs.existsSync(svTokens)) {
    engines.push({ id: 'sensevoice', kind: 'sensevoice', weight: 1, modelPath: svModel, tokensPath: svTokens, threads: 4 })
  }
  return engines
}

export { randomUUID }
