#!/usr/bin/env node
/**
 * 端到端冒烟：用桩 ctx 跑真实引擎，验证「N 引擎 → 融合 → 记录」整条链路。
 *   node scripts/smoke.mjs [音频.wav]
 * 不走 dsh 运行时，只验证插件自身的逻辑与本地模型是否可用。
 */
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { apply, normalizeConfig } from '../lib/index.js'
import { discoverEngines } from '../lib/engines.js'

const positional = process.argv.slice(2).filter((a) => !a.startsWith('--'))
const audioPath = positional[0] ?? path.join(os.homedir(), 'voice-ab', 'wav', 'seg', '01.wav')
if (!fs.existsSync(audioPath)) {
  console.error(`找不到音频：${audioPath}\n用法：node scripts/smoke.mjs <16k 单声道 wav>`)
  process.exit(1)
}
const useStubLlm = process.argv.includes('--stub-llm')
const audio = new Uint8Array(fs.readFileSync(audioPath))
const auditDir = fs.mkdtempSync(path.join(os.tmpdir(), 'asr-fusion-smoke-'))
const auditFile = path.join(auditDir, 'fusions.jsonl')

let captured = null
const ctx = {
  speechToText: {
    register(provider) {
      captured = provider
      return () => { captured = null }
    },
  },
  get(name) {
    if (name !== 'llm' || !useStubLlm) return undefined
    // 桩：验证 llm-merge 分支，不真的调模型
    return {
      prepareCall: async () => ({
        config: {},
        stream: () => (async function* () {
          yield { type: 'text-delta', text: '{"text":"帮我把 docker-compose 里的 healthcheck 超时改到 30 秒。","confidence":0.82,"pickedFrom":"whisper"}' }
        })(),
      }),
    }
  },
  effect(fn) {
    fn()
    return () => {}
  },
}

const engines = discoverEngines()
console.log(`发现引擎：${engines.map((e) => `${e.id}(${e.kind})`).join(', ') || '（无）'}`)
apply(ctx, normalizeConfig({ engines, fusion: { strategy: useStubLlm ? 'llm-merge' : 'weighted-best' }, audit: { enabled: true, keep: 5 }, auditFile }))
if (captured === null) throw new Error('provider 没有注册')
console.log(`provider: ${captured.info.id} / ${captured.info.name} / ${captured.info.location}`)
console.log(`准备状态: ${JSON.stringify(captured.preparation.snapshot())}`)

const started = performance.now()
const transcript = await captured.transcribe({ audio, language: 'zh' })
console.log(`\n音频 ${transcript.audioSeconds}s，耗时 ${((performance.now() - started) / 1000).toFixed(2)}s`)
console.log(`融合文本: ${transcript.text}`)
const record = JSON.parse(fs.readFileSync(auditFile, 'utf8').trim().split('\n').pop())
console.log(`策略: ${record.fusion.strategy}  置信度: ${record.fusion.confidence}  一致性: ${record.fusion.agreement}  来源: ${record.fusion.pickedFrom}`)
console.log('各引擎:')
for (const h of record.hypotheses) console.log(`  ${h.engine.padEnd(10)} conf=${h.confidence.toFixed(2)} support=${h.support.toFixed(2)} ${h.latencyMs}ms  ${h.text}`)
fs.rmSync(auditDir, { recursive: true, force: true })
