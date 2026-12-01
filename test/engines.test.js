import assert from 'node:assert/strict'
import test from 'node:test'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { discoverEngines, readWav } from '../lib/engines.js'
import { normalizeConfig } from '../lib/index.js'

/** 造一段 16-bit PCM 单声道 WAV，供解析测试。 */
function makeWav({ seconds = 1, sampleRate = 16000, samples = null } = {}) {
  const count = samples ?? Math.round(seconds * sampleRate)
  const data = Buffer.alloc(count * 2)
  for (let i = 0; i < count; i += 1) data.writeInt16LE(Math.round(Math.sin(i / 8) * 8000), i * 2)
  const header = Buffer.alloc(44)
  header.write('RIFF', 0, 'ascii')
  header.writeUInt32LE(36 + data.length, 4)
  header.write('WAVE', 8, 'ascii')
  header.write('fmt ', 12, 'ascii')
  header.writeUInt32LE(16, 16)
  header.writeUInt16LE(1, 20)
  header.writeUInt16LE(1, 22)
  header.writeUInt32LE(sampleRate, 24)
  header.writeUInt32LE(sampleRate * 2, 28)
  header.writeUInt16LE(2, 32)
  header.writeUInt16LE(16, 34)
  header.write('data', 36, 'ascii')
  header.writeUInt32LE(data.length, 40)
  return new Uint8Array(Buffer.concat([header, data]))
}

test('readWav parses duration, channels and sample count', () => {
  const parsed = readWav(makeWav({ seconds: 2 }))
  assert.equal(parsed.sampleRate, 16000)
  assert.equal(parsed.channelCount, 1)
  assert.equal(parsed.samples.length, 32000)
  assert.ok(Math.abs(parsed.seconds - 2) < 1e-6)
  assert.equal(parsed.bytes, 44 + 64000)
})

test('readWav rejects non-WAV and non-16-bit input', () => {
  assert.throws(() => readWav(new Uint8Array([1, 2, 3])), /RIFF\/WAVE/)
  const floatWav = makeWav()
  floatWav[20] = 3 // format 3 = IEEE float
  assert.throws(() => readWav(floatWav), /16-bit PCM/)
})

test('discoverEngines finds models in the documented cache locations', () => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'asr-fusion-home-'))
  try {
    assert.deepEqual(discoverEngines({}, home), [])

    const whisperDir = path.join(home, 'Library', 'Caches', 'dsh-ears', 'whisper')
    fs.mkdirSync(whisperDir, { recursive: true })
    fs.writeFileSync(path.join(whisperDir, 'ggml-large-v3-turbo.bin'), 'x')

    const svDir = path.join(home, '.dsh', 'speech-to-text', 'sensevoice', 'models', 'sensevoice-onnx')
    fs.mkdirSync(svDir, { recursive: true })
    fs.writeFileSync(path.join(svDir, 'model.onnx'), 'x')
    fs.writeFileSync(path.join(svDir, 'tokens.txt'), 'x')

    const engines = discoverEngines({}, home)
    assert.deepEqual(engines.map((e) => e.kind).sort(), ['sensevoice', 'whisper'])
    assert.ok(engines.every((e) => e.weight === 1))
  } finally {
    fs.rmSync(home, { recursive: true, force: true })
  }
})

test('normalizeConfig applies defaults and names unnamed engines', () => {
  const config = normalizeConfig({
    engines: [{ kind: 'whisper' }, { kind: 'openai', id: 'cloud', weight: 0.5 }],
  })
  assert.equal(config.providerId, 'fused')
  assert.equal(config.language, 'zh')
  assert.equal(config.fusion.strategy, 'llm-merge')
  assert.equal(config.audit.keep, 50)
  assert.equal(config.engines[0].id, 'engine-1')
  assert.equal(config.engines[0].weight, 1)
  assert.equal(config.engines[1].id, 'cloud')
  assert.equal(config.engines[1].weight, 0.5)
})

test('normalizeConfig keeps an empty engine list empty so discovery can run', () => {
  assert.deepEqual(normalizeConfig({}).engines, [])
  assert.deepEqual(normalizeConfig(undefined).engines, [])
})
