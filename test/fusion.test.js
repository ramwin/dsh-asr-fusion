import assert from 'node:assert/strict'
import test from 'node:test'
import {
  buildFusionPrompt,
  buildRecord,
  fusedConfidence,
  parseFusionResponse,
  fusionPlan,
  pickWeightedBest,
  scoreHypotheses,
} from '../lib/fusion.js'
import { clamp01, editDistance, normalizeForCompare, similarity, supportMatrix } from '../lib/schema.js'

test('normalizeForCompare drops punctuation, spaces and case', () => {
  assert.equal(normalizeForCompare('帮我把 docker-compose 里的 health check 改到 30 秒。'), '帮我把dockercompose里的healthcheck改到30秒')
})

test('editDistance and similarity behave at the edges', () => {
  assert.equal(editDistance('abc', 'abc'), 0)
  assert.equal(editDistance('', 'abc'), 3)
  assert.equal(similarity('', ''), 1)
  assert.equal(similarity('abc', ''), 0)
  assert.equal(similarity('健康检查', '健康检查'), 1)
  assert.ok(similarity('健康检查', '健康检查了') > 0.7 && similarity('健康检查', '健康检查了') < 1)
  assert.ok(similarity('健康检查', '健康监视') > 0.4 && similarity('健康检查', '健康监视') < 0.7)
})

test('clamp01 rejects non-finite values instead of leaking NaN', () => {
  assert.equal(clamp01(Number.NaN), 0)
  assert.equal(clamp01('nope'), 0)
  assert.equal(clamp01(-1), 0)
  assert.equal(clamp01(2), 1)
  assert.equal(clamp01(0.25), 0.25)
})

test('supportMatrix gives agreed candidates high support and the outlier low support', () => {
  const hypothesis = [
    { text: '帮我把 docker-compose 里的 healthcheck 超时改到 30 秒' },
    { text: '帮我把 docker-compse 里的 healthcheck 超时改到 30 秒' },
    { text: '明天开会' },
  ]
  const { support, agreement, pairwise } = supportMatrix(hypothesis)
  assert.equal(pairwise[0][0], 1)
  assert.equal(pairwise[0][1], pairwise[1][0])
  assert.ok(support[0] > 0.8)
  assert.ok(support[1] > 0.8)
  assert.ok(support[2] < 0.3)
  assert.ok(agreement > 0 && agreement < 1)
})

test('single hypothesis has full support and agreement 1', () => {
  const { support, agreement } = supportMatrix([{ text: '只有一路' }])
  assert.deepEqual(support, [1])
  assert.equal(agreement, 1)
})

test('scoreHypotheses mixes declared engine confidence with support', () => {
  const scored = scoreHypotheses([
    { engine: 'a', text: '同一个句子', engineConfidence: 0.9 },
    { engine: 'b', text: '同一个句子' },
  ], [1, 2])
  const { hypotheses } = scored
  assert.equal(hypotheses[0].confidenceSource, 'logprob')
  assert.equal(hypotheses[1].confidenceSource, 'agreement')
  assert.equal(hypotheses[1].weight, 2)
  // 声明 0.9 与支持度 1 各占一半
  assert.ok(Math.abs(hypotheses[0].confidence - 0.95) < 1e-9)
})

test('weighted-best prefers the heavier engine when both are supported equally', () => {
  const { hypotheses } = scoreHypotheses([
    { engine: 'light', text: '同一个句子' },
    { engine: 'heavy', text: '同一个句子' },
  ], [0.1, 10])
  assert.equal(pickWeightedBest(hypotheses).engine, 'heavy')
})

test('fusedConfidence decreases as engines disagree', () => {
  const agree = scoreHypotheses([
    { engine: 'a', text: '帮我把超时改到 30 秒' },
    { engine: 'b', text: '帮我把超时改到 30 秒' },
  ], [1, 1])
  const disagree = scoreHypotheses([
    { engine: 'a', text: '帮我把超时改到 30 秒' },
    { engine: 'b', text: '明天开会讨论预算' },
  ], [1, 1])
  const high = fusedConfidence(agree.hypotheses, agree.agreement)
  const low = fusedConfidence(disagree.hypotheses, disagree.agreement)
  assert.ok(high > low)
  assert.ok(high <= 1 && low >= 0)
})

test('empty input never yields NaN confidence', () => {
  assert.equal(fusedConfidence([], 0), 0)
})

test('buildFusionPrompt lists every engine with its confidence and demands one JSON line', () => {
  const prompt = buildFusionPrompt([
    { engine: 'whisper', confidence: 0.81, text: '候选一' },
    { engine: 'sensevoice', confidence: 0.62, text: '候选二' },
    { engine: 'cloud', confidence: 0.4, text: '候选三' },
  ])
  assert.ok(prompt.includes('[whisper] confidence=0.81 候选一'))
  assert.ok(prompt.includes('[sensevoice]'))
  assert.ok(prompt.includes('[cloud]'))
  assert.ok(prompt.includes('"pickedFrom"'))
  assert.ok(prompt.includes('不要翻译'))
})

test('parseFusionResponse accepts bare JSON, fenced JSON and plain text', () => {
  assert.deepEqual(parseFusionResponse('{"text":"最终","confidence":0.8,"pickedFrom":"whisper"}'), {
    text: '最终', confidence: 0.8, pickedFrom: 'whisper',
  })
  assert.deepEqual(parseFusionResponse('```json\n{"text":"围栏","confidence":2,"pickedFrom":null}\n```'), {
    text: '围栏', confidence: 1, pickedFrom: null,
  })
  assert.equal(parseFusionResponse('好的，结果是：{"text":"夹在中间"}').text, '夹在中间')
  assert.equal(parseFusionResponse('就是一句纯文本').text, '就是一句纯文本')
  assert.equal(parseFusionResponse('   '), null)
  assert.equal(parseFusionResponse('{"confidence":0.5}'), null)
  assert.equal(parseFusionResponse('{坏掉的 json'), null)
})

test('buildRecord stamps the schema id and keeps the three layers', () => {
  const record = buildRecord({
    id: 'abc',
    createdAt: '2026-12-01T00:00:00.000Z',
    input: { language: 'zh', engineCount: 2 },
    engines: [{ id: 'whisper' }],
    hypotheses: [],
    fusion: { text: 'x', confidence: 0.5 },
  })
  assert.equal(record.schema, 'dsh.asr-fusion/1')
  assert.equal(record.id, 'abc')
  assert.ok(record.input && record.engines && record.hypotheses && record.fusion)
})

test('fusionPlan skips the model when engines already agree', () => {
  const base = { configured: 'llm-merge', skipWhenAgreementAtLeast: 0.9 }
  assert.equal(fusionPlan({ ...base, hypothesisCount: 2, agreement: 1 }), 'consensus')
  assert.equal(fusionPlan({ ...base, hypothesisCount: 2, agreement: 0.9 }), 'consensus')
  // 分歧明显时才值得花一次模型调用
  assert.equal(fusionPlan({ ...base, hypothesisCount: 2, agreement: 0.58 }), 'llm-merge')
  assert.equal(fusionPlan({ ...base, hypothesisCount: 1, agreement: 1 }), 'single-engine')
  assert.equal(fusionPlan({ ...base, hypothesisCount: 0, agreement: 0 }), 'none')
  // 关掉共识短路（阈值 0）就要走模型
  assert.equal(fusionPlan({ hypothesisCount: 2, agreement: 1, configured: 'llm-merge', skipWhenAgreementAtLeast: 0 }), 'llm-merge')
  // 配置成纯启发式时不调模型
  assert.equal(fusionPlan({ hypothesisCount: 2, agreement: 0.5, configured: 'weighted-best', skipWhenAgreementAtLeast: 0.9 }), 'weighted-best')
})

test('pickWeightedBest breaks ties by glossary hits instead of taking the first engine', async () => {
  const { pickWeightedBest, scoreHypotheses } = await import('../lib/fusion.js')
  // 两个引擎互相矛盾（置信度都会是 0），其中一个命中了白名单术语
  const { hypotheses } = scoreHypotheses([
    { engine: 'whisper', text: '法律是在地上的家人' },
    { engine: 'sensevoice', text: '把Redis的TTL改成60秒' },
  ], [1, 1])
  // 两边互相矛盾 → 置信度极低且完全相同（不一定是精确 0，因为归一化后还共享个别字符）
  assert.ok(hypotheses[0].confidence < 0.2)
  assert.equal(hypotheses[0].confidence, hypotheses[1].confidence)
  assert.equal(pickWeightedBest(hypotheses, ['Redis', 'TTL']).engine, 'sensevoice')
  // 没有白名单时退回原来的顺序（第一个）
  assert.equal(pickWeightedBest(hypotheses).engine, 'whisper')
})

test('language-mismatched hallucinations are not plausible candidates', async () => {
  const { isPlausibleCandidate, cjkCount } = await import('../lib/fusion.js')
  // 实测 whisper 在中文语音上会整句输出冰岛语
  assert.equal(isPlausibleCandidate('Var vel þérsta titillega gæts hljós mig.', 'zh'), false)
  assert.equal(isPlausibleCandidate('就是把TTL改成60秒', 'zh'), true)
  assert.equal(isPlausibleCandidate('   ', 'zh'), false)
  // 英文语音不套用这条规则
  assert.equal(isPlausibleCandidate('set the TTL to 60 seconds', 'en'), true)
  assert.equal(isPlausibleCandidate('set the TTL to 60 seconds', 'auto'), true)
  assert.equal(cjkCount('ab中文cd'), 2)
})
