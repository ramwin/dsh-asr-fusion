/**
 * 融合层：把 N 个引擎的假设合并成一条结果 + 一个可解释的置信度。
 *
 * 纯函数，不碰网络和文件，便于单测。
 */
import { clamp01, supportMatrix, SCHEMA_ID } from './schema.js'

/** 融合策略。llm-merge 需要调用模型；其余是纯启发式兜底。 */
export const FUSION_STRATEGIES = Object.freeze(['llm-merge', 'weighted-best', 'consensus', 'single-engine', 'none'])

/** CJK 字符数；用来判断「中文语音却输出了纯外文」这种幻觉。 */
export function cjkCount(text) {
  return (String(text ?? '').match(/[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]/gu) ?? []).length
}

/**
 * 候选是否可信：中文/日文/韩文语音却一个 CJK 字符都没有，视为语言不匹配的幻觉
 * （实测 whisper 会整句输出冰岛语）。英文语音不适用这条规则。
 */
export function isPlausibleCandidate(text, language) {
  const trimmed = String(text ?? '').trim()
  if (trimmed === '') return false
  const cjkLanguage = ['zh', 'yue', 'ja', 'ko'].includes(String(language ?? '').toLowerCase())
  if (!cjkLanguage) return true
  return cjkCount(trimmed) > 0
}

/**
 * 决策：这次要不要调模型。
 * - 0 个候选 → none
 * - 1 个 → single-engine
 * - 多引擎且一致性已达标 → consensus（直接取最佳，省掉模型调用）
 * - 其余按配置走 llm-merge 或 weighted-best
 */
export function fusionPlan({ hypothesisCount, agreement, configured, skipWhenAgreementAtLeast }) {
  if (hypothesisCount === 0) return 'none'
  if (hypothesisCount === 1) return 'single-engine'
  const threshold = Number(skipWhenAgreementAtLeast)
  if (Number.isFinite(threshold) && threshold > 0 && agreement >= threshold) return 'consensus'
  return configured === 'llm-merge' ? 'llm-merge' : 'weighted-best'
}

/**
 * 每个引擎的「本地置信度」：有引擎自带置信度就与支持度各占一半，没有就纯用支持度。
 * 只依赖跨引擎一致性，因此不需要声学概率也能工作——这是本插件对 whisper.cpp /
 * sherpa-onnx 这类不暴露 logprob 的引擎的妥协，输出里以 confidenceSource 标明。
 */
export function scoreHypotheses(hypotheses, weights) {
  const scored = hypotheses.map((h) => ({ ...h }))
  const { support, agreement } = supportMatrix(scored)
  scored.forEach((h, index) => {
    const declared = Number(h.engineConfidence)
    const hasDeclared = Number.isFinite(declared) && declared >= 0 && declared <= 1
    const base = clamp01(support[index])
    h.support = base
    h.confidence = hasDeclared ? clamp01(0.5 * base + 0.5 * declared) : base
    h.confidenceSource = hasDeclared ? 'logprob' : 'agreement'
    h.weight = weights[index] ?? 1
  })
  return { hypotheses: scored, agreement }
}

/** 候选里命中了多少个白名单术语（大小写不敏感）；用来做平局判据。 */
export function countGlossaryHits(text, glossary) {
  if (!Array.isArray(glossary) || glossary.length === 0) return 0
  const haystack = String(text ?? '').toLowerCase()
  return glossary.filter((term) => haystack.includes(String(term).toLowerCase())).length
}

/**
 * 加权挑选「最被支持」的一条，作为启发式兜底。
 * 平局顺序：置信度×权重 → 白名单命中数 → 先出现的引擎。
 * 命中数这一档是为了避免「两个引擎都不可信时选中一段胡编」（实测 whisper 会整句幻觉）。
 */
export function pickWeightedBest(scored, glossary = []) {
  let best = null
  for (const hypothesis of scored) {
    const score = clamp01(hypothesis.confidence) * clamp01(hypothesis.weight)
    const hits = countGlossaryHits(hypothesis.text, glossary)
    if (best === null
      || score > best.score + 1e-9
      || (Math.abs(score - best.score) <= 1e-9 && hits > best.hits)) {
      best = { hypothesis, score, hits }
    }
  }
  return best?.hypothesis ?? null
}

/**
 * 融合后的置信度：加权平均的引擎置信度，再乘一个一致性系数。
 * 一致性低时整体置信度下调，避免「两个引擎都说得很像但其实都不确定」。
 */
export function fusedConfidence(scored, agreement) {
  if (scored.length === 0) return 0
  let numerator = 0
  let denominator = 0
  for (const h of scored) {
    const w = h.weight > 0 ? h.weight : 0
    numerator += h.confidence * w
    denominator += w
  }
  const mean = denominator === 0 ? 0 : numerator / denominator
  return clamp01(mean * (0.5 + 0.5 * clamp01(agreement)))
}

/**
 * 融合提示词：把 N 个候选、各自置信度和引擎身份交给模型。
 * @param glossary 可选术语白名单；候选里出现只差一两个音的写法时按白名单输出
 */
export function buildFusionPrompt(hypotheses, glossary = []) {
  const list = hypotheses
    .map((h, index) => `${index + 1}. [${h.engine}] confidence=${h.confidence.toFixed(2)} ${h.text}`)
    .join('\n')
  return [
    `下面是同一段语音被 ${hypotheses.length} 个不同 ASR 引擎转写的结果。它们错的地方通常不一样。`,
    '',
    '请输出最接近说话人原意的一句话：',
    '- 中文用简体；英文技术术语保持原样，包含大小写、下划线与连字符（如 snake_case、camelCase、docker-compose）。',
    '- 多个引擎一致的部分优先；冲突处选择更符合技术语境、且被更多引擎支持的写法。',
    '- 不要补充任何引擎都没提到的内容；不要翻译、不要解释、不要加引号。',
    '- 只输出一行 JSON：{"text":"最终文本","confidence":0到1之间的小数,"pickedFrom":"最接近的那个引擎 id"}',
    '',
    ...glossary.length === 0 ? [] : [
      `术语白名单（出现只差一两个音的写法时，按白名单输出；差得远就保留原样别猜）：${glossary.join('、')}`,
      '',
    ],
    list,
  ].join('\n')
}

/**
 * 解析模型返回。容忍 ``` 围栏和前后废话；解析失败时返回 null，由调用方回退。
 */
export function parseFusionResponse(raw) {
  if (typeof raw !== 'string' || raw.trim() === '') return null
  const fenced = raw.replace(/^```(?:json)?\s*/i, '').replace(/```\s*$/i, '').trim()
  const candidates = [fenced]
  const first = fenced.indexOf('{')
  const last = fenced.lastIndexOf('}')
  if (first >= 0 && last > first) candidates.push(fenced.slice(first, last + 1))
  for (const candidate of candidates) {
    try {
      const parsed = JSON.parse(candidate)
      const text = typeof parsed.text === 'string' ? parsed.text.trim() : ''
      if (text === '') continue
      return {
        text,
        confidence: Number.isFinite(Number(parsed.confidence)) ? clamp01(Number(parsed.confidence)) : null,
        pickedFrom: typeof parsed.pickedFrom === 'string' ? parsed.pickedFrom : null,
      }
    } catch {
      continue
    }
  }
  // 退化：模型没按 JSON 输出，但给了纯文本，就当文本用
  const plain = fenced.replace(/^["'“”]+|["'“”]+$/gu, '').trim()
  if (plain === '' || plain.startsWith('{')) return null
  return { text: plain, confidence: null, pickedFrom: null }
}

/**
 * 组装一条完整记录（即公开契约 dsh.asr-fusion/1 的主体）。
 * 纯函数：调用方负责录音信息、耗时和 LLM 结果。
 */
export function buildRecord({ id, createdAt, input, engines, hypotheses, fusion }) {
  return {
    schema: SCHEMA_ID,
    id,
    createdAt,
    input,
    engines,
    hypotheses,
    fusion,
  }
}
