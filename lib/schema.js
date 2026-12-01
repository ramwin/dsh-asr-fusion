/**
 * 输入输出契约：dsh.asr-fusion/1
 *
 * 设计参考了几家开源/公开 ASR 输出约定，只借「字段语义」，不绑定它们的传输格式：
 * - OpenAI Whisper `verbose_json`：segments、avg_logprob、no_speech_prob
 * - Google Cloud STT：alternatives[].confidence（0..1）
 * - AWS Transcribe：alternatives[].items[].confidence
 * - Deepgram：alternatives[].confidence、words[].confidence
 *
 * 统一后只有三层：request → hypotheses[]（N 个引擎）→ fusion（最终结果 + 置信度）。
 */

export const SCHEMA_ID = 'dsh.asr-fusion/1'

/** 置信度的三种来源；写入输出，避免把「模型自评」和「引擎给出的概率」混为一谈。 */
export const CONFIDENCE_SOURCES = Object.freeze([
  'logprob', // 引擎直接给出概率（本插件目前不产生该来源）
  'self-consistency', // 同一引擎多次采样的自洽程度
  'agreement', // 跨引擎文本一致性（默认）
])

/** 0..1 夹紧；非有限值按 0 处理，避免 NaN 传到置信度里。 */
export function clamp01(value) {
  const n = Number(value)
  if (!Number.isFinite(n)) return 0
  return n < 0 ? 0 : n > 1 ? 1 : n
}

/**
 * 归一化文本：去掉标点和空白、英文小写。
 * 只用于相似度比较，绝不用于输出。
 */
export function normalizeForCompare(text) {
  return String(text ?? '')
    .toLowerCase()
    .replace(/[^\p{Letter}\p{Number}]+/gu, '')
}

/** Levenshtein 距离（滚动一维，字符级）。 */
export function editDistance(a, b) {
  const s = String(a ?? '')
  const t = String(b ?? '')
  if (s === t) return 0
  if (s.length === 0) return t.length
  if (t.length === 0) return s.length
  let prev = Array.from({ length: t.length + 1 }, (_, j) => j)
  for (let i = 1; i <= s.length; i += 1) {
    const cur = [i]
    for (let j = 1; j <= t.length; j += 1) {
      cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (s[i - 1] === t[j - 1] ? 0 : 1))
    }
    prev = cur
  }
  return prev[t.length]
}

/** 归一化编辑相似度：1 = 完全相同，0 = 毫无重叠。空串对空串算 1。 */
export function similarity(a, b) {
  const s = normalizeForCompare(a)
  const t = normalizeForCompare(b)
  if (s.length === 0 && t.length === 0) return 1
  const longest = Math.max(s.length, t.length)
  if (longest === 0) return 1
  return clamp01(1 - editDistance(s, t) / longest)
}

/**
 * 两两相似度矩阵 + 每个引擎的跨引擎支持度（除自己外最高的那一个）。
 * @param hypotheses 按引擎顺序排列，text 为已去掉空结果后的文本
 */
export function supportMatrix(hypotheses) {
  const n = hypotheses.length
  const pairwise = Array.from({ length: n }, () => new Array(n).fill(0))
  for (let i = 0; i < n; i += 1) {
    pairwise[i][i] = 1
    for (let j = i + 1; j < n; j += 1) {
      const s = similarity(hypotheses[i].text, hypotheses[j].text)
      pairwise[i][j] = s
      pairwise[j][i] = s
    }
  }
  const support = hypotheses.map((_, i) => {
    if (n === 1) return 1
    let best = 0
    for (let j = 0; j < n; j += 1) if (j !== i && pairwise[i][j] > best) best = pairwise[i][j]
    return clamp01(best)
  })
  // 全局一致性：所有无序对的平均相似度
  let sum = 0
  let pairs = 0
  for (let i = 0; i < n; i += 1) {
    for (let j = i + 1; j < n; j += 1) {
      sum += pairwise[i][j]
      pairs += 1
    }
  }
  return { pairwise, support, agreement: pairs === 0 ? 1 : clamp01(sum / pairs) }
}
