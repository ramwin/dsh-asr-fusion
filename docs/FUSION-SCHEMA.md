# 输入输出契约：`dsh.asr-fusion/1`

这份文档只规定**数据结构**，不规定传输方式。插件内部、审计日志（JSONL）和
`asr_fusion_last` 工具返回的都是同一个结构。

## 为什么需要它

单个 ASR 引擎的输出通常只有一句话；要「多引擎融合」，就必须先有一个能容纳
N 个候选、每项都能带置信度和失败原因的结构。这里借了几家公开输出的**字段语义**
（不绑定它们的传输格式）：

| 来源 | 借用的语义 |
|---|---|
| OpenAI Whisper `verbose_json` | `segments[].avg_logprob`、`no_speech_prob` → 置信度是概率而非「感觉」 |
| Google Cloud STT | `alternatives[].confidence`（0..1） |
| AWS Transcribe | `alternatives[].items[].confidence`（逐词置信度） |
| Deepgram | `alternatives[].confidence`，以及「一个引擎多个候选」的表达 |

统一之后只有三层：**request → hypotheses[] → fusion**。

## 完整结构

```jsonc
{
  "schema": "dsh.asr-fusion/1",
  "id": "8f2c…",                        // 本次融合的 uuid
  "createdAt": "2026-12-01T03:20:11.482Z",

  "input": {
    "language": "zh",                   // 语言提示；auto 表示自动检测
    "audioSeconds": 4.34,
    "sampleRate": 16000,
    "channelCount": 1,
    "bytes": 138880,
    "engineCount": 2
  },

  "engines": [                          // 配置里的引擎清单（未必都成功）
    { "id": "whisper",    "kind": "whisper",    "weight": 1, "available": true },
    { "id": "sensevoice", "kind": "sensevoice", "weight": 1, "available": true }
  ],

  "hypotheses": [                       // 只包含成功且非空的候选
    {
      "engine": "whisper",
      "kind": "whisper",
      "weight": 1,
      "text": "帮我把Dork Compose里的Health Check超时改到30秒",
      "latencyMs": 1090,
      "error": null,
      "support": 0.812,                 // 跨引擎支持度：除自己外最高相似度
      "confidence": 0.812,              // 本引擎这条候选的置信度
      "confidenceSource": "agreement"   // logprob | self-consistency | agreement
    },
    {
      "engine": "sensevoice",
      "kind": "sensevoice",
      "weight": 1,
      "text": "帮我把dockercomp里的health check超时改到30秒。",
      "latencyMs": 520,
      "error": null,
      "support": 0.812,
      "confidence": 0.812,
      "confidenceSource": "agreement"
    }
  ],

  "fusion": {
    "strategy": "llm-merge",            // llm-merge | weighted-best | single-engine | none
    "text": "帮我把 docker-compose 里的 health check 超时改到 30 秒。",
    "confidence": 0.7421,               // 融合后的整体置信度，0..1
    "agreement": 0.812,                 // 所有引擎两两相似度的平均
    "pickedFrom": "whisper",            // 模型认为最接近的引擎（启发式策略下为胜出引擎）
    "latencyMs": 1520,                  // 端到端耗时（含所有引擎与融合）
    "failedEngines": []                 // 失败/超时/空结果的引擎，一票缺失不拖垮整次
  }
}
```

## 置信度怎么算（可复现）

```text
# 1. 两两相似度（归一化编辑相似度：去标点空白、英文小写后算）
pairwise[i][j] = 1 - editDistance(norm(text_i), norm(text_j)) / max(len)

# 2. 每条候选的跨引擎支持度：除自己外最像的那个
support_i = max_{j != i} pairwise[i][j]

# 3. 单引擎置信度
若引擎自带概率（confidenceSource=logprob）：confidence_i = 0.5*support_i + 0.5*declared_i
否则（agreement）：                          confidence_i = support_i

# 4. 整体一致性
agreement = mean_{i<j} pairwise[i][j]

# 5. 融合置信度：加权平均后再乘一致性系数
confidence_fusion = clamp01( (Σ w_i*confidence_i / Σ w_i) * (0.5 + 0.5*agreement) )
```

性质（测试里钉死）：

- 任一引擎置信度只在 `[0, 1]`，非有限值按 0。
- 引擎之间越一致，`agreement` 越高、融合置信度越高；两个引擎给出完全不同的句子时，
  融合置信度会掉到 0.5 倍附近。
- 只有一个引擎成功时 `strategy=single-engine`，置信度就是该引擎的支持度（此时无跨引擎
  证据，`agreement` 记为 1）。
- 所有引擎都失败或结果为空时 `strategy=none`、`text=""`；上层把空串当「没听到语音」。

> **为什么默认是 `agreement` 而不是 `logprob`**：whisper.cpp（`@fugood/whisper.node`）
> 和 sherpa-onnx 的 SenseVoice 当前都不把逐词对数概率暴露给 JavaScript 层，硬造一个
> 「概率」会误导用户。跨引擎一致性是可观测、可复现的证据，所以作为默认来源；引擎哪天
> 给出概率，只需在候选上填 `engineConfidence` 即可自动升级为 `logprob` 来源。

## 融合策略

| strategy | 何时使用 | 说明 |
|---|---|---|
| `llm-merge` | 默认；≥2 个引擎成功且 dsh 的 LLM 可用 | 把 N 条候选连同置信度交给模型，要求返回 `{text, confidence, pickedFrom}` |
| `weighted-best` | LLM 不可用、超时、返回不可解析 | 按 `confidence × weight` 选一条，零额外延迟 |
| `single-engine` | 只有 1 个引擎成功 | 不做融合，直接透出 |
| `none` | 全部失败/空 | 返回空串 |

模型的融合提示词要求**只输出一行 JSON**；解析器容忍 ``` 围栏、前后废话，解析失败即回退
`weighted-best`——融合永远不能因为模型抽风而让语音输入失败。

## 与 Provider 契约的关系

DSH 的 speech-to-text Provider 只接受 `{audio, language}`、只返回
`{text, audioSeconds, inferenceSeconds}`（见 `@deepseek-ai/dsh-experimental-speech-to-text`
的类型）。也就是说**置信度无法塞进那条返回值**。本插件的做法：

1. 融合后的文本照常返回，UI 体验与普通 Provider 一致；
2. 完整记录写 `~/.dsh/asr-fusion/fusions.jsonl`（保留最近 N 条，默认 50）；
3. 暴露只读工具 `asr_fusion_last`，让 Agent 能查最近几次融合，解释「这次为什么错」。

这样既不破坏既有契约，又让置信度真正可查、可用。

## 版本

- `dsh.asr-fusion/1`（2026-12-01）：初版。字段冻结；新增字段必须可选，删除或改语义要升主版本。
