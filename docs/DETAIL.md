# 语音识别融合（Fused speech recognition）

把一个麦克风录音同时交给**两个以上**语音识别引擎，融合成一条转写，并给出每个引擎的
置信度和整体一致性。

## 为什么

单引擎的错误分布是「偏科」的：实测同一批中文夹技术英文的录音，Whisper 的英文术语
保留率更高但中文偶有错字，SenseVoice 中文更干净但技术术语常被音译。两者错的地方
不一样，融合之后中文错字率和术语保留率同时改善。

## 它做什么

- 注册成一个 **speech-to-text Provider**，所以现有语音输入界面（麦克风按钮、语言选择、
  准备状态）直接可用，不需要新的 UI。
- 同一段音频并行跑 N 个引擎，每个引擎独立超时；失败的引擎记为「一票缺失」，不影响其余。
- 用 dsh 的默认 Agent 模型做融合；模型不可用或超时则退回启发式选优，**融合失败不会让
  语音输入失败**。
- 完整记录（每个引擎的候选、置信度、一致性、策略、耗时）写进审计日志，并可通过
  `asr_fusion_last` 工具查询。

## 输入输出

数据结构见 [输入输出契约](docs/FUSION-SCHEMA.md)（`dsh.asr-fusion/1`）。要点：

- `hypotheses[]`：每个引擎一条，带 `confidence`、`support`、`confidenceSource`、`latencyMs`、`error`。
- `fusion`：最终文本 + `confidence`（0..1）+ `agreement` + `strategy` + `pickedFrom`。
- 置信度默认来自**跨引擎一致性**，因为它可观测、可复现；引擎将来暴露概率时自动升级。

## 配置

默认配置下会自动发现本机已有的模型：dsh-ears 缓存里的 whisper GGML 模型，以及官方
voice-input bundle 准备的 SenseVoice ONNX 模型。要用别的组合，在 profile 的
`cordis.patch.yml` 里覆盖：

```yaml
- id: asr-fusion
  config:
    providerId: fused
    providerName: 融合识别
    language: zh
    engines:
      - id: whisper
        kind: whisper
        weight: 1
        modelPath: /path/to/ggml-large-v3-turbo.bin
      - id: sensevoice
        kind: sensevoice
        weight: 1
        modelPath: /path/to/model.onnx
        tokensPath: /path/to/tokens.txt
        threads: 4
      - id: cloud-qwen
        kind: openai
        weight: 0.8
        endpoint: https://example.com/v1/audio/transcriptions
        model: qwen3-asr-flash
        apiKey: ${env.ASR_API_KEY}
    fusion:
      strategy: llm-merge     # 或 weighted-best
      provider: ""            # 留空 = dsh 默认模型
      model: ""
      timeoutMs: 20000
    engineTimeoutMs: 30000
    audit:
      enabled: true
      keep: 50
```

引擎 `kind` 支持 `whisper`（本地 whisper.cpp）、`sensevoice`（本地 sherpa-onnx）、
`openai`（任意 OpenAI 兼容的 `/audio/transcriptions` 端点）、`mimo`（小米 MiMo ASR，
`mimo-v2.5-asr`，按音频时长计费，需要 `apiKey` 或环境变量 `MIMO_API_KEY`）。`openai` 可以出现多次，
于是「三个以上引擎」也就是配置里多写几行。

## 依赖

插件本身没有运行时依赖，引擎按需加载：

| 引擎 | 需要的包 | 说明 |
|---|---|---|
| `whisper` | `@fugood/whisper.node` | 通常随 dsh-ears 一起装进 profile |
| `sensevoice` | `sherpa-onnx-node` | 通常随官方 voice-input bundle 装进 dsh 安装目录 |
| `openai` | 无（用内置 fetch） | 只需要端点和 key |
| `mimo` | 无（用内置 fetch） | 小米 MiMo ASR，`apiKey` 或 `MIMO_API_KEY`；音频以 base64 上传云端 |

包在 profile 或用户目录找到就可用，找不到该引擎自动记为不可用。**只剩一个可用引擎时照常工作**（融合退化为单引擎直出，`strategy=single-engine`）；只有一个都不可用才报准备失败，并写明每个引擎的状态。

## 已知限制

- 延迟是各引擎中最慢的那个加上融合时间；两个本地引擎实测约 1.5–2 秒，单引擎约 1 秒。
- 两个以上引擎才有「融合」收益；只配一个时等价于普通单引擎识别器。
- 置信度是**相对指标**（同一批录音内可比），没有做概率校准，不要当成绝对正确率。
- 融合用的是文本层一致性；如果所有引擎都听错成同一个词，融合无法发现（它们会「一致地错」）。
- 审计日志只保留最近 N 条，不含音频本身。
- 词表/热词不在本插件范围内：那是各引擎自己的 prompt 偏置，属于上游配置。
