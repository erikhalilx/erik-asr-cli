# qwen-asr-cli

供 Agent、脚本和应用调用的本地 Qwen3-ASR 工具。输入本机音视频，输出 UTF-8 JSON Lines 以及可选字幕。CLI 默认离线运行，首次安装权重和推理依赖需显式运行 `setup` 或传入 `--allow-setup`。

## 适用系统 / Supported systems

- Apple Silicon macOS（arm64）。支持 MLX 字词强制对齐。
- Windows 10 或 11，x64。使用 CPU 转写，可选普通话逐字强制对齐，真机端到端验证待完成。
- 两个平台均需原生架构的 Python 3.12。Intel Mac、Windows ARM64 和 Linux 超出本版适用范围。

Apple Silicon macOS supports MLX forced word alignment. The Windows 10/11 x64 backend uses CPU transcription with optional Mandarin character alignment. Windows end-to-end testing is pending. Both targets require native Python 3.12.

## 安装

先安装原生架构的 **Python 3.12**。在本仓库根目录运行以下命令。

**macOS Apple Silicon**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/qwen-asr-cli doctor --json
.venv/bin/qwen-asr-cli setup --plan --json
.venv/bin/qwen-asr-cli setup --json
```

**Windows 10 / 11 x64 PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\qwen-asr-cli.exe doctor --json
.\.venv\Scripts\qwen-asr-cli.exe setup --plan --json
.\.venv\Scripts\qwen-asr-cli.exe setup --json
```

在 Agent 中把上面的可执行文件路径作为命令，参数使用数组传递。如果已将其加入 PATH，可以直接用 `qwen-asr-cli`。独立安装会部署锁定的 FFmpeg、Silero VAD、推理运行时和选定权重。CLI 自身安装只需要 Python 和构建依赖。

## 调用

```sh
qwen-asr-cli transcribe --input "采访.mp4" --lang auto --offline --output-dir ./out --json
qwen-asr-cli transcribe --input "采访.mp4" --start 12.5 --end 42 --audio-index 0 --output-dir ./clip --json
qwen-asr-cli benchmark --input "采访.mp4" --end 30 --json
```

Apple Silicon 上可用 MLX 按需部署字词对齐。

```sh
qwen-asr-cli setup --backend mlx --align required --json
qwen-asr-cli transcribe --input "采访.mp4" --lang zh --align required --output-dir ./aligned --format json,srt,words-srt --json
```

| 平台 | 默认部署 | 字词时间戳 |
| --- | --- | --- |
| Apple Silicon macOS | MLX + Qwen3-ASR-0.6B | `--align required` 需要 Qwen3-ForcedAligner，支持 zh、en、yue、fr、de、it、ja、ko、pt、ru、es |
| Windows 10 / 11 x64 | Sherpa-ONNX + Qwen3-ASR-0.6B INT8，CPU | 可选 `zh-large-pinyin` 普通话逐字强制对齐 |

`--backend sherpa` 可在 Apple Silicon 上使用同一 CPU 路线。`--align auto` 使用已就绪的对齐能力；缺少对齐时输出语音区间字幕。`--align off` 跳过对齐。带 `words-srt` 的请求必须返回真实字词时间戳。`--hotwords-file` 接收 UTF-8 文件，每行一个热词，最多 32 个。`--audio-index` 从 0 开始，只数音轨。索引越界返回 `AUDIO_INDEX_UNAVAILABLE`，同时给出 `audioIndex` 和 `availableAudioIndices`。字幕使用源素材时间，包括裁剪调用。词级数据也在 `transcript.json` 的 `wordSegments` 中。

Windows 上按需安装约 32 MB 的中文对齐模型，已部署的转写模型可以继续使用。

```powershell
qwen-asr-cli setup --backend sherpa --lang zh --align required --json
qwen-asr-cli transcribe --input "采访.mp4" --lang zh --align required --offline --output-dir ./aligned --format json,srt,words-srt --json
```

中文对齐成功时，JSON 会标注 `alignmentMethod=sherpa-mfa-gmm-hmm`、`alignmentModel=zh-large-pinyin` 和 `alignmentUnit=hanzi`。英文、中英混说、数字或词典外字符会使顶层结果回退至 VAD 时间戳（`auto`），同时保留其他片段真实对齐的字词，或返回 `ALIGNMENT_UNAVAILABLE`（`required`）。`words-srt` 要求整次任务对齐成功。

Windows alignment is an optional model download (~32 MB). If any segment cannot be reliably aligned, `auto` falls back to VAD timing in the top-level result and preserves verified timings in `partialWordSegments`. `required` and `words-srt` fail with `ALIGNMENT_UNAVAILABLE`.


当前已在 Apple Silicon 上验证 MLX 的本地转写与强制对齐。Windows x64 已核对其运行时包和能力路由，真机推理与 8 GB 设备性能仍待验证。

## 复用本机权重 / Import existing weights

在 Apple Silicon macOS 上，可以从已有的 `qwen.local.json` 导入 MLX 转写及对齐权重。省略 `--config` 时使用 `~/Library/Application Support/LocalTranscription/qwen.local.json`。导入支持相对于配置文件或绝对的模型路径，逐文件校验 SHA-256，并将匹配的文件独立复制到 CLI 缓存。预检与导入均离线，原文件保持只读。

On Apple Silicon macOS, import compatible MLX weights from an existing `qwen.local.json`. Both commands run offline. The plan is read-only, and import stores separate, checksum-verified copies.

```sh
qwen-asr-cli models import --config "/path/to/qwen.local.json" --plan --json
qwen-asr-cli models import --config "/path/to/qwen.local.json" --json
qwen-asr-cli setup --backend mlx --align required --plan --json
```

读取最后一条 `type=result` 的 `outcome`、`models[].status`、`reusedBytes`、`serviceReady` 和 `setupPlan`。`complete` 退出码为 0，`partial` 或 `unavailable` 为 1。部分成功仍保留已导入组。每组状态为 `already_installed`、`importable`、`imported`、`missing`、`invalid` 或 `failed`。预检的 `reusedBytes` 是预计复用量，执行时是实际导入量。预检的 `setupPlan` 反映当前缓存，执行后反映导入后的缓存。`remainingAfterImport` 列出按预检结果导入后仍需处理的组件。运行时、VAD 和推理自检由后续 `setup` 处理，完成后由 `doctor` 确认就绪。

Agents can read `outcome`, `models[].status`, `reusedBytes`, `serviceReady`, and `setupPlan` from the final JSON result. Exit 0 means both groups are available for import or installed. Exit 1 includes partial success. Run `setup` for remaining components and `doctor` to check inference readiness.

## Agent 协议

每个 stdout 行为独立 JSON 对象。`transcribe` 成功时以 `type: "result"` 结尾，转写数据放在 `result` 对象中。进度事件包括 `type: "progress"` 和 `stage`。日志由 stderr 承载，退出码 0 为成功，2 为参数错误，130 为取消，1 为其他错误。调用方可根据 `type: "error"` 与稳定的 `code` 处理 `NEEDS_SETUP`、`ALIGNMENT_UNAVAILABLE`、`NO_SPEECH`、`TIMEOUT`、`OUTPUT_EXISTS` 等状态。`doctor` 是查询命令，读取 `ready`、`code` 和 `plan` 判断就绪情况。

`result.alignment` 是 `forced` 或 `none`。`timestampGranularity` 是 `word` 或 `vad-span`。`detectedLanguage` 为语言代码或 `auto`，后者表示后端未报告单一检测语言。Sherpa 接受 `--lang` 作为识别提示，其结果未提供可依赖的已检测语种。VAD 区间可能跨多个句子。基准命令报告推理及端到端耗时、实时率和可取得的进程峰值 RSS。

### 对齐覆盖 / Alignment coverage

[JSON Lines 示例 / Examples](docs/alignment-protocol.md)

`doctor` 用 `transcriptionReady` 报告转写就绪状态。各后端的 `mandarinCharacterAlignmentCapable` 和 `mandarinEnglishMixedAlignmentCapable` 描述能力。`alignmentAvailability` 描述当前请求的安装与自检状态。

`auto` 完成全片识别后，退出码为 0。若部分片段无法对齐，顶层 `alignment=none`、`segments` 为完整 VAD 粗稿、`wordSegments=[]`。可选的 `partialWordSegments` 保存成功片段的真实字词时码。`alignmentCoverage` 统计成功和总识别片段数。`alignmentIssues` 列出机器可读原因及可用的片段序号和时间范围。所有时码均为源素材时间。模型缺失以 `ALIGNER_MISSING` 表示，混说等词表限制以 `UNSUPPORTED_TEXT` 表示，实际对齐故障以 `ALIGNMENT_FAILED` 表示。`required` 和 `words-srt` 要求完整对齐，失败退出码为 1，并保留 `ALIGNMENT_UNAVAILABLE`。`DECODE_FAILED` 和 `INFERENCE_FAILED` 单独报告。

In auto mode, exit 0 delivers the complete transcript. When alignment is partial, legacy fields keep the full coarse transcript and an empty word timeline. Check `partialWordSegments`, `alignmentCoverage`, and `alignmentIssues` for verified timings and gaps. Required alignment fails with exit 1 if any segment cannot be aligned.


准备好的运行时和权重离线复用。数据根目录默认为 macOS 的 `~/Library/Application Support/qwen-asr-cli` 或 Windows 的 `%LOCALAPPDATA%\qwen-asr-cli`。可用 `QWEN_ASR_HOME` 覆盖数据目录，`QWEN_ASR_FFMPEG` 指定 FFmpeg。已有导出文件会使任务返回 `OUTPUT_EXISTS`。首次独立部署大致下载 1.88 GB（Mac 转写）、额外 1.84 GB（Mac 对齐）或 0.88 GB（Windows 转写），另计运行时和解包空间。上游版本与 SHA-256 记录在 `src/qwen_asr_cli/resources/`。第三方依赖由 setup 从上游下载，参见 [第三方组件](THIRD_PARTY_NOTICES.md)。

开发测试可运行 `python3.12 -m unittest discover -s tests`，需先安装 CLI 或设定 `PYTHONPATH=src`。
