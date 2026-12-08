# 第三方组件

- Qwen3-ASR 与 Qwen3-ForcedAligner 模型由 Qwen 发布，采用 Apache-2.0。 [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)
- CPU 推理和 INT8 模型转换来自 Sherpa-ONNX。Sherpa-ONNX 源码采用 Apache-2.0，模型沿用发布方所列的 Qwen 权重条款。 [Sherpa-ONNX](https://github.com/k2-fsa/sherpa-onnx)
- Apple Silicon 运行时使用 MLX 和 mlx-qwen3-asr。 [MLX](https://github.com/ml-explore/mlx) · [mlx-qwen3-asr on PyPI](https://pypi.org/project/mlx-qwen3-asr/0.4.4/)
- 语音检测使用 Silero VAD，采用 MIT。 [Silero VAD](https://github.com/snakers4/silero-vad)
- FFmpeg 由 imageio-ffmpeg wheel 或本机提供。FFmpeg 的适用许可取决于构建选项。 [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) · [FFmpeg 法律说明](https://ffmpeg.org/legal.html)
- Windows 普通话逐字对齐按需下载 Sherpa 打包的 `zh-large-pinyin`（资产 830329175，SHA-256 见模型清单）。打包说明沿用原模型许可，来源仓库标注 MIT。 [Sherpa 打包说明](https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/mfa/README.md) · [上游模型及许可](https://github.com/lars76/forced-alignment-chinese)
