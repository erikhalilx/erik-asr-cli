# 对齐结果示例 / Alignment result examples

以下为 JSON Lines 最后一行的示意，省略与对齐无关的字段。时间均为源素材秒数。`alignmentCoverage` 以有识别文本的 VAD 片段计数，`segmentIndex` 从 0 开始，指向回退时的顶层 `segments`。

完整普通话对齐，退出码 0。

```jsonl
{"version":1,"type":"result","result":{"alignment":"forced","timestampGranularity":"word","alignmentUnit":"hanzi","alignmentCoverage":{"alignedSegments":1,"totalSegments":1},"alignmentIssues":[],"segments":[{"text":"你好","startSec":10.2,"endSec":10.7}],"wordSegments":[{"word":"你","startSec":10.2,"endSec":10.4},{"word":"好","startSec":10.4,"endSec":10.7}]}}
```

含混说片段，`auto` 退出码 0。顶层 `segments` 含全部识别文本，`partialWordSegments` 仅含通过强制对齐的字词。

```jsonl
{"version":1,"type":"result","result":{"alignment":"none","timestampGranularity":"vad-span","segments":[{"text":"好","startSec":10,"endSec":11},{"text":"这是 AI","startSec":13,"endSec":14}],"wordSegments":[],"partialWordSegments":[{"word":"好","startSec":10.2,"endSec":10.7}],"alignmentCoverage":{"alignedSegments":1,"totalSegments":2},"alignmentIssues":[{"code":"UNSUPPORTED_TEXT","message":"MFA requires Mandarin text without digits, Latin text or symbols","segmentIndex":1,"startSec":13,"endSec":14}]}}
```

同一混说片段在 `required` 下退出码 1。仅在完整真实对齐时生成字词 SRT。

```jsonl
{"version":1,"type":"error","code":"ALIGNMENT_UNAVAILABLE","reasonCode":"UNSUPPORTED_TEXT","message":"MFA requires Mandarin text without digits, Latin text or symbols"}
```
