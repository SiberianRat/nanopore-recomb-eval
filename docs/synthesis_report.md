# 测序后逐读段报告

每个样本使用同一次无聚类、自校准运行的输入 FASTQ、原始调用、流水线摘要和最终联合调用。
两个调用文件均为 gzip JSONL，读段顺序须与 FASTQ 完全相同。目标文件每个非空行写一个
manifest 中的完整构建体 ID。重复 ID、未知 ID 和空清单都会中止运行。

```sh
python -m recomb_eval.synthesis_report sample --manifest core.tsv --fastq input/example --calls example/base/calls.jsonl.gz --summary example/base/pipeline_summary.json --joint example/final.gz --name example --batch batchA --targets targets/example.txt --out sample-example --workers 12 --note "本样本仅预期目标清单中的构建体"
python -m recomb_eval.synthesis_report render --out cohort-report --example example sample-example/sample.json
```

每个输出目录须为新目录。独立完成各样本后，在 `render` 命令末尾依次附上各份
`sample.json`。样本名须唯一且参考面板须相同。示例默认采用输入顺序中的第一个样本。
样本名使用非空、可打印的单行标签，不含路径。HTML 使用批次、样本显示名、目标数和调用者提供的
`--note` 描述范围。请在备注中写明该样品的实际目标范围。逐设计 ID 保存在 `designs.csv`。

可向 `sample` 添加 `--background background.json`，使用由该文件确定的样品主要背景模板。
将每个构建体的片段依序连接，在整个替代面板上重复双向唯一精确匹配，并使用与 C 相同的目标范围、
质控和缺失条件。附加指标 `C_bg` 单独计数，原设计 C、T 和来源分区仍按原设计计算。
HTML、计数 CSV 和逐读段表用破折号表示未运行，JSON 使用 `null`。运行后零命中记录为 0。
报告不导出背景文件内容或模板序列。模板差异可改变精确匹配数，不能单凭差值确认真实变异。

本版 `sample.json` 使用 v2 数据格式。旧摘要未区分短投影与达到阈值的端部标记，
请从逐读段输入重新运行所有样品，再合并生成报告。

## 样本产物

- `targets.txt` 保存输入清单原件。`sample.json` 保存清单顺序、面板长度范围、哈希、自校准来源、缺失阈值、全部样本和逐设计计数。
- `reads.tsv.gz` 用于内部复核，含读段 ID、QC、方向、原始事件与供体、最终调用与已定路径、唯一精确命中、宽松指标归属及逐项计数标志。按 TSV 引号规则读取，逐列累加末尾的指标即可复算样本计数。
- `exact_id` 仅在全参考面板及两个方向上只有一次完整命中时填写，包括清单外命中。多重命中标记为 `multi`。原始精确数在 QC 前统计。逐设计 `eligible` 为该设计唯一精确命中中通过 QC 的数量。

## 计算口径

主比例为指标读段数除以全部通过测序的输入读段数。QC排除路线与全局质量差的并集进入 U，
局部质量提醒可保留。保留集内的来源未定数单独用于 U 的条件比例。

- C 要求通过 QC、最终单来源、无缺失或截短标记、唯一精确命中清单内完整核心。单来源内部的碱基变异与噪声判定可以未定。
- T 包含 C。额外读段须为通过质控的单来源，无缺失、截短标记或回跳事件，唯一原始供体属于目标，两个端点有效且方向一致。跨度差的绝对值不超过 3 bp 与供体长度 2% 向上取整的较大值。
- X 包含通过质控、复核支持跨亲本来源的读段。亲本对未定或缺少候选断点均可计入。原始检测提示重组且有多个不同供体、复核后来源仍不确定的读段单列于 U。
- L 为通过质控后的跨片段缺失、片段内缺失或最终单来源缺失的并集。END 为通过质控且至少一端带上游截短标记的读段数。
  5′ 和 3′ 分别检查 `deletions` 中的 `truncation_5p` 和 `truncation_3p`。
  逐读段表保留两端原始整数投影长度。仅投影非零不触发 END，也不单独排除 C、T 或 C_bg。
  L 与 X、U 的交集另列。
- C、其余单来源、X 和 U 互斥且覆盖全部读段。C、X、L 和 U 有重叠，不可相加。没有逐读段独立真值，宽松长度相容率未经校准，精确匹配和碱基差异都不能单独确定物理合成结果。

## 队列产物

`counts.csv` 给出计数、占全部读段比例和主指标在 QC 保留集中的比例。分母为零时显示破折号。
`designs.csv` 按样本列出全参考面板，保留零计数和清单外标志。两个 CSV 均为带 BOM 的 UTF-8。
`report.html` 可离线打开，在浏览器选择 A4 横向打印并关闭浏览器页眉页脚。
最多 12 个样品时分为六页，依次为结果总览、设计匹配、跨亲本与未决、缺失与截短、实际算例和复现方法。
更多样品按每表 12 行续页。样本级审计表仅用于内部追溯。

## 核验

```sh
python -m pytest tests/test_synthesis_report.py
```
