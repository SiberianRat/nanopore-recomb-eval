# 从原始读段到分析报告

## 安装和输入

使用 Python 3.10 或更高版本，在源码根目录执行 `python -m pip install ".[structure,report]"`。
仅用已有样本汇总文件绘制报告时，可安装 `python -m pip install ".[report]"`。
结构分析需要 edlib 序列比对库。若当前平台没有可用的预编译包，可配置编译器，或先在同一 conda 环境安装 edlib。
可选的原生代码加速按项目 README 配置。绘图环境须有绘图库可找到、能显示中文的中日韩字体，例如思源黑体。

| 参数 | 输入内容 |
| --- | --- |
| `--manifest` | 制表符分隔的设计清单。表头包含 `construct_id`（构建体标识）、`fragment_index`（片段序号）、`fragment_seq`（片段序列）。每个构建体有 15 个片段，序号从 1 到 15，每个序号一行。 |
| `--fastq` | 单个样本的 FASTQ 读段文件，或存放该样本读段文件的目录。 |
| `--targets` | 目标构建体标识的文本文件，每行一个，拼写与设计清单一致。 |
| `--name`、`--batch` | 报告中显示的样本名称、批次名称。 |
| `--out` | 尚不存在的输出目录，包括空目录在内的已有路径均不可使用。 |

FASTQ 是同时保存读段序列和逐碱基质量值的格式。TSV 是制表符分隔的表格。文件名以 `.gz` 结尾表示使用 gzip 压缩。

## 从原始数据运行一个样本

```sh
recomb-analyze --manifest design.tsv --fastq "reads/sample one.fastq.gz" --targets targets.txt --name "样本一" --batch "批次一" --workers 4 --out "run one"
```

`--workers` 指定支持并行的步骤使用的进程数，默认 1。`--min-reads` 指定报告判定单个目标检出所需的最少兼容读段数，默认 1。该阈值仅用于目标检出判定，不筛除输入读段。两者均须为正整数。
增加 `--collect-only` 会完成逐读段复核并生成 `sample/summary.json`，适合收齐多个样本后统一绘图。

分析依次进行初始调用、结构证据审查、局部供体评分、误差竞争评分和初始结果汇总，然后复核结构及短片段，进行条件预测，最后复核片段来源、协调结果并生成样本汇总。所有阶段都在本机运行，无数据上传或后台分析服务。
中间文件保存在新输出目录中。某一步失败时，后续步骤停止，已写出的文件保留；失败步骤自身的输出可能不完整。重新执行整条命令时使用另一个新目录。

默认使用软件包内的四个模型文件。可用 `--models "模型目录"` 指定另一套兼容模型，目录内须同时包含 `final-adaptive.json`、`focused.json`、`locked.json` 和 `conditional.json`。
这四个评分文件保存从合成验证数据汇总得到的计数、拟合系数及校准分组，不含原始序列。这些参数只提供暂定的技术校准。真实样本缺少逐读段真值，模型给出的置信度在其他设计、批次或实验条件下仍需验证。比较样本时应记录使用的模型并保持评分口径一致。

## 从已有检查点生成样本汇总

已有同一次分析产生的调用、初始汇总、条件预测和最终复核结果时，可直接运行以下命令。示例中的路径均相对于当前目录。

```sh
recomb-report sample --manifest design.tsv --fastq "reads/sample one.fastq.gz" --calls "run one/base/calls.jsonl.gz" --previous "run one/previous" --conditional "run one/conditional.gz" --reviewed "run one/reviewed.gz" --out "collected sample"
```

三个比较阶段应来自相同的原始输入。

- `previous/` 保存 `synthesis_report` 对初始联合调用 `final.gz` 的评分汇总。“初始”指本次流程的内部比较基线，不代表已发布的 v0.5.0 结果。
- `conditional.gz` 保存条件预测结果，对应新增片段复核之前的中间阶段。
- `reviewed.gz` 保存片段来源判断经最终复核后的逐读段结果。

## 汇总多个样本

对同一设计面板的每个样本分别运行采集，使用独立的输出目录。一次队列报告最多纳入 12 个样本。把各样本的汇总文件作为独立参数传入。

```sh
recomb-report render --min-reads 1 --out "cohort report" "run one/sample/summary.json" "run two/sample/summary.json"
```

## 查找和解读结果

完整单样本运行将以下报告写入输出目录下的 `report/`。单独运行 `render` 时，它们位于该命令的 `--out` 目录中。

| 输出 | 用途 |
| --- | --- |
| `report.pdf`、`report.html` | 阅读报告或在浏览器中离线查看。 |
| `comparison.pdf`、`analysis.pdf` | 查看比较结果和分析图表。 |
| `summary.xlsx`、`Tables/`、`Figures/` | 查看汇总工作簿、导出的表格和图片。 |
| `术语与计算方法.txt` | 核对指标定义、筛选条件和分母。 |

单样本输出目录下的 `sample/` 保留五份压缩明细表。单独运行 `recomb-report sample` 时，在该命令指定的输出目录查看这些表。

| 相对路径 | 解读要点 |
| --- | --- |
| `sample/classification.tsv.gz` | 按读段查看分类。比较比例时先核对该分类可评估的读段数。 |
| `sample/partial.tsv.gz` | 记录缺少显式路径的跨构建体读段的逐读段证据。每行对应一次原始区块转换，给出从 1 开始的转换序号，以及按读段方向表示的闭区间并集。这些证据不计入已映射断点事件。 |
| `sample/fragments.tsv.gz` | 查看片段层面的判断。同一读段可以涉及多个片段。 |
| `sample/breakpoints.tsv.gz` | 显式路径中每次相邻亲本切换记一行、计一个事件。同一次切换的多个不相交区间仍属同一事件；不同切换即使位置重合也分别计数。同一读段可贡献多个事件。只有完成全部坐标投影的事件才纳入中位数坐标轴图。 |
| `sample/losses.tsv.gz` | 分开查看片段缺失与读段截短。末端覆盖不足本身不能证明构建体发生片段缺失。 |

计数和比例取决于相应阶段、覆盖情况和可评估条件。置信度统计只描述满足相应条件的子集；跨样本引用比例时，同时注明该子集分母及总读段数。

输入、检查点、表格和报告均可能保留内部构建体标识、读段标识、样本名或批次名。含私有标识的文件请勿对外分享。
