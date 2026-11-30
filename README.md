# ZenParse · A 股财报分块与取数

ZenParse 是一款专为 A 股上市公司财报 PDF 设计的分块工具。它将财报切分为**保留上下文的正文块和表格块**，供检索与问答使用。正文块保留段落所属的章节，表格块保留表格的标题、单位和注释。ZenParse 还能提取**带原文出处的财务指标**，方便按页码和单元格回到原表核对。

## 看一个分块示例

下面用青岛啤酒 2024 年年报展示同一份 PDF 怎样生成正文块和表格块。每张图都是年报原页的局部截图，图下是 ZenParse 这次运行实际写入父块的完整 `content`。

**输入 · PDF 第 9 页，经营情况段落**

![青岛啤酒年报第 9 页局部，经营情况段落披露全年销量为 753.8 万千升](docs/examples/tsingtao-2024-sales-text.png)

**输出 · 正文父块 `a92242a0` 的完整文本**

> 五、报告期内主要经营情况
>
> 2024 年公司共实现产品销量 753.8 万千升，实现营业收入人民币 321.38 亿元，实现归属于上市公司股东的净利润人民币 43.45 亿元，实现归属于上市公司股东的扣除非经常性损益的净利润人民币 39.51 亿元。

这一段和小节标题一起存入了正文父块。因为内容较短，本次生成的唯一子块 `5261ac46` 也保留了这段全文。检索命中子块后，可以通过它的 `parent_id` 找回父块，通过 `metadata.page_numbers` 回到第 9 页核对。

**输入 · PDF 第 11 页，产销量表**

![青岛啤酒年报第 11 页局部，产销量情况分析表的八列表头和啤酒数据行](docs/examples/tsingtao-2024-sales-table.png)

**输出 · 表格父块 `fca5e733` 的完整 Markdown 源码**

```markdown
### (2). 产销量情况分析表

| 主要产品 | 单位 | 生产量 | 销售量 | 库存量 | 生产量比上年增减（%） | 销售量比上年增减（%） | 库存量比上年增减（%） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 啤酒 | 万千升 | 723 | 754 | 52 | -2.39 | -5.85 | 0.78 |
```

表格父块用 Markdown 保存表名、表头和整行数据。`|` 分隔单元格，所以“万千升”对应“单位”，`754` 对应“销售量”。第 9 页的正文写的是 `753.8`，第 11 页的表格列的是 `754`，两个块各自保留了原页的数字。

[查看这两个父块和各自子块的完整 JSON](docs/examples/tsingtao-2024-sales-chunks.json) · [读懂其中的字段](#输出结果说明) · [查看年报原件（PDF）](https://static.cninfo.com.cn/finalpage/2025-03-31/1222962014.PDF#page=9)

## 适用场景

- **财务分析**　从资产负债表、利润表和现金流量表提取已支持的科目，如货币资金、营业收入和经营活动产生的现金流量净额，用于跨期比较。
- **财报检索与问答**　将年报、半年报和季报中的正文与表格切分后放入检索库，让问答系统在引用数字时也能取到对应的表头和说明。
- **数据审阅**　根据质量分数筛选分块，按页码检查原文，核对入库内容。

---

## 功能特点

- **父子分块架构（SmartChunker）**
  - 父块（ParentChunk）：尽量覆盖完整语境的一大段内容，用于构建上下文与章节结构
  - 子块（ChildChunk）：在父块内部按滑动窗口细分，适合向量检索和问答召回

- **表格上下文识别（TableGroup）**
  - 自动识别表格的标题、单位说明、注释等上下文
  - 将「标题 + 表格主体 + 注释」组合成一个 `TableGroup`，保证表格在检索/问答中不丢上下文
  - 尝试将表格内容转为标准 Markdown 表格，保留行列结构，便于前端展示或导出审阅

- **多引擎 PDF 解析与高级模型（可选）检测**
  - 支持 `pdfplumber` / `unstructured` / `pymupdf` 等多种底层引擎，由 `engine_checker` 自动检测并按优先级选择
  - 在 `hybrid_table` 策略下，对“低质量表格 / 明显应该有表格却没识别出来的页面”按需触发 DocLayout‑YOLO 等高级模型做高级表格检测。
  - 自动对比并合并 `pdfplumber` 与高级模型的结果：去重、保留质量更高/更完整的表格
  - 支持从 HuggingFace 自动下载 DocLayout‑YOLO 模型，首次运行自动完成配置；详细配置说明和选型建议见 [`docs/strategy_and_models.md`](docs/strategy_and_models.md)

- **报告财年识别**
  - 财务取数入口 `process_report()` 用报告文件名和封面标题确定财年。两者冲突时，`year_conflict` 保留候选年份。每一列的期间由其表头单独解析。
  - 分块入口 `process()` 可接收已核验的财年，例如 `pipeline.process(pdf_path, fiscal_year=2020)`。父块、子块、章节块及会计准则判定均使用该年份。
  - 省略 `fiscal_year` 时，`process()` 只读取 `trusted_report_dirs` 中符合命名约定的文件。例如，`2021-03-23__北京康辰药业股份有限公司__603590__康辰药业__2020年__年度报告.pdf` 取 2020。公告日期前缀可省略，报告类型支持年报、半年报及季报。默认配置登记了 `input/pdfs`。相对目录按 YAML 所在目录解析，传入配置字典时按当前工作目录解析。
  - 普通文件名（如 `report_2020.pdf`）、仅含公告日期的文件名和来源目录未登记的文件，使用 `process()` 时财年保持未知，三个准则返回 `UNKNOWN`。表格的比较期间单独记录在 `table_metadata.time_periods`。

- **财报语义增强与准则适配（含 Standards Adapter，可选）**
  - 在分块和表格上自动标注会计科目、时间期间、是否为财务数据等信息
  - 针对 2017–2021 年新收入 / 金融工具 / 租赁准则落地后，新旧报表之间“科目改名、口径变了、数字不好比”的问题，提供一层自动适配
  - 能识别当前报表是按新准则还是旧准则披露，并把“叫法不同但本质相同”的项目对齐（如预收款项 vs 合同负债、应收票据 vs 应收款项融资），提供统一新旧准则口径的“标准化指标”，方便做 5–10 年跨期分析或喂给大模型使用；详情见 `docs/standards_adapter.md`

- **质量评估与审阅辅助**
  - 每个分块都有 `quality_score`、信息密度、连贯性等指标，便于筛选和调参与调试
  - 提供整体统计信息（页数、块数、质量分布、处理耗时），用于评估某份年报的抽取效果
  - 附带审阅脚本（如 `scripts/preview_chunks.py`），支持将分块结果导出为 Excel，按页码排序人工检查
    示例：
    `python scripts/preview_chunks.py output/某公司年报_chunks_20251128_194530.json --show-children --limit 0 --xlsx output/review.xlsx`
    更详细的审阅流程见 `docs/review_chunks.md`

- **工程化与批处理能力**
  - 使用统一日志系统（默认输出到 `logs/`），方便排查问题
  - 基于 `config.yaml` 的配置化设计，可以按项目需求调整解析/分块策略
  - 提供 `runner.py` 命令行工具，支持目录遍历、文件列表、去重处理，适合批量跑整套年报

---

## 已经有 MinerU，为什么还要用 ZenParse？

**MinerU 从 PDF 里读出文字和表格。ZenParse 再看表名、行名和列头，区分本年和上年、集团和母公司，取出你要的那笔数。**

以康辰药业 2020 年年报为例，同一份文件里有两个叫“营业收入”的数字。问整个集团的收入时，该取哪一个？

| 年报里的科目 | 金额（人民币元） | 来源 |
| --- | ---: | --- |
| 营业收入 · 整个集团 | 808,643,947.92 | PDF 第 74 页，合并利润表 |
| 营业收入 · 仅母公司 | 792,437,079.81 | PDF 第 76 页，母公司利润表 |

查询“合并营业收入”会取第一行。ZenParse 还能从上年比较列读出 1,065,924,550.73 元，并在第 6 页找到年报披露的同比降幅 24.14%。[查看这笔收入的原始单元格和核对结果](bench/results/kangchen-revenue.json)

### 加上 ZenParse，能多读对多少？

我们用 MinerU 4.2.3 Standard 解析了 10 家公司的年报，再让两种方法读取**同一批表格**。金额、单位、期间、合并或母公司口径都正确，并且能指回原始单元格，才算读对一项。

| 用来核对的单元格 | 用通用规则读 MinerU 表格 | 用 ZenParse 读同一批表格 |
| --- | ---: | ---: |
| 第一组，来自 6 家公司 | 78 / 148 | **148 / 148** |
| 第二组，来自 8 家公司，含复杂表头 | 33 / 148 | **78 / 148** |

第一组的 148 个原值在 MinerU 表格中都能找到，加上 ZenParse 后多读对了 70 项。上表是冻结版本的成绩，当时青岛啤酒同表并列集团和母公司金额，被抽查的 35 项全部弃答。后续版本按列区分口径，在同一批样本上取对了这 35 项的金额、单位和期间。原评分器要求列头全文与参考一致，严格命中仍为 0/35。[列级口径修复与重测结果](bench/results/column_scope_v1.md)

两组查的是不同单元格。400 个预设项目中还有 104 个缺少可用的参考答案，已有的参考答案来自机器转录，仍待人工复核。[完整对照](bench/results/summary.md) · [错误案例](bench/results/error_audit.md) · [评测方法](bench/README.md) · [复现结果](bench/results/REPLAY.md)

## 用 Python 查一笔收入

仓库附有康辰药业的数字版 PDF，可以先用 pdfplumber 运行这个例子。

```python
from pathlib import Path
from zenparse import ZenPipeline
from zenparse.data.metrics_accessor import MetricsAccessor

pdf = next(Path("input/pdfs").glob("*603590*.pdf"))
report = ZenPipeline().process_report(pdf, backend="pdfplumber")
metrics = MetricsAccessor(report)
result = metrics.get_metric("revenue", period=2020, scope="consolidated")

print(result["value"])                   # 808643947.92，本年合并营业收入（元）
print(result["prior"]["value"])          # 1065924550.73，上年合并营业收入（元）
print(result["reported_yoy"]["value"])   # -24.14，年报披露的同比变动（%）
print(result["source_cells"][0])         # 原始行名、列头、原值和位置
```

把 `scope="consolidated"` 改为 `scope="parent"` 即可查母公司。金额保存为十进制字符串，可用 `Decimal` 计算。遇到空白、找不到科目或读数冲突时，先看 `status` 判断原因。年报明确写了零才返回零。

### 回到某一天，当时能查到多少？

康辰这份年报于 2021 年 3 月 23 日披露。下面的查询在披露当天可以取到收入，把日期改为前一天则返回 `no_eligible_filing`。这样做历史分析时，就能按当时已公开的信息取数。

```python
from zenparse.filings import metric_as_of

observation = metric_as_of(
    [report], company_code="603590", fiscal_year=2020, as_of="2021-03-23",
    metric_key="revenue", scope="consolidated",
)
print(observation["status"])
```

同一天有两份不同版本时，查询会提示版本有歧义。要比较更正前后的金额，或核对下一份年报怎么写同一年的数字，可用 `compare_disclosures` 查看两份公告、各自的原始单元格和差额。[接口与参数](zenparse/filings.py)

### 用 MinerU 批量解析 PDF

在独立的 Python 3.11–3.14 环境中安装 `mineru==4.2.3` 和 Standard 模型，然后在仓库根目录运行下面的命令，把示例路径替换成该环境的 `mineru-kit` 路径。[MinerU 模型配置](https://opendatalab.github.io/MinerU/usage/model_source/)

```bash
python runner.py -i input/pdfs --financial-report mineru \
  --mineru-executable /path/to/mineru-env/bin/mineru-kit \
  --mineru-cache .cache/mineru -o output/financial
```

输出包含财务数据、核验结果、来源和供检索使用的分块。每份 PDF 通过 SHA-256 识别版本。页码从 1 起，表格行列从 0 起。MinerU 只提供整张表的位置时，ZenParse 会同时保存表框和 HTML 行列地址，方便核对数字。

已有缓存可以在只装 PyYAML 和 loguru 的应用环境中重放。仓库附有康辰年报的整本 MinerU 缓存，可运行以下测试核对结果。

```bash
python -m pytest -q tests/test_report_pipeline.py
```

---

## 目录结构（核心部分）

- `zenparse/`
  - `pipeline.py`：端到端管线（PDF → 元素 → 表格组 → 父子分块）
  - `data/pdf_parser.py`：PDF 解析（多引擎，中文财报优化）
  - `data/context_identifier.py`：表格上下文识别，生成 `TableGroup`
  - `data/smart_chunker.py`：智能分块器，生成父块/子块
  - `data/models.py`：数据模型定义（`DocumentElement`、`Chunk`、`TableGroup` 等）
  - `core/logger.py`：统一日志系统
  - `core/engine_checker.py`：解析引擎检测工具
- `runner.py`：命令行批量处理工具
- `config.yaml`：默认配置
- `input/`：示例输入目录
- `output/`：分块结果 JSON 输出目录

---

## 快速开始

### 1. 环境准备

```bash
git clone <your-repo-url>
cd ZenParse

python -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

pip install -r requirements.txt
```

建议使用 Python 3.10+（最低 3.8），并在有一定内存的环境下运行（处理大体量 PDF 时更稳）。

### 2. 准备 PDF 文件

默认示例目录：

- `input/pdfs/`：放待处理的 PDF 文件
- `input/pdf_file_list/pdf_list_test.txt`：示例文件名列表（每行一个）

你也可以使用自己的目录，只要在命令行参数中指定即可。

### 3. 使用命令行批量处理

**（1）处理一个目录下所有 PDF**

```bash
python runner.py -i input/pdfs -o output
```

- 会扫描 `input/pdfs` 目录下的所有 `.pdf`
- 对每个 PDF 生成 `<原文件名>_chunks.json` 到 `output/` 目录

**（2）处理单个 PDF 文件**

```bash
python runner.py -i input/pdfs/某公司年报.pdf -o output
```

**（3）使用文件列表（推荐批量精确控制）**

```bash
python runner.py \
  --file-list input/pdf_file_list/pdf_list_test.txt \
  --search-dirs input/pdfs input/pdfs_raw \
  --output output
```

- `--file-list`：指定一个文本文件，每行一个文件名（支持 `#` 注释）
- `--search-dirs`：在这些目录中搜索对应的 PDF 文件

**（4）直接指定多个文件名**

```bash
python runner.py \
  --files 2020年年报.pdf,2019年年报.pdf \
  --search-dirs input/pdfs input/pdfs_raw \
  --output output
```

**（5）避免覆盖输出（添加时间戳）**

```bash
python runner.py -i input/pdfs -o output --timestamp
```

输出文件会变成：`xxx_chunks_20251125_130003.json` 这种格式。

---

## 命令行参数

`runner.py` 支持丰富的命令行参数：

| 参数 | 简写 | 说明 |
| :--- | :--- | :--- |
| `--input` | `-i` | 输入 PDF 文件或目录，可重复使用多次 |
| `--output` | `-o` | 输出 JSON 目录（默认 `output/`） |
| `--config` | `-c` | 指定配置文件路径（默认 `config.yaml`） |
| `--timestamp` | `-t` | 在输出文件名后添加时间戳（避免覆盖已有文件） |
| `--file-list` | `-l` | 从文本文件读取待处理文件名列表（每行一个） |
| `--files` | `-f` | 逗号分隔的文件名列表（如 `a.pdf,b.pdf`） |
| `--search-dirs` | `-s` | 搜索 PDF 的目录，可提供多个目录 |

---

## 配置说明（`config.yaml`）

示例：

```yaml
pdf_parsing:
  # 解析策略：
  # - auto         自动按优先级选择可用引擎
  # - pdfplumber   只使用 pdfplumber（速度快、对电子版财报效果好）
  # - unstructured 使用 unstructured 的高分辨率解析（适合复杂/扫描版，但较慢）
  # - hybrid_table 启用高级表格检测与结构化（最慢，仅在特别需要表格结构时建议开启）
  strategies:
    - pdfplumber

context:
  context_before: 10
  context_after: 3

chunking:
  parent_size: 4000
  child_size: 1200
  overlap: 200
  min_chunk_size: 50
  min_quality_score: 0.3
```

关键字段解释：

- `pdf_parsing.strategies`
  - 支持：`auto` / `pdfplumber` / `unstructured` / `hybrid_table`
  - 建议：一般用 `pdfplumber`；需要更强表格/扫描版支持时可以尝试 `unstructured` 或 `hybrid_table`（更占资源）
- `context.context_before` / `context.context_after`
  - 表格上下文搜索范围（前后多少个元素），主要用于找到「表标题」「单位说明」「注释」
- `chunking.parent_size`
  - 父块目标大小（字符数），越大上下文越完整，但后续召回粒度会变粗
- `chunking.child_size` / `chunking.overlap`
  - 子块大小与重叠大小，用于滑动窗口切分  
  - 一般来说：父块偏大、子块偏小且有适当重叠，是比较稳妥的配置
- `min_chunk_size` / `min_quality_score`
  - 过滤过短或质量过低的分块，减少噪声

### 表格抽取与高级模型配置（`table_extraction`）

```yaml
table_extraction:
  advanced_model: doclayout_yolo       # doclayout_yolo / detectron2 / none
  model_path: null                     # 自定义权重路径，null 表示从 HuggingFace 自动下载
  model_repo: "juliozhao/DocLayout-YOLO-DocStructBench"  # HuggingFace 模型仓库
  model_filename: "doclayout_yolo_docstructbench_imgsz1024.pt"  # 模型文件名
  quality_threshold: 0.65              # 表格质量低于此值触发高级检测
  detection_conf: 0.30                 # YOLO 置信度阈值
  detection_iou: 0.50                  # YOLO NMS IoU 阈值
  merge_iou_threshold: 0.55            # 表格去重合并 IoU 阈值
  bbox_padding_ratio: 0.02             # YOLO 框裁剪前的扩张比例
  render_dpi: 150                      # 检测用页面渲染 DPI
  skip_ocr_for_digital: true           # 数字 PDF 下跳过 OCR 兜底
  ocr_trigger_char_threshold: 10       # bbox 内字符数低于此值时认为"文本过少"
```

**建议**：
- **大部分数字财报**：`advanced_model: doclayout_yolo` + 合理设置 `quality_threshold`，`model_path: null` 自动下载模型。
- **若只追求速度**：`advanced_model: none`，只用 pdfplumber。
- **若有扫描版/难页**，可将 `skip_ocr_for_digital` 设为 `false`，允许文本阶段触发 OCR 兜底。

详细配置说明和选型建议请参考 [`docs/strategy_and_models.md`](docs/strategy_and_models.md)。

---

## 输出结果说明

默认运行 `runner.py` 时，每份 PDF 生成一个 `*_chunks.json` 文件。`parents` 和 `children` 分别保存父块和子块，`sources` 登记来源文件，`overview` 汇总分块数量、质量分布和父块预览。上面的青岛啤酒示例使用 `process_report()` 重放 MinerU 缓存，也会返回父子块，并以 PDF 的 SHA-256 作为 `source_ref`。

**以第 9 页为例**，下面从真实 JSON 中选出与定位、检索和筛选有关的字段。这对父子块的 `content` 相同，全文见上方第 9 页示例。下载的 JSON 节选了这两组父子块，保留每条记录的全部字段和本次运行的 ID。[打开青岛啤酒分块 JSON](docs/examples/tsingtao-2024-sales-chunks.json)

```json
{
  "parents": [
    {
      "chunk_id": "a92242a0",
      "chunk_type": "text_group",
      "child_ids": ["5261ac46"],
      "contains_financial_data": true,
      "financial_indicators": ["收入", "利润", "营业收入", "净利润", "营业", "经营", "股东", "报告"],
      "quality_score": 0.6438,
      "metadata": {
        "source_ref": "30587da5c430903d58bf32d0d554f587987f227f960c45bc0b16daf6a2f2f83d",
        "page_numbers": [9],
        "char_count": 125,
        "report_type": "financial_report",
        "fiscal_year": 2024
      }
    }
  ],
  "children": [
    {
      "chunk_id": "5261ac46",
      "parent_id": "a92242a0",
      "start_char": 0,
      "end_char": 125,
      "page_number": 9,
      "contains_financial_data": true,
      "metadata": {
        "source_ref": "30587da5c430903d58bf32d0d554f587987f227f960c45bc0b16daf6a2f2f83d",
        "page_numbers": [9],
        "report_type": "年度报告",
        "fiscal_year": 2024
      }
    }
  ]
}
```

- **找上下文**　子块的 `parent_id` 指向父块的 `chunk_id`，父块的 `child_ids` 列出它的子块。这里的子块从字符 0 到 125（末端不含），覆盖整个 125 字符的正文块。
- **回到原文**　用 `metadata.source_ref` 在 `sources` 里找到 PDF，再用 `metadata.page_numbers` 定位到第 9 页。`fiscal_year` 记录报告财年。
- **筛选分块**　`contains_financial_data` 标记块内含有财务内容，`financial_indicators` 列出识别到的词，例如“营业收入”和“净利润”。`quality_score` 是用于筛选分块的启发式评分。

---

## 在代码中使用 ZenPipeline

如果你希望在自己的 Python 代码中直接调用：

```python
from zenparse import ZenPipeline

pipeline = ZenPipeline("config.yaml")
parents, children, table_groups = pipeline.process(
    "input/pdfs/2020-01-21__江苏安靠智能输电工程科技股份有限公司__300617__安靠智电__2019年__年度报告.pdf"
)

print(len(parents), len(children), len(table_groups))
```

在此基础上，你可以：

- 将 `parents` / `children` 向量化，构建检索库
- 对 `table_groups` 做进一步结构化处理或可视化
- 使用 `metadata` 中的页码、财报年份、公司代码等进行过滤

---

## 注意事项

- 目前优化重点是 **中文 A 股财报类 PDF**，对其他类型文档也能工作，但效果可能不如财报场景
- 使用 `unstructured` / `detectron2` 等高级特性时，对环境和依赖版本有一定要求，推荐先在小规模样本上测试
- PDF 质量本身（扫描清晰度、排版混乱程度）会直接影响解析效果

# 声明
本项目的开发者并非会计专业出身，所有财务相关理解主要来自个人投资过程中的阅读和自学（包括但不限于上述书籍和公开资料）。  
代码和文档难免存在理解偏差或不严谨之处，如你在使用中发现任何错误或有更好的口径建议，非常欢迎指正：

- 邮件：`souflex@163.com`
- 或在仓库中提交 issue

你的反馈会直接帮助这套工具变得更可靠，在此提前致谢。
