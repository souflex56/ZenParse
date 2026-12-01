# ZenParse · A 股财报分块与取数

ZenParse 面向 A 股财报 PDF，既能把年报切成**保留章节和表头的检索块**，也能按**期间和报表口径**提取财务指标，并给出页码和表格行列，方便核对原文。

---

## 已有 MinerU 等 PDF 解析器，为什么还要用 ZenParse？

MinerU 把 PDF 转成文字和表格。ZenParse 结合表名、行名和列头，判断同名科目属于哪张报表、哪个期间，以及该列采用合并口径还是母公司口径。

以康辰药业 2020 年年报为例，两张利润表都列有“营业收入”，金额却不同。

| 年报科目 | 金额（人民币元） | 原文位置 |
| --- | ---: | --- |
| 营业收入（合并口径） | `808,643,947.92` | 第 74 页，合并利润表 |
| 营业收入（母公司口径） | `792,437,079.81` | 第 76 页，母公司利润表 |

查询合并营业收入时，ZenParse 会命中第 74 页的金额，并关联上年合并收入 `1,065,924,550.73` 元和第 6 页披露的同比变动 `-24.14%`。[查看原始单元格与核对记录](bench/results/kangchen-revenue.json)

### 实测对比（同一批 MinerU 解析表格）

用 MinerU 4.2.3 Standard 解析 10 家 A 股公司的年报，再用通用行列规则和 ZenParse 读取同一批表格。严格命中要求报表、科目、口径、期间、列报基础、金额和单位与参考一致，并能用页码和逻辑行列回查原值、行名和列头。

| 评测样本 | 通用规则读取 MinerU 表格 | ZenParse 读取同一批表格 |
| --- | ---: | ---: |
| 外部主样本（6 家有可评分项） | 78 / 148 | **148 / 148** |
| 外部补充样本（8 家有可评分项，含同表多口径） | 33 / 148 | **78 / 148** |

> 两组成绩均为冻结结果，取数只读 MinerU 表格。两组来自同一批年报，各覆盖 400 个预设项中的 148 项，两组可评分项互不重叠。[冻结对照](bench/results/summary.md)
>
> 后续版本改进了列级口径识别和跨页续表处理，并用原 PDF 辅助还原挤在同一行的金额。在同一补充样本上回放，**148 项金额与机器参考一致，其中 104 项达到原严格命中标准**。这批样本已用于排错，参考答案仍待双人独立复核。[列级口径回放](bench/results/column_scope_v1.md) · [PDF 辅助读取与双层评分方法](bench/layered/README.md)

---

## 分块效果示例

下面用青岛啤酒 2024 年年报的两处销量披露，对照原页截图和 ZenParse 生成的父块。[年报原件 PDF](https://static.cninfo.com.cn/finalpage/2025-03-31/1222962014.PDF#page=9)

### 1. 正文父块（第 9 页 · 经营情况）

![青岛啤酒年报第 9 页局部，经营情况段落披露全年销量为 753.8 万千升](docs/examples/tsingtao-2024-sales-text.png)

> 五、报告期内主要经营情况
>
> 2024 年公司共实现产品销量 753.8 万千升，实现营业收入人民币 321.38 亿元，实现归属于上市公司股东的净利润人民币 43.45 亿元，实现归属于上市公司股东的扣除非经常性损益的净利润人民币 39.51 亿元。

小节标题和正文一起存入父块 `a92242a0`。检索命中子块 `5261ac46` 后，凭 `parent_id` 可取回父块，按 `metadata.page_numbers` 可翻到第 9 页核对。

### 2. 表格父块（第 11 页 · 产销量分析表）

![青岛啤酒年报第 11 页局部，产销量情况分析表的八列表头和啤酒数据行](docs/examples/tsingtao-2024-sales-table.png)

```markdown
### (2). 产销量情况分析表

| 主要产品 | 单位 | 生产量 | 销售量 | 库存量 | 生产量比上年增减（%） | 销售量比上年增减（%） | 库存量比上年增减（%） |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 啤酒 | 万千升 | 723 | 754 | 52 | -2.39 | -5.85 | 0.78 |
```

表名、列头、单位和数值保存在同一块中。第 9 页正文披露销量为 `753.8` 万千升，第 11 页表格列为 `754` 万千升，两个分块各自保留了原页的写法。

<details>
<summary>查看两组父子块的 JSON 和字段说明</summary>

示例 JSON 收录了上面两页的两组父子块。默认分块模式下，`runner.py` 为每份 PDF 生成一个 `*_chunks.json`，其中包含 `sources`（源文件）、`overview`（统计与质量分布）、`parents` 和 `children`。[青啤分块示例](docs/examples/tsingtao-2024-sales-chunks.json)

以下节选第 9 页父子块的关键字段。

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
        "fiscal_year": 2024
      }
    }
  ]
}
```

- 通过子块的 `parent_id` 找到对应父块。本例正文子块覆盖父块的字符区间 `[0, 125)`。部分表格子块的位置是估算值，核对原文时应使用页码和表格行列。
- **原文溯源**：通过 `metadata.source_ref` 在 `sources` 中定位源文件，再按 `metadata.page_numbers` 翻到对应页码（页码从 1 起算，表格行列从 0 起算）；`process_report()` 统一使用 PDF 的 SHA-256 作为 `source_ref`。
- **筛选与质检**：`contains_financial_data`、`financial_indicators` 和 `quality_score` 可用于入库前过滤低质量或非财务片段。

</details>

---

## 快速开始

### 1. 安装与验证

建议使用 Python 3.10 或更高版本。

```bash
git clone https://github.com/souflex56/ZenParse.git
cd ZenParse

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

仓库自带康辰药业 2020 年年报及对应 MinerU 缓存，装完依赖可直接运行测试验证取数：

```bash
python -m pip install pytest
python -m pytest -q tests/test_report_pipeline.py
```

### 2. Python 取数：查指标与时点回溯

用仓库自带的康辰药业年报（`pdfplumber` 后端，无需额外模型）：

```python
from pathlib import Path
from zenparse import ZenPipeline
from zenparse.data.metrics_accessor import MetricsAccessor

pdf = next(Path("input/pdfs").glob("*603590*.pdf"))
report = ZenPipeline().process_report(pdf, backend="pdfplumber")
metrics = MetricsAccessor(report)

result = metrics.get_metric("revenue", period=2020, scope="consolidated")
print(result["value"])                  # "808643947.92"（合并营业收入，元）
print(result["prior"]["value"])         # "1065924550.73"（上年合并营业收入，元）
print(result["reported_yoy"]["value"])  # "-24.14"（年报披露同比，%）
print(result["source_cells"][0])        # 原始行名、列头、原值与单元格位置
```

- 改为 `scope="parent"` 即可查询母公司口径。
- 直接披露的金额以十进制字符串返回，可用 `Decimal` 计算。使用前先检查 `result["status"]`。金额缺失、空白或口径无法确定时，`value` 为 `None`。

**按披露日查询历史数据（Point-in-Time）**

在传入的年报中，`metric_as_of` 按自然日选择截至观察日已披露的最新版本，包含观察日当天的公告。康辰这份年报的披露日为 `2021-03-23`。只传这一份时，查询前一天返回 `no_eligible_filing`，查询披露日返回 `ok`。

```python
from zenparse.filings import metric_as_of

obs = metric_as_of(
    [report],
    company_code="603590",
    fiscal_year=2020,
    as_of="2021-03-23",
    metric_key="revenue",
    scope="consolidated",
)
print(obs["status"])
```

若最新可用披露日有多份不同的年报文件，查询返回 `ambiguous_filing`。要比较更正前后的金额，或核对次年年报中的比较数，可调用 [`compare_disclosures`](zenparse/filings.py)。

### 3. Python 分块：构建 RAG 知识库

```python
from zenparse import ZenPipeline

pipeline = ZenPipeline("config.yaml")
parents, children, table_groups = pipeline.process(
    "input/pdfs/2020-01-21__江苏安靠智能输电工程科技股份有限公司__300617__安靠智电__2019年__年度报告.pdf"
)
print(len(parents), len(children), len(table_groups))
```

可将 `children` 向量化用于检索，按 `parent_id` 取回上下文，也可按 `metadata` 中已识别的页码、财年或公司代码筛选。

### 4. 命令行批量运行

`runner.py` 支持**分块模式**（默认）与**财务取数模式**（`--financial-report`）：

```bash
# 模式 A：批量生成 RAG 分块 JSON（输出 *_chunks.json）
python runner.py -i input/pdfs -o output

# 模式 B：搭配 MinerU 批量导出财务事实、核验结果与分块
python runner.py -i input/pdfs --financial-report mineru \
  --mineru-executable /path/to/mineru-env/bin/mineru-kit \
  --mineru-cache .cache/mineru -o output/financial

# 按文件列表精确批量运行，并用时间戳避免覆盖
python runner.py -l input/pdf_file_list/pdf_list_test.txt \
  -s input/pdfs input/pdfs_raw -o output --timestamp
```

> 冷解析建议使用独立的 Python 3.11–3.14 环境，安装 `mineru==4.2.3` 并配置 Standard 档所需的运行依赖和模型。将 `--mineru-executable` 指向该环境的 `mineru-kit`。已有匹配的全本缓存时可直接回放。[MinerU 模型配置](https://opendatalab.github.io/MinerU/usage/model_source/)

<details>
<summary>查看 runner.py 完整命令行参数表</summary>

| 参数 | 简写 | 说明 |
| :--- | :--- | :--- |
| `--input` | `-i` | 输入 PDF 文件或目录，可多次指定 |
| `--output` | `-o` | 输出 JSON 目录（默认 `output/`） |
| `--config` | `-c` | 配置文件路径（默认 `config.yaml`） |
| `--financial-report` | — | 导出带证据的财务事实与核验，可选 `mineru` 或 `pdfplumber` |
| `--mineru-cache` | — | 已验证的 MinerU Middle JSON 缓存目录 |
| `--mineru-executable` | — | 隔离环境中的 `mineru-kit` 可执行文件路径（默认 `mineru-kit`） |
| `--timestamp` | `-t` | 输出文件名追加时间戳，避免覆盖已有结果 |
| `--file-list` | `-l` | 文本文件列表，每行一个文件名（支持 `#` 注释） |
| `--files` | `-f` | 逗号分隔的文件名列表（如 `a.pdf,b.pdf`） |
| `--search-dirs` | `-s` | 解析 `--file-list` / `--files` 时的搜索目录，可传多个 |

</details>

---

## 核心特性

- **跨页续表与行列还原**　续页缺少表头时，ZenParse 可核对相邻页的版式、列数和科目，识别重复页眉并沿用前页表头。如果 MinerU 把多行金额挤在一起，ZenParse 会用 PyMuPDF 核对原 PDF 的列边界和文字位置，还原能够确认的行列并保留文字坐标。
- **多引擎解析**　支持 `pdfplumber`、`unstructured`、`pymupdf` 和 `hybrid_table`。混合策略优先用 pdfplumber 提取表格。如果整份文档未检出表格或存在低质量表格，且 DocLayout-YOLO 模型可用，就对整份 PDF 逐页补检。[解析策略与模型](docs/strategy_and_models.md)
- **父子分块与表格上下文**　正文子块用于检索，父块保留上下文。表格可与识别到的标题、单位和附注组成 `TableGroup`。财务取数时，含已提取事实的表格行可单独生成子块。
- **新旧会计准则适配**　默认在 2017–2021 年过渡期内，结合年报披露、科目和年份判断收入、金融工具和租赁准则。跨期查询可追溯实际取用的科目，例如旧准则的“预收款项”和新准则的“合同负债”。[准则适配说明](docs/standards_adapter.md)
- **质量评分与 Excel 审阅**　可按质量评分和财务标签筛选分块，也可将父块和子块按页码导出到两个工作表。以下命令使用上面的青啤示例。[审阅指南](docs/review_chunks.md)

  ```bash
  python -m pip install openpyxl
  python scripts/preview_chunks.py docs/examples/tsingtao-2024-sales-chunks.json \
    --show-children --limit 0 --xlsx output/tsingtao-review.xlsx
  ```

---

## 配置与财年规则

仓库默认 [`config.yaml`](config.yaml) 的核心项如下（完整高级表格检测参数见 [`docs/strategy_and_models.md`](docs/strategy_and_models.md)）：

```yaml
trusted_report_dirs:
  - input/pdfs

pdf_parsing:
  # 可选: auto | pdfplumber | unstructured | pymupdf | hybrid_table
  strategies:
    - hybrid_table

table_extraction:
  advanced_model: doclayout_yolo   # doclayout_yolo | detectron2 | none（只求速度设为 none）
  quality_threshold: 0.65          # 低于该质量的表格触发高级检测
  skip_ocr_for_digital: true       # 非扫描件未提取到正文时，跳过最后一次 OCR 尝试

context:
  context_before: 10               # 向前搜索表标题/单位的元素数
  context_after: 3                 # 向后搜索表格注释的元素数

chunking:
  parent_size: 4000
  child_size: 1200
  overlap: 200
  min_chunk_size: 50
  min_quality_score: 0.3
```

**财年识别规则**

- `process_report()` 结合文件名与封面标题确定财年（冲突时在 `year_conflict` 中保留候选），每列期间由表头单独解析。
- `process()` 推荐显式传入已核验年份，如 `pipeline.process(pdf_path, fiscal_year=2020)`。

<details>
<summary>省略 fiscal_year 时 process() 的默认财年推断边界</summary>

- 未传入 `fiscal_year` 时，`process()` 仅从 `trusted_report_dirs` 登记目录中符合 `[公告日期__]公司__代码__简称__财年__报告类型.pdf` 命名约定的文件推断财年（例如 `2021-03-23__北京康辰药业股份有限公司__603590__康辰药业__2020年__年度报告.pdf` → `2020`，公告日期可省，支持年报/半年报/季报）。
- 相对目录以 YAML 所在目录为基准；直接传入配置字典时以当前工作目录为基准。
- 普通文件名（如 `report_2020.pdf`）或未登记目录中的文件，财年保持未知，输出 JSON 中三项会计准则判定均为 `unknown`；表格内的比较期间仍会单独记录在 `table_metadata.time_periods`。

</details>

---

## 项目结构

```text
ZenParse/
├── runner.py                          # 命令行批量入口（分块 / 财务取数）
├── config.yaml                        # 默认配置
├── zenparse/
│   ├── pipeline.py                    # 主入口：process() 分块 / process_report() 取数
│   ├── filings.py                     # 时点查询 metric_as_of() 与公告对比 compare_disclosures()
│   ├── data/
│   │   ├── pdf_parser.py              # 多引擎 PDF 解析与混合表格检测
│   │   ├── engine_checker.py          # 解析引擎可用性检测
│   │   ├── mineru_backend.py          # MinerU 后端与缓存重放
│   │   ├── pdf_row_recovery.py        # MinerU 塌行表格的原 PDF 坐标还原
│   │   ├── financial_facts.py         # 财务事实抽取与勾稽核验
│   │   ├── financial_tables.py        # 财务报表网格结构解析
│   │   ├── metrics_accessor.py        # 标准化指标查询（合并/母公司、跨准则）
│   │   ├── standards_detector.py      # 2017–2021 会计准则切换识别
│   │   ├── standards_mapping.py       # 新旧准则科目映射
│   │   ├── context_identifier.py      # 表格上下文识别（TableGroup）
│   │   ├── smart_chunker.py           # 父子分块器
│   │   └── models.py                  # 核心数据模型
│   └── core/                          # 配置、日志、设备管理与异常定义
├── scripts/preview_chunks.py          # 导出 Excel 审阅分块
├── docs/                              # 解析策略、准则适配与审阅指南
└── bench/                             # 评测集、对照结果与复现脚本
```

---

## 说明与反馈

- 本项目主要面向 **A 股中文电子版财报 PDF**。处理扫描件或其他类型的文档时，建议先用少量样本核对效果。
- 我并非会计专业出身，对财务口径和准则的理解来自个人投资阅读和公开资料。如果你发现科目归类、勾稽关系或解析有误，欢迎提交 GitHub Issue，或发邮件至 `souflex@163.com`。
