# 双层评分 v2 提案

适用输入为单份 A 股年度报告、单个评测臂的预设金额槽，按文档 SHA 隔离。旧入口仍为 `python -m bench.run`，旧结果见 [11 月 30 日诊断](../results/column_scope_v1.md)。本目录的入口生成单文档审计材料。新测量规则来自已经看过的案例，确认性评测另用[独立预注册协议](HOLDOUT.md)。

## 判定

| 输出 | 计数单位与分母 |
| --- | --- |
| fact | 按报表、合并范围、指标、期间起止、列报基础分槽。每个正例要求一致的 Decimal 标准金额与币种，比较的是预测已换算的标准值。正例漏答计 FN，答错或金额/单位冲突计 FP+FN。经核定负例分别计 TN 或 FP。错误的指标或口径无法填补原槽。输出的非 ok 观测按弃答处理。 |
| citation | 每个已回答且完成证据审查的正例，分别回读该槽全部肯定引文。报告支持数、已答已审分母、已审正例数、总正例数，以及事实已对时的条件忠实率。 |
| grounded | 事实与全部逻辑引文均通过时正例计 TP。任何一条坏引文导致已作答正例计 FP+FN。完全相同的重复声明不能增加 TP。独立映射确认源网格丢格时仍计入分母。 |
| rows | 输出全部预设槽、候选数量、两层状态和每条失败引文在该槽预测中的下标。未裁决槽标 unresolved，保留其作答数量；无映射决议的正例标 evidence_unreviewed，不进入联合层分母。域外输出单列，能定位到别的已审槽金格的域外错归按目标错槽每槽至多一次计联合 FP。事实层分数始终与引文内容和锚点无关。 |

评审先从原 PDF 独立裁定一个槽及其标准值、币种、印刷刻度、表名与列报基础，再按臂建立可接受的原格映射。因而参考标准名“营业成本”与该格印出的“减：营业成本”可以共存。引文仍须给出该格印出的科目、原数和完整列头，仅统一排版空白。该规则不全局删除“减”“合并”“母公司”或重述标记。多层头按已审顺序拼接；续页头按已审的具体表、行、列回读。直接表头可由同页推定，跨页须返回对应页。若返回了源路径，一并核对网格的物理来源路径。上面的证据指标只证明原值、科目、列头与逻辑格的对应关系；PDF 字形与表名、币种、刻度等语境由独立金标审核。表框、物理 cell 框和精细坐标另报，旧报告的物理覆盖率见原冻结结果。

## 从冻结产物运行

安装现有回放依赖，从仓库根目录运行。每个文件均使用新路径，目录需预先存在。保管人从独立登记本提供 case 和预测摘要。评分后重新计算的散列不能证明事前封存。

```bash
python -m bench.layered.run freeze method.json
python -m bench.layered.run emit --arm zen --doc-id 600600_2024 \
  --pdf "$PDF" --source "$CACHE" --method-lock method.json --output predictions.json
python -m bench.layered.run score --case case.json --case-sha256 "$SEALED_CASE_SHA256" \
  --predictions predictions.json --predictions-sha256 "$SEALED_PREDICTIONS_SHA256" \
  --method-lock method.json --output scored.json
```

emit 只接收原 PDF、源产物、方法锁与文档标识。current 臂的 source 为冻结的旧版分块 JSON，mineru、zen 和 zen_pdf 臂的 source 为绑定原 PDF 的 Standard 全本缓存。zen_pdf 对塌成整列长串的候选表额外读取原 PDF 字形位置，与生产财务管线一致，使用该臂自己的 PDF 行列映射核验引文。原来的 zen 和 mineru 臂继续只读取缓存网格。比较两种输入时分别标明臂名与取证来源。正式封存时，另行核对 current 源文件在旧版 baseline 清单中的 PDF 绑定，并将该绑定和原文件散列登记进 case。评测两个抽取版本时，在相应源码副本用同一发射适配器分别生成方法锁和预测，在同一评分副本加载两个独立的预测文件。连续运行多个文档时，每份均有独立输出和摘要。

case.json 顶层字段如下。路径相对 case 文件，refs 与 anchors 内联并随 case 整体封存。

| 字段 | 内容 |
| --- | --- |
| doc_id、pdf、pdf_sha256 | 报告标识、原 PDF 路径与原文件 SHA-256 |
| arm、source、source_sha256 | current、mineru、zen 或 zen_pdf，原产物路径与其 SHA-256 |
| grid_sha256 | zen_pdf 臂需要此项。独立映射使用的派生网格按 grid_digest 取指纹，评分时与预测绑定的网格和当次原页还原结果三方核对。 |
| emitter_sha256 | 预先允许的发射方法锁文件散列。评分方可以使用另一个冻结版本。 |
| scorer_sha256 | 本次确认性比较统一使用的评分方法锁文件散列。随 case 事前封存，另制方法锁无法在原 case 下得分。 |
| refs | 一份文档的完整金标列表，字段沿用 bench.protocol.read_refs。机器诊断只使用 bench.run 已完成逐框校验的有效 expected 状态。正式实验需在汇总前执行样本外协议的双评、完整性和独立性检查。 |
| anchors | 每条包含 slot、cell、header_cell、raw_subject、raw_value、header。slot 为报表、范围、指标、期间起止、基础六项。两个地址的格式均为 [物理页, 表 ID, 逻辑行, 逻辑列]，页从 1 开始，行列从 0 开始。多级表头使用有序 header_cells 地址数组。每个可接受位置一条映射；不可恢复的正例使用 {"slot":[…],"state":"unrecoverable"}。 |

score 重新读取 source 网格并验证映射及预测。独立登记的散列、原 PDF/缓存绑定、源文件与方法锁任何一项不符均中止。此入口自身无法证明标注员独立、样本外抽样、签名或预注册发生的时间；这些由独立保管人执行。正式比较在相同已裁决槽上合并各文档计数，并整簇配对推断。缺臂、未裁决或未审映射须在汇总前报告并中止确认性结论。
