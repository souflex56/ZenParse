# FinanceParse-Bench

本面板评估 A 股合并资产负债表、利润表、现金流量表中 20 个科目的本期及比较期金额。每份年报预设 40 个槽位。开发集为仓库已有的五家公司，外部面板为十家不同发行人的 2024 年年报。外部 PDF 的官方链接、物理文件 SHA-256 和本地位置见 `manifests/blind.json`。每份报告单独给分，配对差值按发行人整簇抽样。

## 参考答案与复核

开发候选有 200 条，保留原文金额、当前列和比较列、表头及金额单位的来源页；可定位时另存印刷数字的字形框，坐标系为 PDF 点、左上为原点。候选生成器仅使用 Poppler 读取源 PDF。第二步用 PyMuPDF 裁取每个字形框检查原文数字。两种读取方法都来自 PDF 文本层，仍需独立检查字形、期间、单位和报表范围。诊断仅对第二引擎按原框能逐字回读金额的机器候选计分。未成功转录的槽位保持 `unresolved`。外部面板在冻结转录脚本和发行人清单后一次性生成，不据此调整抽取器。

```bash
python -m bench.fetch_blind
python -m bench.candidates bench/manifests/dev.json /tmp/dev-candidates.jsonl
python -m bench.check_boxes bench/manifests/dev.json /tmp/dev-candidates.jsonl
python -m bench.candidates bench/manifests/blind.json /tmp/blind-candidates.jsonl --source-freeze bench/manifests/blind_transcription_freeze.json
```

正式评测由两人独立对照 PDF 填写 `{"reviewer":"姓名或稳定ID","annotations":[...]}`，每条标注使用候选行的字段。两人分别从原页核定，避免互相查看标注或把候选批量标为正确。检查表名与单位、合并范围、期间起止、原值和证据原页。对明确空白或不适用的单元格填写 `expected="absent"` 并保留证据；输出了数值会计为假阳性。报告未解析或暂未核实的槽位保留为未解决。单元格为真实零时填写 `expected="present"` 与 `value="0"`。两个文件的分歧由第三人核实，保留三份原始标注以便重放。

```bash
python -m bench.review first.json second.json reviewed.jsonl --resolution adjudication.json
```

## 冻结与运行

三臂共用同一问题面板。A 将原仓库的表格父块交给固定通用读取器，B 对 MinerU Middle JSON 使用同一读取器，C 在 B 的同一缓存上运行 ZenParse 财务理解。读取器获得公开科目列表，使用明确表名、单位和列年份以及字面科目匹配；会计别名、跨页语义与核验由 C 实现。A 默认在临时目录从 Git 对象 `f7c4b34c93247b549460a7b755a17810fa64abd1` 加载旧管线。若旧版 runner 已独立跑完，可登记其输出及日志以节省时间。绑定清单中的文件名相对原 runner 输出目录，重放时通过 --legacy-dir 指定。

```bash
python -m bench.bind_baseline bench/manifests/dev.json /path/to/f7c4b34-checkout /tmp/dev-baseline.json --run-log /path/to/f7c4b34-checkout/run.log
```

MinerU 全本缓存由项目的 `mineru` 财报后端产生。传入同一缓存目录，文件名含源 PDF SHA、MinerU 版本和档位。评测验证源文件 SHA、缓存文件 SHA、Middle JSON 内容指纹、全本标志、版本和档位。保存的报告记录实际后端、模型版本与冷解析耗时（缓存提供时）、重放耗时、各臂后处理耗时。计费金额需要独立账单记录，因此本地运行保留 null。

开发诊断可使用机器候选和历史快照。正式评测使用双人已复核面板及固定提交新生成的 A。以下指令在仓库根目录运行，已安装项目运行环境、Git 和 Poppler。

```bash
python -m bench.protocol bench/manifests/dev.json bench/manifests/dev_candidates.jsonl /tmp/dev.lock.json --diagnostic --cache-dir /path/to/mineru-cache --snapshots bench/manifests/dev_snapshots.json
python -m bench.run bench/manifests/dev.json bench/manifests/dev_candidates.jsonl /tmp/dev.lock.json /tmp/dev-results.json --cache-dir /path/to/mineru-cache --snapshots bench/manifests/dev_snapshots.json
python -m bench.freeze /tmp/algorithm.lock.json
python -m bench.protocol bench/manifests/blind.json reviewed.jsonl /tmp/blind.lock.json --algorithm-lock /tmp/algorithm.lock.json --dev-manifest bench/manifests/dev.json --cache-dir /path/to/mineru-cache --snapshots /tmp/blind-baseline.json
python -m bench.run bench/manifests/blind.json reviewed.jsonl /tmp/blind.lock.json /tmp/blind-results.json --algorithm-lock /tmp/algorithm.lock.json --dev-manifest bench/manifests/dev.json --cache-dir /path/to/mineru-cache --snapshots /tmp/blind-baseline.json --legacy-dir /path/to/f7c4b34-checkout/output
```

先冻结开发配置、源代码与指标，再由持出集维护者运行外部面板。封存锁含输入清单、标注、旧版输出清单、所有源代码与输入缓存指纹。已存在且不相同的锁不会被覆盖。需要复现实验时保存锁、输入、权重修订及运行环境。缺失后端的诊断保留独立状态并返回退出码 2。正式运行要求全部面板、真实复核和完整的三臂。任何 `--diagnostic` 结果均不可作为正式发布证据。

## 结果口径

- **底层可恢复率**统计源页能匹配行标签及原始数字的正例比例，衡量当前表格结构是否保留该行的数值。正常返回也需要明确的报表范围、单位和期间。
- **严格命中**需要报表类别、范围、期间起止、披露口径、标准化值、单位一致，且证据指向正确 PDF 页和可解引用的表、行、列。评分器从底层网格核对实际行名、列头与原值。只匹配了金额或页码会在诊断中单列。
- **错误与弃答**按预定义槽位计算。错误答案同时产生 FP 和 FN。彼此冲突的金额或单位不能靠任选其一得分。可识别的错范围或错期间声明落在面板外时也计 FP；额外未标注的合法科目不纳入面板。无输出计 FN；未完成的参考标注单独计数并禁止正式评分。独立列出负例上的误报率。
- **物理坐标**单独报告提供真实 cell 框的覆盖率，以及该框是否包含参考金额字形的中心。表级 bbox 单列为逻辑定位，不计为物理单元格命中。完整表格 TEDS、扫描图像 OCR、页间所有合并表头不在本面板的结论范围。
- **核验与成本**统计各勾稽规则的通过、矛盾和不适用情况。无适用规则不能算通过。跨发行人配对 bootstrap 给出 C 与 B 严格 F1 差的 95% 区间。统计单位是发行人，同一公司所有行共同重采样；缺臂或不完整的正式实验不会给出该比较。

## 本次冻结面板

首轮外部面板有 400 个预设槽位。Poppler 转录给出 168 个候选，PyMuPDF 从实际字形框逐字回读通过 152 个。另有 4 个回读通过的金额引用了晚于金额页的表头，因而排除。本次诊断可评分 148 个槽位，覆盖 6 家，另 252 个槽位待复核。每家单列可评分数、未解决数和来源页问题，配对区间只使用存在可评分槽位的发行人。

独立补查另外 148 个槽位，根据原 PDF 单独登记合并主表页段、多列合并/母公司口径、单位以及相对列头，并用第二个文本引擎核对金额字形框。追加文件存于 `supplemental/blind_additional.jsonl`，这批数据作为后续双人复核材料。保留原始首轮面板与分母可供复现。两批共 296 个候选槽位，另有 104 个待判读；所有 400 个均待独立人工签核。补查可用以下命令从同批原始 PDF 重建。

```bash
python -m bench.supplemental.transcribe bench/manifests/blind.json bench/manifests/blind_candidates.jsonl /tmp/blind-additional.jsonl
```

本次冻结由 `python -m bench.freeze bench/results/algorithm_lock.json` 生成，正式冻结、诊断锁定和重放时，向 `bench.protocol` 与 `bench.run` 同时传入 `--algorithm-lock bench/results/algorithm_lock.json`。源码锁只排除与实验无依赖关系的多公告查询模块 `zenparse/filings.py`，评测使用的解析器、财务抽取与核验、基线读取器、评分器、配置及依赖清单都参与散列。每个面板的缓存、标注和基线绑定指纹单独保存在执行锁里。附加转录未进入首轮评测。

补充候选的单独探索性诊断使用 `supplemental/blind_panel.jsonl`。该面板在读取外部系统成绩前预登记，共保留 400 个槽位，只启用与主诊断无交集的 148 个新候选。生成过程用 `python -m bench.supplemental.make_panel` 重新核对两个面板不相交，记录源 PDF 清单、候选和规则哈希至 `supplemental/panel_lock.json`。补充成绩使用原先锁定的同一套读取器、评分器和三组运行结果，文件名包含 `blind_supplemental`，单独报告分母及发行人覆盖。这里的两次“148”来自不同原文格，均为机器参考。

首份源码锁归档于 `results/algorithm_lock_v0.json`。正式供本次各诊断重放的 `results/algorithm_lock.json` 只更新了类型声明文件的指纹，移除重复的同名字段声明；两份锁均早于外部诊断。
