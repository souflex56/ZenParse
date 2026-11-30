# 列级报表口径 v1 · 2026-11-30 已见面板回放

基线为 11 月 29 日合并提交 `6e5fabe24636381035e24de29f1e4e3a6c0a13f8`。用该提交的独立源码副本重跑三个面板，三个 `scored_outcomes` 均与 [冻结版](summary.md) 逐项相等。下表另记在该提交上应用列级口径补丁后的结果。三个面板均在 Python 3.12.2、PyMuPDF 1.26.1 上完成全部三臂。旧 ZenParse 分块臂与 MinerU 字面读取臂的计分结果均与冻结版一致。

| 面板 | 可评分正例 / 预设槽位 | 原财务层 TP / FP / FN | 新财务层 TP / FP / FN | 严格 F1（原 → 新） | 数值正确（原 → 新） |
|---|---:|---:|---:|---:|---:|
| 开发 | 200 / 200 | 190 / 0 / 10 | 190 / 0 / 10 | 0.9744 → 0.9744 | 190 → 190 |
| 外部主诊断 | 148 / 400 | 148 / 0 / 0 | 148 / 0 / 0 | 1.0000 → 1.0000 | 148 → 148 |
| 外部补充诊断 | 148 / 400 | 78 / 7 / 70 | 82 / 42 / 66 | 0.6695 → 0.6029 | 85 → 124 |

**青岛啤酒。** 补充面板的 35 个可评分槽位均为合并口径，分布在第 85、86、87、88 页，各有 10、8、11、6 项；另有 5 个预设槽位缺少参考。35 项从全部弃答变为全部返回，均在参考指定的报表、口径、期间和列报基础下与参考数值、单位、页码相符。用返回的逻辑行列地址向原 MinerU 网格回读，35 个数值字符串、原始科目和原始列头均匹配。第 85 页货币资金的四个数值包含母公司两期，由独立于评分器的回归断言覆盖。

**严格证据。** 青啤 35 项仍为 0 个严格命中，新增 35 个 FP，对应 35 个 FN。每个实际列头都比参考的 `header_cell` 多出“合并”，如“2024年12月31日合并”对“2024 年 12 月 31 日”。另有 6 项的原始科目与参考存在字面差异（股东权益、归母股东权益、减：营业成本各两期）。冻结评分器将已作答而未通过证据判定的正例各计一次 FP 和 FN。海康威视第 158 页“合并资产负债表 - 续”的流动负债合计、负债合计、权益合计及归母权益合计本年末余额新增 4 个严格命中。补充面板严格 F1 因而下降。

上述统计来自原机器候选和逐框校验。开发、主诊断、补充诊断各有 5、6、8 家发行人具备可评分槽位，两个外部面板复用了相同的十份年报。此次修复已使用青啤错误报告，结果仅衡量已见样本。母公司口径只做回归断言。人工双评和样本外测试均待独立开展。

## 回归验证

在本地工作树执行 `python -m pytest -q`，合并基线为 99 项通过，应用补丁后为 115 项通过。真实数据测试从仓库的 `replay-inputs.tar.gz` 读取青啤全本 MinerU 缓存，在第 85–88 页各取一个科目，核对四列共 16 个格的原始值、口径、期间、单位和源地址。同一测试在合并基线上四个科目均返回 `not_found`。另以原 PDF 和缓存调用 `ZenPipeline.process_report`，第 85 页四个货币资金事实均可通过 `MetricsAccessor` 查询，并可在父块、子块中查到对应事实 ID。

## 重放此补丁

在已应用本补丁的仓库根目录，用 Bash 和 [原回放环境](REPLAY.md) 执行。下列命令为本次代码生成独立算法锁、执行锁及完整逐槽结果。每轮新建临时目录，原冻结文件可用于对照。

```bash
set -e
run_dir=$(mktemp -d)
tar -xzf bench/results/replay-inputs.tar.gz -C "$run_dir"
python -m bench.fetch_blind
python -m bench.freeze "$run_dir/algorithm.json"
for panel in dev blind blind_supplemental; do
  cohort=${panel%_supplemental}
  manifest="bench/manifests/$cohort.json"
  labels="bench/manifests/${cohort}_candidates.jsonl"
  if [[ $panel == blind_supplemental ]]; then labels=bench/supplemental/blind_panel.jsonl; fi
  opts=(--cache-dir "$run_dir/cache" --snapshots "bench/results/${cohort}_baseline.json"
        --algorithm-lock "$run_dir/algorithm.json")
  if [[ $cohort == blind ]]; then opts+=(--dev-manifest bench/manifests/dev.json); fi
  python -m bench.protocol "$manifest" "$labels" "$run_dir/$panel.lock.json" --diagnostic "${opts[@]}"
  python -m bench.run "$manifest" "$labels" "$run_dir/$panel.lock.json" "$run_dir/$panel.json" \
    --legacy-dir "$run_dir/legacy" "${opts[@]}"
done
```

## 本次版本指纹

- 财务抽取源码 SHA-256 为 `82dcb85fc58dffb86c9195b4b74b86b885c7c130b00cb27df0b8b1668c715f90`。
- 评分器 SHA-256 为 `7cb8511d654246aa032bafd7dc7f728b848bb318b9312b2c207d5496a4b83327`。
- 算法锁 SHA-256 为 `3cb115f8fa2aaade53ccddfe167dcdd738e2786803bf9d8d3ce714051be4a8b7`。

| 面板 | 执行锁 SHA-256 | 完整计分结果 SHA-256 |
|---|---|---|
| dev | `f2659f5d7d77f0d87f64e23bb823f6e62508f41767859f7550553ef724e932ea` | `b0d399f62fe72d91a4536075c79a13aa2e924a8725f05d343bc9b30d7ea6b424` |
| blind | `d25f48b6824976a732b77784aca09e52252aaa51d7cab5437f1da22762c0ba50` | `4d9ad6559adf613dd9d621c1afa0fb69c3130cd728af88eea638cd974aa7e4f3` |
| blind_supplemental | `165e93b20cc3d62080db68d02c579d3c3bff27afe9f37bf87be14c855e91c949` | `6ea6e45bc45bc1bcf25c8ca1d2b7dc79f42bb7cb41b843ff6d6f1fbf69dd929d` |

结果摘要取自 `bench.results.replay.scored_outcomes`，含三臂各发行人计分、逐项错误及核验统计。哈希以 `json.dumps(outcomes, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")` 计算，耗时和运行路径不参与计分。
