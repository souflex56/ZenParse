# 复现三组财报诊断

这批结果使用提交 `4c021fb1ae75634ffb75505b2e7a8e93c1c1b48a` 中的代码和配置。要重放当时的结果，请从仓库根目录创建独立工作树。开发集的五份 PDF 随仓库提供。首次运行外部面板时，脚本按已冻结的巨潮公告地址下载十份年报并逐一校验 SHA-256。已经存在的正确文件会直接复用。

```bash
git worktree add --detach ../ZenParse-replay-4c021fb 4c021fb1ae75634ffb75505b2e7a8e93c1c1b48a
cd ../ZenParse-replay-4c021fb
python3.12 -m venv .venv
.venv/bin/python -m pip install PyMuPDF==1.26.1 PyYAML==6.0.2 loguru==0.7.3
.venv/bin/python bench/results/replay.py
```

只查看开发集时可加 `--split dev`，外部主面板使用 `--split blind`，探索性补充面板使用 `--split blind_supplemental`。整个重放过程使用已保存的解析产物。各发行人得分、逐槽错误、会计勾稽统计或配对区间与记录结果不一致时，命令将以非零状态退出。耗时可随机器变化。

| 文件 | 用途 |
| --- | --- |
| [输入包](replay-inputs.tar.gz) | 15 份 MinerU Standard 全本缓存及对应的原 ZenParse 分块，另附两次解析的运行日志 |
| [算法锁](algorithm_lock.json) | 评测的源代码、旧版提交和配置的 SHA-256 |
| [开发数据锁](dev_execution_lock.json) · [外部主面板数据锁](blind_execution_lock.json) · [补充面板数据锁](blind_supplemental_execution_lock.json) | 绑定源 PDF 清单、参考面板、缓存和旧版输出 |
| [开发结果](dev_diagnostic.json) · [外部主面板结果](blind_diagnostic.json) · [补充结果](blind_supplemental_diagnostic.json) | 每个报告的严格命中、缺失、错误、耗时和核验依据 |

输入包为 13,329,522 字节，SHA-256 为 `84ba96bd2178fb78ab2c12f9a0d19a72fef9f12f6ea3b098ad27b3d424c8bd5f`。缓存合计 3,560 个物理页，来自五份开发年报和十份外部年报。重放会逐份检查缓存与旧版分块的文件散列。

重做模型推理、重新转录原始数字或引入双人标注时，参见[评测协议](../README.md)。重新生成的运行时间和旧版 runner 随机生成的块 ID 可能变化，需要为新实验建立独立的数据锁。
