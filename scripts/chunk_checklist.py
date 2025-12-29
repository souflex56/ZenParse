#!/usr/bin/env python3
"""分块抽查 checklist（Step 2.1）。

从已生成的 chunk JSON 中抽样 3–5 份，输出页码连续性、section_path 覆盖、父子关联与粒度统计。
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# 确保仓库根目录在 sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# 兼容缺少 src.data_loader 的环境：只有在未手动传入文件时才需要它
try:  # pragma: no cover - 动态存在
    from src.data_loader import select_pdf_subset  # type: ignore  # noqa: E402
except Exception as exc:  # pragma: no cover
    select_pdf_subset = None  # type: ignore
    _import_error = exc


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _page_gaps(pages: List[int]) -> List[List[int]]:
    gaps: List[List[int]] = []
    if not pages:
        return gaps
    pages = sorted(set(pages))
    for i in range(1, len(pages)):
        if pages[i] - pages[i - 1] > 1:
            gaps.append([pages[i - 1] + 1, pages[i] - 1])
    return gaps


def analyze_chunk_file(path: Path) -> Dict[str, Any]:
    data = _load_json(path)
    parents = data.get("parents", [])
    children = data.get("children", [])
    overview = data.get("overview", {}) or {}
    overview_pages = (overview.get("counts") or {}).get("page_count") or 0

    # 页码与 section 覆盖
    pages = []
    section_non_empty = 0
    section_level_non_empty = 0
    for chunk in parents + children:
        meta = chunk.get("metadata") or {}
        pages.extend(meta.get("page_numbers") or ([chunk.get("page_number")] if chunk.get("page_number") else []))
        if meta.get("section_path"):
            section_non_empty += 1
        if meta.get("section_level") is not None:
            section_level_non_empty += 1
    gaps = _page_gaps([p for p in pages if p is not None])

    # 父子关联
    parent_ids = {p.get("chunk_id") for p in parents if p.get("chunk_id")}
    child_with_parent = sum(1 for c in children if c.get("parent_id") in parent_ids)
    orphan_children = len(children) - child_with_parent
    parents_with_children = sum(1 for p in parents if p.get("child_ids"))

    # 粒度（基于 metadata.char_count 或 content 长度）
    def chunk_len(c: Dict[str, Any]) -> int:
        meta = c.get("metadata") or {}
        return int(meta.get("char_count") or len(c.get("content") or ""))

    lengths = [chunk_len(c) for c in children]
    stats = {}
    if lengths:
        stats = {
            "min": min(lengths),
            "p50": int(statistics.median(lengths)),
            "p90": int(statistics.quantiles(lengths, n=10)[8]) if len(lengths) >= 2 else int(lengths[0]),
            "max": max(lengths),
        }

    page_cov_ratio = round(len(set(pages)) / overview_pages, 3) if overview_pages else None

    gap_preview = gaps[:10]
    if len(gap_preview) < len(gaps):
        gap_preview.append(f"...共{len(gaps)}段缺口")

    return {
        "file": path.name,
        "parents": len(parents),
        "children": len(children),
        "pages_covered": len(set(pages)),
        "pages_total": overview_pages,
        "page_cov_ratio": page_cov_ratio,
        "page_gaps": gap_preview,
        "section_path_coverage": f"{section_non_empty}/{len(parents)+len(children)}",
        "section_path_ratio": (section_non_empty / (len(parents) + len(children))) if parents or children else None,
        "section_level_filled": section_level_non_empty,
        "parents_with_children": parents_with_children,
        "orphan_children": orphan_children,
        "length_stats": stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="分块抽查 checklist (Step 2.1)")
    parser.add_argument("--stage", default="stage0", help="阶段名称，默认 stage0")
    parser.add_argument("--config", default="config/weak_supervision_config.yaml", help="主配置文件（未手动传入文件时使用）")
    parser.add_argument("--sample", type=int, default=5, help="抽查文件数，默认 5")
    parser.add_argument("--full", action="store_true", help="扫描所有 chunk 文件（生成问题清单时推荐开启）")
    parser.add_argument(
        "--problematic-output",
        type=str,
        default=None,
        help="可选：输出问题 PDF 清单 JSON 路径（如 data/output/quality/problematic_pdfs_stage1.json）",
    )
    parser.add_argument("--page-cov-threshold", type=float, default=0.98, help="页覆盖率阈值，低于则判问题")
    parser.add_argument("--section-path-threshold", type=float, default=0.8, help="section_path 填充率阈值，低于则判问题")
    parser.add_argument("--allow-orphan", type=int, default=0, help="允许的孤儿 child 上限，超过则判问题")
    parser.add_argument(
        "chunk_files",
        nargs="*",
        help="可选：直接指定要检查的 chunk JSON 路径（绕过 config/stage，支持多个）",
    )
    args = parser.parse_args()

    sample_files: List[Path] = []
    manual_mode = bool(args.chunk_files)

    # 手动传入路径时直接使用，不依赖配置或 select_pdf_subset
    if args.chunk_files:
        for p in args.chunk_files:
            path = Path(p)
            if path.exists():
                sample_files.append(path)
            else:
                print(f"[warn] 文件不存在，已跳过: {path}")
    else:
        if select_pdf_subset is None:
            print(
                "缺少 src.data_loader.select_pdf_subset，且未手动传入 chunk 文件路径；"
                "请补齐依赖或直接提供要检查的 JSON 路径。"
            )
            return

        config_path = Path(args.config)
        if not config_path.exists():
            print(f"配置文件不存在: {config_path}；请用 --config 指定，或直接传 chunk 文件路径。")
            return

        cfg = yaml.safe_load(config_path.read_text())
        try:
            chunk_dir = Path(cfg["data"]["chunk_output"])
            summary_path = cfg["data"]["summary"]
            pdf_dir = cfg["data"]["pdf_dir"]
            stage_config = cfg["stages"]
        except Exception as exc:  # pragma: no cover - 配置缺项时提示
            print(f"配置缺少 data.chunk_output/summary/pdf_dir/stages 等字段: {exc}")
            return

        subset = select_pdf_subset(
            stage=args.stage,
            summary_path=summary_path,
            pdf_dir=pdf_dir,
            stage_config=stage_config,
        )

        expected: List[Path] = []
        for rec in subset["records"]:
            stem = Path(rec["pdf_path"]).stem
            f = chunk_dir / f"{stem}_chunks.json"
            if f.exists():
                expected.append(f)

        if args.full:
            sample_files = expected
        else:
            sample_files = expected[: args.sample]

    if not sample_files:
        msg = "未找到可抽查的 chunk 文件"
        msg += "（检查传入路径是否存在）" if manual_mode else "，请先运行 01_batch_chunking.py"
        print(msg)
        return

    stage_label = args.stage if not manual_mode else "manual"
    print(f"[Stage: {stage_label}] 抽查 {len(sample_files)} 份 chunk：")
    problematic: List[Dict[str, Any]] = []
    for f in sample_files:
        report = analyze_chunk_file(f)

        # 判定是否问题文件
        reasons: List[str] = []
        if report["page_cov_ratio"] is not None and report["page_cov_ratio"] < args.page_cov_threshold:
            reasons.append(f"page_cov {report['page_cov_ratio']}")
        if report["section_path_ratio"] is not None and report["section_path_ratio"] < args.section_path_threshold:
            reasons.append(f"section_path_ratio {report['section_path_ratio']}")
        if report["orphan_children"] > args.allow_orphan:
            reasons.append(f"orphan_children {report['orphan_children']}")
        if reasons and args.problematic_output:
            problematic.append({"pdf_stem": Path(report["file"]).stem.replace("_chunks", ""), "reasons": reasons})

        print(f"- {report['file']}")
        print(f"  parents/children: {report['parents']} / {report['children']}")
        cov_ratio = f"{report['page_cov_ratio']*100:.1f}%" if report['page_cov_ratio'] is not None else "未知"
        print(f"  pages_covered: {report['pages_covered']}/{report['pages_total'] or '未知'} (覆盖率: {cov_ratio}), gaps: {report['page_gaps'] or '无'}")
        print(f"  section_path_coverage: {report['section_path_coverage']}, section_level_filled: {report['section_level_filled']}")
        print(f"  parents_with_children: {report['parents_with_children']}, orphan_children: {report['orphan_children']}")
        if report["length_stats"]:
            s = report['length_stats']
            print(f"  child length chars (min/p50/p90/max): {s['min']}/{s['p50']}/{s['p90']}/{s['max']}")
        if reasons:
            print(f"  [标记为问题文件] reasons: {reasons}")
        print("")

    # 写问题清单
    if args.problematic_output:
        out_path = Path(args.problematic_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "stage": args.stage,
            "thresholds": {
                "page_cov": args.page_cov_threshold,
                "section_path_ratio": args.section_path_threshold,
                "allow_orphan": args.allow_orphan,
            },
            "problematic": problematic,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[done] 写入问题清单: {out_path} (count={len(problematic)})")


if __name__ == "__main__":
    main()
