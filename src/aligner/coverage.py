"""Mandarin syllable coverage and missing-syllable analysis."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .pinyin_utils import DEFAULT_SYLLABLES_PATH, SyllableTable


def analyze_coverage(
    candidates_index_path: Path,
    syllables_path: Path = DEFAULT_SYLLABLES_PATH,
    out_report_path: Path | None = None,
) -> dict[str, Any]:
    table = SyllableTable(syllables_path)
    idx_data = json.loads(candidates_index_path.read_text(encoding="utf-8"))
    candidates = idx_data.get("candidates", [])

    by_syllable: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_syllable[c["syllable"]].append(c)

    covered = []
    missing = []
    multi_candidate = []
    missing_by_initial: dict[str, list[str]] = defaultdict(list)

    for info in table.all_syllables():
        cands = by_syllable.get(info.syllable, [])
        if cands:
            covered.append(
                {
                    "syllable": info.syllable,
                    "count": len(cands),
                    "best_score": max(c["score"] for c in cands),
                }
            )
            if len(cands) >= 2:
                multi_candidate.append(info.syllable)
        else:
            missing.append(info.syllable)
            init_key = info.initial if info.initial else "<zero>"
            missing_by_initial[init_key].append(info.syllable)

    total = len(table)
    cov_count = len(covered)
    report = {
        "total_target_syllables": total,
        "covered_count": cov_count,
        "coverage_percent": round(cov_count / max(1, total) * 100.0, 2),
        "missing_count": len(missing),
        "multi_candidate_count": len(multi_candidate),
        "total_candidate_slices": len(candidates),
        "missing_syllables": missing,
        "missing_by_initial": dict(missing_by_initial),
        "covered_details": covered,
    }

    if out_report_path is not None:
        out_report_path.parent.mkdir(parents=True, exist_ok=True)
        out_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"Coverage: {cov_count}/{total} ({report['coverage_percent']}%) | "
        f"Multi-candidate (>=2): {len(multi_candidate)} | Missing: {len(missing)}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Mandarin syllable coverage from candidates_index.json.")
    parser.add_argument("--candidates", type=Path, required=True, help="Path to candidates_index.json.")
    parser.add_argument("--syllables", type=Path, default=DEFAULT_SYLLABLES_PATH, help="Path to zh_syllables.json.")
    parser.add_argument("--out", type=Path, default=Path("work/coverage_report.json"), help="Output report JSON path.")
    args = parser.parse_args()

    analyze_coverage(
        candidates_index_path=args.candidates,
        syllables_path=args.syllables,
        out_report_path=args.out,
    )


if __name__ == "__main__":
    main()
