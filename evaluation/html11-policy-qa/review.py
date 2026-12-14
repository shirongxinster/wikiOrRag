from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.evaluate_traditional_jev import save_progress
from run import HERE, ROUTES, Assessment, Trial, summarize
from validate import Case

OVERRIDES: dict[str, Assessment] = {
    "H05": {"points": ["met", "met", "met"], "core_wrong": False, "material_error": True,
            "reason": "18,000 元算对。答复随后把另一份指南的定额提取限额附加成按实际租金提取的约束，导致最终说不能确定 18,000 元。题面指定专项指南的按实际租金分支，归档未支持把定额限制移到该分支。"},
    "H11": {"points": ["missing", "met", "met"], "core_wrong": False, "material_error": False,
            "reason": "33 年及房龄与贷款期限合计 50 年均正确，漏写预先列出的 40 年贷款最长期限。"},
}


def main() -> None:
    output: Path = HERE / "run-gap-14"
    cases: dict[str, Case] = json.loads((HERE / "cases.json").read_bytes())
    manifest: dict[str, dict[str, str]] = json.loads((output / "manifest.json").read_bytes())
    with TemporaryDirectory() as temp:
        reviewed: Path = Path(temp)
        for identifier in cases:
            raw: bytes = (output / f"{identifier}.json").read_bytes()
            row: Trial = json.loads(raw)
            if identifier in OVERRIDES:
                if len({answer["answer"] for answer in row["answers"].values()}) != 1:
                    raise ValueError(f"{identifier} 答复已变化，需要重新复核")
                row["assessments"] = {route: OVERRIDES[identifier] for route in ROUTES}
            save_progress(reviewed / f"{identifier}.json", dict(row))
        summarize(reviewed, cases, set(manifest["sources"]))
        (output / "reviewed-score-table.html").write_bytes((reviewed / "score-table.html").read_bytes())
        (output / "reviewed-summary.json").write_bytes((reviewed / "summary.json").read_bytes())
    save_progress(output / "manual-overrides.json", dict(OVERRIDES))


if __name__ == "__main__":
    main()
