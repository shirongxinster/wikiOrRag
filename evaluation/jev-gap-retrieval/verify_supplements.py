from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import cast

from decisionrag.jev import _settings, openrouter_decisions
from scripts.evaluate_jev_gap_retrieval import Trace, context_for
from scripts.evaluate_traditional_jev import save_progress

MIN_SCORE: float = 0.80
CHECKS: dict[str, str] = {
    "applicable": ("只判断待核补充证据。正文是否明确属于用户所问的业务、办理阶段、对象、日期和情形，"
                   "或明确是适用的通用规则？相似业务、其他阶段、需要额外推测或正文未限定时判否。"),
    "adds_evidence": ("待核补充证据是否逐字能支持至少一个用户明确问到且前十段无法支持的要点？"
                      "只有通用介绍、列出邻近办理条件、重复或无法肯定时判否。"),
}


def check(path: Path, key: str, output: Path) -> None:
    trace: Trace = json.loads(path.read_bytes())
    if trace["selected"] is None:
        return
    context: dict[str, str] = context_for(trace["case"], trace["evidence"]["fusion"])
    context["待核补充证据"] = json.dumps(trace["evidence"]["gated"][-1], ensure_ascii=False)
    questions: dict[str, object] = {name: {"type": "noul", "instructions": prompt} for name, prompt in CHECKS.items()}
    started: float = perf_counter()
    response: dict[str, object] = openrouter_decisions(context, questions, key)
    elapsed: float = perf_counter() - started
    answers: dict[str, dict[str, object]] = cast(dict[str, dict[str, object]], response["answers"])
    values: dict[str, float] = {}
    for name in CHECKS:
        score: object = answers[name].get("noul")
        if answers[name].get("type") != "noul" or type(score) not in (float, int) or not 0 <= cast(float, score) <= 1:
            raise ValueError(f"{path.stem} 未返回有效核验分数")
        values[name] = float(cast(float, score))
    selected: str = "gated" if min(values.values()) >= MIN_SCORE else "fusion"
    save_progress(output / path.name, {"scores": values, "choice": selected, "decision_seconds": elapsed,
                                      "usage": response.get("usage") or {}})
    print(path.stem, values, selected, flush=True)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args: argparse.Namespace = parser.parse_args()
    directory: Path = args.directory
    output: Path = directory / "verification"
    output.mkdir(exist_ok=True)
    manifest: dict[str, list[str]] = json.loads((directory / "manifest.json").read_bytes())
    paths: list[Path] = [directory / f"{i}.json" for i in manifest["case_ids"]
                         if not (output / f"{i}.json").exists()]
    key: str = _settings()["OPENROUTER_API_KEY"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda path: check(path, key, output), paths))


if __name__ == "__main__":
    main()
