from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

from scripts.evaluate_final_answers import Answer
from scripts.evaluate_jev_accuracy import Grade, Reply, api_key, request_model
from scripts.evaluate_traditional_jev import save_progress
from summarize import ROUTES, Trial

RULES: str = (
    "独立复核政策问答。候选政策原文优先，参考答案仅用于定位题目意图。"
    "范围按题面判断。未问的办理渠道、条件、例外、材料或时间不能仅因未提及而扣分。"
    "但题面明确涉及的条件必须覆盖，附加会导致错误办理的结论须扣分。"
    "归档不足且参考答案不能用归档复核时，标为 review 并说明，不能因拒绝编造而判为错误。"
    "评价内容等价的答案应一致。pass 为完整正确，partial 为核心正确但有实质遗漏，"
    "fail 为核心错误或增加会误导办理的条件。只返回以匿名编号为键的 JSON，值为 grade 和 reason。"
)


def review(path: Path, output: Path, key: str) -> None:
    row: Trial = json.loads(path.read_bytes())
    first: dict[str, Grade] = row["grades"]
    seen: set[str] = {item["grade"] for item in first.values()}
    if len(seen) == 1 and "review" not in seen:
        return
    order: list[str] = list(ROUTES)
    Random("review-" + path.stem).shuffle(order)
    labels: dict[str, str] = {}
    unique: dict[str, str] = {}
    for route in order:
        answer: Answer = row["answers"][route]
        content: str = answer["answer"]
        label: str = next((existing for existing, text in unique.items() if text == content), str(len(unique) + 1))
        unique[label] = content
        labels[route] = label
    case: dict[str, object] = {"题面": row["case"]["question"], "参考日": row["case"]["as_of"],
        "参考答案": row["case"]["gold"], "原文候选": row["evidence"]["fusion"], "匿名回答": unique}
    reply: Reply = request_model([{"role": "system", "content": RULES},
        {"role": "user", "content": json.dumps(case, ensure_ascii=False)}], key, 11000)
    grades: dict[str, Grade] = json.loads(reply["content"])
    if grades.keys() != unique.keys() or any(item["grade"] not in {"pass", "partial", "fail", "review"}
                                             or not item["reason"].strip() for item in grades.values()):
        raise ValueError(f"{path.stem} 复核返回无效")
    final: dict[str, Grade] = {route: grades[label] for route, label in labels.items()}
    save_progress(output, {"initial": first, "reviewed": final})
    print(path.stem, {route: item["grade"] for route, item in final.items()}, flush=True)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args: argparse.Namespace = parser.parse_args()
    output: Path = args.source / "review"
    output.mkdir(exist_ok=True)
    paths: list[Path] = sorted(p for p in args.source.glob("E*.json") if not (output / p.name).exists())
    key: str = api_key(Path("C:/Users/user/deepseek.txt"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda path: review(path, output / path.name, key), paths))


if __name__ == "__main__":
    main()
