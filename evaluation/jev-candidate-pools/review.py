from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.evaluate_jev_accuracy import Grade, api_key
from scripts.evaluate_jev_candidate_pools import judge
from scripts.evaluate_traditional_jev import save_progress
from summarize import Trial


def review_row(path: Path, output: Path, key: str) -> None:
    row: Trial = json.loads(path.read_bytes())
    initial: dict[str, Grade] = row["grades"]
    statuses: set[str] = {value["grade"] for value in initial.values()}
    if len(statuses) == 1 and "review" not in statuses:
        return
    for attempt in range(3):
        try:
            reviewed: dict[str, Grade] = judge(f"review-{path.stem}-{attempt + 1}", row, row["answers"], key)
            break
        except (ValueError, KeyError, OSError, RuntimeError) as error:
            print(path.stem, "复判待重试", attempt + 1, type(error).__name__, flush=True)
            if attempt == 2:
                raise RuntimeError(f"{path.stem} 未取得有效复判") from error
    save_progress(output / path.name, {"initial": initial, "reviewed": reviewed})
    print(path.stem, {route: grade["grade"] for route, grade in reviewed.items()}, flush=True)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args: argparse.Namespace = parser.parse_args()
    root: Path = args.directory
    output: Path = root / "review"
    output.mkdir(exist_ok=True)
    key: str = api_key(Path("C:/Users/user/deepseek.txt"))
    manifest: dict[str, list[str]] = json.loads((root / "manifest.json").read_bytes())
    paths: list[Path] = [root / f"{identifier}.json" for identifier in manifest["case_ids"]
                         if (root / f"{identifier}.json").exists() and not (output / f"{identifier}.json").exists()]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda path: review_row(path, output, key), paths))


if __name__ == "__main__":
    main()
