from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import cast

project_root: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from decisionrag.retrieval import query, query_hybrid
from decisionrag.vectors import OLLAMA_URL, load_index


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="查询本地公积金 DecisionRAG")
    parser.add_argument("question")
    parser.add_argument("--attributes", default="{}")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--mode", choices=("hybrid", "lexical"), default="lexical")
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    args: argparse.Namespace = parser.parse_args()
    attributes: dict[str, object] = cast(dict[str, object], json.loads(args.attributes))
    if not isinstance(attributes, dict) or args.limit < 1:
        raise ValueError("属性必须为 JSON 对象，候选条数必须为正整数")
    if args.mode == "hybrid":
        index = load_index(project_root, args.ollama_url)
        result = query_hybrid(project_root, args.question, attributes, args.limit, index, args.ollama_url)
    else:
        result = query(project_root, args.question, attributes, args.limit)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
