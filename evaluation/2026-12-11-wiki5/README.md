# 第五条路线复跑

在项目根目录运行以下命令。默认使用上一轮保存的 126 道题，以同一题号和参考日复跑。相同输出目录支持按题续跑，也可用 `--case W01` 重跑指定题的缺失结果。用 `--output` 指定新目录可发起独立实跑。

```powershell
uv run --locked python -B -X utf8 -m scripts.evaluate_wiki5
uv run --locked python -B -X utf8 -c "import runpy; from pathlib import Path; runpy.run_path('evaluation/2026-12-10-llmwiki-full/grade.py')['run'](Path('evaluation/2026-12-11-wiki5'))"
uv run --locked python -B -X utf8 -m scripts.compare_wiki5
```

- [BM25 索引](bm25.json) 和 [向量索引](vectors.json) 共用按条款切分的段落顺序。
- [实跑记录](live.json) 保存题面、两路前十、RRF 候选、Jev 评分、入模证据、答复和引用。
- [运行异常](runtime-errors.json) 记录需要重试的题号。
- [同集比较](report.md) 逐题展示两条路线的答案及判分。
