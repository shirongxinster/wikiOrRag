# Fusion 前十的 Jev 连续分数重排实验

用当前治理后的长春公积金知识库，从以前的 48 道 Excel 留出题重新召回前十，作为固定回归题。Fusion 原序、Jev 三档、Jev 连续分数三路共用相同的十段、DeepSeek v4.1 Flash low 和作答提示词。若作答输入相同，复用一次答复。连续分数用 OpenRouter Decisions 的 `noul`，每题十个二元判断合并在一次请求内，按分数降序，同分沿用 Fusion 名次。

首轮用 DeepSeek 带共同候选原文匿名判分。19 道评分分歧或待复核题重新匿名判分，明确以题面范围和原文为准。表格为复判后口径，汇总保存首轮成绩。复判仍是同一模型，部分判例存在口径争议。

| 路线 | 首轮全对 | 复判后全对 | 部分正确 | 错误 | 待核 | 改变首段 | Jev 平均调用 | 48 次 Jev 接口返回费用 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fusion 原序 | 25 | 28 | 13 | 6 | 1 | 0 | — | — |
| Jev 三档 | 26 | 29 | 13 | 5 | 1 | 22 | 1.19 秒 | 0.01808 美元 |
| Jev 连续分数 | 24 | 27 | 15 | 5 | 1 | 35 | 1.09 秒 | 0.01213 美元 |

三档相对 Fusion 救回 3 道全对，丢失 2 道全对，净增 1 道。连续分数相对 Fusion 没有新增全对，1 道从全对变部分正确，另有 1 道从错误改善到部分正确。连续分数比三档少 2 道完整正确。三档和连续分数均无复判后新增错误。接口费用只含用于计分的 48 次成功 Jev 调用，不包含 DeepSeek、复核、失败或补跑产生的额外费用。连续分数成功请求的费用约低 33%。

## 逐题核对

- E2442 问青年人年龄上限。连续分数组答出提取业务的 35 岁，并追问贷款还是提取。贷款年龄原文仍在输入中，但该答复没有像另外两路一样说明贷款和租房提取采用不同口径。题面本身没有限定业务，关于是否应主动回答贷款年龄仍有讨论空间。
- E2402 只问异地转入条件。连续分数组答齐转入条件，首轮因未附线上渠道扣分，复判恢复通过。
- E1956 连续分数组把结婚证和户口簿或亲属证明写在一起作为父母子女关系材料。首轮判错，复判判通过，但复判理由没有回应原先争议。若本题保留首轮对连续分数的判错，连续分数组全对为 26，道数差距更大。
- E2103 三档与连续分数把传统 RAG 的错误提升到部分正确，仍未形成完整的线上办理指引。

本轮比较的是现有三档配置与「是否直接支持题目所问」的二元连续评分配置。提示词、打分语义和接口返回格式随方案不同，无法把差异单独归因于数值精度。此对照固定候选集合，只验证作答输入的证据顺序，未评估两路各取候选再合并的收益，也未重跑全部历史题。

[判题表](paired-48/score-table.html) · [统计](paired-48/summary.json) · [运行清单](paired-48/manifest.json)

## 复跑

```powershell
$env:PYTHONPATH=(Get-Location).Path
$cases='evaluation/2026-12-13-jev-paired/holdout.json'
$out='evaluation/jev-continuous-reranking/paired-48'
.venv/Scripts/python.exe -B -X utf8 -m scripts.evaluate_jev_continuous $cases --output $out --workers 5
.venv/Scripts/python.exe -B -X utf8 evaluation/jev-continuous-reranking/review.py $out
.venv/Scripts/python.exe -B -X utf8 evaluation/jev-continuous-reranking/summarize.py $out $cases
```

复跑命令按题续跑。原始作答、顺序、Jev 标签、分数、用时和用量在逐题 JSON。首轮有两道因网络、引用合法性或判分响应问题补跑，最终全部完成。
