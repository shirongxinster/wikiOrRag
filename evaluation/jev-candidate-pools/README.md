# Fusion 与双路交替候选的同预算对照

使用当前长春公积金知识库。其中 32 题使用固定种子 2026121303 从原有 64 道 Excel 留出题抽样，是候选策略回归对照。另在原 492 道历史题核对标注条款召回，并把三道 Fusion 前十未出现标注条款的题实跑作答。

- Fusion 直接作答使用现有 RRF 前十。
- Fusion 加 Jev 使用 RRF 前二十，Jev 连续分数排序后取十。
- 双路交替加 Jev 使用 BM25 正分排名与向量排名，按相同名次先词项后向量交替并去重，取满二十，Jev 连续分数排序后取十。

两种 Jev 按相同的条款 ID 和偏移顺序接收候选，评分相同也用这个顺序处理。每题两种 Jev 路线各发一次批量请求。三路共用 DeepSeek v4.1 Flash low 和同一作答提示词。匿名判分给评审两组候选的并集，不暴露各路线名称。15 道分歧或待核题再次换匿名顺序复判。原始盲评和复判均保存。

## 历史 492 题标注条款

Fusion 前十命中 489 道，Fusion 前二十与双路交替前二十各命中 491 道，补回相同的两道。这里统计每题单个标注条款。多个段落能支持同一结论时，标注命中和答对可以不同。

| 题 | 标注条款在 Fusion 前二十 / 双路交替前二十的位置 | 经过 Jev 后 | 三路作答 |
| --- | ---: | --- | --- |
| cases-03-0011 未提足能否补提 | 12 / 1 | 两路都排到第 1，并引用 | 全对 / 全对 / 全对，Fusion 前十通过其他原文也答对 |
| cases-05-0047 首次商贷提取业务材料 | 11 / 18 | 排到第 3 / 第 2，两路都引用 | 部分正确 / 全对 / 全对 |
| cases-10-0020 实施细则公布日 | 未命中 / 未命中 | 其余片段的文件元数据能支持作答 | 全对 / 全对 / 全对 |

[492 题召回名次](recall-492.json) · [3 道定向题彩色表](coverage-3/score-table.html)

## 32 道 Excel 题作答

| 路线 | 首轮全对 | 复判后全对 | 部分正确 | 错误 | 待核 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fusion 前十 | 13 | 17 | 4 | 6 | 5 |
| Fusion 前二十 + Jev 选十 | 16 | 16 | 7 | 4 | 5 |
| 双路交替去重二十 + Jev 选十 | 16 | 15 | 5 | 5 | 7 |

复判后相对 Fusion 直接作答，Fusion 扩到二十加 Jev 救回 3 道、失去 4 道全对。双路交替加 Jev 救回 2 道、失去 4 道全对。对照两种前二十，双路交替平均引入 4.47 个 Fusion 前二十之外的片段，28 道最终入选的十段发生变化，3 道答复实际引用了 Fusion 前二十以外的段落。三道中两道依旧全对，一道从全对降为错误。双路交替唯一比 Fusion 前二十加 Jev 多答对的一题 E2391，两路使用了相同的柜台材料依据，直接使用 Fusion 前十也答对。

- E2184 问补正或核实的办理时限，两种前二十加 Jev 都找回一般办理时限条款，排第一并引用，传统 Fusion 前十未包含该条。
- E2356 问新申请多子女公积金贷款，双路交替引入并引用了另一段已有贷款变更借款人材料的规定，把两种情形混在一起。正确业务的多子女政策仍在作答证据中。
- E2114 的评分理由对是否覆盖“其他法定关系证明”的要求存在分歧，不能把一道分数差当作普遍优势。首轮两种 Jev 同为 16 道全对。

两路 Jev 费用分别约为 0.01532 与 0.01504 美元，平均 Jev 请求时长分别约 0.80 与 0.78 秒。费用为用于计分的 32 次成功请求的接口用量，排除 DeepSeek、检索与重试开销。

[彩色判题表](paired-32/score-table.html) · [首轮与复判统计](paired-32/summary.json)

## 复跑

```powershell
$env:PYTHONPATH=(Get-Location).Path
$experiment='evaluation/jev-candidate-pools'
.venv/Scripts/python.exe -B -X utf8 -m scripts.evaluate_jev_candidate_pools "$experiment/cases.json" --output "$experiment/paired-32" --workers 5
.venv/Scripts/python.exe -B -X utf8 "$experiment/review.py" "$experiment/paired-32"
.venv/Scripts/python.exe -B -X utf8 "$experiment/summarize.py" "$experiment/paired-32"
.venv/Scripts/python.exe -B -X utf8 "$experiment/audit_recall.py"
```

按题保存候选、连续分数、作答、引用、匿名判分和 Jev 用量。首次有两题因上游响应异常补跑，最终 32 道全部完成。实验使用既有历史题，适用于本库现有题型的诊断，未验证生产问题分布。
