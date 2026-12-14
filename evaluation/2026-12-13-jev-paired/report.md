# 长春公积金 RAG 与 Jev 同候选对照

2026 年 12 月 13 日冻结知识库和作答提示词。每题先用同一份 BM25 与向量融合的前 10 个候选，再对照直接作答、Jev 保护筛选、Jev 只重排、Jev 复核后择优。DeepSeek v4.1 Flash low 作答。DeepSeek 首轮匿名评分，评分分歧和待复核题共 19 道，再用共同候选原文和显式依赖复判。复判使用同一判分模型，因此个别政策争议仍可人工复核。

## 两批留出题合计

| 题集 | 传统 RAG | Jev 只重排 | 净变化 |
| --- | ---: | ---: | ---: |
| 第一批 | 23/48 | 24/48 | +1 |
| 第二批 | 25/64 | 27/64 | +2 |
| 合计 | 48/112（42.9%） | 51/112（45.5%） | +3（2.7 个百分点） |

完全答对的配对分歧为救回 5 道、丢失 2 道，双侧精确检验 p=0.453。按原文复判新增 1 道从部分正确降为错误（第二批 E2288）。这道题的归档候选支持普通贷款的婚姻证明，未直接写明 Excel 参考答案要求的多子女专门证明。另两道第二批提分题存在判分口径争议。E2356 将原文没有明列抚养费金额进一步答成确定「不影响」，且未覆盖参考答案的支付义务条件。E2331 的两份答复都答出了补正材料，复判对传统 RAG 额外提示的文件差异扣了分。若把这两道计为平局，完整正确净增只剩 1 道。

合计平均 DeepSeek 输入约 3,343 token，两路基本相同。Jev 只重排每题增加一次 Jev 判定。两路平均阶段用时约为 8.10 秒和 8.76 秒，由并发评测的每题阶段时长加权得到。实际 Jev 账单金额未知。当前只重排可通过评测入口选择。

第二批按固定种子抽取 64 道，同文去重时排除第一批题。E2351 连续发生空响应，补跑时同题两路与判分同步使用 10,000 输出 token 上限，两路均判错。 [第二批判题表](confirmation-score-table.html) · [抽样清单](confirmation-provenance.json) · [第二批统计](confirmation-summary.json)

## Excel 留出题

从同级研究项目《问答对.xlsx》公积金类中排除可核对的历史评测同文问句，再按固定种子抽 48 道。出题表、行号、随机种子、去重覆盖范围见 [抽样清单](holdout-provenance.json)。去重覆盖规范化同文问句，语义重复与此前未登记的使用记录仍可能存在。参考答案来自 Excel，有的口径需要与当前归档对读。

| 路线 | 首轮完全答对 | 原文复判后完全答对 | 救回 / 失去完全正确 | 新增被判错 | DeepSeek 平均输入 token | 单题阶段用时均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 传统 RAG | 21/48 | 23/48 | — | — | 3,350 | 8.21 秒 |
| Jev 保护筛选 | 19/48 | 23/48 | 3 / 3 | 2 | 2,497 | 7.86 秒 |
| Jev 只重排 | 21/48 | 24/48 | 3 / 2 | 0 | 3,352 | 7.14 秒 |
| Jev 复核后择优 | 22/48 | 22/48 | 0 / 1 | 0 | 6,051 | 14.76 秒 |

只重排的净变化是 1 题，即 2.08 个百分点。配对的 5 道分歧呈 3 胜 2 负，双侧精确检验 p=1.0。本轮观测到小幅提升，证据不足以确认稳定提准。并发实验用时为各路线 Jev 与作答阶段实测相加，排除了共同的索引、检索和判分。复核择优按生成两份不同输入的答复及 Jev 复核的顺序耗时计。服务返回了 DeepSeek token，Jev 的实际扣费仍缺账单数据。

[可点击判题表](holdout-score-table.html) · [首轮与复判统计](holdout-summary.json)

## 回退和收益的具体来源

| 题 | 观察 |
| --- | --- |
| E2237 提前结清与 12 个月间隔 | 管理办法第十三条的「同一套住房无需间隔」在保护筛选输入里仍是首条。作答模型把它错误地排除出现金提前结清情形，属于适用条件读错。 |
| E2146 非本市公积金贷款提前部分还款 | 保留路线答对了能多次申请，却把另一个提取口径的单次限额带进来，判分因误导额度而降为错误。 |
| E1921、E1956 亲属身份证明 | Jev 路线答复更准确地区分配偶的结婚证与父母、子女的户口簿或亲属关系材料。基础候选已包含同一条文。 |
| E2413 拆迁安置住房提取 | 只重排答复交代了《提取管理办法》的满足条件后一次性提取，以及指南按不动产权证首次登记计算的时限。 |
| E2334 组合贷款提交主体 | 只重排答复只交代了公积金贷款部分。Excel 参考答案描述了组合贷款整体材料转交银行，归档候选的直接描述主要涉及新建商品房公积金贷款，实务口径仍需核对。 |
| E2449 商贷还贷提取的征信报告 | Excel 仅答「必须」。归档答复允许满足数据共享与授权的情形。重排答复又加入另一段联网核验规则，复判认为适用限定交代不足。 |
| E2054 单位变更缴存比例、E2394 异地转入 | 各路线共用的候选缺少该业务的直接材料清单，提高排序能力无法提供库外原文。 |

历史 492 题记录中，传统 RAG 全对 467，Jev 全对 468。35 道历史分歧或共同错题在这次统一复跑中，传统 RAG、保护筛选、只重排分别全对 28、26、27 道。复核后择优在历史诊断题得 30 道，留出题得 22 道，说明以旧错题试出来的收益并未复现。 [历史错题复跑判题表](diagnostic-score-table.html)

## 复跑

在项目根目录运行。Ollama 使用归档模型 `qwen3-embedding:8b-2k`，凭据路径指向本机既有配置。

```powershell
$evaluationPath = 'evaluation/2026-12-13-jev-paired'
$env:PYTHONPATH = (Get-Location).Path
.venv/Scripts/python.exe -B -X utf8 -m scripts.evaluate_jev_accuracy "$evaluationPath/holdout.json" --output "$evaluationPath/holdout" --credential C:/Users/user/deepseek.txt --ollama-url http://127.0.0.1:11435 --routes baseline protected reranked --workers 4
.venv/Scripts/python.exe -B -X utf8 "$evaluationPath/check_answer_selection.py" "$evaluationPath/holdout" "$evaluationPath/holdout-answer-selection" --candidate reranked --url http://127.0.0.1:11435
.venv/Scripts/python.exe -B -X utf8 "$evaluationPath/review_disagreements.py" "$evaluationPath/holdout" "$evaluationPath/holdout-source-review" --credential C:/Users/user/deepseek.txt
.venv/Scripts/python.exe -B -X utf8 "$evaluationPath/render.py"
```

命令按题续跑。要重新实测，给评测、复核和择优指定新输出目录。评测运行时记录模型、题集与源码哈希。
