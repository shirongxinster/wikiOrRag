# DecisionRAG 公积金数据治理

从两批长春公积金政策 HTML 生成同源的结构化知识和事项 Wiki。首轮重点核查离职提取与装修提取，其余事项提供证据入口。

* [事项 Wiki](knowledge/wiki/index.md)
* [质量报告](knowledge/quality.md)
* [治理记录](curation/公积金.json)

## 重跑构建

在本目录使用 Python 3.12 或更新版本。治理构建只使用标准库，查询依赖由 `uv` 按锁文件安装。

```powershell
uv run --locked python -B -X utf8 -m governance.build
uv run --locked python -B -X utf8 -m tests.smoke
uv run --locked python -B -X utf8 -m tests.test_decisionrag
```

首次归档或追加政策时，可用 `--source` 指定原研究项目的 `data` 目录。程序只读取其中 `gold_sources/公积金` 和 `gold_sources_batch2/公积金`，并复制文件到本项目的 `raw/`。构建既有归档无需输入外部路径。

在 `curation/公积金.json` 的 `wiki_evidence` 中，可按事项添加 Wiki 原文引用，使用和规则相同的条款定位条件。仅需留在来源层的标题、元数据等结构块可在 `wiki_source_only` 中按条款 ID 说明理由。`knowledge/coverage.json` 记录 Wiki 直接引用、来源层保留项和待确定归属的条款。

## 本地查询

查询和事项名称、别名及描述统一使用 jieba 精确模式切词，事项词项召回按共同词项排序。规则路搜索 `rules.json` 的规则正文，同一条规则命中至少两个词项时按事项 ID 汇总，每个事项取最佳规则。传入已知属性后计算结构化规则，返回候选事项、规则状态、待补属性和原文条款 ID。日期差按自然月及周年计算。

```powershell
uv run --locked python -B -X utf8 scripts/query_decisionrag.py "我离职半年了，能提取公积金吗？" --attributes '{"terminated":true,"elsewhere":false,"sealed_at":"2025-12-08","as_of":"2026-06-08","restricted":false,"local_unpaid":false}'
```

## 事项向量与混合查询

公积金事项的词项召回使用服务事项表 E 列的 `aliases`，治理 JSON 将这些别名保存在 `search_aliases`，原工作表、单元格和事项 ID 保存在 `search_sources`。向量索引继续使用治理名称、原有别名和政策描述。

向量索引以事项名称、别名及业务描述为输入。默认使用本机 Ollama 的 `qwen3-embedding:8b-2k`。索引保存在 `knowledge/item_vectors.json`，含模型摘要和事项内容指纹，事项文本或嵌入模型变化时需要重建。

```powershell
uv run --locked python -B -X utf8 -m decisionrag.vectors
uv run --locked python -B -X utf8 scripts/query_decisionrag.py "已经不在原公司上班了，账上的钱可以拿走吗？" --mode hybrid --limit 3
uv run --locked python -B -X utf8 -m tests.hybrid_smoke
```

命令行默认融合事项词项召回和规则词项召回。加 `--mode hybrid` 后加入余弦向量召回。倒数排名融合中，规则路权重为任一事项召回路的一半。混合查询返回各路排名、余弦分数、融合分数、政策规则和原文证据。`rule_rank` 为 null 表示该事项没有规则命中。混合模式的输出是候选排序，低相关分数的事项仍可能进入候选。

## 事项判定和规则决策

混合检索使用 Ollama 提供向量。Jev 的事项、政策意图和事实判定统一使用 OpenRouter Decisions API 的 `typesafe/jev-1.13`。在项目根目录的 `.env` 中填写 `OPENROUTER_API_KEY`，也可以通过同名环境变量提供。

默认问答路线使用三路召回及事项判定，筛出参考日有效的规则。Jev 逐条评分，有直接依据时保留若干高分规则。没有直接依据时保留少量召回排名靠前的适用规则，再由本机 Ollama 的生成模型结合题面、规则和原文作答。程序核验返回的引用编号。生成模型默认使用 `qwen3.5:9b-q4_K_M`，可通过环境变量 `DECISIONRAG_ANSWER_MODEL` 指定其他本机模型。

```powershell
uv run --locked python -B -X utf8 -m decisionrag.application "我离职半年了，能不能取公积金？"
uv run --locked python -B -X utf8 -m tests.grounded_smoke
uv run --locked python -B -X utf8 -m tests.decision_smoke
```

可以用 `--attributes` 补充已确认事实，或通过 `as_of` 指定历史及未来申请日期，默认使用北京时间当天。当前只从问句识别明确的离职陈述、标注了业务含义的日期、面积和吉林省房屋位置，其余属性由追问确认。

单轮和多轮命令均可通过 `--route rules` 使用原有规则执行路线，按事项流程计算资格和额度、返回结构化待补属性。默认路线直接在答复里追问必要事实。

事实说明和提取触发词在 `curation/公积金.json` 的属性定义中维护，并发布到 `knowledge/attributes.json`。`curation/问答判断.json` 保存各事项补充的事实属性。明确的日期、面积和业务类别由程序解析并校验。

## 多轮问答

离休退休可核查退休和账户封存状态，租房可核查首次申请或重新核定的条件，并计算公租房及商品房的政策额度。商品房可选择定额、缴存额或实际租金核定。正式通知与综合指南的定额差异随回答提示。

购房提取按房型追问申请日期和购房款口径。还贷提取根据贷款类别和办理方式核查期限、材料和对应的本息或现金金额。异地住房、阶段性首付款、商贷结清金额及存在适用口径差异的情形会提示人工核查。

~~~powershell
uv run --locked python -B -X utf8 -m decisionrag.dialogue "我离职半年了，能不能取公积金？" --as-of 2026-12-08
uv run --locked python -B -X utf8 -m tests.dialogue_smoke
uv run --locked python -B -X utf8 -m tests.expanded_items_smoke
uv run --locked python -B -X utf8 -m tests.housing_items_smoke
uv run --locked python -B -X utf8 -m tests.remaining_items_smoke
~~~

默认路线使用本事项的对话记录处理补充和更正。规则执行路线可按属性补答，包括分轮提供不完整日期。两条路线都支持使用「换个问题，我想问装修提取」发起新咨询，输入「退出」结束。对话信息保存在当前进程。

## 数据结构


| 产物                           | 用途                    |
| ---------------------------- | --------------------- |
| raw/                         | 按批次保存原始 HTML 与伴随元数据   |
| documents.json               | 政策元数据、原始文件路径和 SHA-256 |
| clauses.json                 | 条文、章节、表格和原文字符区间       |
| items.json                   | 分类、别名、关联事项及规则         |
| rules.json                   | 规则结论、逻辑、公式、依据与复核状态    |
| attributes.json              | 统一属性、单位与缺失值约定         |
| relations.json               | 事项分类、政策补充、调整、废止及例外    |
| coverage.json                | 文档引用计数和待治理条款 ID       |
| decisionrag/                 | 本地事项检索、结构化规则计算及原文证据返回 |
| scripts/query_decisionrag.py | 命令行查询入口               |

结构化条件中的 `elapsed_calendar` 表示按自然月或自然年周年比较。缺少日期时结果为未知。特殊日期的具体办理口径待核查。规则的生效时间和关联规则由消费方一起读取。装修公式表示政策核定上限。提取管理办法内的限制条款和待核查缺口保留在规则中。

条款 ID 由批次、文件、标题及正文产生。同一归档重跑得到相同结果，HTML 位置变化但正文和标题一致时仍可保留 ID。证据选择器必须唯一匹配，发生变动时构建会报出定位信息。新增文件后，在治理记录内核对受影响的事项和规则，添加或调整证据选择器，然后重新构建。
