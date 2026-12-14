# Jev 与决策模型在 RAG 中的公开实现

核查日期为 2026 年 12 月 13 日。以下数字来自项目作者或论文作者公开的结果。

| 来源 | 模型做什么决定 | 程序怎么用 | 指标 |
| --- | --- | --- | --- |
| TypeSafe CLERC 官方示例 | 对单个问题和段落判断是否能支持被隐去引文对应的具体法律命题 | 每段独立请求，读出连续 `noul`，在 BM25 前 30 内降序排 | 40 道引文定位题，正确段落位于首位 5% → 30%，前十 38% → 65% |
| Jev 英文第三方基准 | 同批候选做二元证据相关性评分 | 固定混合检索前 20，按连续分数排序 | XQuAD-EN nDCG@10 +0.82 个百分点，SciFact +7.62。与 NVIDIA cross-encoder 差距小 |
| Jev 土耳其语基准 | 同批候选做二元证据相关性评分 | 由肯定选项概率排序，相同分数沿用原始名次 | 1,044 题 XQuAD-TR，nDCG@5 94.314 → 98.151。反转候选后，18 道抽样题的前五集合都变了，首要证据名次变了 3 道 |
| DecisionRAG | 先判断去哪份文件找，接着评段落，最后可加一道相对排序选择题 | 保留有希望的文件，按原文阅读顺序给证据，合并向量候选，取五段作答 | 同一 Qwen3.5-27B，MTRAG 答复判对比例为向量加 Qwen3 重排 39.4%、DecisionRAG 44.1%、再合并向量候选 47.3% |
| RankRAG | 对问题、段落预测 True 或 False | 用 True 的概率重排，取前几条给同一模型作答 | PopQA 同模型推理消融 59.0% → 64.1%，Natural Questions 精确匹配 48.0% → 50.6% |
| CRAG | 对证据集合按分数判足够、不足、不确定 | 整理本地证据，或触发外部补检索，或兼用 | 同 LLaMA2-7B PopQA 50.5% → 54.9%，结果包含补检索和证据提炼 |
| Self-RAG | 模型学习是否要检索、段落是否相关、答案是否有依据 | 用反思标记决定检索及评价生成片段 | 同一 7B 训练模型推理消融，PopQA 固定检索第一段 41.8% → 完整推理 45.5% |
| RankZephyr | 读一组候选，直接输出候选 ID 排列 | 逐窗口重排 | TREC DL19，BM25 前 20 重排后的 nDCG@10 由 0.5058 到 0.6489。该指标衡量证据排序 |

## 可直接查看的原始资料

- [TypeSafe 官方法律引文重排 Cookbook](https://docs.typesafe.ai/cookbooks/rerank_typesafe)
- [英文 Jev 可复现基准](https://github.com/emretheus/jev-rag-benchmark) 和 [土耳其语基准](https://github.com/erendikmenn/jev-rag-benchmark)
- [jev-reranker 源码](https://github.com/hotchpotch/jev-reranker)提供单条评分、全候选放在一起逐条评分、两两比较三种办法。重排默认无最低分阈值，过滤另有阈值。
- [Aness Belbati 的 Jev 对照](https://github.com/anessbelbati/jev-rerank-bench)公布提示词、样本级数据和原始输出。主结果是八个英语数据集、1,617 个可评分问题。Jev 四档评分的 nDCG@10 按数据集等权为 0.692，Cohere Pro 为 0.691。按每个问题等权则是 0.738 与 0.756。同批逐段二元概率为 0.685 与 0.737。没有确立 Jev 相对专用重排器的普遍优势。
- [DecisionRAG 论文](https://arxiv.org/html/2610.35868v1)的表 3、7、8 分别展示作答、最后一步相对排序、导航和仅重排对照。ConditionalQA 在同候选的二元评分后增加多项选择，首位命中 71.9% → 76.5%。同模型用文档导航补充向量候选，相比仅给 Jev 向量前百，首位命中 65.7% → 73.4%。
- [RankRAG 论文](https://proceedings.neurips.cc/paper_files/paper/2024/file/db93ccb6cf392f352570dd5af0a223d3-Paper-Conference.pdf)、[CRAG 论文](https://arxiv.org/html/2401.15884v3)与[项目](https://github.com/HuskyInSalt/CRAG)、[Self-RAG 项目](https://github.com/AkariAsai/self-rag)、[RankZephyr 论文](https://arxiv.org/html/2312.02724)与[工具](https://github.com/castorini/rank_llm)。
- [Gao Dalie 专栏](https://gaodalie.substack.com/p/jev-rag-a-more-efficient-solution)和作者[公开源码](https://github.com/GaoDalie/JEV-RAG-A-More-Efficient-Solution-for-RAG-Systems-/blob/main/app.py)。源码的默认路径用 GPT-4.1 nano 为每段生成 0–4 档和置信度，依次排序，再过滤和截取。该源码无法复现 Jev 提升数字。
- [Qwen3-Reranker 开源权重与调用示例](https://github.com/QwenLM/Qwen3-Embedding)。可以作为同候选、同作答预算下的专用重排对照。
- [Instinct-Reranker 论文及开权重入口](https://arxiv.org/abs/2612.00868)。0.8B、2B、4B 模型独立判断每一段，返回肯定概率，作者分别评测重排、固定阈值过滤和是否触发回答。

## 本项目具体差在哪里

`decisionrag/jev.py` 读取 `choice`，上层在 `scripts/evaluate_traditional_jev.py` 映射为 2、1、0，同分沿用融合名次。目前测的是三档重排和基于档位的保护筛选。连续分数重排、真正的候选间比较、按文件或条款关系补证据均是不同的实验。应先探测现有 OpenRouter 接口在当前模型上能否实际返回所需分数，保留同批、同模型的验证记录。不同接口的输出字段及概率含义需要分别核实。

最小实验固定同一批前十、同一作答模型和提示词，比较融合原序、三档和连续分数重排。三组十段都保留，引用编号随排序重新映射。排序问题只问「这段有没有用户所问且适用的直接依据」，用日期、业务、对象和触发条件区分近似候选。把补充前提、例外和材料的覆盖作为额外指标。再按配对全对率、严重回退、每题调用成本判断是否扩大试验。若连续分数仍无明显增益，可单独评估证据不足时触发同文件或显式引用补检索，避免同时改变候选池和排序器后无法判断收益来源。
