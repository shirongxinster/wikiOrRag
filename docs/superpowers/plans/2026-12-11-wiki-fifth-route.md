# Wiki Fifth Route Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 使用新建的 `公积金政策Wiki` 建立全文和向量双路召回，经 RRF、Jev 筛选和 LLM 生成后，与既有 `knowledge/wiki` 的同一测试集结果进行对比。

**Architecture:** 评测脚本读取新 Wiki 的来源页，按条款锚点切成可追溯段落。BM25 和 qwen3 embedding 分别召回，RRF 取前 10 段，复用项目 Jev 的 direct/support/discard 评分和生成提示词。测试集沿用上一轮 126 题、130 轮，输出独立目录，不改动既有知识库和旧结果。

**Tech Stack:** Python 3.12、项目现有 jieba、Ollama embedding、OpenRouter Jev、Ollama Qwen 生成模型、JSON/Markdown 评测产物。

---

### Task 1: 固化测试范围和索引输入

**Files:**
- Create: `evaluation/2026-12-11-wiki5/run.py`
- Create: `evaluation/2026-12-11-wiki5/README.md`

- [ ] 复用上一轮测试集装载逻辑和模型配置。
- [ ] 为新 Wiki 页面建立可追溯段落输入，保留来源文件、条款 ID、章节和字符位置。
- [ ] 对新 Wiki 页面计算内容指纹，确保断点续跑时知识版本变化会被发现。

### Task 2: 实现第五条检索路线

**Files:**
- Modify: `evaluation/2026-12-11-wiki5/run.py`

- [ ] 对同一段落计算 jieba/BM25 分数和向量余弦分数。
- [ ] 使用项目现有 RRF 偏移和排序规则合并两路结果，保留前 10 段。
- [ ] 复用 Jev 段落评分，只把 direct/support 段落按等级排序后交给生成模型。
- [ ] 保存每题每轮的候选、两路排名、Jev 等级、最终证据、答复和引用。
- [ ] 允许中断后按题目续跑，并把运行异常单独写入 `runtime-errors.json`。

### Task 3: 运行同集对照

**Files:**
- Create: `evaluation/2026-12-11-wiki5/live.json`
- Create: `evaluation/2026-12-11-wiki5/vectors.json`
- Create: `evaluation/2026-12-11-wiki5/grades.json`
- Create: `evaluation/2026-12-11-wiki5/report.md`

- [ ] 使用 126 题、130 轮和与旧 Wiki 相同的 embedding、Jev、生成模型运行。
- [ ] 复用同一自动判分口径，核对回答、召回充分性、Jev 过滤充分性和引用支持度。
- [ ] 汇总新 Wiki 与旧 `knowledge/wiki` 的通过率、部分通过、失败、引用和召回差异。
- [ ] 对关键差异保留逐题证据，区分召回、Jev 筛选和生成阶段问题。

### Task 4: 验证和交付

**Files:**
- Modify: `evaluation/2026-12-11-wiki5/README.md`

- [ ] 校验 JSON、Python 和 Markdown 均为 UTF-8 无 BOM。
- [ ] 校验每个引用编号均落在该轮实际入模证据范围内。
- [ ] 运行项目治理冒烟检查，确认本次评测没有修改既有 `knowledge` 产物。
- [ ] 在报告中记录模型、索引段落数、测试集版本、异常数和未完成的人工复核项。
