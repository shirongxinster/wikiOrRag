## Wiki 页面生成流程

你记得的 LLM 参与，对应的是上游的**政策归集**。首轮治理记录写的是「在会话中按原文归集事项」，然后由 Python 用这份治理结果生成 Wiki。我前面说「生成 Wiki 没调用 LLM」，指的是**重建 Markdown 文件的脚本**。现有记录能定位到治理会话这一步，但无法确认当时用了哪个模型、哪段提示词。 [首轮治理记录 (line 3)](K:/works/028.数产尖刀班/others/decisionRag20261208/01.数据治理.md:3) · [治理质量报告 (line 46)](K:/works/028.数产尖刀班/others/decisionRag20261208/knowledge/quality.md:46)

````
```mermaid
flowchart TD
    HTML["11 篇政策 HTML"]

    subgraph PREP["准备 Wiki 的内容"]
        HTML --> PARSE["Python 解析正文和表格"]
        PARSE --> SOURCE["政策文件信息与原文条款<br/>同时发布为 documents.json 和 clauses.json"]

        HTML --> CURATION["codex对照原文<br/>归集事项、撰写规则、指定原文依据"]
        CURATION --> CONFIG["curation/公积金.json<br/>保存事项、规则及条款引用"]
    end

    subgraph BUILD["Python 生成 Wiki 文件"]
        SOURCE --> RESOLVE["按配置定位条款<br/>校验每条引用能否唯一匹配"]
        CONFIG --> RESOLVE
        RESOLVE --> ITEM["按事项汇集规则、属性和政策关系"]
        ITEM --> PAGE["用固定模板写 Markdown<br/>规则说明取 result，政策原文取引用的条款正文"]
        PAGE --> WIKI["knowledge/wiki/ 下的事项页与目录<br/>例如 purchase.md 和 index.md"]
    end
```
````

以「解困房」为例，左边的解析步骤已经抽出了这段原文。右边的治理配置只引用了「廉价房」，所以 Python 按模板生成购房 Wiki 时，只带入了廉价房那段。**决定哪段原文进哪一页的是配置里的引用，负责排版和写文件的是 Python。** [保障房规则配置 (line 3200)](K:/works/028.数产尖刀班/others/decisionRag20261208/curation/公积金.json:3200) · [Wiki 页面构建代码 (line 143)](K:/works/028.数产尖刀班/others/decisionRag20261208/governance/curate.py:143)

```
既然公积金.json中很多条款没有引用，那么就是LLM的阶段产生的问题了是吧
```

**对。像「解困房」这种应当收录的政策细节，缺口产生在 Codex（LLM）参与编写治理配置的阶段。** Python 已经把解困房条款抽进 `clauses.json`，但 `curation/公积金.json` 的保障房规则只引用了廉价房。Wiki 构建器按已有引用写页面，因此没有带入解困房条款。 [解困房条款 (line 15558)](K:/works/028.数产尖刀班/others/decisionRag20261208/knowledge/clauses.json:15558) · [保障房规则配置 (line 3200)](K:/works/028.数产尖刀班/others/decisionRag20261208/curation/公积金.json:3200)

**能定位到治理阶段，具体原因还需要区分。** 现有记录无法确认当时是治理范围没有要求逐条覆盖，还是 Codex 在整理同组条款时漏挂了其中一条。构建器会校验**已填写的引用**能否找到原文，但「应该引用却没填」只会出现在覆盖报告里，构建仍然通过。报告里的 78 个未引用结构块也包含导言等内容，不能直接当作 78 处业务遗漏。 [引用校验代码 (line 95)](K:/works/028.数产尖刀班/others/decisionRag20261208/governance/curate.py:95) · [治理质量报告](K:/works/028.数产尖刀班/others/decisionRag20261208/knowledge/quality.md)
