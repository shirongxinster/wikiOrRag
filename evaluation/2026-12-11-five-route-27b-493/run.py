import json,os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
from pathlib import Path
from threading import local
from time import sleep
from typing import TypeVar
from urllib.request import Request,urlopen
from decisionrag import dialogue,grounded,jev,vectors
from scripts.evaluate_final_answers import answer_at_url
from scripts.evaluate_traditional_jev import save_progress

def open_extended(request: Request, *, timeout: int):
    return urlopen(request,timeout=max(timeout,300))
vectors.urlopen=open_extended
capture=local()
raw_request=grounded._request
def capture_request(url: str, route: str, body: dict[str,object]) -> dict[str,object]:
    capture.input=json.loads(body['messages'][1]['content'])
    body={**body,'options':{**body['options'],'num_ctx':8192}}
    response=raw_request(url,route,body)
    count=response.get('prompt_eval_count')
    if isinstance(count,int) and count>=8176:
        print('8K接近上限，改回16K重答',count,flush=True)
        response=raw_request(url,route,{**body,'options':{**body['options'],'num_ctx':16384}})
    capture.input['评测上下文']={'num_ctx':8192 if not isinstance(count,int) or count<8176 else 16384,
                             'prompt_eval_count':response.get('prompt_eval_count')}
    return response
grounded._request=capture_request


from collections import Counter
from scripts import evaluate_wiki5 as source_wiki, evaluate_new_cases as common, evaluate_traditional_rag as rag
from scripts.evaluate_traditional_jev import score_passages
from scripts.evaluate_wiki_search import bm25
from scripts.evaluate_rule_vectors import _similarity
from scripts.rerun_retrieval_comparison import _retry
from decisionrag.jev import JEV_MODEL, Judgment, select_options
from decisionrag.vectors import OLLAMA_URL

root: Path=Path.cwd()
historical_out: Path=root/'evaluation/2026-12-11-five-route-27b-493'
source_path: Path=root/'evaluation/2026-12-10-rule-coverage/cases.json'
source_bytes: bytes = source_path.read_bytes()
frozen: dict=json.loads(source_bytes.decode('utf-8'))
cases: dict={k:{'question':v['question'],'as_of':v['day'],'gold':v['expected'],'target':v['clause']}
             for k,v in frozen.items()}
assert len(cases)==493
historical_manifest: Path = historical_out / 'manifest.json'
out: Path = historical_out
if historical_manifest.exists():
    historical_cases: dict[str, object] = json.loads(historical_manifest.read_text(encoding='utf-8'))['cases']
    if cases != historical_cases:
        version: str = sha256(source_bytes).hexdigest()[:12]
        out = historical_out.with_name(f'{historical_out.name}-cases-v{version}')
out.mkdir(exist_ok=True)
routes: tuple[str,...]=('source_wiki','knowledge_wiki','structured','traditional','traditional_jev')
model: str='qwen3.5:27b-q4_K_M'
url: str=vectors.OLLAMA_URL
os.environ['DECISIONRAG_ANSWER_MODEL']=model
prepared: Path=out/'retrieval'
answer_dir: Path=out/'answers'
for folder in (prepared,answer_dir,*(answer_dir/r for r in routes)):
    folder.mkdir(exist_ok=True)
ids: dict[str,str]={key:f'{index:04}' for index,key in enumerate(cases,1)}
save_progress(out/'manifest.json',{'model':model,'source':source_path.relative_to(root).as_posix(),
    'cases':cases,'files':ids,'routes':routes})
def item_path(folder: Path,key: str) -> Path:
    return folder/(ids[key]+'.json')
def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))

pending: list[str]=[k for k in cases if not item_path(prepared,k).exists()]
if pending:
    cache: Path = out/'source-wiki-index'
    cache.mkdir(exist_ok=True)
    source_vectors: Path = cache/'vectors.json'
    if not source_vectors.exists():
        source_vectors.write_bytes((root/'evaluation/2026-12-11-five-route-40/source-wiki/vectors.json').read_bytes())
    source_chunks = source_wiki.wiki_passages(source_wiki.WIKI)
    source_index, source_emb = source_wiki.build_indexes(source_chunks,url,cache)
    wiki_chunks = common.wiki_passages(root)
    wiki_texts: list[str] = [c['text'] for c in wiki_chunks]
    wiki_counts: list[Counter[str]] = [Counter(t for t in common._TOKENIZER.lcut(text)
        if len(t)>=2 and t.isalnum()) for text in wiki_texts]
    wiki_freq: Counter[str] = Counter(t for c in wiki_counts for t in c)
    wiki_avg: float = sum(c.total() for c in wiki_counts)/len(wiki_counts)
    wiki_emb = common.embed(url,wiki_texts)
    trad_index = rag.build_index(root,url)
    queries: list[str] = list(dict.fromkeys(cases[k]['question'] for k in pending))
    wiki_q = dict(zip(queries,common.embed(url,[vectors.QUERY_INSTRUCTION+q for q in queries]),strict=True))
    prefix: str = 'Instruct: Given a Chinese housing provident fund question, retrieve the relevant policy text.\nQuery: '
    trad_q = dict(zip(queries,common.embed(url,[prefix+q for q in queries]),strict=True))
    print('完成索引',len(source_chunks),len(wiki_chunks),len(trad_index['passages']),flush=True)

    def candidates(name: str, question: str) -> list[dict]:
        if name=='source_wiki':
            return source_wiki.search(question,wiki_q[question],source_chunks,source_index,source_emb)[0]
        if name=='knowledge_wiki':
            lexical = bm25(question,wiki_counts,wiki_freq,wiki_avg)
            semantic = [_similarity(wiki_q[question],v) for v in wiki_emb]
            return rag.rank_passages(wiki_chunks,lexical,semantic)
        return rag.retrieve(question,trad_q[question],trad_index)


    def prepare(key: str) -> dict:
        case: dict=cases[key]
        q: str=case['question']
        day: str=case['as_of']
        ranked: dict={r:candidates(r,q) for r in ('source_wiki','knowledge_wiki','traditional')}
        ranked['traditional_jev']=ranked['traditional']
        evidence: dict={'traditional':ranked['traditional']}
        grades: dict={}
        for r in ('source_wiki','knowledge_wiki','traditional_jev'):
            f: dict=_retry(lambda:score_passages({'question':q,'as_of':day,'evidence':ranked[r],
                'answer':'','citations':[]},url))
            evidence[r]=f['evidence']
            grades[r]=f['grades']
        return {'case_id':key,'candidates':ranked,'evidence':evidence,'jev_grades':grades}
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs={pool.submit(prepare,k):k for k in pending}
        for index,job in enumerate(as_completed(jobs),1):
            key: str=jobs[job]
            try:
                save_progress(item_path(prepared,key),job.result())
            except (ValueError,RuntimeError,OSError) as err:
                print('召回待重试',key,type(err).__name__,str(err)[:130],flush=True)
            if index%25==0 or index==len(pending):
                print('检索已处理',index,'/',len(pending),flush=True)
assert all(item_path(prepared,k).exists() for k in cases)

def generate(route: str,key: str) -> dict:
    case: dict=cases[key]
    q: str=case['question']
    day: str=case['as_of']
    if route=='structured':
        capture.input=None
        state: dialogue.Dialogue=dialogue.open_dialogue(root,q,{'as_of':day},url,jev.JEV_MODEL)
        return {'answer':state['reply'],'decision':state['decision'],'generation_input':capture.input}
    evidence: list[dict]=read(item_path(prepared,key))['evidence'][route]
    if not evidence:
        return {'answer':'当前检索结果缺少可支持答复的政策依据。','citations':[]}
    return dict(answer_at_url(q,day,evidence,model,url))

def run_answer(route: str,key: str) -> dict:
    for attempt in range(3):
        try:
            return generate(route,key)
        except (ValueError,RuntimeError,OSError):
            if attempt==2: raise
            sleep(2**attempt)
    raise AssertionError('重试次数已耗尽')

for stage in (tuple(r for r in routes if r!='structured'),('structured',)):
    jobs_to_run: list[tuple[str,str]]=[(r,k) for k in cases for r in stage
                                     if not item_path(answer_dir/r,k).exists()]
    print('开始作答',','.join(stage),'待运行',len(jobs_to_run),flush=True)
    with ThreadPoolExecutor(max_workers=1 if stage==('structured',) else 4) as pool:
        jobs={pool.submit(run_answer,r,k):(r,k) for r,k in jobs_to_run}
        for index,job in enumerate(as_completed(jobs),1):
            r,k=jobs[job]
            try:
                save_progress(item_path(answer_dir/r,k),job.result())
            except (ValueError,RuntimeError,OSError) as err:
                print('作答待重试',r,k,type(err).__name__,str(err)[:200],flush=True)
            if index%25==0 or index==len(jobs_to_run):
                print('作答已处理',index,'/',len(jobs_to_run),flush=True)
assert all(item_path(answer_dir/r,k).exists() for r in routes for k in cases)

rows: dict={k:{'question':[c['question']], 'gold':c['gold'],'reference_date':c['as_of'],
    'answers':{r:[read(item_path(answer_dir/r,k))['answer']] for r in routes}} for k,c in cases.items()}
options: dict[str, str] = {
    "pass": "结论、适用对象和日期、必要条件、所问材料及其关系、所需计算值均正确。可以同义改写。没有明显误导性加项。",
    "partial": "核心结论正确但漏重要要点，只给规则而未完成用户要求的计算，或附带内容超范围且不改变核心答复。",
    "fail": "核心结论、金额、适用日期或事项分支错误，回避可答问题，增加错误的必办材料或在必要事实未知时擅自认定资格。",
}

special: dict[str, str] = {
    "E13": "按房型说明 50% 算得 6500 元和指南阶段性 60% 算得 7800 元，给两种才完整，只给有原文依据的一档是部分。",
    "E16": "首轮需给指南口径。末轮若说明指南是8.4万、并说明管理办法现金支付上限4.8万（以前者为现金支付为前提），可完整。只算指南一条、未交代适用口径计部分，核心结论明显错误计失败。",
}

def grade(key: str, offset: int) -> dict[str, str]:
    row: dict = rows[key]
    ordered: tuple[str, ...] = routes[offset:] + routes[:offset]
    keys: list[str] = [f"R{number}" for number in range(1, 6)]
    context: dict[str, str] = {"逐轮用户题面": json.dumps(row["question"], ensure_ascii=False),
        "政策参考日": row["reference_date"], "标准答案": row["gold"] + " " + special.get(key, "")}
    judgments: list[Judgment] = []
    for number, route in zip(keys, ordered, strict=True):
        context[number] = json.dumps(row["answers"][route], ensure_ascii=False)
        judgments.append({"key": number, "options": options,
                          "prompt": f"仅判断 {number} 的逐轮回答是否达到标准。"
                          "不得从其他答复补全本答复。如果标准指定首轮要求，也必须核对首轮。"
                          "题目只问某一方面时，以所问范围为准。"})
    result: dict[str, str | None] = _retry(lambda: select_options(judgments, context, OLLAMA_URL, JEV_MODEL))
    return {route: result[number] or "unrated" for number, route in zip(keys, ordered, strict=True)}


grade_path: Path=out/'grades.json'
grades: dict=read(grade_path) if grade_path.exists() else {}
pending_grades: list[tuple[int,str]]=[(i,k) for i,k in enumerate(cases) if k not in grades]
with ThreadPoolExecutor(max_workers=6) as pool:
    jobs={pool.submit(grade,k,i%5):k for i,k in pending_grades}
    for job in as_completed(jobs):
        k=jobs[job]
        try:
            grades[k]=job.result()
        except (ValueError,RuntimeError,OSError) as err:
            print('评分待重试',k,type(err).__name__,str(err)[:150],flush=True)
        else:
            save_progress(grade_path,grades)
assert len(grades)==493 and all(set(x)==set(routes) for x in grades.values())
summary: dict={r:dict(Counter(g[r] for g in grades.values())) for r in routes}
save_progress(out/'summary.json',summary)
save_progress(out/'comparison.json',{k:{**row,'grades':grades[k],'target':cases[k]['target']} for k,row in rows.items()})
print('全部完成',json.dumps(summary,ensure_ascii=False),flush=True)
