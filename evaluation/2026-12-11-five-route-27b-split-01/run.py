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
from scripts.audit_rule_coverage import model_json

root: Path=Path.cwd()
out: Path = root / 'evaluation/2026-12-11-five-route-27b-split-01'
source_path: Path = root / 'evaluation/2026-12-10-rule-coverage/splits-10/cases-01.json'
source_bytes: bytes = source_path.read_bytes()
frozen: dict = json.loads(source_bytes.decode('utf-8'))
cases: dict = {key: {'question': case['question'], 'as_of': case['day'],
    'gold': case['expected'], 'target': case['clause']} for key, case in frozen.items()}
assert len(cases) == 50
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
manifest: dict = {'model': model, 'judge_model': model, 'jev_model': jev.JEV_MODEL,
    'source_sha256': sha256(source_bytes).hexdigest(), 'source': source_path.relative_to(root).as_posix(),
    'cases': cases, 'files': ids, 'routes': list(routes)}
manifest_path: Path = out / 'manifest.json'
if manifest_path.exists():
    if json.loads(manifest_path.read_bytes()) != manifest:
        raise ValueError('运行目录的题库或模型配置与本次请求不一致')
else:
    save_progress(manifest_path, manifest)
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
            if index%10==0 or index==len(pending):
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
            if index%10==0 or index==len(jobs_to_run):
                print('作答已处理',index,'/',len(jobs_to_run),flush=True)
assert all(item_path(answer_dir/r,k).exists() for r in routes for k in cases)

rows: dict={k:{'question':[c['question']], 'gold':c['gold'],'reference_date':c['as_of'],
    'answers':{r:[read(item_path(answer_dir/r,k))['answer']] for r in routes}} for k,c in cases.items()}
options: dict[str, str] = {
    "pass": "结论、适用对象和日期、必要条件、所问材料及其关系、所需计算值均正确。可以同义改写。没有明显误导性加项。",
    "partial": "核心结论正确但漏重要要点，只给规则而未完成用户要求的计算，或附带内容超范围且不改变核心答复。",
    "fail": "核心结论、金额、适用日期或事项分支错误，回避可答问题，增加错误的必办材料或在必要事实未知时擅自认定资格。",
}

def grade(key: str, offset: int) -> dict[str, dict[str, str]]:
    row: dict = rows[key]
    ordered: tuple[str, ...] = routes[offset:] + routes[:offset]
    labels: list[str] = [f'R{number}' for number in range(1, len(routes) + 1)]
    prompt: str = (
        '你是长春住房公积金评测裁判。根据题目、参考日期和标准答案独立评分每个匿名回答。'
        '只按题目所问范围评分，允许等价表达和有依据的补充。核心错误或无依据拒答记 fail。'
        '精确区分适用范围、例外、金额、时点和分支。'
        '输出单个 JSON 对象，键必须完整且仅为 R1 到 R5，每个值包含 grade 和 reason，'
        'grade 只能为 pass、partial、fail，reason 为中文简短理由。'
    )
    payload: dict[str, object] = {'题目': row['question'][0], '政策参考日': row['reference_date'],
        '标准答案': row['gold'], '评分规则': options,
        '匿名回答': {label: row['answers'][route][0] for label, route in zip(labels, ordered, strict=True)}}
    for attempt in range(3):
        result: object = model_json(url, model, prompt, payload)
        if isinstance(result, dict) and set(result) == set(labels) and all(
            isinstance(value, dict) and isinstance(value.get('grade'), str) and value['grade'] in options
            and isinstance(value.get('reason'), str) and value['reason'].strip() for value in result.values()
        ):
            return {route: {'grade': result[label]['grade'], 'reason': result[label]['reason']}
                for label, route in zip(labels, ordered, strict=True)}
        if attempt == 0:
            prompt += ' 每个回答都必须有一个评分，不要使用数组，不可省略任何 R 编号。'
    raise ValueError(f'{key}：评分返回格式不符合要求')


grade_path: Path = out / 'grades.json'
grades: dict = read(grade_path) if grade_path.exists() else {}
pending_grades: list[tuple[int, str]] = [(index, key) for index, key in enumerate(cases) if key not in grades]
print('开始 27B 盲评', len(pending_grades), '题', flush=True)
for index, key in pending_grades:
    grades[key] = grade(key, index % len(routes))
    save_progress(grade_path, grades)
    if len(grades) % 5 == 0:
        print('已评分', len(grades), '/', len(cases), flush=True)
assert set(grades) == set(cases) and all(set(scores) == set(routes) for scores in grades.values())
summary: dict = {route: dict(Counter(grades[key][route]['grade'] for key in cases)) for route in routes}
save_progress(out / 'summary.json', summary)
save_progress(out / 'comparison.json', {key: {**row, 'grades': grades[key], 'target': cases[key]['target']}
    for key, row in rows.items()})
print('全部完成', json.dumps(summary, ensure_ascii=False), flush=True)
