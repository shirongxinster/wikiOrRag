from __future__ import annotations

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from statistics import median
from threading import Lock, local
from time import perf_counter, sleep
from typing import Any
from urllib.request import Request, urlopen

from decisionrag import jev, vectors
from scripts import evaluate_final_answers as answers
from scripts.render_evaluation_table import render_table
from scripts import evaluate_new_cases as common
from scripts import evaluate_traditional_rag as rag
from scripts import evaluate_wiki5 as source_wiki
from scripts.evaluate_rule_vectors import _similarity
from scripts.evaluate_traditional_jev import save_progress, score_passages
from scripts.evaluate_wiki_search import bm25
from scripts.rerun_retrieval_comparison import _retry

pilot = import_module('evaluation.2026-12-12-deepseek-v41-flash-5.run')
started: float = perf_counter()
root: Path = Path.cwd()
out: Path = Path(__file__).resolve().parent
if sys.argv[1:] == ['--smoke']:
    out = out / 'smoke'
elif sys.argv[1:]:
    raise SystemExit('仅支持 --smoke')
source: Path = root / 'evaluation/2026-12-10-rule-coverage/splits-10/cases-03.json'
source_bytes: bytes = source.read_bytes()
frozen: dict[str, dict[str, Any]] = json.loads(source_bytes)
assert frozen
if sys.argv[1:] == ['--smoke']:
    first_key: str = next(iter(frozen))
    frozen = {first_key: frozen[first_key]}
cases: dict[str, dict[str, str]] = {
    case_id:{'question':row['question'], 'as_of':row['day'], 'gold':row['expected'], 'target':row['clause']}
    for case_id,row in frozen.items()
}
ids: dict[str, str] = {case_id:f'{number:04}' for number,case_id in enumerate(cases,1)}
routes: tuple[str, ...] = pilot.ROUTES
url: str = vectors.OLLAMA_URL
api_key: str = pilot.read_key(pilot.CREDENTIAL)
prepared: Path = out / 'retrieval'
answer_dir: Path = out / 'answers'
for folder in (prepared, *(answer_dir / route for route in routes)):
    folder.mkdir(parents=True, exist_ok=True)
manifest: dict[str, Any] = {'source':source.relative_to(root).as_posix(), 'source_sha256':sha256(source_bytes).hexdigest(),
    'cases':cases, 'files':ids, 'model':pilot.MODEL, 'judge_model':jev.JEV_MODEL,
    'judge_provider':'openrouter', 'evidence_jev_provider':'openrouter', 'evidence_jev_model':jev.JEV_MODEL,
    'evidence_jev_routes':['source_wiki', 'knowledge_wiki', 'traditional_jev'],
    'base_url':pilot.BASE_URL, 'reasoning_effort':'low', 'routes':list(routes), 'generation_workers':1}
manifest_path: Path = out / 'manifest.json'
if manifest_path.exists():
    assert pilot.read_json(manifest_path) == manifest
else:
    save_progress(manifest_path, manifest)


def open_extended(request: Request, *, timeout: int) -> Any:
    return urlopen(request, timeout=max(timeout, 300))


vectors.urlopen = open_extended


def item_path(folder: Path, case_id: str) -> Path:
    return folder / (ids[case_id] + '.json')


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
    with ThreadPoolExecutor(max_workers=3) as pool:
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


timing_path: Path = out / 'phase-times.json'
prior_times: dict[str, float] = pilot.read_json(timing_path) if timing_path.exists() else {}
retrieval_s: float = prior_times.get('retrieval', 0.0) + perf_counter() - started
save_progress(timing_path, {**prior_times, 'retrieval':retrieval_s})
print('检索阶段用时', round(retrieval_s, 1), '秒', flush=True)
generation_started: float = perf_counter()
thread_state: local = local()
request_lock: Lock = Lock()
next_request: float = 0.0

def limit_requests() -> None:
    global next_request
    with request_lock:
        delay: float = next_request - perf_counter()
        if delay > 0:
            sleep(delay)
        next_request = perf_counter() + 2.2



def postpone_requests(seconds: float) -> None:
    global next_request
    with request_lock:
        next_request = max(next_request, perf_counter() + seconds)


def adapter(endpoint: str, route: str, body: dict[str, Any]) -> dict[str, Any]:
    if route != '/api/chat':
        raise ValueError('远程适配器仅接收生成请求')
    limit_requests()
    return pilot.remote_request(body, api_key, thread_state.timing)


answers._request = adapter


def generate(route: str, case_id: str) -> dict[str, Any]:
    case: dict[str, str] = cases[case_id]
    evidence: list[dict[str, Any]] = pilot.read_json(item_path(prepared, case_id))['evidence'][route]
    timing: dict[str, Any] = {'generation_s': [], 'api_attempts': 0}
    thread_state.timing = timing
    start: float = perf_counter()
    errors: list[str] = []
    if not evidence:
        return {'answer':'当前检索结果缺少可支持答复的政策依据。','citations':[],
            'generation_s':[], 'api_attempts':0, 'wall_s':round(perf_counter()-start,4)}
    for attempt in range(6):
        try:
            result: dict[str, Any] = dict(answers.answer_at_url(case['question'], case['as_of'], evidence, pilot.MODEL, url))
        except (TimeoutError, RuntimeError, ValueError, KeyError, PermissionError) as exc:
            errors.append(str(exc)[:170])
            print('作答重试', ids[case_id], route, attempt + 1, errors[-1], flush=True)
            if 'HTTP 429' in errors[-1] or 'HTTP 401' in errors[-1]:
                postpone_requests(min(60, 8 * (2 ** attempt)))
            if attempt == 5:
                return {'answer':'', 'citations':[], **timing, 'wall_s':round(perf_counter()-start,4), 'errors':errors}
            sleep(min(30, 3 * (2 ** attempt)))
        else:
            return {**result, **timing, 'wall_s':round(perf_counter()-start,4), 'errors':errors}
    raise AssertionError('作答循环没有结果')


todo: list[tuple[str, str]] = [(route, case_id) for case_id in cases for route in routes
    if not item_path(answer_dir / route, case_id).exists()
    or not pilot.read_json(item_path(answer_dir / route, case_id))['answer']]
print('开始 DeepSeek 作答', len(todo), flush=True)
with ThreadPoolExecutor(max_workers=1) as pool:
    generation_jobs = {pool.submit(generate, route, case_id):(route, case_id) for route, case_id in todo}
    for index, job in enumerate(as_completed(generation_jobs), 1):
        route, case_id = generation_jobs[job]
        save_progress(item_path(answer_dir / route, case_id), job.result())
        if index % 10 == 0 or index == len(todo):
            print('作答', index, '/', len(todo), flush=True)
generation_s: float = prior_times.get('generation', 0.0) + perf_counter() - generation_started
save_progress(timing_path, {**prior_times, 'retrieval':retrieval_s, 'generation':generation_s})
if any(not pilot.read_json(item_path(answer_dir / route, case_id))['answer'] for case_id in cases for route in routes):
    raise RuntimeError('仍有未生成的答复，重新启动将仅补跑空答复')


def grade(index: int, case_id: str, replies: dict[str, str]) -> dict[str, str | None]:
    case: dict[str, str] = cases[case_id]
    offset: int = index % len(routes)
    ordered: tuple[str,...] = routes[offset:] + routes[:offset]
    labels: list[str] = [f'R{number}' for number in range(1, len(routes) + 1)]
    context: dict[str, str] = {'题目':case['question'], '政策参考日':case['as_of'], '标准答案':case['gold'],
        '评分规则':json.dumps(pilot.OPTIONS, ensure_ascii=False),
        **{label:replies[route] for label, route in zip(labels, ordered, strict=True)}}
    prompts: list[jev.Judgment] = [{'key':label, 'options':pilot.OPTIONS,
        'prompt':f'只按题目所问范围独立评判匿名回答 {label}。允许等价表达和有依据的补充。精确区分范围、例外、数值、时点与分支。'} for label in labels]
    result: dict[str, str | None] = _retry(lambda: jev.select_options(prompts, context, url, jev.JEV_MODEL))
    return {route:result[label] if replies[route].strip() else None for label, route in zip(labels, ordered, strict=True)}


new: dict[str, dict[str, dict[str, Any]]] = {case_id:{
    route:pilot.read_json(item_path(answer_dir / route, case_id)) for route in routes} for case_id in cases}
grade_started: float = perf_counter()
grade_path: Path = out / 'grades-deepseek.json'
ratings: dict[str, dict[str, str | None]] = pilot.read_json(grade_path) if grade_path.exists() else {}
with ThreadPoolExecutor(max_workers=4) as pool:
    grading_jobs = {pool.submit(grade, index, case_id, {route:new[case_id][route]['answer'] for route in routes}):case_id
        for index, case_id in enumerate(cases) if case_id not in ratings}
    for index, job in enumerate(as_completed(grading_jobs), 1):
        ratings[grading_jobs[job]] = job.result()
        save_progress(grade_path, ratings)
        if index % 10 == 0:
            print('Jev 评分', index, '/', len(grading_jobs), flush=True)
assert set(ratings) == set(cases)
grade_s: float = prior_times.get('grade_deepseek', 0.0) + perf_counter() - grade_started
phases: dict[str, float] = {'retrieval':retrieval_s, 'generation':generation_s, 'grade_deepseek':grade_s}
save_progress(timing_path, phases)
counts: dict[str, dict[str, int]] = {route:dict(Counter(row[route] or 'unrated' for row in ratings.values()))
    for route in routes}
generation_records: list[dict[str, Any]] = [result for row in new.values() for result in row.values()]
calls: list[float] = [seconds for result in generation_records for seconds in result['generation_s']]
summary: dict[str, Any] = {'model':pilot.MODEL, 'judge_model':jev.JEV_MODEL, 'reasoning_effort':'low',
    'judge_provider':'openrouter', 'evidence_jev_provider':'openrouter', 'evidence_jev_model':jev.JEV_MODEL,
    'questions':len(cases), 'answers':len(generation_records), 'phase_s':{stage:round(seconds,3) for stage,seconds in phases.items()},
    'new_evaluation_s':round(sum(phases.values()),3), 'api_calls':len(calls), 'api_median_s':round(median(calls),3),
    'generation_failures':sum(not result['answer'] for result in generation_records), 'grades':{'deepseek':counts}}
comparison: dict[str, Any] = {case_id:{**cases[case_id], 'deepseek':new[case_id],
    'grades':{'deepseek':ratings[case_id]}} for case_id in cases}
save_progress(out / 'comparison.json', comparison)
save_progress(out / 'summary.json', summary)
render_table(out)
print('全部完成', json.dumps(summary, ensure_ascii=False), flush=True)
