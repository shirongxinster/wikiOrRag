from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from statistics import median
from threading import Lock, local
from time import monotonic, perf_counter, sleep
from typing import Any, TypedDict
from urllib.error import HTTPError, URLError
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

BASE_URL: str = 'https://www.rayinai.com/v1'
MODEL: str = 'deepseek-v4.1-flash'
CREDENTIAL: Path = Path('C:/Users/user/deepseek.txt')
ROUTES: tuple[str, ...] = ('source_wiki', 'knowledge_wiki', 'traditional', 'traditional_jev')


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes())


def read_key(path: Path) -> str:
    match: re.Match[str] | None = re.fullmatch(r"\s*api-key\s*[:=]\s*(.+?)\s*", path.read_text(encoding='utf-8-sig'), re.I)
    if match is None:
        raise ValueError('凭据文件中缺少 api-key')
    return match[1].strip(chr(34) + chr(39))


def remote_request(body: dict[str, Any], key: str, timing: dict[str, Any]) -> dict[str, Any]:
    messages: list[dict[str, str]] = [dict(message) for message in body['messages']]
    messages[0]['content'] += '\n只输出符合以下 JSON Schema 的 JSON 对象：' + json.dumps(body['format'], ensure_ascii=False)
    payload: dict[str, Any] = {'model': MODEL, 'messages': messages, 'response_format': {'type':'json_object'},
        'temperature': 0, 'stream': False, 'thinking': {'type':'enabled'}, 'reasoning_effort':'low', 'max_tokens': 3500}
    request: Request = Request(BASE_URL + '/chat/completions', data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
        headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json', 'User-Agent': 'DecisionRAG-Evaluation/1'})
    start: float = perf_counter()
    timing['api_attempts'] += 1
    try:
        with urlopen(request, timeout=60) as response:
            result: dict[str, Any] = json.load(response)
    except HTTPError as exc:
        if exc.code in (408, 429, 500, 502, 503, 504):
            raise RuntimeError(f'模型服务暂时失败，HTTP {exc.code}') from None
        raise PermissionError(f'模型请求被拒绝，HTTP {exc.code}') from None
    except URLError as exc:
        raise RuntimeError(f'模型连接失败：{type(exc.reason).__name__}') from None
    finally:
        timing['generation_s'].append(round(perf_counter() - start, 4))
    if result.get('model') != MODEL:
        raise ValueError('接口返回的模型标识与指定模型不一致')
    choice: dict[str, Any] = result['choices'][0]
    message: dict[str, Any] = choice['message']
    content: object = message.get('content')
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"接口未输出正式答案，结束原因 {choice.get('finish_reason')}")
    return {'message': message}

OPTIONS: dict[str, str] = {'pass': '正确回答题目要求的全部要点。准确且不误导的补充不扣分，即使它不属于题目所问、也不在简短标准答案中。', 'partial': '核心答案正确，但漏答题目明确要求的重要要点、缺少必要限定或未完成题目要求的计算。不能仅因回答比标准答案长或包含正确额外说明而扣分。', 'fail': '答错题目核心结论，拒答可答问题，或增加会误导办理的错误要求。'}
JUDGE_INSTRUCTIONS: str = (
    "对同一题的匿名回答逐条独立判分。使用给定规则和参考答案，"
    "允许等价表达和准确且不误导的补充。每个回答给出具体理由，"
    "扣分时说明错漏的条件、数值或结论。只返回 JSON 对象，"
    "键为回答编号，值为含 grade 和 reason 的对象。"
)

started: float = perf_counter()
root: Path = Path.cwd()
out: Path = Path(__file__).resolve().parent
source: Path = root / 'evaluation/2026-12-10-rule-coverage/splits-10/cases-06.json'
source_bytes: bytes = source.read_bytes()
frozen: dict[str, dict[str, Any]] = json.loads(source_bytes)
assert len(frozen) == 50
frozen = {'cl-e3b4c0e44fda9f5f5146/1': frozen['cl-e3b4c0e44fda9f5f5146/1']}
cases: dict[str, dict[str, str]] = {
    case_id:{'question':row['question'], 'as_of':row['day'], 'gold':row['expected'], 'target':row['clause']}
    for case_id,row in frozen.items()
}
ids: dict[str, str] = {case_id:f'{number:04}' for number,case_id in enumerate(cases,43)}
routes: tuple[str, ...] = ROUTES
url: str = vectors.OLLAMA_URL
api_key: str = read_key(CREDENTIAL)
prepared: Path = out / 'retrieval'
answer_dir: Path = out / 'answers'
for folder in (prepared, *(answer_dir / route for route in routes)):
    folder.mkdir(parents=True, exist_ok=True)
manifest: dict[str, Any] = {'source':source.relative_to(root).as_posix(), 'source_sha256':sha256(source_bytes).hexdigest(),
    'cases':cases, 'files':ids, 'model':MODEL, 'judge_model':MODEL,
    'judge_provider':'rayinai', 'evidence_jev_provider':'openrouter', 'evidence_jev_model':jev.JEV_MODEL,
    'answer_grading_rubric':{'instructions':JUDGE_INSTRUCTIONS, 'options':OPTIONS},
    'knowledge_wiki_retrieval':'passage_scoring_with_linked_evidence',
    'runner_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
    'knowledge_sha256':{path.relative_to(root).as_posix():sha256(path.read_bytes()).hexdigest()
        for path in sorted([*source_wiki.WIKI.glob('pages/**/*.md'), *(root / 'knowledge/wiki').glob('*.md'),
                           *(root / 'knowledge').glob('*.json')])},
    'answer_template_sha256':sha256(Path(answers.__file__).read_bytes()).hexdigest(),
    'evidence_jev_routes':['source_wiki', 'knowledge_wiki', 'traditional_jev'],
    'base_url':BASE_URL, 'reasoning_effort':'low', 'routes':list(routes), 'generation_workers':2}
manifest_path: Path = out / 'manifest.json'
if manifest_path.exists():
    assert read_json(manifest_path) == manifest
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
            return common.expand_wiki_evidence(rag.rank_passages(wiki_chunks, lexical, semantic), wiki_chunks)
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


timing_path: Path = out / 'phase-times.json'
prior_times: dict[str, float] = read_json(timing_path) if timing_path.exists() else {}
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
    return remote_request(body, api_key, thread_state.timing)


answers._request = adapter


def generate(route: str, case_id: str) -> dict[str, Any]:
    case: dict[str, str] = cases[case_id]
    evidence: list[dict[str, Any]] = read_json(item_path(prepared, case_id))['evidence'][route]
    timing: dict[str, Any] = {'generation_s': [], 'api_attempts': 0}
    thread_state.timing = timing
    start: float = perf_counter()
    errors: list[str] = []
    for attempt in range(6):
        try:
            result: dict[str, Any] = dict(answers.answer_at_url(case['question'], case['as_of'], evidence, MODEL, url))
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
    or not read_json(item_path(answer_dir / route, case_id))['answer']]
print('开始 DeepSeek 作答', len(todo), flush=True)
with ThreadPoolExecutor(max_workers=2) as pool:
    generation_jobs = {pool.submit(generate, route, case_id):(route, case_id) for route, case_id in todo}
    for index, job in enumerate(as_completed(generation_jobs), 1):
        route, case_id = generation_jobs[job]
        save_progress(item_path(answer_dir / route, case_id), job.result())
        if index % 10 == 0 or index == len(todo):
            print('作答', index, '/', len(todo), flush=True)
generation_s: float = prior_times.get('generation', 0.0) + perf_counter() - generation_started
save_progress(timing_path, {**prior_times, 'retrieval':retrieval_s, 'generation':generation_s})
if any(not read_json(item_path(answer_dir / route, case_id))['answer'] for case_id in cases for route in routes):
    raise RuntimeError('仍有未生成的答复，重新启动将仅补跑空答复')


class Score(TypedDict):
    grade: str
    reason: str


def judge(
    context: dict[str, object], endpoint: str, key: str, model: str,
    labels: tuple[str, ...], grades: set[str], request_lock: Lock, starts: list[float],
) -> dict[str, Score]:
    payload: dict[str, object] = {
        "model": model, "temperature": 0, "thinking": {"type": "enabled"},
        "reasoning_effort": "low", "max_tokens": 5500, "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": JUDGE_INSTRUCTIONS},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ],
    }
    request: Request = Request(
        endpoint, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json",
            "User-Agent": "DecisionRAG-Evaluation/1",
        },
    )
    for attempt in range(5):
        try:
            with request_lock:
                sleep(max(0.0, starts[0] + 2.2 - monotonic()))
                starts[0] = monotonic()
            with urlopen(request, timeout=90) as response:
                result: dict = json.load(response)
            if result.get("model") != model:
                raise RuntimeError("判分接口返回了不同的模型")
            scores: dict[str, Score] = json.loads(result["choices"][0]["message"]["content"])
            if set(scores) != set(labels) or any(
                value["grade"] not in grades or not value["reason"].strip() for value in scores.values()
            ):
                raise ValueError("判分缺少有效等级或理由")
            return scores
        except (HTTPError, URLError, TimeoutError, ValueError, KeyError, TypeError) as error:
            if attempt == 4 or isinstance(error, HTTPError) and error.code in (401, 403):
                raise
            print("判分重试", context["题号"], attempt + 1, type(error).__name__, flush=True)
            sleep(3 * (attempt + 1))
    raise RuntimeError("判分循环未返回结果")

def grade_case(entry: tuple[int, str]) -> tuple[str, dict[str, Score]]:
    index, case_id = entry
    row: dict[str, str] = cases[case_id]
    offset: int = index % len(routes)
    order: tuple[str, ...] = routes[offset:] + routes[:offset]
    context: dict[str, object] = {
        "题号": ids[case_id], "题目": row["question"],
        "政策参考日": row["as_of"], "参考答案": row["gold"], "评分规则": OPTIONS,
        "匿名回答": {label: new[case_id][route]["answer"] for label, route in zip(labels, order, strict=True)},
    }
    scores: dict[str, Score] = judge(context, BASE_URL + "/chat/completions", api_key, MODEL, labels, set(OPTIONS), request_lock, judge_starts)
    return case_id, {route: scores[label] for label, route in zip(labels, order, strict=True)}


new: dict[str, dict[str, dict[str, Any]]] = {case_id:{
    route:read_json(item_path(answer_dir / route, case_id)) for route in routes} for case_id in cases}
grade_started: float = perf_counter()
grade_path: Path = out / 'grades-deepseek.json'
ratings: dict[str, dict[str, Score]] = read_json(grade_path) if grade_path.exists() else {}
labels: tuple[str, ...] = ("R1", "R2", "R3", "R4")
judge_starts: list[float] = [0.0]
pending_grades: list[tuple[int, str]] = [(index, case_id) for index, case_id in enumerate(cases)
    if case_id not in ratings]
print("DeepSeek grading:", len(pending_grades), flush=True)
with ThreadPoolExecutor(max_workers=4) as pool:
    grading_jobs = {pool.submit(grade_case, entry):entry[1] for entry in pending_grades}
    for index, job in enumerate(as_completed(grading_jobs), 1):
        case_id, scores = job.result()
        ratings[case_id] = scores
        save_progress(grade_path, ratings)
        if index % 5 == 0 or index == len(grading_jobs):
            print("DeepSeek grading:", index, "/", len(grading_jobs), flush=True)
assert set(ratings) == set(cases)
grade_s: float = prior_times.get('grade_deepseek', 0.0) + perf_counter() - grade_started
phases: dict[str, float] = {'retrieval':retrieval_s, 'generation':generation_s, 'grade_deepseek':grade_s}
save_progress(timing_path, phases)
counts: dict[str, dict[str, int]] = {route:dict(Counter(row[route]['grade'] for row in ratings.values()))
    for route in routes}
generation_records: list[dict[str, Any]] = [result for row in new.values() for result in row.values()]
calls: list[float] = [seconds for result in generation_records for seconds in result['generation_s']]
summary: dict[str, Any] = {'model':MODEL, 'judge_model':MODEL, 'reasoning_effort':'low',
    'judge_provider':'rayinai', 'evidence_jev_provider':'openrouter', 'evidence_jev_model':jev.JEV_MODEL,
    'questions':len(cases), 'answers':len(generation_records), 'phase_s':{stage:round(seconds,3) for stage,seconds in phases.items()},
    'new_evaluation_s':round(sum(phases.values()),3), 'api_calls':len(calls), 'api_median_s':round(median(calls),3),
    'generation_failures':sum(not result['answer'] for result in generation_records), 'grades':{'deepseek':counts}}
comparison: dict[str, Any] = {case_id:{**cases[case_id], 'deepseek':new[case_id],
    'grades':{'deepseek':{route:score['grade'] for route, score in ratings[case_id].items()}},
    'judge_reasons':{route:score['reason'] for route, score in ratings[case_id].items()}} for case_id in cases}
save_progress(out / 'comparison.json', comparison)
save_progress(out / 'summary.json', summary)
table: Path = render_table(out)
html: str = table.read_text(encoding="utf-8")
reasons: dict[str, str] = {f"{ids[case_id]}-{route}": score["reason"]
    for case_id, row in ratings.items() for route, score in row.items()}
reasons_json: str = json.dumps(reasons, ensure_ascii=False).replace("<", "\\u003c")
html = html.replace("</dl>", '<dt>DeepSeek 判分理由</dt><dd id="judge-reason"></dd></dl>', 1)
html = html.replace('  const cells =', f'  const judgeReasons = {reasons_json};\n  const cells =', 1)
html = html.replace('    dialog.showModal();',
    '    document.getElementById("judge-reason").textContent = judgeReasons[button.dataset.cell];\n'
    '    dialog.showModal();', 1)
table.write_text(html, encoding="utf-8")
print('全部完成', json.dumps(summary, ensure_ascii=False), flush=True)
