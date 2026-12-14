from __future__ import annotations

import argparse
import re
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import NotRequired, TypedDict, cast

from decisionrag.application import ADDITIONAL_AMOUNTS, ADDITIONAL_BOOLEANS, ADDITIONAL_COUNTS, COLLATERAL_PRICES
from decisionrag.application import DATE_LABELS, DATE_TEXT, QUESTIONS, Decision, decide, decide_with_rules, evaluate_request, judge_turn, validate_facts
from decisionrag.jev import JEV_MODEL
from decisionrag.retrieval import load_selected
from decisionrag.vectors import OLLAMA_URL


class DateParts(TypedDict, total=False):
    year: int
    month: int
    day: int


class Dialogue(TypedDict):
    decision: Decision
    opening: str
    pending: str | None
    last_answered: str | None
    date_parts: DateParts
    reply: str
    supplied_facts: NotRequired[dict[str, object]]


QUESTION_ORDER: tuple[str, ...] = (
    "disability_proof", "disability_termination_proof", "terminated", "sealed_at", "elsewhere", "local_unpaid",
    "self_owned", "home_province", "household_unpaid", "purchase_date", "deed_start", "restricted",
    "other_home_used", "used_count", "area",
    "retired", "sealed", "rent_no_home", "renting_locally", "rent_paid_months", "rent_interval_met",
    "rent_type", "rent_method", "rent_region", "rent_multi_child", "rent_special", "rent_filed",
    "rent_actual", "rent_monthly_contribution",
    "housing_eligible", "housing_interval_met", "housing_local", "purchase_kind", "purchase_paid_trade",
    "purchase_already_used", "purchase_proof_date", "purchase_cap_base",
    "repay_lender", "repay_kind", "repay_repledged", "repay_months", "repay_first", "repay_previous_date",
    "repay_period_amount", "repay_event_date", "repay_event_used", "repay_overlap", "repay_cash_amount", "repay_linked",
    *QUESTIONS,
)
BOOLEAN_ANSWERS: dict[str, tuple[str, str]] = {
    "disability_proof": (r"(?:我)?(?:已经|已)?(?:拿到|有|取得)(?:完全丧失劳动能力)?鉴定结论(?:了)?", r"(?:还没|没有|没)(?:拿到|取得)?(?:鉴定结论|鉴定)"),
    "disability_termination_proof": (r"(?:已经|已)?(?:拿到|有|取得)(?:单位出具的)?(?:离职|终止劳动关系)证明(?:了)?", r"(?:还没|没有|没)(?:拿到|取得)?(?:离职|终止劳动关系)证明"),
    "terminated": (r"(?:我)?(?:已经|已)?(?:离职|辞职|终止劳动关系)(?:了)?", r"(?:我)?(?:还没|没有|尚未)离职"),
    "elsewhere": (r"(?:我)?(?:现在)?还?在异地(?:继续)?缴存(?:公积金)?", r"(?:现在)?(?:不|没|没有|未)在异地(?:继续)?缴存(?:公积金)?"),
    "local_unpaid": (r"(?:我)?还有?(?:一笔)?(?:本市|长春市)?公积金贷款没(?:有)?结清", r"(?:我)?(?:没有|无)未结清的(?:长春市|本市)?公积金贷款"),
    "restricted": (r"(?:账户)?(?:目前)?(?:还)?在限制(?:提取)?期间", r"(?:账户)?(?:目前)?不在限制(?:提取)?期间"),
    "self_owned": (r"(?:是)?(?:我|配偶|我们)(?:自己)?的自住(?:房|住房)", r"(?:这套房)?不是(?:我|配偶|我们)(?:自己)?的自住(?:房|住房)"),
    "household_unpaid": (r"(?:我们|我和配偶)?还有?(?:一笔)?公积金贷款没(?:有)?结清", r"(?:我们|我和配偶)?(?:没有|无)未结清的公积金贷款"),
    "other_home_used": (r"(?:家里)?(?:已经)?用过另一套(?:房|住房)", r"(?:家里)?(?:没有|没)用过另一套(?:房|住房)"),
    "loan_male": (r"男|男性", r"女|女性"),
    "retired": (r"(?:我)?(?:已|已经)?(?:退休|离休)(?:了)?", r"(?:我)?(?:没|没有|还没|尚未)(?:退休|离休)"),
    "sealed": (r"(?:账户)?(?:已经|已)?封存(?:了)?", r"(?:账户)?(?:还没|没|没有|尚未)封存"),
    "rent_no_home": (r"(?:我们|我和配偶)?(?:都|均)?(?:没有|没|无)(?:自有)?(?:住房|房子|房)", r"(?:我|配偶|我们)?(?:在当地)?有(?:自有)?(?:住房|房子|房)"),
    "renting_locally": (r"(?:我)?在缴存(?:城市|地)租房(?:自住)?", r"(?:我)?(?:不|没有)在缴存(?:城市|地)租房(?:自住)?"),
    "rent_interval_met": (r"(?:首次|第一次|已满|满12个月|满一年)", r"(?:未满|还没满|未满12个月|不到一年)"),
    "rent_multi_child": (r"(?:有)?(?:两个|两名|俩|三个)孩子", r"(?:只有)?(?:一个孩子|一个子女|没有孩子)"),
    "rent_special": (r"(?:我是)?(?:新市民|青年人|多子女家庭)", r"(?:三个条件都不符合|都不是)"),
    "rent_filed": (r"(?:已|已经)?(?:备案|能提供备案信息)(?:了)?", r"(?:没|未|没有)备案"),
    "housing_eligible": (r"符合|本人名下自住房", r"不符合"),
    "housing_interval_met": (r"不涉及|首次|已满(?:12个月|一年)?", r"未满(?:12个月|一年)?|不到一年"),
    "housing_local": (r"在长春市(?:内)?|长春市内|长春", r"在外地|异地|不在长春"),
    "purchase_paid_trade": (r"实际买卖|买的", r"赠与|继承|没有买卖"),
    "purchase_already_used": (r"申请过|提过", r"没提过|首次"),
    "repay_first": (r"首次|第一次", r"再次|以前办过"),
    "repay_event_used": (r"已办理|提过", r"没提过|首次"),
    "repay_overlap": (r"不足一年内提过|有", r"没提过|已满一年"),
    "repay_repledged": (r"重新抵押过", r"未重新抵押|没有重新抵押"),
    "repay_linked": (r"已授权且可查询", r"没授权|查不到"),
}
ADDITIONAL_REPLIES: dict[str, dict[str, str]] = {
    "loan_collateral_home": {"新建商品住房": "新建商品住房", "新建商品房": "新建商品住房", "新房": "新建商品住房",
                             "存量住房": "存量住房", "存量房": "存量住房", "二手房": "存量住房", "二手住房": "存量住房"},
    "emigration_proof": {
        "定居签证或户籍注销材料": "定居签证或户籍注销材料", "有定居签证": "定居签证或户籍注销材料",
        "定居签证": "定居签证或户籍注销材料", "户籍注销材料": "定居签证或户籍注销材料",
        "外国护照": "只有外国护照", "只有外国护照": "只有外国护照", "均未取得": "均未取得",
        "都没有": "均未取得", "没有": "均未取得",
    },
    "loan_early_kind": {
        "部分还款": "部分还款", "提前部分还款": "部分还款", "还一部分": "部分还款",
        "全部结清": "全部结清", "提前结清": "全部结清", "一次还清": "全部结清",
    },
    "inheritance_kind": {"继承或受遗赠": "继承或受遗赠", "继承人": "继承或受遗赠", "受遗赠人": "继承或受遗赠", "直系亲属收款至职工账户": "直系亲属收款至职工账户", "配偶父母子女": "直系亲属收款至职工账户", "直系亲属": "直系亲属收款至职工账户", "都不是": "其他", "其他": "其他"},
    "construction_kind": {"建造": "建造", "自建": "建造", "翻建": "翻建", "拆除重建": "翻建", "大修": "大修", "结构加固": "大修"},
    "emergency_kind": {"受灾租房": "受灾租房", "房子受灾要租房": "受灾租房", "临时救助": "临时救助", "政府临时救助": "临时救助", "两者都有": "两者都有", "都不是": "其他", "其他": "其他"},
    "certificate_kind": {"本人": "本人", "本人办理": "本人", "自己去": "本人", "配偶": "配偶代办", "配偶代办": "配偶代办", "其他人员": "其他人员代办", "其他人员代办": "其他人员代办", "单位经办人": "其他人员代办"},
    "loan_kind": {"新房": "新房", "新建商品房": "新房", "二手房": "二手房", "存量住房": "二手房", "提前还款": "提前还款", "提前部分还款": "提前还款", "提前结清": "提前还款"},
}
SWITCH: re.Pattern[str] = re.compile(r"^(?:/new\s+|换个问题[，,。 ]*|换个事项[，,。 ]*|另一个问题[，,。 ]*)")
CORRECTION: re.Pattern[str] = re.compile(r"^(?:刚才?说错了|我刚才?说错了|更正一下|我纠正一下)[，,。 ]*")
PROVINCES: str = (
    r"(?:吉林|辽宁|黑龙江|河北|河南|山东|山西|陕西|甘肃|青海|四川|湖北|湖南|安徽|江西|江苏|浙江|福建|"
    r"广东|海南|贵州|云南|台湾)省|(?:北京|天津|上海|重庆)市|内蒙古自治区|广西壮族自治区|"
    r"宁夏回族自治区|新疆维吾尔自治区|西藏自治区|香港特别行政区|澳门特别行政区"
)


def _state(decision: Decision, opening: str, last_answered: str | None) -> Dialogue:
    priority: tuple[str, ...] = ()
    if decision["item_id"] == "departure" and re.search(r"从.{0,6}离职后", opening):
        priority = ("sealed_at", "elsewhere")
    elif decision["item_id"] == "retirement":
        priority = ("sealed",)
    pending: str | None = next((key for key in (*priority, *QUESTION_ORDER) if key in decision["missing_attributes"]), None)
    reply: str = QUESTIONS[pending] if pending and len(decision["missing_attributes"]) > 1 else decision["answer"]
    return {"decision": decision, "opening": opening, "pending": pending, "last_answered": last_answered,
            "date_parts": {}, "reply": reply}


def open_dialogue(root: Path, text: str, facts: dict[str, object], url: str, model: str) -> Dialogue:
    decision: Decision = decide(root, text, facts, url, model)
    return {**_state(decision, text, None), "supplied_facts": {**facts, "as_of": decision["facts"]["as_of"]}}


def open_rule_dialogue(root: Path, text: str, facts: dict[str, object], url: str, model: str) -> Dialogue:
    return _state(decide_with_rules(root, text, facts, url, model), text, None)


def _date_reply(text: str, parts: DateParts, reference: date) -> DateParts | None:
    exact: re.Match[str] | None = re.fullmatch(DATE_TEXT.removesuffix("日?") + r"[号日]?", text)
    if exact:
        return {"year": int(exact["year"]), "month": int(exact["month"]), "day": int(exact["day"])}
    match: re.Match[str] | None = re.fullmatch(
        r"(?:(?P<year>\d{4})年?|(?P<relative>去年|前年|今年|明年))?"
        r"(?:(?P<month>\d{1,2})月)?(?:(?P<day>\d{1,2})[号日])?", text
    )
    if match is None or not any(match.groups()):
        return None
    result: DateParts = {**parts}
    if match["year"]:
        result["year"] = int(match["year"])
    if match["relative"]:
        result["year"] = reference.year + {"前年": -2, "去年": -1, "今年": 0, "明年": 1}[match["relative"]]
    if match["month"]:
        result["month"] = int(match["month"])
    if match["day"]:
        result["day"] = int(match["day"])
    return result


def _short_answer(key: str, text: str) -> object:
    if key in ADDITIONAL_REPLIES:
        return ADDITIONAL_REPLIES[key].get(text)
    if key in COLLATERAL_PRICES and not re.search(r"(?:万|元)$", text):
        return None
    if key in BOOLEAN_ANSWERS or key in ADDITIONAL_BOOLEANS:
        positive, negative = BOOLEAN_ANSWERS.get(key, (r"可以|已经|符合|能|已办", r"不可以|还没|不符合|不能|未办"))
        if text in {"是", "有", "对", "是的"} or re.fullmatch(positive, text):
            return True
        if text in {"不是", "没有", "无", "否", "没", "没有的"} or re.fullmatch(negative, text):
            return False
    if key == "used_count":
        if text in {"没有", "没办过", "一次也没有", "零次", "0次"}:
            return 0
        counts: dict[str, int] = {"零": 0, "一": 1, "两": 2, "二": 2, "三": 3}
        match: re.Match[str] | None = re.fullmatch(r"(?:办过|办理过)?(\d+|[零一两二三])次?", text)
        if match:
            count: str = match[1]
            return int(count) if count.isascii() and count.isdigit() else counts[count]
    if key in {"rent_paid_months", "repay_months", *ADDITIONAL_COUNTS}:
        months: re.Match[str] | None = re.fullmatch(r"(?:已经|已|满)?(\d+|[零一二两三四五六七八九十])(?:个?月|整?年|周?岁)?", text)
        if months:
            value: str = months[1]
            return int(value) if value.isdecimal() else "零一二两三四五六七八九十".replace("两", "").index(value.replace("两", "二"))
        if text in {"半年", "一年", "两年"}:
            return {"半年": 6, "一年": 12, "两年": 24}[text]
    if key in {"rent_actual", "rent_monthly_contribution", "purchase_cap_base", "repay_period_amount", "repay_cash_amount", *ADDITIONAL_AMOUNTS}:
        amount: re.Match[str] | None = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(万)?元?", text)
        if amount:
            return str(Decimal(amount[1]) * 10000) if amount[2] else amount[1]
    if key == "purchase_kind":
        return {
            "新房": "新房", "新建商品房": "新房", "二手房": "二手房", "再交易住房": "二手房",
            "拍卖房": "拍卖房", "公有住房": "公有住房", "拆迁安置房": "拆迁安置房",
            "保障性住房": "保障性住房", "新房首付款": "新房首付款", "首付款": "新房首付款",
        }.get(text)
    if key == "repay_lender":
        return {
            "市公积金贷款": "市公积金贷款", "长春市公积金贷款": "市公积金贷款",
            "非市公积金贷款": "非市公积金贷款", "商贷": "非市公积金贷款", "商业贷款": "非市公积金贷款",
        }.get(text)
    if key == "repay_kind":
        return {
            "按年提取": "按年提取", "按年": "按年提取", "提前部分还款": "提前部分还款",
            "结清": "结清", "提前结清": "结清", "冲还贷": "冲还贷", "约定提取": "约定提取",
        }.get(text)
    if key == "rent_type":
        return {"商品房": "商品房", "公租房": "公租房", "公共租赁住房": "公租房", "保障性租赁住房": "公租房"}.get(text)
    if key == "rent_method":
        return {"定额": "定额", "缴存额": "缴存额", "按缴存额": "缴存额", "实际租金": "实际租金", "按实际租金": "实际租金"}.get(text)
    if key == "rent_region":
        if text in {"长春市区", "市区"}:
            return "长春市区"
        if re.fullmatch(r"(?:公主岭|九台|双阳|榆树|农安|德惠)[市区县]?|铁路电力分中心下辖分理处|其他列明地区", text):
            return "其他列明地区"
        if text in {"未列明", "其他地区"}:
            return "未列明"
    if key == "area":
        area: re.Match[str] | None = re.fullmatch(r"(?:(?:建筑|房屋)面积(?:是|为)?)?(\d+(?:\.\d+)?)\s*(?:平方米|平米|㎡|平)?", text)
        if area:
            return area[1]
    if key == "home_province":
        province: re.Match[str] | None = re.fullmatch(rf"(?:在|位于)?({PROVINCES}|吉林)", text)
        if province:
            return "吉林省" if province[1] == "吉林" else province[1]
    return None


def _update(root: Path, state: Dialogue, updates: dict[str, object], answered: str | None) -> Dialogue:
    old: Decision = state["decision"]
    item_id: str = cast(str, old["item_id"])
    facts: dict[str, object] = {**old["facts"], **updates}
    validate_facts(facts)
    selected, rules = load_selected(root, item_id, facts)
    policy_rules: tuple[str, ...] = old.get("policy_rules", ())
    result: Decision = {**evaluate_request(selected, rules, facts, policy_rules),
                        "candidate_ids": old["candidate_ids"], "policy_rules": policy_rules}
    return _state(result, state["opening"], answered)


def _evaluate(root: Path, state: Dialogue, key: str, value: object) -> Dialogue:
    try:
        return _update(root, state, {key: value}, key)
    except ValueError:
        return {**state, "reply": "这个回答的格式或取值无效。" + QUESTIONS[key]}


def _continue_date(root: Path, state: Dialogue, key: str, text: str) -> Dialogue | None:
    day: date = date.fromisoformat(cast(str, state["decision"]["facts"]["as_of"]))
    previous: DateParts = state["date_parts"] if state["pending"] == key else {}
    parts: DateParts | None = _date_reply(text.removeprefix("是"), previous, day)
    if parts is None:
        return None
    if "year" not in parts:
        return {**state, "pending": key, "date_parts": parts, "reply": "请确认这个日期的年份。"}
    if "month" not in parts:
        return {**state, "pending": key, "date_parts": parts, "reply": "请确认这个日期的月份。"}
    if "day" not in parts:
        return {**state, "pending": key, "date_parts": parts, "reply": "请确认这个日期是几号。"}
    try:
        value: str = date(parts["year"], parts["month"], parts["day"]).isoformat()
    except ValueError:
        return {**state, "pending": key, "date_parts": {}, "reply": "这个日期不存在，请重新输入年月日。"}
    return _evaluate(root, state, key, value)


def _explicit_boolean(text: str, missing: list[str]) -> tuple[str, bool] | None:
    matches: list[tuple[str, bool]] = [
        (key, value)
        for key in missing if key in BOOLEAN_ANSWERS
        for pattern, value in zip(BOOLEAN_ANSWERS[key], (True, False), strict=True)
        if re.fullmatch(pattern, text)
    ]
    return matches[0] if len(matches) == 1 else None


def _record_explicit_reply(root: Path, state: Dialogue, text: str, url: str, model: str) -> Dialogue | None:
    item_id: str = cast(str, state["decision"]["item_id"])
    known: dict[str, object] = state["decision"]["facts"]
    candidate, rules = load_selected(root, item_id, known)
    pending: str | None = state["pending"]
    if pending in (*COLLATERAL_PRICES, "loan_collateral_home"):
        text = f"抵押物价值。{text}"
    judged = judge_turn(root, candidate, rules, text, known, pending, url, model)
    updates: dict[str, object] = judged["facts"]
    sealed: list[str] = re.findall(r"(?:公积金)?账户(?:是|于)?((?:\d{4}年)?\d{1,2}月\d{1,2}[日号])封存", text)
    partial: DateParts | None = None
    if item_id == "departure" and len(sealed) == 1 and "sealed_at" not in known:
        day: date = date.fromisoformat(cast(str, known["as_of"]))
        partial = _date_reply(sealed[0], {}, day)
    if item_id == "loan" and state["pending"] is None:
        kind: object = _short_answer("loan_kind", text)
        if kind in {"新房", "二手房"}:
            updates["loan_kind"] = kind
    found: dict[str, object] = {key: value for key, value in updates.items() if key not in known}
    if state["pending"] is None and (judged["policy_rules"] or judged["request_kind"] == "personal"):
        decided: Dialogue = {**state, "opening": text,
                             "decision": {**state["decision"], "policy_rules": judged["policy_rules"]}}
        return _update(root, decided, found, next(iter(found)) if len(found) == 1 else None)
    if not found and partial is None:
        return None
    updated: Dialogue = _update(root, state, found, next(iter(found)) if len(found) == 1 else None)
    if partial is None or updated["decision"]["status"] != "需补充信息":
        return updated
    return _continue_date(root, updated, "sealed_at", sealed[0])


def continue_dialogue(root: Path, state: Dialogue, text: str, url: str, model: str) -> Dialogue:
    cleaned: str = text.strip().rstrip("。！？!?")
    route: str | None = state["decision"].get("route")
    open_turn = open_dialogue if route == "evidence" else open_rule_dialogue
    switch: re.Match[str] | None = SWITCH.match(cleaned)
    if switch:
        question: str = cleaned[switch.end():].strip()
        return open_turn(root, question, {}, url, model) if question else {
            **state, "reply": "请在“换个问题”后接上新的业务问题。",
        }
    if route == "evidence":
        thread: str = f"{state['opening']}\n客服上一轮：{state['reply']}\n用户补充：{cleaned}"
        supplied: dict[str, object] = state.get("supplied_facts", {"as_of": state["decision"]["facts"]["as_of"]})
        return open_turn(root, thread, supplied, url, model)
    if not state["decision"]["item_id"]:
        return open_turn(root, state["opening"] + "。" + cleaned,
                         {"as_of": state["decision"]["facts"]["as_of"]}, url, model)
    correction: re.Match[str] | None = CORRECTION.match(cleaned)
    if correction is None:
        explicit_reply: Dialogue | None = _record_explicit_reply(root, state, cleaned, url, model)
        if explicit_reply is not None:
            return explicit_reply
    key: str | None = state["last_answered"] if correction else state["pending"]
    if key is None:
        return {**state, "reply": "可用“刚说错了，…”更正上一条补答，或用“换个问题，…”开始新事项。"}
    answer: str = cleaned[correction.end():].strip() if correction else cleaned
    if correction and not answer:
        return {**state, "reply": "请说出更正后的答案。" + QUESTIONS[key]}
    if correction is None:
        explicit: tuple[str, bool] | None = _explicit_boolean(answer, state["decision"]["missing_attributes"])
        if explicit is not None:
            updated: Dialogue = _evaluate(root, state, *explicit)
            if updated["pending"] == state["pending"] and state["date_parts"]:
                return {**updated, "date_parts": state["date_parts"], "reply": state["reply"]}
            return updated
    if key in DATE_LABELS:
        date_result: Dialogue | None = _continue_date(root, state, key, answer)
        if date_result is not None:
            return date_result
    value: object = _short_answer(key, answer)
    if value is None:
        return {**state, "reply": "还需要确认这一项。" + QUESTIONS[key]}
    return _evaluate(root, state, key, value)


def _display(state: Dialogue) -> None:
    print(state["reply"], flush=True)
    if state["pending"] is None:
        for source in state["decision"]["evidence"]:
            print(f"- {source['heading']} · {source['source']} · {source['id']}")


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="公积金多轮问答")
    parser.add_argument("question")
    parser.add_argument("--as-of")
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    parser.add_argument("--jev-model", default=JEV_MODEL)
    parser.add_argument("--route", choices=("evidence", "rules"), default="evidence")
    args: argparse.Namespace = parser.parse_args()
    root: Path = Path(__file__).resolve().parents[1]
    facts: dict[str, object] = {"as_of": args.as_of} if args.as_of else {}
    open_turn = open_dialogue if args.route == "evidence" else open_rule_dialogue
    state: Dialogue = open_turn(root, args.question, facts, args.ollama_url, args.jev_model)
    _display(state)
    while True:
        try:
            line: str = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if line in {"/exit", "退出"}:
            break
        if line:
            state = continue_dialogue(root, state, line, args.ollama_url, args.jev_model)
            _display(state)


if __name__ == "__main__":
    main()
