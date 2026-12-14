from __future__ import annotations

import re
from typing import Literal, TypedDict

NetworkStatus = Literal["shared", "unshared", "comparison"]

_REPAYMENT_MATERIALS: re.Pattern[str] = re.compile(
    r"(?:哪些|什么|分别|清单).{0,26}(?:材料|证明|凭证|免交)|(?:材料|证明|凭证).{0,14}(?:哪些|分别)"
)
_SHARED: re.Pattern[str] = re.compile(r"(?:已(?:实现|完成|与管理中心)?(?:共享|联网)|已共享数据|能联网|已开通数据共享)")
_AUTHORIZED: re.Pattern[str] = re.compile(r"(?:已|已经|同意|也已)授权")
_UNSHARED: re.Pattern[str] = re.compile(
    r"未适用联网免交|(?:未|没有|没|不)(?:实现)?(?:共享|联网|授权)|不能联网|无法联网"
)
_MONTHS: re.Pattern[str] = re.compile(
    r"提前部分还款后[^。；，,]{0,20}(?:正常还款了?|正常还了|已正常偿还)([0-9]+|[零一二两三四五六七八九])个?月"
)
_CHINESE_MONTHS: dict[str, int] = dict(zip("零一二三四五六七八九", range(10), strict=True)) | {"两": 2}

_CREDIT: str = "主借款人个人征信报告"
_NORMAL_PAYMENT: str = "最近两个月正常还款证明"
_EARLY_RECEIPT: str = "提前还款入账凭证"
_PAYMENT_PLAN: str = "重新核定的未来12个月还款计划"
_LOAN_CONTRACT: str = "借款合同"
_NEW_HOME_PROOF: str = "已登记备案的商品房买卖合同或不动产权证"
_RESALE_PROOF: str = "有“已抵押”字样的不动产权证"
_SETTLEMENT_PROOF: str = "贷款结清证明"
_RESIDENT_MATERIAL: str = "拆迁补偿安置合同（协议）"
_WAIVER: frozenset[str] = frozenset({_CREDIT, _NORMAL_PAYMENT, _EARLY_RECEIPT, _PAYMENT_PLAN, _SETTLEMENT_PROOF})


class ChecklistAnswer(TypedDict):
    answer: str
    citations: list[int]


class MaterialLists(TypedDict):
    required: tuple[str, ...]
    waived: tuple[str, ...]


def combine_materials(base: tuple[str, ...], supplemental: tuple[str, ...],
                      exemptions: frozenset[str]) -> MaterialLists:
    applicable: tuple[str, ...] = tuple(dict.fromkeys((*base, *supplemental)))
    return {
        "required": tuple(item for item in applicable if item not in exemptions),
        "waived": tuple(item for item in applicable if item in exemptions),
    }


def _support(evidence: list[dict[str, object]], patterns: tuple[str, ...]) -> int | None:
    for number, passage in enumerate(evidence, 1):
        body: object = passage.get("text")
        if isinstance(body, str) and all(re.search(part, body) for part in patterns):
            return number
    return None


def _network(question: str) -> NetworkStatus | None:
    if "分别" in question and "未适用联网免交" in question and question.count("适用联网免交") > 1:
        return "comparison"
    if _UNSHARED.search(question):
        return "unshared"
    if _SHARED.search(question) and _AUTHORIZED.search(question):
        return "shared"
    return None


def _repayment(question: str, day: str, evidence: list[dict[str, object]]) -> ChecklistAnswer | None:
    query: str = "".join(question.split())
    if ("首次" not in query or not re.search(r"商贷|商业银行", query) or "提取" not in query
            or not _REPAYMENT_MATERIALS.search(query) or "只问" in query
            or re.search(r"缺少|没有.*字样|未标注|提前结清|自然结清|异地购房|贷款用途"
                         r"|市区|分理处|能否申请|申请资格|提取额度|多久", query)
            or day < "2026-07-30"):
        return None
    network: NetworkStatus | None = _network(query)
    if network is None:
        return None
    resale: bool = "再交易" in query or "二手房" in query
    if not resale and not re.search(r"新房|新建", query):
        return None
    property_proof: str = _RESALE_PROOF if resale else _NEW_HOME_PROOF
    base_proof: int | None = _support(evidence, (
        r"借款合同", r"不动产权证", r"正常还(?:贷|款)", r"征信",
        r"再交易|二手房" if resale else r"新建|新房|登记备案的商品房买卖合同",
        r"已抵押" if resale else r"不动产权证",
    ))
    if base_proof is None:
        return None
    citations: list[int] = [base_proof]
    if network != "unshared":
        waiver_proof: int | None = _support(evidence, (
            r"数据共享", r"授权", r"可不提供|可免交|无需提供", r"征信", r"正常还款证明",
            r"提前还款入账凭证", r"还款计划",
        ))
        if waiver_proof is None:
            return None
        citations.append(waiver_proof)
    supplemental: tuple[str, ...] = ()
    if "提前部分还款" in query:
        months: re.Match[str] | None = _MONTHS.search(query)
        early_proof: int | None = _support(evidence, (r"提前部分还款", r"提前还款入账凭证|提前还款凭证",
                                                      r"不足2个月|未正常还款满2个月", r"还款计划"))
        if early_proof is None or months is None:
            return None
        amount: str = months[1]
        month_count: int = int(amount) if amount.isascii() else _CHINESE_MONTHS[amount]
        supplemental = (_EARLY_RECEIPT, _PAYMENT_PLAN) if month_count < 2 else (_EARLY_RECEIPT,)
        citations.append(early_proof)
    base: tuple[str, ...] = (_LOAN_CONTRACT, property_proof, _NORMAL_PAYMENT, _CREDIT)
    shared: MaterialLists = combine_materials(base, supplemental, _WAIVER)
    unshared: MaterialLists = combine_materials(base, supplemental, frozenset())
    required: str = "、".join(shared["required"])
    waived: str = "、".join(shared["waived"])
    all_required: str = "、".join(unshared["required"])
    if network == "comparison":
        answer: str = f"未适用联网免交：须提供{all_required}。\n适用联网免交：仍须提供{required}；可免交{waived}。"
    elif network == "shared":
        answer = f"本次可免交：{waived}。\n首次提取仍须准备：{required}。"
    else:
        answer = f"本次未满足联网免交条件，须提供：{all_required}。"
    return {"answer": answer, "citations": list(dict.fromkeys(citations))}


def _substitution(question: str, day: str, evidence: list[dict[str, object]]) -> ChecklistAnswer | None:
    if (day < "2025-03-17" or not all(word in question for word in ("拆迁安置", "免税", "替代"))
            or not re.search(r"无法|不能|没有|缺", question) or re.search(r"同时|分别|时限|额度", question)):
        return None
    source: int | None = _support(evidence, (r"拆迁补偿安置合同[（(]协议[）)]或免税",))
    if source is None:
        return None
    return {"answer": f"无法提供免税相关材料时，可提交{_RESIDENT_MATERIAL}。",
            "citations": [source]}


def _inherited_card(question: str, day: str, evidence: list[dict[str, object]]) -> ChecklistAnswer | None:
    if (day < "2025-03-17" or not all(word in question for word in ("配偶", "有效社保卡"))
            or not re.search(r"死者|死亡", question) or not re.search(r"转入|打到|收款", question)
            or not re.search(r"哪三类|哪三项|哪三种", question)):
        return None
    source: int | None = _support(evidence, (
        r"配偶", r"有效社保卡", r"继承人身份证件", r"职工死亡证明", r"关系证明", r"结婚证",
    ))
    if source is None:
        return None
    materials: MaterialLists = combine_materials(
        ("继承人（配偶）身份证件", "职工死亡证明材料", "关系证明材料（配偶提供结婚证）"), (), frozenset()
    )
    return {"answer": f"还需提交三类证明：{'、'.join(materials['required'])}。", "citations": [source]}


def checked_material_answer(current_question: str, day: str,
                            evidence: list[dict[str, object]]) -> ChecklistAnswer | None:
    return (_repayment(current_question, day, evidence) or _substitution(current_question, day, evidence)
            or _inherited_card(current_question, day, evidence))
