from __future__ import annotations

import argparse
import json
import re
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast

from decisionrag.grounded import GroundedAnswer, answer_from_rules, score_rules
from decisionrag.jev import JEV_MODEL, Judgment, passage_judgments, select_item, select_options
from decisionrag.policy import FactAttribute, JudgmentConfig
from decisionrag.policy import (
    load_fact_attributes, load_judgment_config, policy_judgment, request_kind_judgment, select_policy_rules,
)
from decisionrag.retrieval import (
    RoutingPassage, load_knowledge, load_selected, query_hybrid, rank_policy_rules, routing_passages,
)
from decisionrag.rules import active, assess_rule, evaluate_expression, rule_attributes, rule_dependencies
from decisionrag.types import Candidate, Expression, Rule, RuleAssessment
from decisionrag.vectors import OLLAMA_URL, load_index


class Decision(TypedDict):
    item_id: str | None
    status: str
    answer: str
    facts: dict[str, object]
    missing_attributes: list[str]
    evidence: list[dict[str, object]]
    candidate_ids: list[str]
    policy_rules: NotRequired[tuple[str, ...]]
    routing_evidence_id: NotRequired[str]
    calculation_rule_id: NotRequired[str]
    common_policy: NotRequired[str]
    route: NotRequired[Literal["evidence"]]


class Profile(TypedDict):
    requirements: tuple[str, ...]
    outcome: str
    notes: tuple[str, ...]


PROFILES: dict[str, Profile] = {
    "departure": {"requirements": ("departure-eligibility",), "outcome": "departure-outcome",
                  "notes": ("departure-proof", "extraction-materials", "departure-interval")},
    "renovation": {"requirements": ("renovation-eligibility", "renovation-frequency"), "outcome": "renovation-cap",
                   "notes": ("renovation-material-gap", "renovation-interval-review")},
    "retirement": {"requirements": ("retirement-eligibility",), "outcome": "retirement-outcome",
                   "notes": ("retirement-proof", "retirement-interval")},
    "disability": {"requirements": ("disability-eligibility",), "outcome": "disability-outcome",
                   "notes": ("disability-proof", "disability-proof-current")},
    "rent": {"requirements": ("rent-eligibility", "rent-cycle"), "outcome": "rent-public", "notes": ()},
    "purchase": {"requirements": ("purchase-eligible", "purchase-valid-trade", "housing-interval"), "outcome": "purchase-new", "notes": ()},
    "repayment": {"requirements": ("repayment-eligible", "housing-interval"), "outcome": "repayment-annual", "notes": ()},
    "emigration": {"requirements": ("emigration-eligibility",), "outcome": "emigration-outcome", "notes": ("emigration-basis", "extraction-materials")},
    "assistance": {"requirements": ("assistance-eligibility",), "outcome": "assistance-basis", "notes": ("extraction-materials",)},
    "inheritance": {"requirements": ("inheritance-eligibility",), "outcome": "inheritance-basis", "notes": ()},
    "flexible": {"requirements": ("flexible-eligibility",), "outcome": "flexible-basis", "notes": ("extraction-materials",)},
    "construction": {"requirements": ("construction-eligibility", "housing-interval"), "outcome": "construction-outcome", "notes": ("extraction-materials",)},
    "elevator": {"requirements": ("elevator-eligibility", "housing-interval"), "outcome": "elevator-outcome", "notes": ("extraction-materials",)},
    "emergency": {"requirements": ("emergency-eligibility",), "outcome": "emergency-basis", "notes": ()},
    "certificate": {"requirements": ("certificate-eligibility",), "outcome": "certificate-basis", "notes": ()},
    "loan": {"requirements": (), "outcome": "loan-basis", "notes": ()},
}
PROFILE_VARIANTS: dict[str, tuple[str, dict[str, Profile]]] = {
    "inheritance": ("inheritance_kind", {
        "继承或受遗赠": {"requirements": ("inheritance-proof",), "outcome": "inheritance-standard", "notes": ()},
        "直系亲属收款至职工账户": {"requirements": ("inheritance-proof",), "outcome": "inheritance-relative", "notes": ()},
        "其他": {"requirements": ("inheritance-other",), "outcome": "inheritance-basis", "notes": ()},
    }),
    "construction": ("construction_kind", {
        "建造": {"requirements": (), "outcome": "construction-outcome", "notes": ("construction-build-proof",)},
        "翻建": {"requirements": (), "outcome": "construction-outcome", "notes": ("construction-rebuild-proof",)},
        "大修": {"requirements": ("construction-major",), "outcome": "construction-outcome", "notes": ("construction-major-proof",)},
    }),
    "emergency": ("emergency_kind", {
        "受灾租房": {"requirements": ("emergency-home",), "outcome": "emergency-rent", "notes": ("emergency-verification",)},
        "临时救助": {"requirements": ("emergency-aid-eligible",), "outcome": "emergency-relief", "notes": ("emergency-verification",)},
        "两者都有": {"requirements": (), "outcome": "emergency-overlap", "notes": ()},
        "其他": {"requirements": ("emergency-other",), "outcome": "emergency-basis", "notes": ()},
    }),
    "certificate": ("certificate_kind", {
        "本人": {"requirements": (), "outcome": "certificate-self", "notes": ()},
        "配偶代办": {"requirements": (), "outcome": "certificate-spouse", "notes": ()},
        "其他人员代办": {"requirements": (), "outcome": "certificate-agent", "notes": ()},
    }),
    "loan": ("loan_kind", {
        "新房": {"requirements": ("loan-basic", "loan-deposit", "loan-credit", "loan-history", "loan-term"), "outcome": "loan-new", "notes": ("loan-updated", "loan-old")},
        "二手房": {"requirements": ("loan-basic", "loan-deposit", "loan-credit", "loan-history", "loan-term", "loan-home-age"), "outcome": "loan-resale", "notes": ("loan-updated", "loan-old")},
        "提前还款": {"requirements": ("loan-early-active", "loan-early-overdue", "loan-early-payment"), "outcome": "loan-early", "notes": ()},
    }),
}
QUESTIONS: dict[str, str] = {
    "terminated": "是否已经与原单位解除或终止劳动关系？",
    "elsewhere": "离职后是否在异地继续缴存公积金？",
    "sealed_at": "公积金账户是哪一天封存的？",
    "restricted": "公积金账户目前是否处于限制提取期间？",
    "local_unpaid": "是否有尚未结清的长春市公积金贷款？",
    "self_owned": "这套住房是否为您或配偶拥有的自住住房？",
    "home_province": "住房位于哪个省？",
    "household_unpaid": "您和配偶是否有未结清的公积金贷款？",
    "purchase_date": "新房合同备案日或再交易住房过户日是哪一天？",
    "deed_start": "您从哪一天开始持有这套住房的不动产权证？",
    "other_home_used": "家庭是否已用另一套住房申请过装修提取？",
    "used_count": "您本人此前办理过几次装修提取？",
    "area": "房屋建筑面积是多少平方米？",
    "disability_proof": "是否已取得劳动能力鉴定委员会出具的完全丧失劳动能力鉴定结论？",
    "disability_termination_proof": "是否已取得单位出具的终止或解除劳动关系证明？",
    "retired": "您是否已经办理离休或退休？",
    "sealed": "住房公积金账户是否已经封存？",
    "rent_no_home": "您和配偶在缴存城市均无自有住房吗？",
    "renting_locally": "您是在缴存城市租房自住吗？",
    "rent_paid_months": "您已连续足额缴存了几个月公积金？",
    "rent_interval_met": "这次是首次申请租房提取，还是已距上次核定满12个月？请回答“首次”“已满”或“未满”。",
    "rent_type": "您租的是商品房，还是公租房（含保障性租赁住房）？",
    "rent_method": "您希望按定额、上月缴存额的12倍，还是按实际租金核定？",
    "rent_region": "您的缴存地是长春市区，还是公主岭、九台、双阳、榆树、农安、德惠或铁路电力分中心下辖分理处？",
    "rent_multi_child": "您家是否养育两个及以上子女？",
    "rent_special": "您是否属于新市民、年龄35周岁及以下的青年人，或养育两个及以上子女的家庭？",
    "rent_filed": "您能提供房屋租赁备案信息吗？",
    "rent_actual": "该年度实际房租支出是多少元？",
    "rent_monthly_contribution": "您和配偶上个月公积金缴存额合计多少元？",
    "housing_eligible": "您是否以本人或符合政策的配偶名下、拥有所有权的自住住房申请？涉及共有产权或配偶婚前业务，请先核实适用条件。",
    "housing_interval_met": "如上次以不同情形、贷款或住房提取，距上次是否已满12个月？没有这类记录可答“不涉及”。",
    "housing_local": "住房是否位于长春市行政区域内？",
    "purchase_kind": "您办的是新房、二手房、拍卖房、公有住房、拆迁安置房、保障性住房，还是新房首付款提取？",
    "purchase_paid_trade": "这套住房是否通过实际买卖取得？",
    "purchase_already_used": "您或配偶是否已就这套住房办理过购房提取？",
    "purchase_proof_date": "按适用材料，房屋产权登记、购房合同备案或具备相应购房提取条件的日期是哪一天？",
    "purchase_cap_base": "按本次房型适用的实际购房款或契税计税依据，金额是多少元？",
    "repay_lender": "这是长春市公积金贷款，还是商贷或其他非市公积金贷款？",
    "repay_kind": "您想办理按年提取、提前部分还款提取、结清提取、冲还贷，还是约定提取？",
    "repay_months": "这笔购房贷款已经正常还款几个月？",
    "repay_first": "这是该笔购房贷款首次按年提取吗？",
    "repay_previous_date": "这笔贷款上次按年提取是哪一天？",
    "repay_period_amount": "按此次提取对应期间计算的贷款本息额是多少元？",
    "repay_event_date": "实际提前部分还款或结清是哪一天？",
    "repay_cash_amount": "本次还款或结清实际用现金支付了多少元？",
    "repay_event_used": "您或配偶是否已就这笔提前还款或结清办理过提取？",
    "repay_linked": "您是否已授权且贷款机构能与管理中心联网共享该笔贷款数据？",
    "repay_overlap": "结清前是否在不足12个月内办理过按年提取？",
    "repay_repledged": "这套住房是否已经提取过公积金，且在原贷款结清后又重新抵押？",
    "emigration_settled": "您是否已出境定居？",
    "emigration_proof": "您持有出境定居签证或户籍注销材料，只有外国护照，还是均未取得？",
    "assistance_active": "您目前是否享受城镇最低生活保障？",
    "assistance_proof": "您能提供城镇低保资格材料吗？",
    "inheritance_death": "职工是否已死亡或被法院宣告死亡，且可以提供相应证明？",
    "inheritance_kind": "您是持有继承权或受遗赠权证明的人，还是使用死亡职工本人有效银行卡的配偶、父母或子女？",
    "inheritance_documents": "您能提供所选办理方式要求的申请人身份证件和证明材料吗？普通路径需权利证明及收款卡，亲属路径需关系证明及死亡职工名下的有效社保卡或储蓄卡。",
    "flexible_worker": "这个账户是否是以灵活就业人员身份缴存的？",
    "construction_kind": "您办理的是建造、翻建，还是经房屋安全鉴定的大修？",
    "construction_owned": "这套住房是否为您拥有所有权的自住住房？",
    "construction_grade": "房屋安全性是否鉴定为C级或D级？",
    "construction_documents": "能否提供对应业务材料？建造需规划许可和建房款发票，翻建需原产权证、翻建许可和费用发票，大修需产权证、房屋安全鉴定报告和费用发票。",
    "construction_ready": "您具备这次提取条件的日期是哪一天？",
    "construction_used": "是否已就同一事项办过这次提取？",
    "construction_cost": "建造、翻建或大修实际支付的费用是多少元？",
    "elevator_eligible_home": "加装电梯的住宅是否位于您的公积金缴存地，且产权人是您本人、配偶或双方父母之一？",
    "elevator_used": "您是否已就这次加装电梯申请过提取？",
    "elevator_registered": "这部电梯的特种设备使用登记证是哪一天下发的？",
    "elevator_cost": "您家实际分摊并支付了多少建设费用？财政补贴及运行、保养和维修费用不计入。",
    "emergency_kind": "您属于唯一自住住房因灾暂不能居住、需要租房，还是已获得政府临时救助？",
    "emergency_hardship": "突发事件是否造成了家庭生活严重困难？",
    "emergency_home": "受损住房是否是您和配偶在缴存城市的唯一自住住房，目前因灾暂不能居住且需要租房？",
    "emergency_date": "如果是受灾租房，灾害发生在哪一天？如果按临时救助提取，您在哪一天获得了救助？",
    "emergency_used": "您是否已经就同一获救助事项办理过这项提取？",
    "emergency_cost": "为应对此次突发事件实际支付了多少元？",
    "emergency_aid": "您就这一事项实际获得了多少元临时救助？",
    "certificate_local_deposit": "您的住房公积金是否由长春市住房公积金管理中心缴存，且这次是到异地申请住房贷款？",
    "certificate_kind": "您准备本人去办，还是由配偶或其他人员代办？",
    "loan_kind": "您要申请新房贷款、二手房贷款，还是咨询已发放贷款的提前还款？",
    "loan_active": "这笔长春市住房公积金贷款是否仍在贷款期内？",
    "loan_early_overdue": "这笔贷款是否还有尚未偿还的逾期款？",
    "loan_early_kind": "您打算提前还一部分，还是一次性结清全部贷款？",
    "loan_early_amount": "您打算提前部分还款多少元？",
    "loan_disqualified": "您或配偶是否存在实施细则第四条规定的拒贷情形，例如超过规定阈值的逾期、失信被执行、法院冻结公积金账户或处于违规提取限制贷款期？",
    "loan_history_ok": "家庭是否首次申请公积金贷款，或只用过一次且已结清？",
    "loan_capacity": "主借款人是否具有完全民事行为能力，且对所购自住住房拥有完全产权？",
    "loan_account_ok": "申请时，借款人公积金账户是否处于正常缴存状态？",
    "loan_months": "截至申请日，借款人连续足额缴存了几个月？",
    "loan_transfer": "是否因工作调动断缴不超过2个月，并已补齐欠缴及恢复逐月缴存，补缴后可认定的连续足额缴存期已达到6个月？",
    "loan_repayment_ok": "借款人是否收入稳定、信用良好并具备偿还贷款本息的能力？",
    "loan_down_paid": "是否具备适用规定比例的自筹资金？如比例不确定，可回复“不确定”。",
    "loan_term": "您希望申请多少整年的贷款？",
    "loan_home_age": "二手房房龄是多少整年？",
    "loan_collateral_home": "请确认是新建商品住房还是存量住房？",
    "loan_appraisal_price": "请提供住房评估价，并注明元或万元。",
    "loan_trade_price": "请提供房屋交易价。新建商品住房请以备案买卖合同的交易价为准，并注明元或万元。",
    "loan_male": "主借款人是男性吗？",
    "loan_maturity_age": "按拟申请期限，主借款人到贷款到期日是几周岁？",
    "loan_late_retirement": "您能否依据国家有关规定提供证明，说明实际退休年龄晚于法定退休年龄？",
}
ADDITIONAL_BOOLEANS: tuple[str, ...] = ("emigration_settled", "assistance_active", "assistance_proof", "inheritance_death", "inheritance_documents", "flexible_worker", "construction_owned", "construction_grade", "construction_documents", "construction_used", "elevator_eligible_home", "elevator_used", "emergency_hardship", "emergency_home", "emergency_used", "certificate_local_deposit", "loan_active", "loan_early_overdue", "loan_disqualified", "loan_history_ok", "loan_capacity", "loan_account_ok", "loan_transfer", "loan_repayment_ok", "loan_down_paid", "loan_male", "loan_late_retirement")
ADDITIONAL_COUNTS: tuple[str, ...] = ("loan_months", "loan_term", "loan_home_age", "loan_maturity_age")
COLLATERAL_PRICES: tuple[str, ...] = ("loan_appraisal_price", "loan_trade_price")
ADDITIONAL_AMOUNTS: tuple[str, ...] = (
    "construction_cost", "elevator_cost", "emergency_cost", "emergency_aid", "loan_early_amount", *COLLATERAL_PRICES,
)
ADDITIONAL_CHOICES: dict[str, set[str]] = {
    "emigration_proof": {"定居签证或户籍注销材料", "只有外国护照", "均未取得"},
    "loan_early_kind": {"部分还款", "全部结清"},
    "inheritance_kind": {"继承或受遗赠", "直系亲属收款至职工账户", "其他"},
    "construction_kind": {"建造", "翻建", "大修"},
    "emergency_kind": {"受灾租房", "临时救助", "两者都有", "其他"},
    "certificate_kind": {"本人", "配偶代办", "其他人员代办"},
    "loan_kind": {"新房", "二手房", "提前还款"},
    "loan_collateral_home": {"新建商品住房", "存量住房"},
    "loan_collateral_request": {"求值"},
}
RENT_CHOICES: dict[str, set[str]] = {
    "rent_type": {"商品房", "公租房"}, "rent_method": {"定额", "缴存额", "实际租金"},
    "rent_region": {"长春市区", "其他列明地区", "未列明"},
}
RENT_BOOLEANS: tuple[str, ...] = ("rent_no_home", "renting_locally", "rent_interval_met", "rent_multi_child", "rent_special", "rent_filed")
PURCHASE_TYPES: dict[str, str] = {
    "新房": "new", "二手房": "second", "拍卖房": "auction", "公有住房": "public",
    "拆迁安置房": "resettlement", "保障性住房": "affordable", "新房首付款": "downpayment",
}
HOUSING_CHOICES: dict[str, set[str]] = {
    "purchase_kind": set(PURCHASE_TYPES), "repay_lender": {"市公积金贷款", "非市公积金贷款"},
    "repay_kind": {"按年提取", "提前部分还款", "结清", "冲还贷", "约定提取"},
}
HOUSING_BOOLEANS: tuple[str, ...] = (
    "housing_eligible", "housing_interval_met", "housing_local", "purchase_paid_trade", "purchase_already_used",
    "repay_first", "repay_event_used", "repay_linked", "repay_overlap", "repay_repledged",
)
AMOUNT_KEYS: tuple[str, ...] = (
    "area", "balance", "rent_actual", "rent_monthly_contribution", "purchase_cap_base", "repay_period_amount", "repay_cash_amount",
)
DATE_LABELS: dict[str, str] = {
    "as_of": r"申请日期(?:是|为)|计划于|打算于|拟于",
    "sealed_at": r"(?:账户|公积金)(?:已)?封存(?:于|日是|日期是|日期为|是|为)?",
    "purchase_date": r"(?:合同备案|过户)(?:于|日是|日期是|日期为|是|为)?",
    "deed_start": r"(?:取得不动产权证|不动产权证取得日)(?:是|为|于)?",
    "purchase_proof_date": r"(?:产权登记日|不动产权证登记日|购房提取条件具备日)(?:是|为|于)?",
    "repay_previous_date": r"上次(?:按年)?提取(?:日|日期|时间)?(?:是|为|于)?",
    "repay_event_date": r"(?:提前部分还款|提前结清|已经结清|结清|还款发生)(?:日|日期|时间|在)?(?:是|为|于)?",
    "construction_ready": "具备提取条件(?:之日|日期)?(?:是|为|于)?",
    "elevator_registered": "登记证(?:下发日|下发日期|下发)(?:是|为|于)?",
    "emergency_date": "(?:灾害发生|取得临时救助|获得临时救助)(?:之日|日期)?(?:是|为|于)?",
}
DATE_TEXT: str = r"(?P<year>\d{4})[年/-](?P<month>\d{1,2})[月/-](?P<day>\d{1,2})日?"
PROVINCES: str = (
    r"(?:吉林|辽宁|黑龙江|河北|河南|山东|山西|陕西|甘肃|青海|四川|湖北|湖南|安徽|江西|江苏|浙江|福建|"
    r"广东|海南|贵州|云南|台湾)省|(?:北京|天津|上海|重庆)市|内蒙古自治区|广西壮族自治区|"
    r"宁夏回族自治区|新疆维吾尔自治区|西藏自治区|香港特别行政区|澳门特别行政区"
)


def _amount(text: str, key: str, pattern: str) -> tuple[str, str] | None:
    matches: list[re.Match[str]] = list(re.finditer(pattern, text))
    values: set[str] = {
        str(Decimal(match["number"]) * (10000 if match["unit"] == "万" else 1))
        for match in matches
    }
    return (key, values.pop()) if len(values) == 1 else None


def _collateral_facts(text: str) -> dict[str, object]:
    if "抵押物价值" not in text:
        return {}
    prices: dict[str, object] = dict(
        match for match in (
            _amount(text, "loan_appraisal_price", r"评估价(?:格|值)?[为是：: ]*(?P<number>-?\d+(?:\.\d+)?)\s*(?:(?P<unit>万)元?|元)"),
            _amount(text, "loan_trade_price", r"(?:交易价(?:格)?|成交价(?:格)?|(?:合同|备案)价(?:格)?|买卖合同(?:中)?(?:房屋)?价格)[为是：: ]*(?P<number>-?\d+(?:\.\d+)?)\s*(?:(?P<unit>万)元?|元)"),
        ) if match is not None
    )
    kinds: list[str] = [
        kind for pattern, kind in ((r"新建商品住?房|新房", "新建商品住房"), (r"存量(?:住房|房)|二手(?:住房|房)", "存量住房"))
        if re.search(pattern, text)
    ]
    if len(kinds) == 1:
        prices["loan_collateral_home"] = kinds[0]
    if re.search(r"抵押物价值.{0,12}(?:多少|几[万元]|算一下|帮我算)|(?:算一下|帮我算).{0,12}抵押物价值", text):
        prices["loan_collateral_request"] = "求值"
    return prices


def extract_facts(text: str, supplied: dict[str, object]) -> dict[str, object]:
    facts: dict[str, object] = _collateral_facts(text)
    for key, label in DATE_LABELS.items():
        dates: set[str] = {
            date(int(match["year"]), int(match["month"]), int(match["day"])).isoformat()
            for match in re.finditer(f"(?:{label})[：: ]*{DATE_TEXT}", text)
        }
        if key == "as_of":
            dates.update(
                date(int(match["year"]), int(match["month"]), int(match["day"])).isoformat()
                for match in re.finditer(rf"(?:在|于)\s*{DATE_TEXT}\s*(?:提出)?申请", text)
            )
        if key == "sealed_at":
            dates.update(
                date(int(match["year"]), int(match["month"]), int(match["day"])).isoformat()
                for match in re.finditer(rf"(?:账户|公积金)(?:是|于)?\s*{DATE_TEXT}\s*(?:已经|已)?封存", text)
            )
        if len(dates) == 1:
            facts[key] = dates.pop()
    if re.search(r"(?:公积金)?账户(?:没有限制|未受限|不在限制提取期间)(?=[，、。；,.!?！？;]|$)", text):
        facts["restricted"] = False
    areas: set[str] = set(re.findall(r"(?:建筑面积|房屋面积)[为是：: ]*(\d+(?:\.\d+)?)\s*(?:平方米|平米|㎡)", text))
    if len(areas) == 1:
        facts["area"] = areas.pop()
    provinces: set[str] = {
        "吉林省" if match[1] == "吉林" else match[1]
        for match in re.finditer(rf"(?:房屋|住房|房子)?(?:在|位于)({PROVINCES}|吉林)", text)
    }
    if len(provinces) == 1:
        facts["home_province"] = provinces.pop()
    explicit_departure: bool = bool(
        re.search(r"(?:^|[，,。；;])我(?:正常|刚|已经|已)?(?:离职|辞职|与单位解除劳动关系)(?:半年|了|[一二三四五六七八九十0-9]+个?月)", text)
        and not re.search(r"如果|假如|假设", text)
    )
    if explicit_departure:
        facts["terminated"] = True
    for measure in (
        _amount(text, "purchase_cap_base", rf"(?:购房款|购房金额|契税计税(?:依据|金额)?)[为是：: ]*(?P<number>\d+(?:\.\d+)?)\s*(?P<unit>万)?元?"),
        _amount(text, "repay_period_amount", rf"(?:还本付息额|还款本息|还贷本息)[为是：: ]*(?P<number>\d+(?:\.\d+)?)\s*(?P<unit>万)?元?"),
        _amount(text, "repay_cash_amount", rf"(?:现金(?:实际)?支付|实际现金支付|现金结清金额)[为是：: ]*(?P<number>\d+(?:\.\d+)?)\s*(?P<unit>万)?元?"),
        _amount(text, "construction_cost", rf"(?:建造|翻建|大修)(?:费用|成本|支出)[为是：: ]*(?P<number>\d+(?:\.\d+)?)\s*(?P<unit>万)?元?"),
        _amount(text, "elevator_cost", r"(?:(?P<label>(?:电梯)?(?:分摊费用|实际分摊|支付的建设费用|本户实际出资))[为是：: ]*)?(?<![\d.])(?P<number>\d+(?:\.\d+)?)\s*(?P<unit>万)?元?(?(label)|(?:是|为)本户实际出资)"),
        _amount(text, "emergency_aid", r"(?:临时救助金额|实际获得的救助|获得(?:政府)?临时救助)[为是：: ]*(?P<number>\d+(?:\.\d+)?)\s*(?P<unit>万)?元?"),
        _amount(text, "emergency_cost", r"(?:突发事件实际支出|应急实际支付|同一事项实际(?:花费|支出|支付))[为是：: ]*(?P<number>\d+(?:\.\d+)?)\s*(?P<unit>万)?元?"),
    ):
        if measure:
            facts[measure[0]] = measure[1]
    loan_months: set[str] = set(re.findall(r"(?:连续足额缴存|连续缴存)(?:了)?(\d+)个?月", text))
    if len(loan_months) == 1:
        facts["loan_months"] = int(loan_months.pop())
    construction_kinds: list[str] = [
        kind for pattern, kind in ((r"翻建|拆除重建", "翻建"), (r"大修|结构加固", "大修"),
                                   (r"建造|自建", "建造"))
        if re.search(pattern, text)
    ]
    if len(construction_kinds) == 1:
        facts["construction_kind"] = construction_kinds[0]
    purchase_kinds: list[str] = [
        kind for term, kind in (("新房首付款", "新房首付款"), ("二手房", "二手房"), ("拍卖房", "拍卖房"),
                                ("拆迁安置房", "拆迁安置房"), ("公有住房", "公有住房"),
                                ("保障性住房", "保障性住房"), ("新房", "新房"))
        if term in text
    ]
    if len(purchase_kinds) == 1:
        facts["purchase_kind"] = purchase_kinds[0]
    repayment_kinds: list[str] = [
        kind for pattern, kind in (
            (r"提前部分还款|提前还了?一部分", "提前部分还款"),
            (r"提前结清|已经结清|自然结清|结清了|结清后", "结清"),
            (r"冲还贷", "冲还贷"), (r"约定提取", "约定提取"), (r"按年提取", "按年提取"),
        ) if re.search(pattern, text)
    ]
    if len(repayment_kinds) == 1:
        facts["repay_kind"] = repayment_kinds[0]
    if re.search(r"商贷|商业(?:性|银行)?(?:购房|住房)?贷款", text) and "组合贷" not in text:
        facts["repay_lender"] = "非市公积金贷款"
    elif "长春市公积金贷款" in text:
        facts["repay_lender"] = "市公积金贷款"
    if "公积金贷款" in text:
        loan_kinds: list[str] = [kind for term, kind in (("二手房", "二手房"), ("新房", "新房"), ("商品房", "新房"))
                                 if term in text]
        if len(set(loan_kinds)) == 1:
            facts["loan_kind"] = loan_kinds[0]
    if "公租房" in text or "保障性租赁住房" in text:
        if "商品房" not in text:
            facts["rent_type"] = "公租房"
    elif re.search(r"租(?:住|的)(?:是)?商品房", text):
        facts["rent_type"] = "商品房"
    if re.search(r"(?:我)?(?:已|已经)?(?:退休|离休)了", text) and not re.search(r"如果|假如|假设|快|还没|明年|准备|打算|差点|就|要", text):
        facts["retired"] = True
    for key, value in supplied.items():
        if key == "as_of" or value is not None:
            facts[key] = value
        else:
            facts.pop(key, None)
    validate_facts(facts)
    return facts


BOOLEAN_KEYS: tuple[str, ...] = (
    "terminated", "elsewhere", "restricted", "local_unpaid", "self_owned", "household_unpaid",
    "other_home_used", "retired", "sealed", "disability_proof", "disability_termination_proof", *RENT_BOOLEANS, *HOUSING_BOOLEANS,
    *ADDITIONAL_BOOLEANS,
)
COUNT_KEYS: tuple[str, ...] = ("used_count", "rent_paid_months", "repay_months", *ADDITIONAL_COUNTS)
AMOUNT_ATTRIBUTE_KEYS: tuple[str, ...] = ("area", *AMOUNT_KEYS[1:], *ADDITIONAL_AMOUNTS)
CHOICE_VALUES: dict[str, set[str]] = {**RENT_CHOICES, **HOUSING_CHOICES, **ADDITIONAL_CHOICES}
CHOICE_VALUES["home_province"] = {
    "吉林省", "辽宁省", "黑龙江省", "河北省", "河南省", "山东省", "山西省", "陕西省", "甘肃省", "青海省",
    "四川省", "湖北省", "湖南省", "安徽省", "江西省", "江苏省", "浙江省", "福建省", "广东省", "海南省",
    "贵州省", "云南省", "台湾省", "北京市", "天津市", "上海市", "重庆市", "内蒙古自治区", "广西壮族自治区",
    "宁夏回族自治区", "新疆维吾尔自治区", "西藏自治区", "香港特别行政区", "澳门特别行政区",
}


def validate_facts(facts: dict[str, object]) -> None:
    for key in BOOLEAN_KEYS:
        if key in facts and type(facts[key]) is not bool:
            raise ValueError(f"{key} 必须是 JSON 布尔值")
    for key in DATE_LABELS:
        if key in facts:
            value: object = facts[key]
            if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
                raise ValueError(f"{key} 必须使用 YYYY-MM-DD 日期")
    for key in (*AMOUNT_KEYS, *ADDITIONAL_AMOUNTS):
        if key in facts:
            try:
                number: Decimal = Decimal(str(facts[key]))
            except InvalidOperation as error:
                raise ValueError(f"{key} 必须是数值") from error
            if not number.is_finite() or number < 0 or ((key == "area" or key in COLLATERAL_PRICES) and number == 0):
                raise ValueError(f"{key} 必须是有效的金额或正面积")
    for key in ("used_count", "rent_paid_months", "repay_months", *ADDITIONAL_COUNTS):
        if key in facts:
            count: object = facts[key]
            if type(count) is not int or count < 0:
                raise ValueError(f"{key} 必须是非负整数")
    for key, choices in CHOICE_VALUES.items():
        if key in facts and (not isinstance(facts[key], str) or facts[key] not in choices):
            raise ValueError(f"{key} 取值不在可选范围内")
    if "home_province" in facts and not isinstance(facts["home_province"], str):
        raise ValueError("home_province 必须是省级行政区名称")


def missing_for(expression: Expression, facts: dict[str, object]) -> list[str]:
    state: object = evaluate_expression(expression, facts)
    if state is True or state is False:
        return []
    keys: list[str] = list(dict.fromkeys(
        key for arg in expression.get("args", []) for key in missing_for(arg, facts)
    ))
    if "attribute" in expression:
        keys.append(expression["attribute"])
    if expression.get("op") == "elapsed_calendar":
        keys.extend([expression["start"], expression["end"]])
    return [key for key in keys if key not in facts]


def _result(candidate: Candidate, facts: dict[str, object], status: str, answer: str,
            missing: list[str], decided_by: list[Rule]) -> Decision:
    identifiers: set[str] = {identifier for rule in decided_by for identifier in rule["evidence_ids"]}
    return {"item_id": candidate["item_id"], "status": status, "answer": answer, "facts": facts,
            "missing_attributes": missing, "candidate_ids": [candidate["item_id"]],
            "evidence": [source for source in candidate["evidence"] if source["id"] in identifiers]}


def _rent_result(candidate: Candidate, facts: dict[str, object], rules: dict[str, Rule],
                 reviewed: list[Rule]) -> Decision:
    def ask(keys: list[str], basis: list[Rule]) -> Decision:
        return _result(candidate, facts, "需补充信息", " ".join(QUESTIONS[key] for key in keys), keys, [*reviewed, *basis])

    if "rent_type" not in facts:
        return ask(["rent_type"], [])
    notes: list[Rule] = []
    if facts["rent_type"] == "公租房":
        outcome: Rule = rules["rent-public"]
        label: str = "按所提供的实际支出计算，政策核定额度为"
    else:
        conflict: Rule = rules["rent-market-conflict"]
        if not active(conflict, cast(str, facts["as_of"])):
            return _result(candidate, facts, "需人工核查", "当前申请日期早于2025年5月7日，需要核查当时适用的商品房额度。", [], [conflict, *reviewed])
        notes = [rules["rent-market-sources"]]
        if "rent_method" not in facts:
            return ask(["rent_method"], [conflict])
        if facts["rent_method"] == "定额":
            if "rent_region" not in facts:
                return ask(["rent_region"], [conflict])
            if facts["rent_region"] == "未列明":
                return _result(candidate, facts, "需人工核查", "该缴存机构的定额需要向管理中心核查。", [], [conflict, *reviewed])
            if "rent_multi_child" not in facts:
                return ask(["rent_multi_child"], [conflict])
            zone: str = "urban" if facts["rent_region"] == "长春市区" else "other"
            family: str = "multi" if facts["rent_multi_child"] is True else "standard"
            outcome = rules[f"rent-fixed-{zone}-{family}"]
            notes.append(conflict)
        else:
            prerequisites: list[Rule] = [rules["rent-special-group"]]
            if facts["rent_method"] == "实际租金":
                prerequisites.append(rules["rent-filing"])
            conditions: list[tuple[Rule, object]] = [
                (rule, evaluate_expression(rule["condition"], facts)) for rule in prerequisites
            ]
            failed: list[Rule] = [rule for rule, state in conditions if state is False]
            if failed:
                return _result(candidate, facts, "不符合", "所选计算方式的条件未满足。" + " ".join(rule["result"] for rule in failed)
                               + "可另行核查是否适用定额提取。", [], [*reviewed, *failed])
            missing: list[str] = [key for rule, _ in conditions for key in missing_for(rule["condition"], facts)]
            if missing:
                return ask(missing, prerequisites)
            notes.extend(prerequisites)
            outcome = rules["rent-actual-market" if facts["rent_method"] == "实际租金" else "rent-contribution"]
        label = "按所选方式计算，家庭年度政策核定上限为"
    assessment = assess_rule(outcome, facts)
    if assessment["missing_attributes"]:
        return ask(assessment["missing_attributes"], [outcome, *notes])
    answer: str = " ".join([f"{label} {assessment['value']} 元。", outcome["result"], *(rule["result"] for rule in notes)])
    return _result(candidate, facts, "符合已核实条件", answer, [], [*reviewed, outcome, *notes])


def _housing_checks(candidate: Candidate, facts: dict[str, object], rules: list[Rule],
                    basis: list[Rule]) -> Decision | None:
    for rule in rules:
        condition: Expression = rule["condition"]
        state: object = evaluate_expression(condition, facts)
        if state is False:
            return _result(candidate, facts, "不符合", "当前未满足这条申请条件。" + rule["result"], [], [rule, *basis])
        if state is not True:
            missing: list[str] = missing_for(condition, facts)
            return _result(candidate, facts, "需补充信息", " ".join(QUESTIONS[key] for key in missing), missing, [rule, *basis])
    return None


def _housing_amount(candidate: Candidate, facts: dict[str, object], outcome: Rule,
                    basis: list[Rule], label: str, amount_question: str | None) -> Decision:
    assessment = assess_rule(outcome, facts)
    missing: list[str] = assessment["missing_attributes"]
    if missing:
        question: str = amount_question or " ".join(QUESTIONS[key] for key in missing)
        return _result(candidate, facts, "需补充信息", question, missing, [outcome, *basis])
    if "formula" in outcome and assessment["value"] is None:
        return _result(candidate, facts, "需人工核查", outcome["result"], [], [outcome, *basis])
    notes: list[str] = [
        rule["result"] for rule in basis if rule["type"] in {"专项材料", "一般限制"}
    ]
    amount: str = f"{label} {assessment['value']} 元。" if assessment["value"] is not None else ""
    return _result(candidate, facts, "符合已核实条件", " ".join([amount + outcome["result"], *notes]), [], [outcome, *basis])


def _purchase_result(candidate: Candidate, facts: dict[str, object], rules: dict[str, Rule],
                     basis: list[Rule]) -> Decision:
    kind: str = cast(str, facts["purchase_kind"])
    outcome: Rule = rules[f"purchase-{PURCHASE_TYPES[kind]}"]
    timing: Rule = rules["purchase-timing-review"]
    if "purchase_proof_date" not in facts:
        return _result(candidate, facts, "需补充信息", QUESTIONS["purchase_proof_date"], ["purchase_proof_date"], [outcome, timing])
    if cast(str, facts["purchase_proof_date"]) > cast(str, facts["as_of"]):
        return _result(candidate, facts, "不符合", "申请日尚未到达该住房的提取条件起算日期。", [], [outcome])
    if kind == "二手房":
        wait: Rule = rules["purchase-second-wait"]
        checked: Decision | None = _housing_checks(candidate, facts, [wait], [outcome])
        if checked is not None:
            return checked
        basis = [*basis, wait]
    if kind != "拍卖房" and evaluate_expression(timing["condition"], facts) is True:
        return _result(candidate, facts, "需人工核查", timing["result"], [], [timing, outcome])
    amount_question: str = (
        "这套住房的契税计税依据金额是多少元？" if kind in {"二手房", "拍卖房"} else "实际支付的购房款是多少元？"
    )
    return _housing_amount(candidate, facts, outcome, [*basis, timing, rules["housing-balance"]],
                           "本次房型对应的购房款口径上限为", amount_question)


def _repayment_result(candidate: Candidate, facts: dict[str, object], rules: dict[str, Rule],
                      basis: list[Rule]) -> Decision:
    kind: str = cast(str, facts["repay_kind"])
    municipal: bool = facts["repay_lender"] == "市公积金贷款"
    materials: Rule = rules["repayment-contract-materials"]
    balance: Rule = rules["housing-balance"]

    def ask(key: str, rule: Rule) -> Decision:
        return _result(candidate, facts, "需补充信息", QUESTIONS[key], [key], [rule, *basis])

    if municipal and kind in {"按年提取", "冲还贷"}:
        outcome: Rule = rules["repayment-offset"]
        return _housing_amount(candidate, facts, outcome, basis, "", None)
    if kind == "冲还贷" or (municipal and kind in {"约定提取", "提前部分还款"}):
        offset: Rule = rules["repayment-offset"]
        return _result(candidate, facts, "需人工核查", "所选方式与贷款类型需要核实。" + offset["result"], [], [offset, *basis])
    if kind == "约定提取":
        agreement: Rule = rules["repayment-agreement"]
        checked: Decision | None = _housing_checks(candidate, facts, [agreement], [*basis, materials])
        return checked or _housing_amount(candidate, facts, agreement, [*basis, materials], "", None)
    if kind == "按年提取":
        start: Rule = rules["repayment-annual-start"]
        checked = _housing_checks(candidate, facts, [start], basis)
        if checked is not None:
            return checked
        outcome = rules["repayment-annual"]
        if "repay_first" not in facts:
            return ask("repay_first", outcome)
        if facts["repay_first"] is True:
            normal_months: int = cast(int, facts["repay_months"])
            period: int = 12 * (normal_months // 12 + 1)
            question: str = f"还款计划上未来 {period} 个月的应还本息合计是多少元？"
        else:
            repeat: Rule = rules["repayment-annual-repeat"]
            checked = _housing_checks(candidate, facts, [repeat], basis)
            if checked is not None:
                return checked
            basis = [*basis, repeat]
            question = "请按上次提取至申请日的整年数，提供对应的已还本息金额。"
        return _housing_amount(candidate, facts, outcome, [*basis, start, materials, balance],
                               "本次对应期间的本息口径上限为", question)
    window: Rule = rules["repayment-event-date"]
    once: Rule = rules["repayment-event-once"]
    checked = _housing_checks(candidate, facts, [window, once], basis)
    if checked is not None:
        return checked
    basis = [*basis, window, once, balance]
    if kind == "提前部分还款":
        return _housing_amount(candidate, facts, rules["repayment-early-part"],
                               [*basis, materials, rules["repayment-early-materials"]],
                               "本次提前部分还款的现金口径上限为", None)
    settlement: Rule = rules["repayment-settlement"]
    if not municipal:
        return _result(candidate, facts, "需人工核查", settlement["result"] + materials["result"], [], [settlement, materials, *basis])
    if "repay_overlap" not in facts:
        return ask("repay_overlap", settlement)
    if facts["repay_overlap"] is True:
        return _result(candidate, facts, "需人工核查", settlement["result"], [], [settlement, *basis])
    return _housing_amount(candidate, facts, rules["repayment-municipal-cash"], basis, "本次市公积金贷款现金结清的上限为", None)


def _housing_result(candidate: Candidate, facts: dict[str, object], rules: dict[str, Rule],
                    basis: list[Rule]) -> Decision:
    item: str = candidate["item_id"]
    for key in (("purchase_kind", "housing_local") if item == "purchase" else ("housing_local", "repay_lender", "repay_kind", "repay_repledged")):
        if key not in facts:
            return _result(candidate, facts, "需补充信息", QUESTIONS[key], [key], basis)
    review: Rule = rules[f"{item}-local-review"]
    if facts["housing_local"] is False:
        return _result(candidate, facts, "需人工核查", review["result"], [], [review, *basis])
    if item == "purchase":
        return _purchase_result(candidate, facts, rules, basis)
    repledged: Rule = rules["repayment-repeat-property"]
    if facts["repay_repledged"] is True:
        return _result(candidate, facts, "不符合", repledged["result"], [], [repledged, *basis])
    return _repayment_result(candidate, facts, rules, [*basis, repledged])


def _loan_limits(candidate: Candidate, facts: dict[str, object], rules: dict[str, Rule], day: str) -> Decision | None:
    current: Rule = rules["loan-updated"]
    term: int = cast(int, facts["loan_term"])
    home_age: int = cast(int, facts["loan_home_age"]) if facts["loan_kind"] == "二手房" else 0
    if not active(current, day):
        old: Rule = rules["loan-old"]
        if term > 30 or term + home_age > 40:
            return _result(candidate, facts, "不符合", old["result"], [], [old])
        return _result(candidate, facts, "需人工核查", "历史申请须按当时适用的法定退休日期核对贷款到期日。 " + old["result"], [], [old])
    if term > 40 or term + home_age > 50:
        return _result(candidate, facts, "不符合", current["result"], [], [current])
    keys: list[str] = [key for key in ("loan_male", "loan_maturity_age") if key not in facts]
    if not keys:
        maximum_age: int = 68 if facts["loan_male"] is True else 63
        if cast(int, facts["loan_maturity_age"]) <= maximum_age:
            return None
        if "loan_late_retirement" not in facts:
            keys = ["loan_late_retirement"]
        elif facts["loan_late_retirement"] is True:
            return _result(candidate, facts, "需人工核查", "请提交延迟退休证明，由管理中心核定可延长的期限。 " + current["result"], [], [current])
        else:
            return _result(candidate, facts, "不符合", current["result"], [], [current])
    return _result(candidate, facts, "需补充信息", " ".join(QUESTIONS[key] for key in keys), keys, [current])


def evaluate_item(candidate: Candidate, rules: list[Rule], facts: dict[str, object]) -> Decision:
    item_id: str = candidate["item_id"]
    profile: Profile | None = PROFILES.get(item_id)
    if profile is None:
        return _result(candidate, facts, "需人工核查", f"匹配到{candidate['name']}，该事项请按政策原文核实办理条件。", [],
                       [rule for rule in rules if item_id in rule["item_ids"]])
    relevant: dict[str, Rule] = {rule["id"]: rule for rule in rules if item_id in rule["item_ids"]}
    day: str = cast(str, facts["as_of"])
    variants: tuple[str, dict[str, Profile]] | None = PROFILE_VARIANTS.get(item_id)
    if variants:
        attribute, options = variants
        if attribute not in facts:
            return _result(candidate, facts, "需补充信息", QUESTIONS[attribute], [attribute],
                           [relevant[item_id + "-basis"]])
        variant: Profile = options[cast(str, facts[attribute])]
        profile = {"requirements": (*profile["requirements"], *variant["requirements"]),
                   "outcome": variant["outcome"], "notes": (*profile["notes"], *variant["notes"])}
    required: list[Rule] = [relevant[key] for key in profile["requirements"]]
    inactive: list[Rule] = [rule for rule in required if not active(rule, day)]
    if inactive:
        return _result(candidate, facts, "需人工核查", f"{day} 不在当前资料所载的{candidate['name']}规则适用期内，需核查当日政策。", [], inactive)
    applicable: dict[str, Rule] = {key: rule for key, rule in relevant.items() if active(rule, day)}
    if item_id == "purchase" and facts.get("purchase_kind") == "新房首付款":
        downpayment: Rule = relevant["purchase-downpayment"]
        return _result(candidate, facts, "需人工核查", downpayment["result"], [], [downpayment])
    exceptions: list[Rule] = [
        rule for rule in applicable.values() if rule.get("exception_to") and rule["review_status"] == "原文核对"
        and evaluate_expression(rule.get("condition", {}), facts) is True
    ]
    excluded: set[str] = {key for rule in exceptions for key in rule.get("exception_to", [])}
    missing: list[str] = []
    reviewed: list[Rule] = []
    manual: list[Rule] = []
    for key, rule in applicable.items():
        if key == "housing-loan-priority" and item_id == "repayment" and facts.get("repay_lender") != "非市公积金贷款":
            continue
        if key in excluded or (rule not in required and (rule["type"] != "通用限制" or "condition" not in rule)):
            continue
        condition: Expression = rule["condition"]
        state: object = evaluate_expression(condition, facts)
        reviewed.append(rule)
        if state is (False if rule in required else True):
            if rule["review_status"] == "原文核对":
                prefix: str = "当前未满足这条申请条件。" if rule in required else ""
                return _result(candidate, facts, "不符合", prefix + rule["result"], [], [rule])
            manual.append(rule)
        missing.extend(missing_for(condition, facts))
    if manual:
        return _result(candidate, facts, "需人工核查", " ".join(rule["result"] for rule in manual), [], manual)
    if missing:
        keys: list[str] = list(dict.fromkeys(missing))
        return _result(candidate, facts, "需补充信息", " ".join(QUESTIONS[key] for key in keys), keys, reviewed)
    if item_id == "rent":
        return _rent_result(candidate, facts, relevant, reviewed)
    if item_id in {"purchase", "repayment"}:
        return _housing_result(candidate, facts, relevant, reviewed)
    outcome: Rule = relevant[profile["outcome"]]
    dependencies: list[Rule] = rule_dependencies(tuple(outcome.get("depends_on", [])), relevant)
    if not active(outcome, day) or any(
        not active(rule, day) or rule["review_status"] != "原文核对"
        or evaluate_expression(rule.get("condition", {}), facts) is not True for rule in dependencies
    ):
        return _result(candidate, facts, "需人工核查", "需核查办理结果和额度规则的适用条件。", [], [outcome, *dependencies])
    if outcome["review_status"] != "原文核对":
        return _result(candidate, facts, "需人工核查", outcome["result"], [], [*reviewed, outcome])
    if item_id == "loan" and facts.get("loan_kind") in {"新房", "二手房"}:
        limits: Decision | None = _loan_limits(candidate, facts, relevant, day)
        if limits:
            return limits
    assessment = assess_rule(outcome, facts)
    value: object = assessment["value"]
    if item_id == "renovation" and value is None:
        return _result(candidate, facts, "需补充信息", QUESTIONS["area"], ["area"], [outcome, *reviewed])
    notes: list[Rule] = [applicable[key] for key in profile["notes"] if key in applicable]
    answer: str = outcome["result"]
    if item_id == "renovation":
        answer = f"按所给建筑面积，夫妻合计政策核定上限为 {value} 元。{answer}"
    answer += " " + " ".join(rule["result"] for rule in notes)
    if item_id in {"construction", "elevator", "emergency"} and "formula" in outcome:
        if value is None:
            keys = assessment["missing_attributes"]
            return _result(candidate, facts, "需补充信息", " ".join(QUESTIONS[key] for key in keys),
                           keys, [*reviewed, outcome])
        answer = f"按您提供的金额，政策核定上限为 {max(Decimal(0), cast(Decimal, value))} 元。{answer}"
    status: str = "可申请办理" if item_id == "certificate" else "符合已核实条件"
    return _result(candidate, facts, status, answer.strip(), [], [*reviewed, outcome, *notes])


def _policy_condition(scope: list[Rule], facts: dict[str, object]) -> bool | None:
    states: list[object] = [evaluate_expression(rule.get("condition", {}), facts) for rule in scope]
    if any(state is False for state in states):
        return False
    return True if all(state is True for state in states) else None


def _collateral_result(candidate: Candidate, rules: list[Rule], facts: dict[str, object], basis: Rule) -> Decision:
    kinds: dict[str, str] = {
        "新建商品住房": "loan-collateral-new-price", "存量住房": "loan-collateral-resale-price",
    }
    formula_id: str | None = kinds.get(cast(str, facts.get("loan_collateral_home")))
    if formula_id is None:
        return _result(candidate, facts, "需补充信息", QUESTIONS["loan_collateral_home"], ["loan_collateral_home"], [basis])
    formula: Rule = next(rule for rule in rules if rule["id"] == formula_id)
    assessment: RuleAssessment = assess_rule(formula, facts)
    missing: list[str] = assessment["missing_attributes"]
    if missing:
        return _result(candidate, facts, "需补充信息", " ".join(QUESTIONS[key] for key in missing), missing, [basis])
    value: object = assessment["value"]
    if not isinstance(value, Decimal):
        raise ValueError(f"抵押物价值无法求值：{formula_id}")
    display: Decimal = value / Decimal(10000) if value >= 10000 else value
    amount: str = format(display.normalize(), "f")
    unit: str = "万元" if value >= 10000 else "元"
    result: Decision = _result(candidate, facts, "政策答复",
                               f"按第八条计算，抵押物价值为{amount}{unit}。{formula['result']}", [], [basis, formula])
    return {**result, "calculation_rule_id": formula_id}


def evaluate_request(candidate: Candidate, rules: list[Rule], facts: dict[str, object], rule_ids: tuple[str, ...]) -> Decision:
    if not rule_ids:
        return evaluate_item(candidate, rules, facts)
    by_id: dict[str, Rule] = {rule["id"]: rule for rule in rules if candidate["item_id"] in rule["item_ids"]}
    basis: list[Rule] = [by_id[key] for key in rule_ids]
    day: str = cast(str, facts["as_of"])
    selected: tuple[str, ...] = tuple(rule["id"] for rule in basis if active(rule, day))
    if not selected:
        return _result(candidate, facts, "需人工核查", "请核查申请日适用的政策，当前归档未提供该日期的对应答复。", [], basis)
    if "loan-collateral-value" in selected and (
        facts.get("loan_collateral_request") == "求值" or any(key in facts for key in COLLATERAL_PRICES)
    ):
        return _collateral_result(candidate, rules, facts, by_id["loan-collateral-value"])
    applicable: list[Rule] = rule_dependencies(selected, by_id)
    related_ids: set[str] = {rule["id"] for rule in applicable}
    exceptions: list[Rule] = [
        rule for rule in by_id.values()
        if related_ids.intersection(rule.get("exception_to", [])) and rule["id"] not in related_ids
        and active(rule, day) and _policy_condition(rule_dependencies((rule["id"],), by_id), facts) is not False
    ]
    all_rules: list[Rule] = rule_dependencies((*selected, *(rule["id"] for rule in exceptions)), by_id)
    if any(not active(rule, day) for rule in all_rules):
        current: list[Rule] = [rule for rule in all_rules if active(rule, day)]
        return _result(candidate, facts, "需人工核查", "当前归档缺少申请日有效的前提规则，请向管理中心核实。", [], current)

    superseded: set[str] = set()
    for rule in all_rules:
        if rule["review_status"] != "原文核对" or not rule.get("exception_to"):
            continue
        scope: list[Rule] = rule_dependencies((rule["id"],), by_id)
        if _policy_condition(scope, facts) is True and all(entry["review_status"] == "原文核对" for entry in scope):
            superseded.update(rule["exception_to"])

    parts: list[str] = []
    previous_notice: str = ""
    for rule in all_rules:
        if rule["id"] in superseded:
            continue
        condition: bool | None = _policy_condition(rule_dependencies((rule["id"],), by_id), facts)
        if condition is False and rule.get("exception_to"):
            notice: str = "按已知情况，该例外不适用。例外条款为："
        elif condition is False:
            notice = "按已知情况，以下条款的适用条件未满足。"
        elif condition is not True:
            notice = "以下条款适用于相应条件成立时。"
        else:
            notice = ""
        answer: str = rule["result"]
        if rule["id"] in selected and rule["review_status"] == "原文核对" and "formula" in rule:
            assessment = assess_rule(rule, facts)
            value: object = assessment["value"]
            if isinstance(value, Decimal):
                answer = f"按题述数据计算，适用条件成立时核定上限为 {max(Decimal(0), value):.2f} 元。{answer}"
        parts.append((notice if notice != previous_notice else "") + answer)
        previous_notice = notice
    status: str = "政策答复" if all(rule["review_status"] == "原文核对" for rule in all_rules) else "需人工核查"
    return _result(candidate, facts, status, " ".join(parts), [], all_rules)


class TurnJudgments(TypedDict):
    facts: dict[str, object]
    policy_rules: tuple[str, ...]
    request_kind: str | None


def item_attributes(item_id: str, rules: list[Rule]) -> set[str]:
    relevant: list[Rule] = [rule for rule in rules if item_id in rule["item_ids"]]
    keys: set[str] = set().union(*(rule_attributes(rule) for rule in relevant))
    rules_by_id: dict[str, Rule] = {rule["id"]: rule for rule in relevant}
    profile: Profile | None = PROFILES.get(item_id)
    if profile:
        for identifier in (profile["outcome"], *profile["requirements"], *profile["notes"]):
            if identifier in rules_by_id:
                keys.update(rule_attributes(rules_by_id[identifier]))
    variant: tuple[str, dict[str, Profile]] | None = PROFILE_VARIANTS.get(item_id)
    if variant:
        keys.add(variant[0])
        for profile in variant[1].values():
            for identifier in (profile["outcome"], *profile["requirements"], *profile["notes"]):
                if identifier in rules_by_id:
                    keys.update(rule_attributes(rules_by_id[identifier]))
    return keys


def _fact_judgment(key: str, description: str) -> Judgment:
    if key in DATE_LABELS:
        return {"key": key, "prompt": f"只从用户本轮明确陈述的当前申请事实中识别日期，问句和计划不算已发生日期。{description}",
                "options": {"confirmed": "本轮明确提供了日期，或未知：日期信息不完整或未提及"}}
    if key in BOOLEAN_KEYS:
        return {"key": key,
                "prompt": f"仅依据用户本轮的原话判断，不得从相关业务、常识或其他属性推断。用户是否明确说明：{description}",
                "options": {
                    "yes": f"明确肯定：原话明确说明该事实成立。只有找到对应的肯定陈述才选此项。该属性是“{key}”。",
                    "no": f"明确否定：原话明确说明该事实不成立。只有找到对应的否定陈述才选此项。该属性是“{key}”。",
                }}
    if key in CHOICE_VALUES:
        return {"key": key, "prompt": f"只提取用户本轮明确陈述的属性值，问句、假设、计划和他人情况均选未知。{description}",
                "options": {value: value for value in sorted(CHOICE_VALUES[key])}}
    if key in COUNT_KEYS or key in AMOUNT_ATTRIBUTE_KEYS:
        unit: str = "非负整数" if key in COUNT_KEYS else "非负数值"
        return {"key": key, "prompt": f"用户本轮明确给出的{unit}是多少？未明确提供时选未知。{description}",
                "options": {"unknown": "未知：用户未明确提供数值"}}
    return {"key": key, "prompt": f"本轮明确给出的属性取值是什么？{description}",
            "options": {value: value for value in sorted(CHOICE_VALUES[key])}}


def judge_turn(root: Path, candidate: Candidate, rules: list[Rule], text: str, known: dict[str, object],
               pending: str | None, url: str, model: str) -> TurnJudgments:
    config: JudgmentConfig = load_judgment_config(root)
    item_id: str = candidate["item_id"]
    attributes: dict[str, FactAttribute] = load_fact_attributes(root)
    relevant: set[str] = item_attributes(item_id, rules) | set(config["item_attributes"].get(item_id, []))
    initial: Decision = evaluate_item(candidate, rules, known)
    needed: set[str] = set(initial["missing_attributes"])
    if pending:
        needed.add(pending)
    structured: dict[str, object] = extract_facts(text, {})
    context: dict[str, str] = {
        "事项": candidate["name"], "用户问题": text, "申请日期": cast(str, known["as_of"]),
    }
    if pending:
        context["当前追问"] = QUESTIONS[pending]
    judgments: list[Judgment] = [request_kind_judgment()]
    policy: Judgment | None = policy_judgment(candidate, rules, context["申请日期"])
    if policy is not None:
        judgments.append(policy)
    fact_judgments: list[Judgment] = [_fact_judgment(key, attributes.get(key, {"id": key}).get("fact_description", QUESTIONS[key]))
                     for key in QUESTIONS
                     if key in relevant and key in needed and (key not in known or key == pending) and key not in structured
                     and (key == pending or any(term in text for term in attributes.get(key, {"id": key}).get("fact_triggers", [])))
                     and (key in BOOLEAN_KEYS or key in CHOICE_VALUES or key in COUNT_KEYS or key in AMOUNT_ATTRIBUTE_KEYS)]
    selected: dict[str, str | None] = select_options([*judgments, *fact_judgments], context, url, model)
    facts: dict[str, object] = {key: value for key, value in structured.items()
                                if key in relevant and (key not in known or key == pending)}
    for judgment in fact_judgments:
        key: str = judgment["key"]
        value = selected[key]
        if value is None or value == "unknown":
            continue
        if value == "confirmed":
            if key in structured:
                facts[key] = structured[key]
            continue
        if key in BOOLEAN_KEYS:
            facts[key] = value == "yes"
        elif key in CHOICE_VALUES:
            facts[key] = value
        elif key in COUNT_KEYS or key in AMOUNT_ATTRIBUTE_KEYS:
            if key in structured:
                facts[key] = structured[key]
    validate_facts(facts)
    intent: str | None = selected.get("policy")
    request_kind: str | None = selected["request_kind"]
    policy_rules: tuple[str, ...] = select_policy_rules(intent, policy, rules, context, url, model) if request_kind == "policy" else ()
    return {"facts": facts, "policy_rules": policy_rules,
            "request_kind": request_kind}


def _route_by_passage(root: Path, text: str, day: str, url: str, model: str) -> RoutingPassage | None:
    items, _, clauses = load_knowledge(root)
    passages: list[RoutingPassage] = routing_passages(text, items, clauses, 10)
    judgments, context = passage_judgments(text, day, [
        {"条款": passage["clause_id"], "正文": passage["text"]} for passage in passages
    ])
    for judgment in judgments:
        judgment["prompt"] += "用户没有限定具体提取事项时，只覆盖某一专项业务资格或额度的段落不能作为直接依据。"
    grades: dict[str, str | None] = select_options(judgments, context, url, model)
    best: RoutingPassage | None = next(
        (passage for position, passage in enumerate(passages, 1) if grades[f"段落{position}"] == "direct"), None
    )
    return best


def _answer_common_policy(root: Path, text: str, facts: dict[str, object], routing: RoutingPassage | None,
                          candidate_ids: list[str], url: str, model: str) -> Decision | None:
    day: str = cast(str, facts["as_of"])
    _, rules, clauses = load_knowledge(root)
    active_rules: list[Rule] = [
        rule for rule in rules
        if "common_policy" in rule and active(rule, day)
        and rule["review_status"] == "原文核对"
    ]
    matched: list[Rule] = [
        rule for rule in active_rules if routing is not None and routing["clause_id"] in rule["evidence_ids"]
    ]
    eligible: dict[str, Rule] = {rule["id"]: rule for rule in [*matched, *rank_policy_rules(text, active_rules, 3)]}
    if not eligible:
        return None
    judgment: Judgment = {
        "key": "common_policy",
        "prompt": "只有选项正文直接回答实际所问的核心事项、对象和分支时才选择。"
                  "允许选择覆盖特定多个提取事项的共享规则，必须满足正文限定的事项和情形。"
                  "个人提取资格、具体可提金额、单独办理贷款或题面仍无法确定所问时请选择未知。"
                  "咨询提取资金和未结清贷款的优先顺序属于提取政策。"
                  "问题询问通用办理地点而未说明缴存机构时，允许按规则给出各分支。"
                  "问申请日能否采用晚于该日发布的指南，可以选择覆盖申请日的历史规则说明能够确认的范围。"
                  "申请期限、受理后的审核时限、材料清单及其参照项是不同问题。"
                  "只提到审核或材料不意味着在问审批时限。"
                  "题面明确指定文件时，应选择该文件的口径；历史申请日期查询仍遵守参考日。",
        "options": {identifier: f"{rule['answer_scope']} {rule['result']}" for identifier, rule in eligible.items()},
    }
    chosen: str | None = select_options([judgment], {"用户问题": text, "政策参考日": day}, url, model)["common_policy"]
    if chosen is None:
        return None
    rule: Rule = eligible[chosen]
    evidence: list[dict[str, object]] = [
        {"id": identifier, "document_id": clauses[identifier]["document_id"],
         "heading": clauses[identifier]["heading"], "text": clauses[identifier]["text"],
         "source": clauses[identifier]["source"], "source_spans": clauses[identifier]["spans"]}
        for identifier in rule["evidence_ids"]
    ]
    return {"item_id": None, "status": "政策答复", "answer": rule["result"], "facts": facts,
            "missing_attributes": [], "evidence": evidence, "candidate_ids": candidate_ids,
            "policy_rules": (chosen,),
            "routing_evidence_id": (
                routing["clause_id"] if routing is not None and routing["clause_id"] in rule["evidence_ids"]
                else rule["evidence_ids"][0]
            ),
            "common_policy": rule["common_policy"]}


def _request_facts(text: str, supplied: dict[str, object]) -> dict[str, object]:
    facts: dict[str, object] = extract_facts(text, supplied)
    validate_facts(facts)
    facts.setdefault("as_of", datetime.now(timezone(timedelta(hours=8))).date().isoformat())
    return facts


def _route_request(root: Path, text: str, facts: dict[str, object], url: str,
                   model: str) -> tuple[list[Candidate], str | None, RoutingPassage | None]:
    retrieval = query_hybrid(root, text, facts, 5, load_index(root, url), url)
    candidates: list[Candidate] = retrieval["candidates"]
    item_id: str | None = select_item(text, candidates, url, model)
    routing: RoutingPassage | None = None
    if item_id is None:
        routing = _route_by_passage(root, text, cast(str, facts["as_of"]), url, model)
        if routing is not None and len(routing["item_ids"]) == 1:
            item_id = routing["item_ids"][0]
    return candidates, item_id, routing


def decide(root: Path, text: str, supplied: dict[str, object], url: str, model: str) -> Decision:
    facts: dict[str, object] = _request_facts(text, supplied)
    day: str = cast(str, facts["as_of"])
    candidates, item_id, routing = _route_request(root, text, facts, url, model)
    candidate_ids: list[str] = list(dict.fromkeys(
        [candidate["item_id"] for candidate in candidates] + ([item_id] if item_id else [])
    ))
    _, rules, clauses = load_knowledge(root)
    eligible: list[Rule] = [
        rule for rule in rules if active(rule, day) and rule["review_status"] == "原文核对"
        and (item_id in rule["item_ids"] if item_id else "common_policy" in rule)
        and rule["evidence_ids"]
    ]
    routed: list[Rule] = [
        rule for rule in eligible if routing is not None and routing["clause_id"] in rule["evidence_ids"]
    ]
    ranked: list[Rule] = list({
        rule["id"]: rule for rule in [*routed, *rank_policy_rules(text, eligible, 18)]
    }.values())[:18]
    if not ranked and item_id is None:
        return {"item_id": None, "status": "需补充信息", "answer": "您想咨询哪一类公积金业务？",
                "facts": facts, "missing_attributes": [], "evidence": [], "candidate_ids": candidate_ids,
                "route": "evidence"}
    selected: list[Rule] = score_rules(text, day, ranked, url, model)
    result: GroundedAnswer = answer_from_rules(root, text, day, facts, selected, rules, clauses, url)
    decision: Decision = {"status": result["status"], "answer": result["answer"],
                          "evidence": result["evidence"], "policy_rules": result["policy_rules"],
                          "item_id": item_id, "facts": facts, "missing_attributes": [],
                          "candidate_ids": candidate_ids, "route": "evidence"}
    if routing is not None:
        decision["routing_evidence_id"] = routing["clause_id"]
    if item_id is None:
        cited: set[str] = set(result["policy_rules"])
        common: str | None = next(
            (rule["common_policy"] for rule in selected if rule["id"] in cited and "common_policy" in rule), None
        )
        if common is not None:
            decision["common_policy"] = common
    return decision


def decide_with_rules(root: Path, text: str, supplied: dict[str, object], url: str, model: str) -> Decision:
    facts: dict[str, object] = _request_facts(text, supplied)
    candidates, item_id, routing = _route_request(root, text, facts, url, model)
    candidate_ids: list[str] = [candidate["item_id"] for candidate in candidates]
    if item_id is None:
        common: Decision | None = _answer_common_policy(root, text, facts, routing, candidate_ids, url, model)
        if common is not None:
            return common
        return {"item_id": None, "status": "需补充信息", "answer": "您具体想办理哪一类公积金业务？请说明提取用途或发生的情况。",
                "facts": facts, "missing_attributes": [], "evidence": [], "candidate_ids": candidate_ids}
    selected: Candidate | None = next((candidate for candidate in candidates if candidate["item_id"] == item_id), None)
    rules: list[Rule]
    if selected is None:
        selected, rules = load_selected(root, item_id, facts)
        candidate_ids.append(item_id)
    else:
        _, rules, _ = load_knowledge(root)
    judgments: TurnJudgments = judge_turn(root, selected, rules, text, facts, None, url, model)
    facts = {**facts, **judgments["facts"], **{key: value for key, value in supplied.items() if value is not None}}
    policy_rules: tuple[str, ...] = judgments["policy_rules"]
    result: Decision = (
        evaluate_request(selected, rules, facts, policy_rules)
        if policy_rules or judgments["request_kind"] == "personal" else
        _result(selected, facts, "需人工核查", "目前没有找到能直接回答该问题的政策条款，请向管理中心核实。", [], [])
    )
    if routing is not None:
        result["routing_evidence_id"] = routing["clause_id"]
    return {**result, "candidate_ids": candidate_ids, "policy_rules": policy_rules}


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description="公积金事项判定、规则决策和追问")
    parser.add_argument("question")
    parser.add_argument("--attributes", default="{}")
    parser.add_argument("--ollama-url", default=OLLAMA_URL)
    parser.add_argument("--jev-model", default=JEV_MODEL)
    parser.add_argument("--route", choices=("evidence", "rules"), default="evidence")
    args: argparse.Namespace = parser.parse_args()
    supplied: object = json.loads(args.attributes)
    if not isinstance(supplied, dict):
        raise ValueError("--attributes 必须是 JSON 对象")
    run = decide if args.route == "evidence" else decide_with_rules
    result: Decision = run(Path(__file__).resolve().parents[1], args.question,
                           cast(dict[str, object], supplied), args.ollama_url, args.jev_model)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
