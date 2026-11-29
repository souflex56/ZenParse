import pytest

from zenparse.data.models import DocumentElement, ElementType, StandardFlag
from zenparse.data.standards_detector import StandardsDetector


@pytest.mark.parametrize("prefix", ["自", "将于"])
@pytest.mark.parametrize("terms", [
    ("新收入准则", "新金融工具准则", "新租赁准则"),
    ("《企业会计准则第14号》", "《企业会计准则第22号》", "《企业会计准则第21号》"),
])
@pytest.mark.parametrize(("fiscal", "effective", "expected"), [
    (2020, 2021, StandardFlag.OLD),
    (2021, 2021, StandardFlag.NEW),
    (2020, 2019, StandardFlag.NEW),
])
def test_effective_year(prefix, terms, fiscal, effective, expected):
    elements = [
        DocumentElement(content=f"本公司{prefix}{effective}年1月1日起执行{term}。")
        for term in terms
    ]
    elements.append(DocumentElement(
        element_type=ElementType.TABLE, content="合同负债 应收款项融资 使用权资产"
    ))
    profile = StandardsDetector({}).detect(elements, fiscal)
    assert (profile.revenue, profile.financial_instruments, profile.lease) == (expected,) * 3
    assert profile.decided_by == "explicit_note"


def test_dates_belong_to_their_own_standard():
    note = ("本公司自2019年1月1日起执行新收入准则，"
            "将于2021年1月1日起执行《企业会计准则第21号——租赁》。"
            "本公司已执行新金融工具准则。")
    profile = StandardsDetector({}).detect([DocumentElement(content=note)], 2020)
    assert (profile.revenue, profile.financial_instruments, profile.lease) == (
        StandardFlag.NEW, StandardFlag.NEW, StandardFlag.OLD
    )
    assert profile.decided_by == "explicit_note"


@pytest.mark.parametrize(("note", "fiscal", "expected"), [
    ("本公司已执行新租赁准则。", 2020, StandardFlag.NEW),
    ("本公司未执行新租赁准则。", 2021, StandardFlag.OLD),
])
def test_undated_disclosure(note, fiscal, expected):
    profile = StandardsDetector({}).detect([DocumentElement(content=note)], fiscal)
    assert profile.lease == expected
