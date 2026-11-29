import pytest

from zenparse.data.context_identifier import ChineseFinancialContextIdentifier
from zenparse.data.models import DocumentElement, ElementType, TableGroup, TableType
from zenparse.data.smart_chunker import ChineseFinancialChunker


@pytest.mark.parametrize(("table_type", "items", "child_size"), [
    (TableType.OTHER, [], 1000),  # 整表子块
    (TableType.OTHER, [], 40),  # 按行长度切分
    (TableType.BALANCE_SHEET, ["货币资金", "应收账款"], 1000),
    (TableType.BALANCE_SHEET, [], 1000),  # 按期间数切行
])
def test_comparison_columns_survive_each_table_chunking_path(table_type, items, child_size):
    content = (
        "项目 | 2021年 | 2020年度 | 2019年度 | 2018年度\n"
        "货币资金 | 90 | 80 | 70 | 60\n"
        "应收账款 | 19 | 17 | 13 | 11\n"
        "存货余额 | 21 | 22 | 23 | 24\n"
        "资产合计 | 130 | 119 | 106 | 95"
    )
    table = DocumentElement(element_type=ElementType.TABLE, content=content)
    group = TableGroup(table=table, table_type=table_type, accounting_items=items,
                       unified_content=content, unified_markdown=content)
    group.time_periods = ChineseFinancialContextIdentifier()._extract_time_periods(group)
    chunker = ChineseFinancialChunker({"child_size": child_size, "min_chunk_size": 1})
    parents, children = chunker.create_chunks([table], [group])

    assert children and all(c.is_table for c in children)
    if table_type == TableType.OTHER and child_size == 1000:
        assert len(children) == 1
    else:
        assert len(children) > 1
    for chunk in parents + children:
        if chunk.is_table:
            assert chunk.table_metadata.time_periods == ["2018", "2019", "2020", "2021"]
            assert chunk.metadata.fiscal_year is None


def test_caption_period_does_not_identify_a_row_slice():
    content = "项目 | 金额\n货币资金 | 500\n应收账款 | 100"
    table = DocumentElement(element_type=ElementType.TABLE, content=content)
    group = TableGroup(table=table, table_type=TableType.BALANCE_SHEET,
                       caption=DocumentElement(content="2019年度和2020年度口径说明"),
                       unified_content=content, unified_markdown=content)
    group.time_periods = ChineseFinancialContextIdentifier()._extract_time_periods(group)
    chunker = ChineseFinancialChunker({"min_chunk_size": 1})
    parents, children = chunker.create_chunks([table], [group])

    assert any(p.is_table and p.table_metadata.time_periods == ["2019", "2020"] for p in parents)
    assert len(children) == 2
    assert all(c.table_metadata.time_periods == [] for c in children)


def test_period_labels_keep_date_precision_and_deduplicate_years():
    table = DocumentElement(element_type=ElementType.TABLE, content=(
        "项目 | 2019年度 | 2019年 | 2020年12月 | 2020年12月31日\n"
        "金额 | 11 | 22 | 33 | 44"
    ))
    group = TableGroup(table=table)
    assert ChineseFinancialContextIdentifier()._extract_time_periods(group) == [
        "2019", "2020-12", "2020-12-31"
    ]


def test_data_row_with_a_date_and_an_amount_cannot_supply_column_periods():
    content = "甲产品 | 2020年 | 100.00\n----------------\n乙产品 | 2018年 | 73.25"
    table = DocumentElement(element_type=ElementType.TABLE, content=content)
    group = TableGroup(table=table)
    assert ChineseFinancialContextIdentifier()._extract_time_periods(group) == []
