"""Synthetic ruled PDF exercises the same missing-row-boundary failure as Gree."""
from dataclasses import replace

import pytest

from zenparse.data.financial_facts import extract_financial_report
from zenparse.data.financial_tables import make_element
from zenparse.data.models import ElementType
from zenparse.data.pdf_row_recovery import recover_pdf_rows

fitz = pytest.importorskip('fitz')


def sample_pdf(tmp_path, *, hidden=False, partition=True, split_cost=False):
    path = tmp_path / 'test.pdf'
    with fitz.open() as pdf:
        page = pdf.new_page(width=320, height=200)
        for x in ((20, 140, 230, 300) if partition else (20, 300)):
            page.draw_line((x, 30), (x, 150))
        for y in (30, 56, 150):
            page.draw_line((20, y), (300, y))
        for y, row in [(50, ['项目', '2024年度', '2023年度']),
                       (76, ['营业收入', '123.00', '111.00']),
                       (96, ['营业成本', '', '2.00    2.00' if split_cost else '22.00']),
                       (116, ['净利润', '90.00', '89.00'])]:
            for x, text in zip((30, 150, 240), row):
                if text:
                    page.insert_text((x, y), text, fontsize=9, fontname='helv' if text.isascii() else 'china-s',
                                     render_mode=3 if hidden and text == '123.00' else 0)
        pdf.save(path)
    return path


@pytest.fixture
def collapsed():
    grid = {'source_format': 'html', 'rows': [
        ['项目', '2024年度', '2023年度'],
        ['营业收入营业成本净利润', '123.0090.00', '111.0022.0089.00'],
    ]}
    return make_element('mineru', 1, '/pages/0/blocks/1', (.0625, .15, .9375, .75), ElementType.TABLE,
                        'collapsed source', artifact_id='source', financial_grid=grid)


def test_recover_printed_words_including_empty_period(tmp_path, collapsed):
    pdf = sample_pdf(tmp_path)
    recovered, = recover_pdf_rows([collapsed], pdf)
    assert collapsed.rows[1][1] == '123.0090.00'
    assert recovered.rows[1:] == [['营业收入', '123.00', '111.00'], ['营业成本', '', '22.00'],
                                  ['净利润', '90.00', '89.00']]
    title = make_element('mineru', 1, '/title', None, ElementType.TITLE, '合并利润表')
    unit = make_element('mineru', 1, '/unit', None, ElementType.TEXT, '单位：人民币元')
    report = extract_financial_report([title, unit, recovered], {'doc_id': 'sample', 'fiscal_year': 2024})
    fact, = [f for f in report['facts'] if f['metric_key'] == 'revenue' and f['period']['year'] == 2024]
    e = fact['evidence']
    assert (fact['value'], fact['unit'], e['granularity'], e['backend']) == ('123.00', 'CNY', 'token', 'mineru+pdf_text')
    assert e['artifact_id'] != collapsed.metadata['artifact_id']
    with fitz.open(pdf) as doc:
        p = doc[e['page'] - 1]
        path, word_index = e['source_path'].rsplit('/', 1)
        assert path == 'pdf/pages/0/words'
        word = p.get_text('words')[int(word_index)]
        assert word[4] == fact['raw_value']
        assert e['bbox'] == pytest.approx([v / scale for v, scale in zip(word[:4], (320, 200, 320, 200))])


@pytest.mark.parametrize('variant', ['changed_number', 'wrong_table', 'no_vertical_rules', 'hidden_word',
                                     'wrong_pdf_binding', 'invalid_pdf'])
def test_unverified_layout_preserves_original(tmp_path, collapsed, variant):
    pdf = sample_pdf(tmp_path, hidden=variant == 'hidden_word', partition=variant != 'no_vertical_rules')
    if variant == 'changed_number':
        collapsed.rows[1][1] = '124.0090.00'
    if variant == 'wrong_table':
        collapsed = replace(collapsed, bbox=(.05, .01, .9, .5))
    if variant == 'wrong_pdf_binding':
        collapsed.metadata['pdf_sha256'] = 'different'
    if variant == 'invalid_pdf':
        pdf.write_bytes(b'invalid PDF')
    original, = recover_pdf_rows([collapsed], pdf)
    assert original is collapsed


def test_regular_single_numeric_row_never_opens_pdf(monkeypatch, collapsed):
    collapsed.rows[1] = ['营业收入', '123.00', '111.00']
    monkeypatch.setattr(fitz, 'open', lambda *args: pytest.fail('opened PDF for ordinary single-row table'))
    original = [collapsed]
    assert recover_pdf_rows(original, 'unused.pdf') is original


def test_unassigned_tokens_remain_searchable_without_a_claim(tmp_path, collapsed):
    pdf = sample_pdf(tmp_path, split_cost=True)
    collapsed.rows[1][2] = '111.002.002.0089.00'
    recovered, = recover_pdf_rows([collapsed], pdf)
    assert recovered is not collapsed
    grid = recovered.metadata['financial_grid']
    assert all(row[0] != '营业成本' for row in grid['rows'])
    assert '营业成本' in grid['unassigned_text']
    assert '2.00 / 2.00' in grid['unassigned_text']
    assert grid['unassigned_text'] in recovered.content


def test_ambiguous_rows_are_not_exposed_to_chunk_readers(collapsed):
    from zenparse.data.pdf_row_recovery import _recover

    # A clipped word in the stub may be overflow from the preceding line.
    # Keep the two distant, unambiguous rows. The amounts near the wrap
    # remain discoverable in the original PDF, without a derived association.
    labels = ['科目甲', '科目乙', '科目丙', '科目丁', '科目戊']
    amounts = ['1.00', '2.00', '3.00', '4.00', '5.00']
    collapsed.rows[:] = [['项目', '本年'], [''.join(labels), ''.join(amounts)]]
    header = [(0, 0, 50, 15), (50, 0, 100, 15)]
    body = [(0, 15, 50, 120), (50, 15, 100, 120)]
    words = []
    for r, row in enumerate([collapsed.rows[0], *zip(labels, amounts)]):
        for c, text in enumerate(row):
            x, y = 5 + c * 50, 2 + r * 18
            words.append((x, y, x + 18, y + 9, text, r, c, 0))
    visible = {w[:5]: i for i, w in enumerate(words) if w[4] != '科目丙'}
    grid = _recover(collapsed, (header, body), visible, words, (100, 120))
    assert [r[0] for r in grid['rows']] == ['项目', '科目甲', '科目丁', '科目戊']
    assert {words[i][4] for i in grid['unassigned_pdf_word_ids']} == {'科目乙', '2.00', '3.00'}
