import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from zenparse.data import mineru_backend as backend
from zenparse.data.financial_tables import html_grid, legacy_tables


def middle():
    return {
        'schema': 'docvortex.middle', 'schema_version': '2.0', 'is_full_document': True,
        'metadata': {'file_suffix': 'pdf', 'producer': {'name': 'mineru', 'version': '4.2.3'}},
        'extensions': {'mineru': {'tier': 'standard', 'parse_mode': 'txt'}},
        'pages': [{'page_idx': 0, 'blocks': [
            {'index': 0, 'type': 'paragraph_title', 'bbox': [0.1, 0.1, 0.6, 0.2],
             'content': [{'type': 'text', 'content': '合并资产负债表'}]},
            {'index': 1, 'type': 'table', 'bbox': [0.1, 0.2, 0.9, 0.8], 'content': [
                {'type': 'table_caption', 'content': [{'type': 'text', 'content': '单位：元'}]},
                {'type': 'table_body', 'content': '<table><tr><th>项目</th><th>2020年</th></tr><tr><td>货币资金</td><td>0</td></tr></table>'},
                {'type': 'table_footnote', 'content': [{'type': 'text', 'content': '附注一'}]},
            ]},
        ]}],
    }


def test_html_rowspan_colspan_preserves_original_cell_addresses():
    html = '<table><tr><th rowspan="2">项目</th><th colspan="2">本年</th></tr><tr><td>重述前</td><td>重述后</td></tr></table>'
    rows, refs = html_grid(html, '/body')
    assert rows == [['项目', '本年', '本年'], ['项目', '重述前', '重述后']]
    assert refs['0,1'] == refs['0,2']
    assert refs['1,1'] == '/body/tr[1]/cell[0]'


def test_mineru_page_and_text_evidence():
    payload = middle()
    payload['is_full_document'] = False
    payload['pages'][0]['page_idx'] = 3
    title, caption, table, note = backend.parse_mineru(payload)
    assert (title.content, caption.content, note.content) == ('合并资产负债表', '单位：元', '附注一')
    assert table.page_number == 4
    grid = table.metadata['financial_grid']
    assert grid['context'] == '合并资产负债表\n单位：元'
    assert grid['rows'][1] == ['货币资金', '0']
    assert table.bbox == (0.1, 0.2, 0.9, 0.8)
    assert grid['cell_bboxes'] == {}
    assert grid['cell_paths']['1,1'].endswith('/tr[1]/cell[1]')


def test_cache_replay_and_source_binding(tmp_path, monkeypatch):
    pdf = tmp_path / 'input.pdf'
    pdf.write_bytes(b'test source bytes')
    cache = tmp_path / 'artifacts'
    calls = []

    def fake_local_cli(command, **kwargs):
        calls.append(command)
        Path(command[-1]).write_text(json.dumps(middle()), encoding='utf8')
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(backend.subprocess, 'run', fake_local_cli)
    first = backend.mineru_tables(pdf, cache_dir=cache)
    replay = backend.mineru_tables(pdf, cache_dir=cache)
    assert len(calls) == 1 and first == replay
    cached, = cache.iterdir()
    meta, _ = backend.load_mineru_cache(pdf, cached)
    assert meta == replay[0].metadata['parser_provenance']
    assert {e.metadata['artifact_id'] for e in replay} == {meta['middle_sha256']}
    pdf.write_bytes(b'another report')
    with pytest.raises(ValueError, match='source or stored digest'):
        backend.load_mineru_cache(pdf, cached)
    pdf.write_bytes(b'test source bytes')
    envelope = json.loads(cached.read_text())
    envelope['middle_json']['metadata']['producer']['version'] = '4.3'
    cached.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match='stored digest'):
        backend.mineru_tables(pdf, cache_dir=cache)


@pytest.mark.parametrize('key,value', [('schema', 'docvortex.model'), ('schema_version', '1.0')])
def test_reject_other_protocols(key, value):
    payload = middle()
    payload[key] = value
    with pytest.raises(ValueError, match='docvortex.middle'):
        backend.parse_mineru(payload)


def test_reject_partial_full_report_cache():
    payload = middle()
    payload['is_full_document'] = False
    cache = {'middle_json': payload, 'pdf_sha256': 'example', 'middle_sha256': backend._json_digest(payload)}
    with pytest.raises(ValueError, match='incomplete'):
        backend._unpack(cache, 'example', 'standard')


def test_pdfplumber_retains_real_cells_and_cross_page_title(monkeypatch):
    pdfplumber = pytest.importorskip('pdfplumber')
    root = Path(__file__).resolve().parents[1]
    (pdf,) = (root / 'input' / 'pdfs').glob('*300617*')
    original = pdfplumber.open
    monkeypatch.setattr(pdfplumber, 'open', lambda source: original(source, pages=[167, 168]))
    elements = legacy_tables(pdf)
    title = next(e for e in elements if e.page_number == 167 and '合并利润表' in e.content)
    table = next(e for e in elements if e.page_number == 168 and 'financial_grid' in e.metadata)
    assert elements.index(title) < elements.index(table)
    assert title.metadata['source_path'].endswith('/tail')
    assert title.metadata['artifact_id'] == table.metadata['artifact_id']
    assert pdfplumber.__version__ in table.metadata['artifact_id']
    grid = table.metadata['financial_grid']
    assert grid['rows'][0] == ['项目', '2019年度', '2018年度']
    row = next(i for i, values in enumerate(grid['rows']) if '其中：营业收入' in values)
    assert grid['rows'][row][1] == '318,024,319.30'
    assert all(0 <= v <= 1 for v in grid['cell_bboxes'][f'{row},1'])
    assert grid['cell_paths'][f'{row},1'].endswith(f'/rows/{row}/cells/1')


def test_lower_table_heading_misordered_by_producer():
    payload = middle()
    blocks = payload['pages'][0]['blocks']
    blocks[0].update(content=[{'type': 'text', 'content': '母公司利润表'}], bbox=[.4, .55, .6, .6])
    blocks[1]['bbox'] = [.1, .1, .9, .4]
    blocks[1]['content'] = [blocks[1]['content'][1]]
    blocks.append({**blocks[1], 'bbox': [.1, .65, .9, .9], 'index': 2})
    upper, title, lower = backend.parse_mineru(payload)
    assert upper.metadata['financial_grid']['context'] == ''
    assert lower.metadata['financial_grid']['context'] == title.content == '母公司利润表'
    assert title.metadata['source_path'] == '/pages/0/blocks/0'


def test_partial_mineru_replays_keep_distinct_artifact_ids():
    payload = middle()
    full = backend.parse_mineru(payload)
    payload['is_full_document'] = False
    partial = backend.parse_mineru(payload)
    assert {e.metadata['artifact_id'] for e in partial} == {backend._json_digest(payload)}
    assert full[0].metadata['artifact_id'] != partial[0].metadata['artifact_id']
