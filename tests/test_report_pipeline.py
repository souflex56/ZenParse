"""Replay a real entire annual report without an OCR installation."""
import gzip
import json
from pathlib import Path

from zenparse import ZenPipeline
from zenparse.data.metrics_accessor import MetricsAccessor
from zenparse.data.models import DocumentElement
from zenparse.data.report_identity import file_sha256, report_identity


ROOT = Path(__file__).resolve().parents[1]


def test_full_mineru_report_replay_and_citations(tmp_path):
    pdf = next((ROOT / 'input/pdfs').glob('*603590*.pdf'))
    digest = file_sha256(pdf)
    fixture = ROOT / 'tests/fixtures/kangchen_2020.mineru-4.2.3.standard.json.gz'
    cache = tmp_path / f'{digest}.mineru-4.2.3.standard.json'
    cache.write_bytes(gzip.decompress(fixture.read_bytes()))
    pipeline = ZenPipeline({})
    data = pipeline.process_report(pdf, cache_dir=tmp_path, executable='cache-only-test')
    identity = data['report']
    assert (identity['fiscal_year'], identity['disclosure_date']) == (2020, '2021-03-23')
    assert identity['company_code'] == '603590'
    assert identity['parser']['pdf_sha256'] == digest
    assert identity['parser']['is_full_document']
    accessor = MetricsAccessor(data)
    revenue = accessor.get_metric('revenue', period=2020)
    assert revenue['value'] == '808643947.92'
    assert revenue['prior']['value'] == '1065924550.73'
    assert revenue['reported_yoy']['value'] == '-24.14'
    assert revenue['reported_yoy']['evidence']['page'] == 6
    assert accessor.get_metric('revenue', period=2020, scope='parent')['value'] == '792437079.81'
    assert any(n['evidence']['page'] == 14 for n in revenue['corroborations'])
    facts = {f['fact_id']: f for f in data['facts']}
    cited = facts[revenue['evidence'][0]]
    assert cited['evidence']['page'] == 74
    assert cited['evidence']['granularity'] == 'table'
    for kind in ('parents', 'children'):
        linked = [c for c in data[kind] if c['table_metadata'] and
                  cited['fact_id'] in c['table_metadata']['fact_ids']]
        assert linked
        assert all(cited['evidence']['evidence_id'] in c['table_metadata']['evidence_ids'] for c in linked)
        assert all(c['metadata']['source_ref'] == digest for c in linked)
        assert all(c['metadata']['fiscal_year'] == 2020 for c in linked)
        assert all(c['table_metadata']['time_periods'] == ['2019', '2020'] for c in linked)


def test_report_identity_keeps_disclosure_unknown_and_year_conflicts_visible():
    cover = [DocumentElement(content='公司代码：600123\n甲乙股份有限公司\n2019 年年度报告')]
    data = report_identity('2020年度报告.pdf', cover, 'hash')
    assert data['company_code'] == '600123'
    assert data['company_name'] == '甲乙股份有限公司'
    assert data['fiscal_year'] is None and data['year_conflict'] == [2019, 2020]
    assert data['disclosure_date'] is None and data['version'] is None


def test_real_blank_and_printed_zero_keep_their_different_meanings(monkeypatch):
    import pdfplumber

    pdf = next((ROOT / 'input/pdfs').glob('*002099*.pdf'))
    open_pdf = pdfplumber.open
    monkeypatch.setattr(pdfplumber, 'open', lambda path: open_pdf(path, pages=[77, 116]))
    report = ZenPipeline({}).process_report(pdf, backend='pdfplumber')
    blank, = [f for f in report['facts'] if f['subject'] == '拆出资金'
              and f['evidence']['page'] == 77 and f['period']['end'] == '2019-12-31']
    zero, = [f for f in report['facts'] if f['subject'] == '可供出售金融资产'
             and f['evidence']['page'] == 116 and f['period']['end'] == '2019-01-01']
    assert (blank['raw_value'], blank['value'], blank['status']) == ('', None, 'missing')
    assert (zero['raw_value'], zero['value'], zero['status']) == ('0.00', '0.00', 'ok')
    assert zero['basis'] == 'standards_transition'


def test_cli_different_filings_with_same_name_survive_separate_runs(tmp_path):
    from runner import process_batch

    class Reports:
        def process_report(self, path, **options):
            digest = file_sha256(path)
            return {'report': {'doc_id': digest}, 'sources': {digest: {'sha256': digest}}}

    output = tmp_path / 'result'
    expected = set()
    for folder in ('filing', 'correction'):
        source = tmp_path / folder / 'report.pdf'
        source.parent.mkdir()
        source.write_bytes(folder.encode())
        assert process_batch(Reports(), [str(source)], str(output), financial_backend='mineru')
        expected.add(file_sha256(source))
    assert {json.loads(p.read_text())['report']['doc_id'] for p in output.glob('*.json')} == expected
    for p in output.glob('*.json'):
        source, = json.loads(p.read_text())['sources'].values()
        assert file_sha256(p.parent / source['relative_path']) == source['sha256']
