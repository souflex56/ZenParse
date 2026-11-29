"""Identity and disclosure metadata shared by extraction, citations and replay."""

import hashlib
import re
from datetime import date
from pathlib import Path

from .smart_chunker import fiscal_years_from_filename


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def report_identity(pdf_path, elements, doc_id):
    filename = Path(pdf_path).name
    title_years, _ = fiscal_years_from_filename(filename)
    cover = '\n'.join(e.content for e in elements if e.page_number == 1)
    compact = re.sub(r'\s+', '', cover)
    cover_years = {int(y) for y in re.findall(r'(?<!\d)((?:19|20)\d{2})年?(?:年度报告|年报)', compact)}
    years = title_years | cover_years
    # A title conflict is material even if all comparison columns happen to agree.
    fiscal_year = next(iter(years)) if len(years) == 1 else None
    sources = {}
    if fiscal_year:
        sources['fiscal_year'] = 'cover:1' if cover_years else 'filename:report_title'

    parts = Path(filename).stem.split('__')
    code = next((part for part in parts if re.fullmatch(r'\d{6}', part)), None)
    name = next((part for part in parts if part.endswith('公司')), None)
    if code:
        sources['company_code'] = 'filename:security_code'
    else:
        match = re.search(r'(?:公司代码|证券代码|股票代码)[：:]?(\d{6})(?!\d)', compact)
        if match:
            code, sources['company_code'] = match[1], 'cover:1'
    if name:
        sources['company_name'] = 'filename:company'
    else:
        for line in cover.splitlines():
            candidate = re.sub(r'\s+', '', line)
            if re.fullmatch(r'[\u4e00-\u9fffA-Za-z（）()·]{2,60}股份有限公司', candidate):
                name, sources['company_name'] = candidate, 'cover:1'
                break

    disclosure_date = None
    if len(parts) >= 5 and re.fullmatch(r'\d{4}-\d{2}-\d{2}', parts[0]):
        try:
            disclosure_date = date.fromisoformat(parts[0]).isoformat()
            sources['disclosure_date'] = 'filename:disclosure_date'
        except ValueError:
            pass
    version_match = re.search(r'更正(?:后|版|稿)|修订(?:后|版|稿)|更新(?:后|版|稿)', filename + '\n' + compact[:200])
    version = version_match[0] if version_match else None
    if version:
        sources['version'] = 'filename' if version in filename else 'cover:1'
    report_type = None
    for source, title in (('cover:1', compact), ('filename:report_title', filename)):
        match = re.search(r'(半年度报告|半年报|(?:第?[一二三四1-4])?季度报告|[一二三四]季报|年度报告|年报)', title)
        if match:
            report_type = match[1]
            sources['report_type'] = source
            break
    return {
        'doc_id': doc_id, 'filename': filename, 'company_code': code, 'company_name': name,
        'fiscal_year': fiscal_year, 'report_type': report_type, 'disclosure_date': disclosure_date, 'version': version,
        'metadata_sources': sources, 'year_conflict': sorted(years) if len(years) > 1 else [],
    }
