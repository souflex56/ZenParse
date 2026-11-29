"""Read MinerU 4.2.3 Middle JSON and optionally run its isolated local CLI."""
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

from .financial_tables import html_grid, make_element
from .models import ElementType

MINERU_VERSION = '4.2.3'
TIERS = ('flash', 'basic', 'standard', 'advanced')


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return ''.join(_text(part.get('content', '')) for part in content if isinstance(part, dict))
    return ''


def _bbox(block):
    box = block.get('bbox')
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError('PDF block requires a normalized bbox')
    if not all(type(n) in (float, int) and 0 <= n <= 1 for n in box):
        raise ValueError('invalid normalized PDF bbox')
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError('empty PDF bbox')
    return tuple(box)


def _contract(payload):
    if not isinstance(payload, dict) or (payload.get('schema'), payload.get('schema_version')) != ('docvortex.middle', '2.0'):
        raise ValueError('expected docvortex.middle schema version 2.0')
    meta = payload.get('metadata') or {}
    producer = meta.get('producer') or {}
    if (meta.get('file_suffix'), producer.get('name'), producer.get('version')) != ('pdf', 'mineru', MINERU_VERSION):
        raise ValueError(f'expected PDF from MinerU {MINERU_VERSION}')
    tier = (payload.get('extensions') or {}).get('mineru', {}).get('tier')
    if tier not in TIERS:
        raise ValueError('missing or unknown MinerU tier')
    if not isinstance(payload.get('pages'), list) or type(payload.get('is_full_document')) is not bool:
        raise ValueError('expected Middle JSON document pages and coverage flag')
    return tier


def _place_table_context(elements):
    """Keep prose order within each band, but attach titles to physically adjacent tables.

    PDF reading order can put a caption for a lower statement ahead of the upper
    statement. Full-width, vertically separated table boxes give unambiguous bands.
    Other layouts keep the producer's reading order.
    """
    tables = sorted((e for e in elements if e.element_type == ElementType.TABLE),
                    key=lambda e: e.bbox[1])
    if tables and all(e.bbox[2] - e.bbox[0] >= 0.5 for e in tables) and all(
            first.bbox[3] <= second.bbox[1] for first, second in zip(tables, tables[1:])):
        table_slots = {e.metadata['source_path']: 2*i + 1 for i, e in enumerate(tables)}

        def band(element):
            path = element.metadata['source_path']
            if path in table_slots:
                return table_slots[path]
            if element.bbox:
                center_y = (element.bbox[1] + element.bbox[3]) / 2
                return 2 * sum(t.bbox[1] < center_y for t in tables)
            # Optional caption / footnote box omitted by the producer.
            slot = table_slots[path.rsplit('/content/', 1)[0]]
            return slot - 1 if element.metadata.get('role') == 'table_caption' else slot + 1

        elements.sort(key=band)
    context = []
    for element in elements:
        grid = element.metadata.get('financial_grid')
        if grid is not None:
            grid['context'] = '\n'.join(context[-6:])
            context = []
        elif element.element_type in (ElementType.TITLE, ElementType.SUBTITLE, ElementType.TEXT):
            context.extend(element.content.splitlines())
    return elements


def parse_mineru(payload):
    """Convert Middle JSON while retaining original block paths and physical page numbers."""
    return _elements_from_mineru(payload, _contract(payload), _json_digest(payload))


def _elements_from_mineru(payload, tier, artifact_id):
    result = []
    previous_page = -1
    for page_pos, page in enumerate(payload['pages']):
        page_idx = page['page_idx']
        if type(page_idx) is not int or page_idx <= previous_page:
            raise ValueError('source PDF page indices must be nonnegative and strictly increasing')
        previous_page = page_idx
        previous_index = -1
        number = page_idx + 1
        page_start = len(result)
        for pos, block in enumerate(page['blocks']):
            index = block['index']
            if type(index) is not int or index <= previous_index:
                raise ValueError('invalid or unordered PDF block index')
            previous_index = index
            path = f'/pages/{page_pos}/blocks/{pos}'
            bbox = _bbox(block)
            metadata = {'block_index': index, 'mineru_version': MINERU_VERSION, 'tier': tier,
                        'artifact_id': artifact_id}
            kind = block['type']
            content = block.get('content', '')
            if kind == 'table':
                if not isinstance(content, list):
                    raise ValueError('table block must contain a table_body')
                bodies = [(i, part) for i, part in enumerate(content) if part['type'] == 'table_body']
                if len(bodies) != 1:
                    raise ValueError('expected exactly one table_body')
                body_pos, body = bodies[0]
                caption = []
                notes = []
                for i, part in enumerate(content):
                    if part['type'] not in ('table_caption', 'table_footnote'):
                        continue
                    value = _text(part['content'])
                    item = make_element('mineru', number, f'{path}/content/{i}',
                        _bbox(part) if part.get('bbox') else None, ElementType.TEXT, value,
                        role=part['type'], **metadata)
                    if part['type'] == 'table_caption':
                        caption.append(value)
                        result.append(item)
                    else:
                        notes.append(item)
                body_text = _text(body.get('content'))
                rows, paths = html_grid(body_text, f'{path}/content/{body_pos}/content')
                grid = {'rows': rows, 'cell_paths': paths, 'cell_bboxes': {},
                        'source_format': 'html' if rows else 'spatial_text',
                        'caption': '\n'.join(caption),
                        'continuation': bool(block.get('continues_prev', False))}
                if block.get('cell_merge') is not None:
                    grid['cell_merge'] = block['cell_merge']
                result.append(make_element('mineru', number, path, bbox, ElementType.TABLE,
                    '\n'.join(' | '.join(row) for row in rows) if rows else body_text,
                    financial_grid=grid, **metadata))
                result.extend(notes)
            else:
                text = _text(content)
                if not text:
                    continue
                element_type = {'doc_title': ElementType.TITLE, 'paragraph_title': ElementType.SUBTITLE,
                    'header': ElementType.HEADER, 'footer': ElementType.FOOTER, 'list': ElementType.LIST,
                    'image': ElementType.IMAGE, 'equation': ElementType.FORMULA}.get(kind, ElementType.TEXT)
                result.append(make_element('mineru', number, path, bbox, element_type, text, **metadata))
        result[page_start:] = _place_table_context(result[page_start:])
    return result


def _digest_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _json_digest(payload):
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def _validate_cache(envelope, digest, tier):
    payload = envelope['middle_json']
    if (envelope.get('pdf_sha256'), envelope.get('middle_sha256')) != (digest, _json_digest(payload)):
        raise ValueError('cached Middle JSON does not match its source or stored digest')
    if _contract(payload) != tier or not payload['is_full_document']:
        raise ValueError('unexpected MinerU tier or incomplete report')
    indices = [page['page_idx'] for page in payload['pages']]
    declared_count = (payload['metadata'].get('document') or {}).get('page_count')
    if indices != list(range(len(indices))) or (declared_count is not None and len(indices) != declared_count):
        raise ValueError('cached full report has missing physical pages')
    return payload


def load_mineru_cache(pdf_path, cache_file, *, tier='standard'):
    """Load a bound full-report cache for an independent reader or evaluator."""
    envelope = json.loads(Path(cache_file).read_text(encoding='utf8'))
    payload = _validate_cache(envelope, _digest_file(pdf_path), tier)
    return _provenance(envelope, payload), payload


def _provenance(envelope, payload):
    parser = payload['extensions']['mineru']
    return {'pdf_sha256': envelope['pdf_sha256'], 'middle_sha256': envelope['middle_sha256'],
            'producer': payload['metadata']['producer'], 'parser': parser, 'tier': parser['tier'],
            'schema': payload['schema'], 'schema_version': payload['schema_version'],
            'is_full_document': payload['is_full_document'], **({'runtime': envelope['runtime']} if 'runtime' in envelope else {})}


def _unpack(envelope, digest, tier):
    payload = _validate_cache(envelope, digest, tier)
    elements = _elements_from_mineru(payload, tier, envelope['middle_sha256'])
    if not elements:
        raise ValueError('no usable MinerU document elements')
    provenance = _provenance(envelope, payload)
    for element in elements:
        element.metadata['pdf_sha256'] = digest
        element.metadata['parser_provenance'] = provenance
    return elements


def mineru_tables(pdf_path, *, cache_dir=None, executable='mineru-kit', tier='standard'):
    """Return PDF-bound elements; cache entries are atomically published only after validation."""
    if tier not in TIERS:
        raise ValueError(f'unknown MinerU tier: {tier}')
    pdf = Path(pdf_path).resolve(strict=True)
    digest = _digest_file(pdf)
    cached = None
    if cache_dir is not None:
        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        cached = cache / f'{digest}.mineru-{MINERU_VERSION}.{tier}.json'
        if cached.is_file():
            return _unpack(json.loads(cached.read_text(encoding='utf8')), digest, tier)
    with tempfile.TemporaryDirectory(dir=cached.parent if cached else None) as temporary:
        output = Path(temporary) / 'middle.json'
        start = perf_counter()
        subprocess.run([str(executable), 'parse', str(pdf), '--tier', tier, '--format', 'middle_json',
                        '-o', str(output)], check=True)
        runtime = {'engine': 'local CLI', 'cold_seconds': round(perf_counter() - start, 3)}
        payload = json.loads(output.read_text(encoding='utf8'))
        if digest != _digest_file(pdf):
            raise ValueError('source PDF changed during parsing')
        envelope = {'pdf_sha256': digest, 'middle_sha256': _json_digest(payload), 'middle_json': payload,
                    'runtime': runtime}
        elements = _unpack(envelope, digest, tier)
        if cached:
            output.write_text(json.dumps(envelope, ensure_ascii=False), encoding='utf8')
            os.replace(output, cached)
        return elements
