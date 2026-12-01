"""Recover collapsed MinerU table rows from ruled PDF columns and printed word positions."""
from collections import defaultdict
from dataclasses import replace
import re
from threading import Lock
import unicodedata

from .report_identity import file_sha256


# PyMuPDF's table finder uses module-level scratch state during a page scan.
_TABLE_SCAN = Lock()


def _text(value):
    return ''.join(unicodedata.normalize('NFKC', value).split()).replace('“', '"').replace('”', '"')


def _collapsed(element):
    grid = element.metadata.get('financial_grid') or {}
    rows = grid.get('rows', [])
    return (grid.get('source_format') == 'html' and element.bbox and len(rows) == 2
            and len(rows[0]) == len(rows[1]) >= 2 and _text(rows[0][0]) in ('项目', '科目')
            and any(s.count('.') >= 2 and re.fullmatch(r'[+()0-9.,−-]+', s)
                    for s in map(_text, rows[1][1:])))


def _aligned_table(element, tables, width, height):
    matches = []
    expected = element.rows
    for table in tables:
        if table.row_count != 2 or table.col_count != len(expected[0]):
            continue
        box = [v / scale for v, scale in zip(table.bbox, (width, height, width, height))]
        if max(abs(v - actual) for v, actual in zip(box, element.bbox)) > 0.012:
            continue
        # Each header must span exactly its body column. Ragged, merged or
        # offset columns need richer evidence than a date and x coordinate.
        header, body = [row.cells for row in table.rows]
        if (all(h and b and h[::2] == b[::2] and h[3] == b[1] for h, b in zip(header, body))
                and len({(h[1], h[3], b[3]) for h, b in zip(header, body)}) == 1):
            matches.append((header, body))
    return matches[0] if len(matches) == 1 else None


def _recover(element, table, visible, complete, size):
    header, body = table
    width, height = size
    tops = [[] for _ in header]
    positioned = []
    for word in complete:
        x0, y0, x1, y1, *_ = word
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if not (body[0][0] <= cx <= body[-1][2] and header[0][1] <= cy <= body[0][3]):
            continue
        cols = [i for i, cell in enumerate(body) if cell[0] <= x0 <= x1 <= cell[2]]
        if len(cols) != 1:
            return None
        c = cols[0]
        if cy < body[c][1]:
            tops[c].append(word)
        else:
            positioned.append((cy, c, word))

    def joined(words):
        return ' '.join(w[4] for w in sorted(words))

    if [_text(joined(col)) for col in tops] != [_text(h) for h in element.rows[0]]:
        return None
    # Use word centers rather than PDF reading order (which can be column-major).
    bands = []
    for cy, col, word in sorted(positioned):
        glyph_height = word[3] - word[1]
        if not bands or cy - bands[-1][0] > 0.32 * min(glyph_height, bands[-1][1]):
            if bands and cy - bands[-1][0] < 0.7 * min(glyph_height, bands[-1][1]):
                return None
            bands.append((cy, glyph_height, [[] for _ in header]))
        bands[-1][2][col].append(word)
    if len(bands) < 2 or any(not cols[0] for _, _, cols in bands):
        return None
    body_lines = [cols for _, _, cols in bands]
    # This independent checksum catches missing words, a wrong column boundary
    # and most accidental table matches. It also covers blank monetary cells.
    for c, merged in enumerate(element.rows[1]):
        if _text(''.join(joined(cols[c]) for cols in body_lines)) != _text(merged):
            return None

    bands_with_words = [tops, *body_lines]
    unsafe = set()
    for r, cols in enumerate(bands_with_words):
        for c, words in enumerate(cols):
            if any(visible.get(tuple(w[:5])) is None for w in words):
                # A clipped or duplicate glyph cannot support a quote. A hidden
                # wrap may finish the preceding label on this same visual band.
                if r == 0 or c != 0:
                    return None
                unsafe.update((r - 1, r))
            if r and len({w[5:7] for w in words}) > 1:
                unsafe.update((r - 1, r))
            if r and c and len(words) > 1 and any(ch.isdigit() for w in words for ch in w[4]):
                # Two separate tokens in a numeric column cannot safely be joined.
                unsafe.add(r)
    if 0 in unsafe:
        return None

    rows, paths, boxes, unassigned = [], {}, {}, []
    loose_words = [[] for _ in header]
    for r, cols in enumerate(bands_with_words):
        if r in unsafe:
            # Preserve source word IDs, but publish no row association to the
            # extractor, accessor, chunk renderer or logical evidence reader.
            for col, words in enumerate(cols):
                for word in sorted(words):
                    index = visible.get(tuple(word[:5]))
                    if index is not None:
                        unassigned.append(index)
                        loose_words[col].append(word[4])
            continue
        row = []
        for c, words in enumerate(cols):
            words = sorted(words)
            row.append(joined(words))
            if words:
                ids = [str(visible[tuple(w[:5])]) for w in words]
                address = f'{len(rows)},{c}'
                paths[address] = f'pdf/pages/{element.page_number-1}/words/' + ','.join(ids)
                boxes[address] = (min(w[0] for w in words) / width, min(w[1] for w in words) / height,
                                  max(w[2] for w in words) / width, max(w[3] for w in words) / height)
        rows.append(row)
    if len(rows) < 3:
        return None
    # Keep visible fragments searchable without placing them in a purported row.
    fragments = [f"{rows[0][col]} — {' / '.join(words)}" for col, words in enumerate(loose_words) if words]
    remainder = '\n'.join(['未确定行归属的原页文字（按列）', *fragments]) if fragments else ''
    return {**element.metadata['financial_grid'], 'unassigned_text': remainder, 'rows': rows, 'cell_paths': paths, 'cell_bboxes': boxes,
            'bbox_granularity': 'token', 'unassigned_pdf_word_ids': sorted(unassigned),
            'source_format': 'pdf_word_rows'}


def recover_pdf_rows(elements, pdf_path):
    """Return an enriched view for the financial arm; literal caches remain reproducible.

    Paths index Page.get_text('words', sort=False) on the bound original PDF.
    Word boxes describe printed tokens, not reconstructed physical cell borders.
    """
    by_page = defaultdict(list)
    for i, elem in enumerate(elements):
        if _collapsed(elem):
            by_page[elem.page_number].append(i)
    if not by_page:
        return elements
    try:
        import fitz
    except ImportError:
        return elements
    enriched = list(elements)
    try:
        with fitz.open(pdf_path) as pdf:
            digest = file_sha256(pdf_path)
            for number, indices in by_page.items():
                if number < 1 or number > len(pdf) or pdf.needs_pass:
                    continue
                page = pdf[number - 1]
                if page.rotation or not hasattr(page, 'find_tables'):
                    continue
                with _TABLE_SCAN:
                    tables = page.find_tables().tables
                    hidden = [fitz.Rect(span['bbox']) for span in page.get_texttrace()
                              if span['type'] == 3 or span.get('opacity', 1) == 0]
                    clipped_words = page.get_text('words')
                    # Some PDFs clip the end of a wrapped label. Unclipped text
                    # serves only to verify the original concatenation.
                    flags = fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_PRESERVE_LIGATURES
                    all_words = page.get_text('words', flags=flags)
                visible = {}
                for i, word in enumerate(clipped_words):
                    key = tuple(word[:5])
                    visible[key] = None if key in visible else i
                for index in indices:
                    elem = elements[index]
                    size = page.rect.width, page.rect.height
                    region = fitz.Rect(*[v * scale for v, scale in zip(elem.bbox, size * 2)])
                    if elem.metadata.get('pdf_sha256', digest) != digest or any(region.intersects(b) for b in hidden):
                        continue
                    table = _aligned_table(elem, tables, *size)
                    grid = _recover(elem, table, visible, all_words, size) if table else None
                    if grid:
                        artifact = f"{elem.metadata['artifact_id']}/pdf-rows-v1/{fitz.VersionBind}/{digest}"
                        metadata = {**elem.metadata, 'financial_grid': grid, 'artifact_id': artifact,
                                    'source_backend': 'mineru+pdf_text'}
                        content = '\n'.join(' | '.join(row) for row in grid['rows'])
                        if grid['unassigned_text']:
                            content += '\n' + grid['unassigned_text']
                        enriched[index] = replace(elem, metadata=metadata, content=content)
    except (OSError, RuntimeError, fitz.FileDataError, ValueError):
        # The optional reconstruction must not prevent replay for unreadable,
        # encrypted or unsupported PDFs.
        return elements
    return enriched
