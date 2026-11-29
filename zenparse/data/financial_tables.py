"""Source-preserving table fragments. Page numbers are one-based, grid indices zero-based."""
from html.parser import HTMLParser
from pathlib import Path

from .models import DocumentElement, ElementType


class _TableHTML(HTMLParser):
    """Read one HTML table, keeping each source cell's position before span expansion."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self.cell = None
        self.depth = 0

    def handle_starttag(self, tag, attrs):
        if tag == 'table':
            self.depth += 1
        if self.depth != 1:
            return
        if tag == 'tr':
            self.rows.append([])
        elif tag in ('td', 'th') and self.rows:
            self.cell = (dict(attrs), [])
            self.rows[-1].append(self.cell)
        elif tag == 'br' and self.cell:
            self.cell[1].append('\n')

    def handle_endtag(self, tag):
        if self.depth == 1 and tag in ('td', 'th', 'tr'):
            self.cell = None
        if tag == 'table':
            self.depth -= 1

    def handle_data(self, data):
        if self.cell and self.depth == 1:
            self.cell[1].append(data)


def html_grid(html, source_path):
    """Expand spanning headers while mapping all covered positions to the original cell."""
    parser = _TableHTML()
    parser.feed(html)
    parser.close()
    values, paths = {}, {}
    width = 0
    for row, cells in enumerate(parser.rows):
        col = 0
        for index, (attrs, fragments) in enumerate(cells):
            while (row, col) in values:
                col += 1
            try:
                height = int(attrs.get('rowspan', 1))
                span = int(attrs.get('colspan', 1))
            except (ValueError, TypeError) as exc:
                raise ValueError('invalid table cell span') from exc
            if height == 0:  # HTML rowspan=0 runs through the end of the row group.
                height = len(parser.rows) - row
            if not (0 < height <= len(parser.rows) - row and 0 < span <= 1000):
                raise ValueError('table cell span outside supported grid')
            value = ''.join(fragments).strip()
            for r in range(row, row + height):
                for c in range(col, col + span):
                    if (r, c) in values:
                        raise ValueError('overlapping HTML cells')
                    values[r, c] = value
                    paths[f'{r},{c}'] = f'{source_path}/tr[{row}]/cell[{index}]'
            col += span
            width = max(width, col)
    rows = [[values.get((r, c), '') for c in range(width)] for r in range(len(parser.rows))]
    return rows, paths


def make_element(backend, page, path, bbox, element_type, content, **metadata):
    return DocumentElement(
        element_id=f'{backend}:{path}', element_type=element_type, content=content,
        page_number=page, bbox=bbox,
        metadata={'source_backend': backend, 'source_path': path,
                  'bbox_space': 'normalized_top_left', **metadata},
    )


def _page_box(box, page):
    x0, y0, x1, y1 = box
    left, top, _, _ = page.bbox
    return ((x0-left)/page.width, (y0-top)/page.height,
            (x1-left)/page.width, (y1-top)/page.height)


def _between_tables(page, top, bottom, path):
    if bottom <= top:
        return None
    region = (page.bbox[0], top, page.bbox[2], bottom)
    # Avoid duplicating table boundary characters that merely touch the crop.
    area = page.within_bbox(region)
    text = (area.extract_text() or '').strip()
    if text:
        return make_element('pdfplumber', page.page_number, path, _page_box(region, page),
                            ElementType.TEXT, text)
    return None


def legacy_tables(pdf_path):
    """Retain pdfplumber's observed cells and intervening text for the financial reader."""
    import pdfplumber

    elements = []
    previous = None
    with pdfplumber.open(Path(pdf_path)) as pdf:
        for page in pdf.pages:
            top = page.bbox[1]
            number = page.page_number
            # Join the double vertical borders common in exchange-filed tables.
            tables = page.find_tables({'snap_x_tolerance': 7})
            for index, table in enumerate(sorted(tables, key=lambda t: t.bbox[1])):
                path = f'pages/{number - 1}/tables/{index}'
                box = _page_box(table.bbox, page)
                context = ''
                before = _between_tables(page, top, table.bbox[1], path + '/before')
                if before:
                    elements.append(before)
                    context = '\n'.join(before.content.splitlines()[-8:])
                rows = [[value or '' for value in row] for row in table.extract()]
                boxes, paths = {}, {}
                for r, row in enumerate(table.rows):
                    for c, cell in enumerate(row.cells):
                        if cell is not None:
                            boxes[f'{r},{c}'] = _page_box(cell, page)
                            paths[f'{r},{c}'] = f'{path}/rows/{r}/cells/{c}'
                # Flag structural continuity only on adjacent, aligned table fragments.
                # The financial layer additionally checks title, headers and scope.
                edges = tuple(sorted({round(_page_box(cell, page)[0], 2)
                                      for cell in table.cells}))
                continuation = bool(previous and index == 0 and previous[0] == number - 1
                    and previous[1] > 0.82 and box[1] < 0.18 and len(previous[2]) == len(edges)
                    and all(abs(left - right) <= 0.015 for left, right in zip(previous[2], edges))
                    and not any(word in context for word in ('资产负债表', '利润表', '现金流量表')))
                grid = {'rows': rows, 'cell_paths': paths, 'cell_bboxes': boxes,
                        'caption': '', 'context': context, 'continuation': continuation}
                elements.append(make_element('pdfplumber', number, path, box, ElementType.TABLE,
                    '\n'.join(' | '.join(row) for row in rows), financial_grid=grid,
                    table_settings={'snap_x_tolerance': 7}))
                previous = (number, box[3], edges)
                top = max(top, table.bbox[3])
            after = _between_tables(page, top, page.bbox[3], f'pages/{number-1}/tail')
            if after:
                elements.append(after)
            if hasattr(page, 'close'):
                page.close()
    # Combined with the PDF digest by the evidence index. Increment this revision
    # when the table settings, reading order or addressing contract changes.
    artifact_id = f'pdfplumber-{pdfplumber.__version__}/financial-grid-v1-snap-x7'
    for element in elements:
        element.metadata['artifact_id'] = artifact_id
    return elements
