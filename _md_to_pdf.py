"""
Markdown-to-PDF converter with proper image embedding and table rendering.
Uses: markdown (MD->HTML), xhtml2pdf (HTML->PDF).

Strategy for tables:
- All tables render as proper HTML <table> elements
- Tables with 5-7 columns get reduced font (7pt)
- Tables with 8+ columns get further reduced font (6pt)
- If xhtml2pdf crashes on a specific table, only that table falls back to <pre>
"""
import os, re, base64, html as html_mod, sys, traceback, shutil
from io import BytesIO
import markdown
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping

BASE = os.path.dirname(os.path.abspath(__file__))

# ── Register Arial TTF with reportlab for full Turkish/Unicode support ──
_FONT_SRC = r"C:\Windows\Fonts"
_FONT_LOCAL = os.path.join(BASE, "fonts")
os.makedirs(_FONT_LOCAL, exist_ok=True)

_VARIANTS = [
    ("arial.ttf",   "CustomArial",            0, 0),
    ("arialbd.ttf", "CustomArial_bold",       1, 0),
    ("ariali.ttf",  "CustomArial_italic",     0, 1),
    ("arialbi.ttf", "CustomArial_bolditalic", 1, 1),
]
for fname, reg_name, _b, _i in _VARIANTS:
    dst = os.path.join(_FONT_LOCAL, fname)
    if not os.path.exists(dst):
        src_path = os.path.join(_FONT_SRC, fname)
        if os.path.exists(src_path):
            shutil.copy2(src_path, dst)
    if os.path.exists(dst):
        pdfmetrics.registerFont(TTFont(reg_name, dst))

addMapping("CustomArial", 0, 0, "CustomArial")
addMapping("CustomArial", 1, 0, "CustomArial_bold")
addMapping("CustomArial", 0, 1, "CustomArial_italic")
addMapping("CustomArial", 1, 1, "CustomArial_bolditalic")

# ── Inject into xhtml2pdf's DEFAULT_FONT so it resolves our font by name ──
from xhtml2pdf import default as _xhtml2pdf_default
_custom_entries = {
    "customarial":      "CustomArial",
    "customarial_00":   "CustomArial",
    "customarial_10":   "CustomArial_bold",
    "customarial_01":   "CustomArial_italic",
    "customarial_11":   "CustomArial_bolditalic",
}
_xhtml2pdf_default.DEFAULT_FONT.update(_custom_entries)

from xhtml2pdf import pisa

CSS = """
@page {
    size: A4;
    margin: 2cm 1.5cm;
}
body {
    font-family: 'CustomArial';
    font-size: 10pt;
    line-height: 1.5;
    color: #1a1a1a;
}
h1 { font-size: 18pt; color: #1a1a2e; margin-top: 14pt; margin-bottom: 6pt; page-break-after: avoid; }
h2 { font-size: 14pt; color: #1a1a2e; margin-top: 12pt; margin-bottom: 5pt; page-break-after: avoid; border-bottom: 1px solid #ccc; padding-bottom: 3pt; }
h3 { font-size: 12pt; color: #333; margin-top: 10pt; margin-bottom: 4pt; page-break-after: avoid; }
h4 { font-size: 11pt; color: #444; margin-top: 8pt; margin-bottom: 3pt; }
p  { margin: 4pt 0; }
strong { color: #111; }
em { color: #333; }

img {
    max-width: 100%;
    display: block;
    margin: 6pt auto;
}

table {
    border-collapse: collapse;
    width: 100%;
    margin: 6pt 0;
    font-size: 8pt;
}
th, td {
    border: 1px solid #aaa;
    padding: 2pt 4pt;
    text-align: left;
    vertical-align: top;
}
th {
    background-color: #e8edf5;
    font-weight: bold;
    color: #1a1a2e;
}

code {
    font-family: 'CustomArial';
    font-size: 9pt;
    background-color: #f0f0f0;
    color: #222;
    padding: 1pt 3pt;
}
pre {
    font-family: 'CustomArial';
    font-size: 7pt;
    line-height: 1.25;
    background-color: #f5f5f5;
    color: #222;
    padding: 6pt;
    border: 1px solid #ccc;
    white-space: pre-wrap;
    word-wrap: break-word;
}
blockquote {
    border-left: 3pt solid #1565c0;
    margin: 6pt 0;
    padding: 4pt 8pt;
    color: #333;
    background-color: #f5f8ff;
}

hr { border: none; border-top: 1px solid #ddd; margin: 10pt 0; }
a { color: #1565c0; text-decoration: underline; }
ul, ol { margin: 3pt 0 3pt 15pt; padding: 0; }
li { margin: 2pt 0; }
"""


def embed_images_base64(html_str: str, base_path: str) -> str:
    """Replace relative image paths with base64 data URIs."""
    def replacer(m):
        prefix = m.group(1)
        src = m.group(2)
        suffix = m.group(3)
        if src.startswith('data:') or src.startswith('http'):
            return m.group(0)
        img_path = os.path.join(base_path, src)
        if not os.path.isfile(img_path):
            return m.group(0)
        ext = os.path.splitext(img_path)[1].lower().lstrip('.')
        if ext == 'jpg':
            ext = 'jpeg'
        try:
            with open(img_path, 'rb') as f:
                data = base64.b64encode(f.read()).decode('ascii')
            return f'{prefix}data:image/{ext};base64,{data}{suffix}'
        except Exception:
            return m.group(0)
    return re.sub(r'(<img[^>]+src=["\'])([^"\']+)(["\'])', replacer, html_str)


def strip_details_blocks(md_text: str) -> str:
    """Remove <details>...</details> blocks (ASCII fallbacks hidden for PDF)."""
    return re.sub(r'<details>.*?</details>', '', md_text, flags=re.DOTALL)


def count_table_columns(table_html: str) -> int:
    """Count columns in the first row of an HTML table."""
    first_row = re.search(r'<tr>(.*?)</tr>', table_html, re.DOTALL)
    if not first_row:
        return 0
    return len(re.findall(r'<t[hd]', first_row.group(1)))


def table_to_text(table_html: str) -> str:
    """Convert an HTML table to aligned plain text for fallback."""
    from html.parser import HTMLParser

    class TableExtractor(HTMLParser):
        def __init__(self):
            super().__init__()
            self.rows = []
            self.current_row = []
            self.current_cell = ''
            self.in_cell = False

        def handle_starttag(self, tag, attrs):
            if tag == 'tr':
                self.current_row = []
            elif tag in ('th', 'td'):
                self.current_cell = ''
                self.in_cell = True

        def handle_data(self, data):
            if self.in_cell:
                self.current_cell += data

        def handle_endtag(self, tag):
            if tag in ('th', 'td'):
                self.in_cell = False
                self.current_row.append(self.current_cell.strip())
            elif tag == 'tr':
                if self.current_row:
                    self.rows.append(self.current_row)

    ext = TableExtractor()
    ext.feed(table_html)
    if not ext.rows:
        return ''

    ncols = max(len(r) for r in ext.rows)
    for r in ext.rows:
        while len(r) < ncols:
            r.append('')

    col_widths = [min(max(len(r[c]) for r in ext.rows), 35) for c in range(ncols)]

    lines = []
    for i, row in enumerate(ext.rows):
        cells = [cell[:35].ljust(col_widths[j]) for j, cell in enumerate(row)]
        lines.append(' | '.join(cells))
        if i == 0:
            lines.append('-+-'.join('-' * w for w in col_widths))
    return '\n'.join(lines)


def scale_tables(html_str: str) -> str:
    """
    Add font-size styling to tables based on column count.
    Does NOT convert to <pre> -- keeps proper table rendering.
    """
    table_pattern = re.compile(r'<table>(.*?)</table>', re.DOTALL)

    def size_replacer(m):
        inner = m.group(1)
        ncols = count_table_columns(m.group(0))
        if ncols >= 9:
            return f'<table style="font-size:5.5pt; line-height:1.2;">{inner}</table>'
        elif ncols >= 7:
            return f'<table style="font-size:6.5pt; line-height:1.2;">{inner}</table>'
        elif ncols >= 5:
            return f'<table style="font-size:7pt;">{inner}</table>'
        return m.group(0)

    return table_pattern.sub(size_replacer, html_str)


def try_render_pdf(html_str: str) -> tuple:
    """
    Try rendering HTML to PDF. Returns (pdf_bytes, error_count).
    If it crashes, returns (None, -1).
    """
    try:
        buf = BytesIO()
        status = pisa.CreatePDF(html_str, dest=buf, encoding='utf-8')
        return buf.getvalue(), status.err
    except Exception:
        return None, -1


def convert_problematic_tables_to_pre(html_str: str) -> str:
    """
    Incrementally convert tables to <pre> text blocks only when
    xhtml2pdf cannot render them. Tests each table individually.
    """
    table_pattern = re.compile(r'<table[^>]*>(.*?)</table>', re.DOTALL)
    tables = list(table_pattern.finditer(html_str))

    if not tables:
        return html_str

    problematic = set()

    for i, m in enumerate(tables):
        test_html = f"""<!DOCTYPE html><html><head><style>
        table {{border-collapse:collapse; font-size:7pt;}}
        th, td {{border:1px solid #aaa; padding:2pt 3pt;}}
        </style></head><body>{m.group(0)}</body></html>"""
        _, err = try_render_pdf(test_html)
        if err != 0:
            problematic.add(i)
            print(f"    Table {i+1} ({count_table_columns(m.group(0))} cols) -> fallback to pre-formatted text")

    if not problematic:
        return html_str

    for i in sorted(problematic, reverse=True):
        m = tables[i]
        text = table_to_text(m.group(0))
        replacement = (
            f'<pre style="font-size:6pt; background:#f8f8f8; color:#222; '
            f'border:1px solid #ccc; padding:5pt; white-space:pre-wrap;">'
            f'{html_mod.escape(text)}</pre>'
        )
        html_str = html_str[:m.start()] + replacement + html_str[m.end():]

    return html_str


def convert_md_to_pdf(md_path: str, pdf_path: str, landscape: bool = False):
    """Convert a single markdown file to PDF."""
    print(f"  Converting: {os.path.basename(md_path)} -> {os.path.basename(pdf_path)}")
    base_dir = os.path.dirname(os.path.abspath(md_path))

    with open(md_path, 'r', encoding='utf-8') as f:
        md_text = f.read()

    md_text = strip_details_blocks(md_text)

    html_body = markdown.markdown(
        md_text,
        extensions=['tables', 'fenced_code', 'toc', 'attr_list']
    )

    html_body = embed_images_base64(html_body, base_dir)

    html_body = scale_tables(html_body)

    page_css = CSS
    if landscape:
        page_css = page_css.replace("@page {\n    size: A4;", "@page {\n    size: A4 landscape;")

    full_html = f"""<!DOCTYPE html>
<html><head>
<meta charset="utf-8"/>
<style>{page_css}</style>
</head>
<body>
{html_body}
</body></html>"""

    pdf_bytes, err = try_render_pdf(full_html)

    if pdf_bytes is None or err:
        print(f"    First pass had issues (err={err}), testing tables individually...")
        html_body = convert_problematic_tables_to_pre(html_body)

        full_html = f"""<!DOCTYPE html>
<html><head>
<meta charset="utf-8"/>
<style>{page_css}</style>
</head>
<body>
{html_body}
</body></html>"""

        pdf_bytes, err = try_render_pdf(full_html)
        if pdf_bytes is None:
            print(f"    ERROR: PDF generation failed completely for {md_path}")
            return
        if err:
            print(f"    WARNING: {err} error(s) remain after table fixes")

    with open(pdf_path, 'wb') as f:
        f.write(pdf_bytes)
    size_kb = os.path.getsize(pdf_path) / 1024
    print(f"    -> {size_kb:.0f} KB")


if __name__ == '__main__':
    files = [
        ("01_data_discovery.md", "01_data_discovery.pdf", False),
        ("02_analysis.md", "02_analysis.pdf", False),
        ("03_lean_canvas.md", "03_lean_canvas.pdf", True),
        ("01_data_discovery_tr.md", "01_data_discovery_tr.pdf", False),
        ("02_analysis_tr.md", "02_analysis_tr.pdf", False),
        ("03_lean_canvas_tr.md", "03_lean_canvas_tr.pdf", True),
    ]
    print("Starting PDF conversion...\n")
    for md_name, pdf_name, landscape in files:
        md_path = os.path.join(BASE, md_name)
        pdf_path = os.path.join(BASE, pdf_name)
        if os.path.isfile(md_path):
            try:
                convert_md_to_pdf(md_path, pdf_path, landscape=landscape)
            except Exception as e:
                print(f"    ERROR converting {md_name}: {e}")
                traceback.print_exc()
        else:
            print(f"  SKIP: {md_name} not found")
    print("\nDone.")
