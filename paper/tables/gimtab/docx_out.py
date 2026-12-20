"""Write tables to a journal-style Word document (three horizontal rules, no vertical lines) and to CSV."""
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

FONT = "Arial"
SIZE_BODY = Pt(8)
SIZE_TITLE = Pt(9)
SIZE_NOTE = Pt(7.5)


def _border(cell, edges):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders")
        tcPr.append(b)
    for edge, sz in edges.items():
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single" if sz else "nil")
        if sz:
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:color"), "000000")
        b.append(el)


def _run(par, text, size, bold=False, italic=False):
    r = par.add_run(text)
    r.font.name = FONT
    r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    r.font.size = size
    r.bold = bold
    r.italic = italic
    return r


def _section(doc, landscape):
    sec = doc.sections[-1]
    if landscape != (sec.orientation == WD_ORIENT.LANDSCAPE):
        w, h = sec.page_width, sec.page_height
        sec.orientation = WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT
        sec.page_width, sec.page_height = h, w
    for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, m, Cm(2.0))


def add_table(doc, t, first=False):
    """t: dict(label, title, df, notes=[...], landscape=bool, group_rows=[(row_index, text)])."""
    if not first:
        doc.add_section()
    _section(doc, t.get("landscape", False))
    par = doc.add_paragraph()
    _run(par, f"{t['label']}. ", SIZE_TITLE, bold=True)
    _run(par, t["title"], SIZE_TITLE)
    par.paragraph_format.space_after = Pt(4)
    df = t["df"]
    groups = dict(t.get("group_rows", []))
    n_rows = 1 + len(df) + len(groups)
    tab = doc.add_table(rows=n_rows, cols=df.shape[1])
    tab.alignment = WD_TABLE_ALIGNMENT.CENTER
    tab.autofit = True
    for j, col in enumerate(df.columns):
        c = tab.cell(0, j)
        c.text = ""
        _run(c.paragraphs[0], str(col), SIZE_BODY, bold=True)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        _border(c, {"top": 8, "bottom": 4})
    r = 1
    for i, (_, row) in enumerate(df.iterrows()):
        if i in groups:
            cells = tab.rows[r].cells
            m = cells[0].merge(cells[-1])
            m.text = ""
            _run(m.paragraphs[0], groups[i], SIZE_BODY, italic=True)
            r += 1
        for j, v in enumerate(row):
            c = tab.cell(r, j)
            c.text = ""
            _run(c.paragraphs[0], "" if v is None else str(v), SIZE_BODY)
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
        r += 1
    for c in tab.rows[-1].cells:
        _border(c, {"bottom": 8})
    for row in tab.rows:
        for c in row.cells:
            for p_ in c.paragraphs:
                p_.paragraph_format.space_after = Pt(0)
                p_.paragraph_format.space_before = Pt(1)
    for note in t.get("notes", []):
        np_ = doc.add_paragraph()
        np_.paragraph_format.space_after = Pt(1)
        _run(np_, note, SIZE_NOTE)


def write_docx(tables, path, heading=None):
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = FONT
    st.font.size = SIZE_BODY
    if heading:
        par = doc.add_paragraph()
        _run(par, heading, Pt(11), bold=True)
    for k, t in enumerate(tables):
        add_table(doc, t, first=(k == 0))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    return Path(path)


def write_csv(t, out_dir):
    p = Path(out_dir) / f"{t['file']}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    t["df"].to_csv(p, index=False, encoding="utf-8-sig")
    return p
