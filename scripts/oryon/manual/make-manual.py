#!/usr/bin/env python3
"""make-manual.py <MANUAL.md> <out-dir> -- the user manual as HTML, Word, LaTeX and PDF from one Markdown file.
Needs pandoc, xelatex (TeX Live) and python-docx. MANUAL.md is the Markdown export of the online manual."""
import re, subprocess, sys, pathlib
import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, RGBColor

HERE = pathlib.Path(__file__).resolve().parent
NAME = 'llama-snapdragon-manual'
PAPER = 'Decode Optimization of Qwen4-35B-A3B on Snapdragon X2 Elite via llama.cpp OpenCL'
FROM = 'markdown-raw_tex-raw_html-tex_math_dollars-tex_math_single_backslash-smart-citations-subscript-superscript-example_lists'

def cells(line):
    return [c.strip() for c in re.split(r'(?<!\\)\|', line.strip().strip('|'))]

def load(path):
    s = pathlib.Path(path).read_text(encoding='utf-8').replace('\u2019', "'").replace('\u201c', '"').replace('\u201d', '"')
    lines = s.split('\n')
    title = lines[0].lstrip('# ').strip()
    m = re.match(r'(\w{3} \d+, \d{4})', lines[2]); date = m.group(1) if m else ''
    s = '\n'.join(lines[3:]).replace('in the companion paper, Doc.', f'in the companion paper, "{PAPER}".')
    out, L, i, code = [], s.split('\n'), 0, False
    while i < len(L):
        if L[i].startswith('```'): code = not code
        if not code and L[i].startswith('|') and i + 1 < len(L) and re.match(r'^\|[ :|-]+\|$', L[i + 1]):
            j = i
            while j < len(L) and L[j].startswith('|'): j += 1
            rows = [cells(x) for k, x in enumerate(L[i:j]) if k != 1]; n = len(rows[0])
            w = []
            for c in range(n):   # column widths follow the content: longest word sets the minimum, text length the share
                t = [re.sub(r'[`\\]|\]\([^)]*\)', '', r[c]) if c < len(r) else '' for r in rows]
                word = max((len(x) for y in t for x in re.split(r'[ /\u2013]', y)), default=1)
                w.append(max(min(max(map(len, t)), 60), min(word, 22) + 3, 9))
            tot = sum(w)
            out += [L[i], '|' + '|'.join('-' * max(3, round(200 * x / tot)) for x in w) + '|'] + L[i + 2:j]; i = j; continue
        out.append(L[i]); i += 1
    return title, date, '\n'.join(out)

def pandoc(text, *args):
    subprocess.run(['pandoc', '-f', FROM, *args], input=text, text=True, check=True)

def slug(t): return re.sub(r'[^\w\- ]', '', re.sub(r'[`\\]', '', t).lower()).strip().replace(' ', '-')

def shade(cell, color):
    p = cell._tc.get_or_add_tcPr(); e = OxmlElement('w:shd'); e.set(qn('w:val'), 'clear'); e.set(qn('w:color'), 'auto'); e.set(qn('w:fill'), color); p.append(e)

def style_docx(f):
    d = docx.Document(f)
    for s in d.sections: s.page_width, s.page_height, s.left_margin, s.right_margin, s.top_margin, s.bottom_margin = Cm(21), Cm(29.7), Cm(2), Cm(2), Cm(2), Cm(2)
    st = d.styles
    def font(name, size, color=None, bold=None, before=None, after=None, face='Calibri'):
        x = next((y for y in st if (y.name or '').lower() == name.lower()), None)
        if x is None: return
        x.font.name = face; x.font.size = Pt(size)
        rf = x.element.get_or_add_rPr().get_or_add_rFonts()
        for a in ('w:asciiTheme', 'w:hAnsiTheme', 'w:eastAsiaTheme', 'w:cstheme'):
            if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
        for a in ('w:ascii', 'w:hAnsi', 'w:cs'): rf.set(qn(a), face)
        if color: x.font.color.rgb = RGBColor.from_string(color)
        if bold is not None: x.font.bold = bold
        if before is not None and hasattr(x, 'paragraph_format'): x.paragraph_format.space_before, x.paragraph_format.space_after = Pt(before), Pt(after)
    for n in ('Normal', 'Body Text', 'First Paragraph', 'Compact'): font(n, 11, before=0, after=6 if n != 'Compact' else 2)
    font('Title', 24, '14344F', True, 0, 4); font('Author', 11, '555555', None, 0, 0); font('Date', 11, '555555', None, 0, 12)
    font('Heading 1', 17, '14344F', True, 18, 6); font('Heading 2', 13, '1F5C8A', True, 12, 4); font('Heading 3', 11.5, '1F5C8A', True, 8, 3)
    font('Verbatim Char', 9.5, face='Consolas'); font('Source Code', 9, before=2, after=8, face='Consolas')
    width = 17.0
    for t in d.tables:
        t.alignment = WD_TABLE_ALIGNMENT.LEFT; t.autofit = False
        g = t._tbl.tblGrid.findall(qn('w:gridCol')); w = [float(x.get(qn('w:w')) or 1) for x in g]; tot = sum(w)
        pr = t._tbl.tblPr; b = OxmlElement('w:tblBorders')
        for e in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
            x = OxmlElement('w:' + e); x.set(qn('w:val'), 'single'); x.set(qn('w:sz'), '4'); x.set(qn('w:space'), '0'); x.set(qn('w:color'), 'C5CDD5'); b.append(x)
        for old in pr.findall(qn('w:tblW')) + pr.findall(qn('w:tblBorders')) + pr.findall(qn('w:tblLayout')): pr.remove(old)
        tw = OxmlElement('w:tblW'); tw.set(qn('w:w'), str(int(width * 567))); tw.set(qn('w:type'), 'dxa')
        lay = OxmlElement('w:tblLayout'); lay.set(qn('w:type'), 'fixed')
        order = ['tblStyle', 'tblpPr', 'tblOverlap', 'bidiVisual', 'tblStyleRowBandSize', 'tblStyleColBandSize', 'tblW', 'jc', 'tblCellSpacing', 'tblInd', 'tblBorders', 'shd', 'tblLayout', 'tblCellMar', 'tblLook']
        for x in (tw, b, lay): pr.append(x)
        kids = sorted(list(pr), key=lambda x: order.index(x.tag.split('}')[1]) if x.tag.split('}')[1] in order else 99)
        for x in list(pr): pr.remove(x)
        for x in kids: pr.append(x)
        for i, x in enumerate(g): x.set(qn('w:w'), str(int(width * 567 * w[i] / tot)))
        size = 9 if len(w) < 6 else 8
        for r, row in enumerate(t.rows):
            trp = row._tr.get_or_add_trPr(); c = OxmlElement('w:cantSplit'); trp.append(c)
            if r == 0 and trp.find(qn('w:tblHeader')) is None: trp.append(OxmlElement('w:tblHeader'))
            for i, cell in enumerate(row.cells):
                cell.width = Cm(width * w[i] / tot)
                if r == 0: shade(cell, 'E4ECF3')
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(1.5)
                    for u in p.runs:
                        u.font.size = Pt(size - 0.5 if u.style is not None and u.style.name == 'Verbatim Char' else size)
                        if r == 0: u.font.bold = True
        after = t._tbl.getnext()   # space after a table
        if after is not None and after.tag == qn('w:p'):
            from docx.text.paragraph import Paragraph
            q = Paragraph(after, t._parent)
            if not (q.style.name or '').lower().startswith('heading'): q.paragraph_format.space_before = Pt(8)
    for pr in d.element.body.iter(qn('w:pPr')):   # pandoc puts wordWrap before pStyle, which the schema does not allow
        k = pr.find(qn('w:pStyle'))
        if k is not None and pr[0] is not k: pr.remove(k); pr.insert(0, k)
    se = d.settings.element; z = se.find(qn('w:zoom'))
    if z is not None:
        se.remove(z); wp = se.find(qn('w:writeProtection')); vw = se.find(qn('w:view')); at = max([list(se).index(x) + 1 for x in (wp, vw) if x is not None], default=0); se.insert(at, z)
    for x in se.findall(qn('w:embedSystemFonts')): se.remove(x)
    for m in d.element.body.iter(qn('w:pgMar')):
        for a, v in (('w:header', '708'), ('w:footer', '708'), ('w:gutter', '0')):
            if m.get(qn(a)) is None: m.set(qn(a), v)
    for x in d.part.numbering_part.element.iter(qn('w:nsid')): x.set(qn('w:val'), x.get(qn('w:val')).rjust(8, '0'))
    d.save(f)

def main():
    src, out = sys.argv[1], pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    title, date, body = load(src)
    meta = ['-M', f'title={title}', '-M', 'author=Satoshi Matsuoka', '-M', f'date={date}', '-M', 'lang=en']
    up = ['--shift-heading-level-by=-1']
    pandoc(body, '-t', 'html5', '-s', '--toc', '--toc-depth=2', '--embed-resources', '--template', str(HERE / 'manual.html'), '--no-highlight', *meta, *up, '-o', str(out / f'{NAME}.html'))
    toc = '\n'.join(f'- [{re.sub("[`]", "", h)}](#{slug(h)})' for h in re.findall(r'^## (.+)$', body, re.M))
    pandoc('**Contents**\n\n' + toc + '\n\n' + body, '-t', 'docx', *meta, *up, '--no-highlight', '-o', str(out / f'{NAME}.docx'))
    style_docx(out / f'{NAME}.docx')
    pandoc(body, '-t', 'latex', '-s', '--toc', '--toc-depth=2', '--no-highlight', '--lua-filter', str(HERE / 'latex.lua'), '-H', str(HERE / 'preamble.tex'),
           '-V', 'documentclass=article', '-V', 'fontsize=11pt', '-V', 'papersize=a4', '-V', 'geometry=margin=2cm', '-V', 'colorlinks=true', '-V', 'linkcolor=accent', '-V', 'urlcolor=accent', *meta, *up, '-o', str(out / f'{NAME}.tex'))
    for _ in range(3):
        r = subprocess.run(['xelatex', '-interaction=nonstopmode', '-halt-on-error', f'{NAME}.tex'], cwd=out, capture_output=True, text=True, errors='replace')
        if r.returncode: print(r.stdout[-3000:]); sys.exit('xelatex failed')
    log = (out / f'{NAME}.log').read_text(errors='replace')
    big = [float(x) for x in re.findall(r'Overfull \\hbox \(([\d.]+)pt', log)]
    print('overfull lines over 5pt:', sum(x > 5 for x in big), 'missing characters:', log.count('Missing character'))
    for e in ('aux', 'log', 'toc', 'out'): (out / f'{NAME}.{e}').unlink(missing_ok=True)
    print(*sorted(f'{p.name} {p.stat().st_size}' for p in out.glob(NAME + '.*')), sep='\n')

main()
