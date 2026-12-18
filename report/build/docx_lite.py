"""Tiny Word (.docx) writer: headings, paragraphs, bullets, figures with captions, tables, TOC fields. No dependencies except Pillow."""
import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image

CM = 360000                  # EMU per cm
DXA = 567                    # twips per cm
BLUE = "0F4761"
TEAL = "0F9ED5"
BAND = "DCEEF8"
NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')


def esc(t):
    return escape(t, {'"': "&quot;"})


def runs(text, base_rpr=""):
    """'plain **bold** *italic*' -> run xml"""
    out = []
    for tok in re.split(r"(\*\*.+?\*\*|\*[^*]+?\*)", text):
        if not tok:
            continue
        rpr = base_rpr
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            tok, rpr = tok[2:-2], base_rpr + "<w:b/>"
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            tok, rpr = tok[1:-1], base_rpr + "<w:i/>"
        parts = tok.split("\n")
        for k, part in enumerate(parts):
            if k:
                out.append("<w:r><w:br/></w:r>")
            out.append(f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{esc(part)}</w:t></w:r>')
    return "".join(out)


def field(instr, result, rpr=""):
    r = f"<w:rPr>{rpr}</w:rPr>"
    return (f'<w:r>{r}<w:fldChar w:fldCharType="begin"/></w:r><w:r>{r}<w:instrText xml:space="preserve"> {instr} </w:instrText></w:r>'
            f'<w:r>{r}<w:fldChar w:fldCharType="separate"/></w:r><w:r>{r}<w:t>{esc(result)}</w:t></w:r><w:r>{r}<w:fldChar w:fldCharType="end"/></w:r>')


def para(inner, style=None, jc=None, keep_next=False, before=None, after=None, page_break_before=False, keep_lines=False):
    ppr = ""
    if style:
        ppr += f'<w:pStyle w:val="{style}"/>'
    if keep_next:
        ppr += "<w:keepNext/>"
    if keep_lines:
        ppr += "<w:keepLines/>"
    if page_break_before:
        ppr += "<w:pageBreakBefore/>"
    if before is not None or after is not None:
        ppr += "<w:spacing" + (f' w:before="{before}"' if before is not None else "") + (f' w:after="{after}"' if after is not None else "") + "/>"
    if jc:
        ppr += f'<w:jc w:val="{jc}"/>'
    return f"<w:p><w:pPr>{ppr}</w:pPr>{inner}</w:p>"


STYLES = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="Times New Roman" w:cs="Times New Roman"/><w:sz w:val="22"/><w:szCs w:val="22"/><w:lang w:val="en-GB"/></w:rPr></w:rPrDefault>
<w:pPrDefault><w:pPr><w:spacing w:after="100" w:line="288" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/><w:pPr><w:jc w:val="both"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:pPr><w:keepNext/><w:keepLines/><w:spacing w:before="280" w:after="120"/><w:jc w:val="left"/><w:outlineLvl w:val="0"/></w:pPr>
<w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/><w:color w:val="{BLUE}"/><w:sz w:val="32"/><w:szCs w:val="32"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:pPr><w:keepNext/><w:keepLines/><w:spacing w:before="200" w:after="80"/><w:jc w:val="left"/><w:outlineLvl w:val="1"/></w:pPr>
<w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/><w:color w:val="{BLUE}"/><w:sz w:val="26"/><w:szCs w:val="26"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:pPr><w:keepNext/><w:keepLines/><w:spacing w:before="140" w:after="60"/><w:jc w:val="left"/><w:outlineLvl w:val="2"/></w:pPr>
<w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/><w:b/><w:color w:val="{BLUE}"/><w:sz w:val="23"/><w:szCs w:val="23"/></w:rPr></w:style>
<w:style w:type="paragraph" w:customStyle="1" w:styleId="FrontHeading"><w:name w:val="Front Heading"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:pPr><w:keepNext/><w:spacing w:before="120" w:after="160"/><w:jc w:val="left"/></w:pPr>
<w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/><w:color w:val="{BLUE}"/><w:sz w:val="34"/><w:szCs w:val="34"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Caption"><w:name w:val="caption"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:pPr><w:spacing w:before="40" w:after="140" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr><w:rPr><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr></w:style>
<w:style w:type="paragraph" w:customStyle="1" w:styleId="TableText"><w:name w:val="Table Text"/><w:basedOn w:val="Normal"/><w:qFormat/>
<w:pPr><w:spacing w:before="20" w:after="20" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr><w:rPr><w:sz w:val="19"/><w:szCs w:val="19"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="ListBullet"><w:name w:val="List Bullet"/><w:basedOn w:val="Normal"/><w:qFormat/>
<w:pPr><w:numPr><w:numId w:val="1"/></w:numPr><w:spacing w:after="50"/><w:ind w:left="454" w:hanging="284"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="TOC1"><w:name w:val="toc 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="39"/>
<w:pPr><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="9290"/></w:tabs><w:spacing w:before="70" w:after="20" w:line="240" w:lineRule="auto"/><w:jc w:val="left"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="TOC2"><w:name w:val="toc 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="39"/>
<w:pPr><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="9290"/></w:tabs><w:spacing w:before="0" w:after="10" w:line="240" w:lineRule="auto"/><w:ind w:left="284"/><w:jc w:val="left"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="TableofFigures"><w:name w:val="table of figures"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="99"/>
<w:pPr><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="9290"/></w:tabs><w:spacing w:before="0" w:after="25" w:line="240" w:lineRule="auto"/><w:jc w:val="left"/></w:pPr><w:rPr><w:sz w:val="21"/></w:rPr></w:style>
<w:style w:type="character" w:styleId="Hyperlink"><w:name w:val="Hyperlink"/><w:uiPriority w:val="99"/></w:style>
<w:style w:type="table" w:default="1" w:styleId="TableNormal"><w:name w:val="Normal Table"/><w:uiPriority w:val="99"/><w:tblPr><w:tblInd w:w="0" w:type="dxa"/><w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:left w:w="108" w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/><w:right w:w="108" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style>
</w:styles>'''

NUMBERING = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:abstractNum w:abstractNumId="0"><w:multiLevelType w:val="hybridMultilevel"/>
<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="&#x27A2;"/><w:lvlJc w:val="left"/><w:pPr><w:ind w:left="454" w:hanging="284"/></w:pPr><w:rPr><w:rFonts w:ascii="Segoe UI Symbol" w:hAnsi="Segoe UI Symbol" w:cs="Segoe UI Symbol"/><w:sz w:val="18"/></w:rPr></w:lvl></w:abstractNum>
<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num></w:numbering>'''

SETTINGS = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:zoom w:percent="100"/><w:defaultTabStop w:val="720"/>
<w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat></w:settings>'''


class Doc:
    def __init__(self, title="", author="", margins_cm=(2.2, 2.3, 2.2, 2.3), text_width_cm=16.4):
        self.body, self.media, self.rels = [], [], []
        self.fig_n = self.tab_n = 0
        self.labels = {}          # key -> "Figure 3" / "Table 5"
        self.title, self.author = title, author
        self.margins = margins_cm
        self.text_width = text_width_cm
        self.images = {}          # path -> rId
        self.pics = 0

    # ---------- text
    def add(self, xml):
        self.body.append(xml)

    def h1(self, t, page_break=False):
        self.add(para(runs(t), "Heading1", page_break_before=page_break))

    def h2(self, t):
        self.add(para(runs(t), "Heading2"))

    def h3(self, t):
        self.add(para(runs(t), "Heading3"))

    def front(self, t, page_break=False):
        self.add(para(runs(t), "FrontHeading", page_break_before=page_break))

    def p(self, t, jc=None, keep_next=False, style=None, after=None, before=None):
        self.add(para(runs(t), style, jc, keep_next, before=before, after=after))

    def bullets(self, items):
        for t in items:
            self.add(para(runs(t), "ListBullet"))

    def page_break(self):
        self.add('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')

    # ---------- figures and tables
    def _rid(self, path):
        if path not in self.images:
            self.images[path] = f"rId{100 + len(self.images)}"
        return self.images[path]

    def picture_xml(self, path, width_cm, alt=""):
        with Image.open(path) as im:
            w, h = im.size
        cx = int(width_cm * CM)
        cy = int(cx * h / w)
        self.pics += 1
        n = self.pics
        rid = self._rid(path)
        return (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
                f'<wp:docPr id="{n}" name="Picture {n}" descr="{esc(alt)}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
                f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic><pic:nvPicPr><pic:cNvPr id="{n}" name="img{n}"/><pic:cNvPicPr/></pic:nvPicPr>'
                f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
                f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic>'
                f'</a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')

    def caption(self, kind, text, key=None):
        if kind == "Figure":
            self.fig_n += 1
            n = self.fig_n
        else:
            self.tab_n += 1
            n = self.tab_n
        if key:
            self.labels[key] = f"{kind} {n}"
        inner = runs(f"{kind} ") + field(f"SEQ {kind} \\* ARABIC", str(n)) + runs(f": {text}")
        self.add(para(inner, "Caption"))

    def figure(self, path, width_cm, caption, key=None, alt=""):
        self.add(para(self.picture_xml(str(path), width_cm, alt or caption), jc="center", keep_next=True, before=60, after=20))
        self.caption("Figure", caption, key)

    def figure_row(self, paths, widths_cm, caption, key=None):
        """two or more pictures side by side (a table without borders), one caption"""
        cells = []
        for pth, wcm in zip(paths, widths_cm):
            tw = int((wcm + 0.1) * DXA)
            cells.append(f'<w:tc><w:tcPr><w:tcW w:w="{tw}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
                         + para(self.picture_xml(str(pth), wcm, caption), jc="center", keep_next=True, before=0, after=0) + "</w:tc>")
        grid = "".join(f'<w:gridCol w:w="{int((w + 0.1) * DXA)}"/>' for w in widths_cm)
        self.add(f'<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid><w:tr>{"".join(cells)}</w:tr></w:tbl>')
        self.caption("Figure", caption, key)

    def table(self, header, rows, widths_cm, caption, key=None, align=None, bold_last=False, bold_first_col=False, keep_together=True, size=None):
        n = len(header)
        align = align or (["left"] + ["center"] * (n - 1))
        szrpr = f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>' if size else ""

        def cell(txt, w, fill=None, bold=False, color=None, jc="center", keep=True):
            tcpr = f'<w:tcW w:w="{int(w * DXA)}" w:type="dxa"/>'
            if fill:
                tcpr += f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>'
            tcpr += '<w:vAlign w:val="center"/>'
            rpr = szrpr + ("<w:b/>" if bold else "") + (f'<w:color w:val="{color}"/>' if color else "")
            return f"<w:tc><w:tcPr>{tcpr}</w:tcPr>" + para(runs(str(txt), rpr), "TableText", jc=jc, keep_next=keep) + "</w:tc>"
        grid = "".join(f'<w:gridCol w:w="{int(w * DXA)}"/>' for w in widths_cm)
        border = "".join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>' for s in ("top", "left", "bottom", "right", "insideH", "insideV"))
        xml = [f'<w:tbl><w:tblPr><w:tblW w:w="{int(sum(widths_cm) * DXA)}" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>{border}</w:tblBorders><w:tblLayout w:type="fixed"/>'
               f'<w:tblCellMar><w:left w:w="70" w:type="dxa"/><w:right w:w="70" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>{grid}</w:tblGrid>']
        xml.append('<w:tr><w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>' + "".join(cell(h, w, TEAL, True, "FFFFFF", "center") for h, w in zip(header, widths_cm)) + "</w:tr>")
        for i, row in enumerate(rows):
            fill = BAND if i % 2 == 0 else None
            last = i == len(rows) - 1
            keep = keep_together or i <= 1 or i >= len(rows) - 2   # a long table may split in the middle (header row repeats)
            tcs = "".join(cell(v, w, fill, (bold_last and last) or (bold_first_col and j == 0), None, align[j], keep) for j, (v, w) in enumerate(zip(row, widths_cm)))
            xml.append(f"<w:tr><w:trPr><w:cantSplit/></w:trPr>{tcs}</w:tr>")
        xml.append("</w:tbl>")
        self.add("".join(xml))
        self.caption("Table", caption, key)

    # ---------- fields
    def toc(self, instr='TOC \\o "1-2" \\h \\z \\u', placeholder="(contents are filled in by Word)"):
        self.add(para(field(instr, placeholder), "Normal", jc="left"))

    def raw_para(self, inner, **kw):
        self.add(para(inner, **kw))

    # ---------- output
    def ref(self, text):
        return re.sub(r"\{(fig|tab):(\w+)\}", lambda m: self.labels.get(m.group(2), "??"), text)

    def save(self, path):
        body = self.ref("".join(self.body))
        t, r, b, l = self.margins
        sect = (f'<w:sectPr><w:footerReference w:type="default" r:id="rId2"/><w:footerReference w:type="first" r:id="rId3"/><w:pgSz w:w="11906" w:h="16838"/>'
                f'<w:pgMar w:top="{int(t * DXA)}" w:right="{int(r * DXA)}" w:bottom="{int(b * DXA)}" w:left="{int(l * DXA)}" w:header="567" w:footer="567" w:gutter="0"/><w:titlePg/></w:sectPr>')
        doc = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {NS}><w:body>{body}{sect}</w:body></w:document>'
        footer = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:ftr {NS}>'
                  + para(field("PAGE", "1", '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:color w:val="156082"/><w:sz w:val="20"/>'), jc="center") + "</w:ftr>")
        footer_first = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:ftr {NS}><w:p/></w:ftr>'
        rels = ['<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
                '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>',
                '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer2.xml"/>',
                '<Relationship Id="rId4" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>',
                '<Relationship Id="rId5" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>']
        exts = set()
        for pth, rid in self.images.items():
            ext = Path(pth).suffix.lower().lstrip(".")
            ext = "jpeg" if ext == "jpg" else ext
            exts.add(ext)
            rels.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{rid}.{ext}"/>')
        ctypes = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                  '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'
                  + "".join(f'<Default Extension="{e}" ContentType="image/{e}"/>' for e in sorted(exts))
                  + '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                  '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
                  '<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>'
                  '<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>'
                  '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
                  '<Override PartName="/word/footer2.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
                  '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/></Types>')
        root_rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                     '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
                     '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/></Relationships>')
        core = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
                'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
                f'<dc:title>{esc(self.title)}</dc:title><dc:creator>{esc(self.author)}</dc:creator></cp:coreProperties>')
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", ctypes)
            z.writestr("_rels/.rels", root_rels)
            z.writestr("word/document.xml", doc)
            z.writestr("word/styles.xml", STYLES)
            z.writestr("word/numbering.xml", NUMBERING)
            z.writestr("word/settings.xml", SETTINGS)
            z.writestr("word/footer1.xml", footer)
            z.writestr("word/footer2.xml", footer_first)
            z.writestr("word/_rels/document.xml.rels",
                       '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + "".join(rels) + "</Relationships>")
            z.writestr("docProps/core.xml", core)
            for pth, rid in self.images.items():
                ext = Path(pth).suffix.lower().lstrip(".")
                ext = "jpeg" if ext == "jpg" else ext
                z.write(pth, f"word/media/{rid}.{ext}")

