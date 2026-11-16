"""Genera la guía en PDF del notebook del ejercicio 2.

Lee el notebook ejecutado (`ejercicios/ej2_twap.ipynb`) tal cual, sin reejecutarlo, y
lo intercala con los comentarios de `comentarios/*.md`. El resultado respeta el orden
de las celdas del notebook: cada celda (Markdown o código, con sus salidas) va seguida
de su análisis.

Uso, desde la raíz del repositorio:
    python docs/ej2_explicado/build_pdf.py            # genera el PDF
    python docs/ej2_explicado/build_pdf.py --html     # deja también el HTML intermedio

Requisitos: mistune, pygments, pypdfium2 y Google Chrome (o Microsoft Edge) instalado.

Formato de los comentarios (`comentarios/*.md`, se leen en orden alfabético):
    === portada ===         HTML de la portada
    === preliminares ===    Markdown previo a las celdas (## y ### entran en el índice)
    === celda N ===         análisis de la celda N. La primera línea puede ser
                            "titulo: ..." (texto de la entrada del índice)
    === cierre ===          Markdown final (## y ### entran en el índice)
Dentro de cualquier bloque, una línea `@@code ruta inicio-fin` inserta esas líneas del
fichero con resaltado de sintaxis y su numeración real.
"""
import argparse
import base64
import html
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import mistune
import pypdfium2 as pdfium
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer
from pygments.token import STANDARD_TYPES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NOTEBOOK = ROOT / "ejercicios" / "ej2_twap.ipynb"
OUTPUT = ROOT / "docs" / "ejercicio_2_notebook_explicado.pdf"
BROWSERS = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path("/usr/bin/google-chrome"), Path("/usr/bin/chromium"),
    Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
]

md = mistune.create_markdown(escape=False, plugins=["table", "strikethrough"])


# ----------------------------------------------------------------- resaltado de código
def _css_class(ttype):
    while ttype not in STANDARD_TYPES:
        ttype = ttype.parent
    return STANDARD_TYPES[ttype]


def highlight_lines(src: str) -> list:
    """Resalta un fragmento de Python y lo devuelve línea a línea (HTML)."""
    lines = [[]]
    for ttype, value in PythonLexer().get_tokens(src):
        cls = _css_class(ttype)
        for i, part in enumerate(value.split("\n")):
            if i:
                lines.append([])
            if part:
                esc = html.escape(part)
                lines[-1].append(f'<span class="{cls}">{esc}</span>' if cls else esc)
    out = ["".join(l) for l in lines]
    if out and out[-1] == "" and src.endswith("\n"):
        out.pop()
    return out


def code_block(src: str, start: int = 1, title: str = "", cls: str = "") -> str:
    rows = []
    for n, line in enumerate(highlight_lines(src), start=start):
        rows.append(f'<div class="l"><span class="ln">{n}</span><span class="lc">{line or "&#8203;"}</span></div>')
    head = f'<div class="code-title">{title}</div>' if title else ""
    short = " short" if len(rows) <= 30 else ""
    return f'<div class="codebox {cls}{short}">{head}<div class="code highlight">{"".join(rows)}</div></div>'


_FILE_CACHE = {}


def file_excerpt(rel: str, a: int, b: int) -> str:
    path = ROOT / rel
    if rel not in _FILE_CACHE:
        src = path.read_text(encoding="utf-8")
        _FILE_CACHE[rel] = highlight_lines(src)
    lines = _FILE_CACHE[rel][a - 1:b]
    rows = "".join(
        f'<div class="l"><span class="ln">{n}</span><span class="lc">{l or "&#8203;"}</span></div>'
        for n, l in enumerate(lines, start=a)
    )
    title = f'<span class="file">{html.escape(rel)}</span> · líneas {a}–{b}'
    short = " short" if b - a < 30 else ""
    return (f'<div class="codebox src{short}"><div class="code-title">{title}</div>'
            f'<div class="code highlight">{rows}</div></div>')


# ----------------------------------------------------------------- comentarios
def load_comments() -> dict:
    blocks, key = {}, None
    for f in sorted((HERE / "comentarios").glob("*.md")):
        for line in f.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^=== (.+?) ===\s*$", line)
            if m:
                key = m.group(1).strip()
                blocks.setdefault(key, [])
                continue
            if key is not None:
                blocks[key].append(line)
    return {k: "\n".join(v).strip("\n") for k, v in blocks.items()}


def render_comment(text: str) -> str:
    """Markdown → HTML con la directiva @@code."""
    parts, buf = [], []
    for line in text.splitlines():
        m = re.match(r"^@@code\s+(\S+)\s+(\d+)-(\d+)(?:@@)?\s*$", line.strip())
        if m:
            parts.append(md("\n".join(buf)))
            buf = []
            parts.append(file_excerpt(m.group(1), int(m.group(2)), int(m.group(3))))
        else:
            buf.append(line)
    parts.append(md("\n".join(buf)))
    return "".join(parts)


# ----------------------------------------------------------------- celdas del notebook
def fix_notebook_markdown(src: str) -> str:
    # Enlaces relativos (no funcionan en un PDF): se deja el texto y la ruta,
    # o solo el texto si ya muestra la ruta, como en [`x.ipynb`](x.ipynb).
    def relative_link(m: re.Match) -> str:
        text, path = m.group(1), m.group(2)
        if path.startswith("../"):
            path = path[3:]
        return text if path in text else f"{text} (<code>{path}</code>)"

    src = re.sub(r"\[([^\]]+)\]\((?!https?:|#|mailto:)([^)\s]+)\)", relative_link, src)
    # Las pocas fórmulas LaTeX del apéndice, en HTML.
    latex = {
        r"$-(e_a-\min(e_0,e_1))-0{,}05e_a/Q$": "−(e<sub>a</sub> − min(e<sub>0</sub>, e<sub>1</sub>)) − 0,05·e<sub>a</sub>/Q",
        r"$e_a$": "e<sub>a</sub>",
        r"$Q$": "Q",
    }
    for k, v in latex.items():
        src = src.replace(k, v)
    return src


def demote_headings(h: str, cls: str) -> str:
    return re.sub(r"<h([1-6])([^>]*)>(.*?)</h\1>", rf'<div class="{cls} {cls}\1">\3</div>', h, flags=re.S)


def strip_style(h: str) -> str:
    return re.sub(r"<style.*?</style>", "", h, flags=re.S)


# ----------------------------------------------------------------- documento
class Doc:
    def __init__(self, build: Path):
        self.build = build
        self.toc = []          # (nivel, texto, id)
        self.n = 0

    def marker(self, level: int, text: str) -> str:
        self.n += 1
        mid = self.n
        self.toc.append((level, text, mid))
        return f'<span class="mk" id="t{mid}">QQMK{mid:03d}QQ</span>'

    def heading_sections(self, h: str) -> str:
        """Añade marcador y entrada de índice a los <h1>/<h2> de preliminares y cierre."""
        def rep(m):
            lvl = int(m.group(1))
            txt = re.sub("<[^>]+>", "", m.group(2))
            mk = self.marker(lvl, txt) if lvl in (1, 2) else ""
            cls = ' class="part-title"' if lvl == 1 else ""
            return f'{mk}<h{lvl}{cls}>{m.group(2)}</h{lvl}>'
        return re.sub(r"<h([1-4])>(.*?)</h\1>", rep, h, flags=re.S)

    # ---------------------------------------------------------------- celdas
    def render_cell(self, i: int, cell: dict, comment: str) -> str:
        src = "".join(cell["source"])
        out = []
        title = ""
        if comment.startswith("titulo:"):
            first, _, comment = comment.partition("\n")
            title = first[len("titulo:"):].strip()
        kind = "Markdown" if cell["cell_type"] == "markdown" else "Código"
        if cell["cell_type"] == "markdown" and re.match(r"^#{1,2} ", src):
            sec_title = re.sub(r"^#+\s*", "", src.splitlines()[0])
            sec_title = re.sub(r"`([^`]*)`", r"\1", sec_title)
            out.append(f'<section class="nbsec">{self.marker(1, "Notebook · " + sec_title)}'
                       f'<h1 class="sec-title"><span class="sec-kicker">Sección del notebook</span>{html.escape(sec_title)}</h1></section>')
        toc_text = f"Celda {i} · {kind}" + (f" — {title}" if title else "")
        ex = cell.get("execution_count")
        badge = f' · <span class="inno">In [{ex}]</span>' if ex else ""
        out.append(f'<div class="cell {cell["cell_type"]}">')
        head = (f'{self.marker(2, toc_text)}<h2 class="cell-h"><span class="cell-num">Celda {i}</span>'
                f'<span class="cell-kind">{kind}{badge}</span>'
                f'{"<span class=cell-title>" + html.escape(title) + "</span>" if title else ""}</h2>')
        # El título de la celda no debe quedarse solo al pie de una página: se agrupa con
        # su contenido cuando este es corto (si es largo, se deja que se parta).
        if cell["cell_type"] == "markdown":
            body = demote_headings(md(fix_notebook_markdown(src)), "nbh")
            first = f'<div class="nbmd"><div class="tag">Contenido original de la celda</div>{body}</div>'
            short = len(src) < 1800
        else:
            first = code_block(src, 1, "Código de la celda", "nbcode")
            short = src.count("\n") < 40
        out.append(f'<div class="keep">{head}{first}</div>' if short else head + first)
        if cell["cell_type"] == "code":
            out.extend(self.render_outputs(i, ex, cell.get("outputs", [])))
        out.append("</div>")
        if comment.strip():
            out.append(f'<div class="analysis"><div class="analysis-h">Análisis de la celda {i}</div>'
                       f'{demote_headings(render_comment(comment), "ch")}</div>')
        return "\n".join(out)

    def render_outputs(self, i, ex, outputs) -> list:
        res = []
        for j, o in enumerate(outputs):
            t = o["output_type"]
            label = f"Salida{' [' + str(ex) + ']' if ex else ''}"
            if t == "stream":
                txt = html.escape("".join(o["text"]).rstrip("\n"))
                if o.get("name") == "stderr":
                    res.append(f'<div class="out err"><div class="out-h">{label} · stderr (avisos)</div><pre>{txt}</pre></div>')
                else:
                    res.append(f'<div class="out"><div class="out-h">{label} · texto</div><pre>{txt}</pre></div>')
            elif t in ("display_data", "execute_result"):
                d = o["data"]
                if "image/png" in d:
                    name = f"c{i:02d}_o{j}.png"
                    (self.build / "img" / name).write_bytes(base64.b64decode(d["image/png"]))
                    res.append(f'<div class="out fig"><div class="out-h">{label} · figura</div><img src="img/{name}"></div>')
                elif "text/html" in d:
                    res.append(f'<div class="out df"><div class="out-h">{label} · tabla</div>{strip_style("".join(d["text/html"]))}</div>')
                else:
                    txt = html.escape("".join(d.get("text/plain", "")))
                    res.append(f'<div class="out"><div class="out-h">{label}</div><pre>{txt}</pre></div>')
            elif t == "error":
                res.append(f'<div class="out err"><div class="out-h">Error</div><pre>{html.escape(o["ename"] + ": " + o["evalue"])}</pre></div>')
        return res

    # ---------------------------------------------------------------- índice
    def toc_html(self, pages: dict) -> str:
        rows = []
        for level, text, mid in self.toc:
            p = pages.get(mid, "")
            rows.append(f'<div class="toc-row lv{level}"><a href="#t{mid}">{html.escape(text)}</a>'
                        f'<span class="dots"></span><span class="pg">{p}</span></div>')
        return '<section class="toc"><h1 class="toc-title">Índice</h1>' + "".join(rows) + "</section>"


def build_html(build: Path, pages: dict) -> str:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    com = load_comments()
    doc = Doc(build)
    (build / "img").mkdir(parents=True, exist_ok=True)

    prelim = doc.heading_sections(render_comment(com.get("preliminares", "")))
    cells = [doc.render_cell(i, c, com.get(f"celda {i}", "")) for i, c in enumerate(nb["cells"])]
    cierre = doc.heading_sections(render_comment(com.get("cierre", "")))

    css = (HERE / "estilo.css").read_text(encoding="utf-8")
    css += HtmlFormatter(style="friendly").get_style_defs(".highlight")
    body = [
        f'<section class="cover">{com.get("portada", "")}</section>',
        doc.toc_html(pages),
        f'<section class="prelim">{prelim}</section>',
        *cells,
        f'<section class="cierre">{cierre}</section>',
    ]
    return ('<!doctype html><html lang="es"><head><meta charset="utf-8">'
            '<title>Ejercicio 2 · Notebook explicado</title>'
            f'<style>{css}</style></head><body>{"".join(body)}</body></html>'), doc


def find_browser() -> Path:
    for b in BROWSERS:
        if b.exists():
            return b
    raise SystemExit("No se encuentra Chrome ni Edge para imprimir el PDF.")


def print_pdf(html_path: Path, pdf_path: Path, profile: Path):
    cmd = [str(find_browser()), "--headless=new", "--disable-gpu", f"--user-data-dir={profile}",
           "--no-pdf-header-footer", "--generate-pdf-document-outline",
           f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()]
    subprocess.run(cmd, check=True, capture_output=True)


def locate_markers(pdf_path: Path) -> dict:
    """Página de cada marcador invisible (texto blanco de 2 px junto a cada título)."""
    pages = {}
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        for n in range(len(pdf)):
            text = pdf[n].get_textpage().get_text_range()
            for m in re.finditer(r"QQMK(\d{3})QQ", re.sub(r"\s+", "", text)):
                pages.setdefault(int(m.group(1)), n + 1)
    finally:
        pdf.close()
    return pages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", action="store_true", help="copiar también el HTML intermedio junto al PDF")
    ap.add_argument("--out", default=str(OUTPUT))
    args = ap.parse_args()
    out = Path(args.out)
    with tempfile.TemporaryDirectory() as tmp:
        build = Path(tmp)
        html_path, pdf_path = build / "guia.html", build / "guia.pdf"
        pages = {}
        for _ in range(2):   # 1.ª pasada: localizar páginas; 2.ª: escribirlas en el índice
            text, doc = build_html(build, pages)
            html_path.write_text(text, encoding="utf-8")
            print_pdf(html_path, pdf_path, build / "perfil")
            pages = locate_markers(pdf_path)
        missing = [t for _, t, mid in doc.toc if mid not in pages]
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(pdf_path, out)
        if args.html:
            shutil.copytree(build, out.with_suffix(""), dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("perfil", "*.pdf"))
        n_pages = len(pdfium.PdfDocument(str(out)))
        print(f"PDF: {out} · {n_pages} páginas · {len(doc.toc)} entradas de índice"
              + (f" · sin página: {missing}" if missing else ""))


if __name__ == "__main__":
    main()
