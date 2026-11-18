"""Genera docs/ejercicio_2_graficas_y_cifras.pdf: el ejercicio 2 contado con sus gráficas y cifras.

A diferencia de docs/ej2_explicado/ (que recorre el notebook celda a celda con el código),
este documento se organiza por temas y casi no muestra código. El texto está en
contenido.md (Markdown con HTML) y admite una directiva propia:

    @@fig CELDA ANCHO | pie de figura

que inserta la imagen que produce la celda CELDA de ejercicios/ej2_twap.ipynb, a ANCHO % del
ancho de la página. Las figuras salen del notebook ya ejecutado: no se reejecuta nada.

Reutiliza de docs/ej2_explicado/build_pdf.py la impresión con Chrome y la localización de
marcadores (índice con páginas en dos pasadas).

Uso:  python docs/ej2_graficas/build_pdf.py [--out RUTA.pdf] [--html]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import tempfile
from pathlib import Path

import mistune
import pypdfium2 as pdfium

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NOTEBOOK = ROOT / "ejercicios" / "ej2_twap.ipynb"
OUTPUT = ROOT / "docs" / "ejercicio_2_graficas_y_cifras.pdf"
BASE_CSS = ROOT / "docs" / "ej2_explicado" / "estilo.css"

_spec = importlib.util.spec_from_file_location("ej2_base", ROOT / "docs" / "ej2_explicado" / "build_pdf.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

MD = mistune.create_markdown(escape=False, plugins=["table", "strikethrough"])
FIG_RE = re.compile(r"^@@fig\s+(\d+)\s+(\d+)\s*\|\s*(.+)$", re.M)


def notebook_images() -> dict:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    imgs = {}
    for i, cell in enumerate(nb["cells"]):
        for out in cell.get("outputs", []):
            png = out.get("data", {}).get("image/png")
            if png:
                imgs.setdefault(i, "".join(png) if isinstance(png, list) else png)
    return imgs


class Doc:
    def __init__(self):
        self.toc, self.n_fig = [], 0
        self.imgs = notebook_images()

    def figure(self, m: re.Match) -> str:
        cell, width, caption = int(m.group(1)), int(m.group(2)), m.group(3).strip()
        self.n_fig += 1
        cap = MD(caption).strip().removeprefix("<p>").removesuffix("</p>")
        return (f'<figure style="width:{width}%"><img src="data:image/png;base64,{self.imgs[cell]}">'
                f'<figcaption><b>Figura {self.n_fig}.</b> {cap} '
                f'<span class="src">Celda {cell} del notebook.</span></figcaption></figure>')

    def headings(self, h: str) -> str:
        def repl(m):
            level, attrs, text = int(m.group(1)), m.group(2), m.group(3)
            mid = len(self.toc)
            self.toc.append((level, re.sub(r"<[^>]+>", "", text), mid))
            return f'<span class="mk">QQMK{mid:03d}QQ</span><h{level}{attrs}>{text}</h{level}>'
        return re.sub(r"<h([12])([^>]*)>(.*?)</h\1>", repl, h, flags=re.S)

    def toc_html(self, pages: dict) -> str:
        rows = [f'<div class="toc-row lv{lv}"><span>{t}</span><span class="dots"></span>'
                f'<span class="pg">{pages.get(mid, "")}</span></div>' for lv, t, mid in self.toc if lv == 1]
        return '<div class="toc2">' + "".join(rows) + "</div>"


GREEK_RE = re.compile(r"([γνρτε])")


def greek(h: str) -> str:
    """Pone γ, ν, ρ, τ y ε en una fuente serif fuera de etiquetas, código y data URIs."""
    parts = re.split(r"(<code>.*?</code>|<[^>]+>)", h, flags=re.S)
    wrap = lambda m: f'<span class="gr">{m.group(1)}</span>'
    return "".join(p if p.startswith("<") else GREEK_RE.sub(wrap, p) for p in parts)


def build_html(pages: dict) -> tuple[str, Doc]:
    doc = Doc()
    src = (HERE / "contenido.md").read_text(encoding="utf-8")
    src = FIG_RE.sub(lambda m: "\n\n" + doc.figure(m) + "\n\n", src)
    body = doc.headings(MD(src))
    body = body.replace("<p>@@indice</p>", doc.toc_html(pages))
    body = greek(body)
    css = BASE_CSS.read_text(encoding="utf-8") + (HERE / "estilo.css").read_text(encoding="utf-8")
    html = (f'<!doctype html><html lang="es"><head><meta charset="utf-8">'
            f"<title>Ejercicio 2 · Gráficas y cifras</title><style>{css}</style></head>"
            f'<body class="g2">{body}</body></html>')
    return html, doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", action="store_true", help="copiar también el HTML intermedio junto al PDF")
    ap.add_argument("--out", default=str(OUTPUT))
    args = ap.parse_args()
    out = Path(args.out)
    with tempfile.TemporaryDirectory() as tmp:
        build = Path(tmp)
        html_path, pdf_path = build / "graficas.html", build / "graficas.pdf"
        pages = {}
        for _ in range(2):   # 1.ª pasada: localizar páginas; 2.ª: escribirlas en el índice
            text, doc = build_html(pages)
            html_path.write_text(text, encoding="utf-8")
            base.print_pdf(html_path, pdf_path, build / "perfil")
            pages = base.locate_markers(pdf_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(pdf_path, out)
        if args.html:
            shutil.copy(html_path, out.with_suffix(".html"))
        n_pages = len(pdfium.PdfDocument(str(out)))
        print(f"PDF: {out} · {n_pages} páginas · {doc.n_fig} figuras")


if __name__ == "__main__":
    main()
