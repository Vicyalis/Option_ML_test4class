# -*- coding: utf-8 -*-
"""Markdown -> HTML(MathJax + 内嵌字体) -> Edge headless PDF。版式按中文期刊论文规范。"""
import sys, re, base64, subprocess, time
from pathlib import Path
import markdown

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
FONT_PATH = Path(r"C:\Files\fonts\CangErXuanSan.ttf")

def font_css():
    b64 = base64.b64encode(FONT_PATH.read_bytes()).decode("ascii")
    return "@font-face{font-family:'CangEr';src:url(data:font/ttf;base64,%s) format('truetype');}" % b64

CSS_BODY = """
@page { size:A4; margin:26mm 22mm 24mm 22mm; }
body { font-family:'CangEr','Microsoft YaHei',sans-serif; font-size:11.5pt; line-height:2.0;
       color:#1a1a1a; margin:0; text-align:justify; }
h1 { font-size:19pt; font-weight:normal; text-align:center; letter-spacing:.03em;
     margin:1.6em 0 0; line-height:1.75; }
.epigraph { font-style:italic; text-align:center; font-size:11pt; color:#3a3a3a;
  margin:2.6em 0 .3em; padding:0 14mm; line-height:1.95; }
.epigraph-src { font-style:italic; text-align:right; font-size:9pt; color:#8a8a8a;
  margin:0 6mm 3.2em 0; }
h2 { font-size:13.5pt; font-weight:normal; margin:2.4em 0 .9em; letter-spacing:.04em; }
h3 { font-size:11.5pt; font-weight:normal; margin:1.7em 0 .5em; color:#333; }
p { margin:.15em 0; text-indent:2em; }
blockquote { margin:1.4em 0; padding:.7em 1.2em; border-left:2px solid #ccc;
             background:#fafafa; color:#3a3a3a; page-break-inside:avoid; }
blockquote p { text-indent:0; margin:.2em 0; }
ul, ol { margin:.5em 0 .6em 1.2em; padding-left:1em; }
li { margin:.15em 0; text-indent:0; }
code { font-family:Consolas,'Courier New',monospace; font-size:9.5pt; background:#f2f4f6;
       padding:1px 4px; border-radius:2px; }
pre { background:#f8f9fa; border:1px solid #e8eaed; border-radius:3px; padding:.9em 1.1em;
      overflow-x:visible; page-break-inside:auto; line-height:1.55; margin:1.2em 0;
      white-space:pre-wrap; word-break:break-word; }
pre code { background:none; padding:0; font-size:8.8pt; }
table { border-collapse:collapse; width:100%; margin:1.3em 0; font-size:9.8pt;
        page-break-inside:avoid; }
th,td { border:none; border-bottom:1px solid #dcdcdc; padding:6px 9px; text-align:left;
        vertical-align:top; }
th { border-top:1px solid #333; border-bottom:1px solid #333; font-weight:normal; background:none; }
table tr:last-child td { border-bottom:1px solid #333; }
img { width:100%; display:block; margin:1.2em auto .3em; page-break-inside:avoid; }
figure img { width:auto; max-width:100%; max-height:330pt; margin:0 auto; }
figure { margin:1.4em 0; page-break-inside:avoid; }
figcaption { text-align:center; font-size:9.5pt; color:#666; margin-top:.35em; line-height:1.7; }
p.orphan-avoid { page-break-after:avoid; }
hr { border:none; border-top:1px solid #e5e5e5; margin:2.6em 0; }
"""

HTML = """<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8"><title>__TITLE__</title>
<script>
MathJax = { tex:{ inlineMath:[['$','$']], displayMath:[['$$','$$']] },
            svg:{ fontCache:'global' }, options:{ enableMenu:false } };
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js" async></script>
<style>__FONT__</style><style>__CSS__</style></head><body>__BODY__</body></html>"""

MATH_RE = re.compile(r"\$\$(.+?)\$\$|\$([^\$\n]+?)\$", re.S)

def protect_math(text):
    store = []
    def repl(m):
        store.append(m.group(0))
        return "QQMATH%dQQ" % (len(store) - 1)
    return MATH_RE.sub(repl, text), store

def restore_math(html, store):
    for i, s in enumerate(store):
        html = html.replace("QQMATH%dQQ" % i, s)
    return html

def build(md_path, out_pdf=None, wait_ms=90000):
    md_path = Path(md_path).resolve()
    text = md_path.read_text(encoding="utf-8")
    text, store = protect_math(text)
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    def figsub(m):
        alt, src = m.group(1), m.group(2)
        return ('<figure><img src="%s" alt="%s"><figcaption>%s</figcaption></figure>'
                % (src, alt, alt))
    body = re.sub(r'<p><img alt="([^"]*)" src="([^"]*)"\s*/?></p>', figsub, body)
    body = restore_math(body, store)
    html = (HTML.replace("__TITLE__", md_path.stem)
                .replace("__FONT__", font_css())
                .replace("__CSS__", CSS_BODY)
                .replace("__BODY__", body))
    html_path = md_path.with_suffix(".html")
    html_path.write_text(html, encoding="utf-8")
    out_pdf = Path(out_pdf).resolve() if out_pdf else md_path.with_suffix(".pdf")
    cmd = [EDGE, "--headless=new", "--disable-gpu", "--no-sandbox", "--allow-file-access-from-files",
           "--virtual-time-budget=%d" % wait_ms, "--no-pdf-header-footer",
           "--print-to-pdf=%s" % out_pdf, html_path.as_uri()]
    t0 = time.time()
    subprocess.run(cmd, capture_output=True, timeout=600)
    ok = out_pdf.exists()
    print("[%s] %s -> %s  %d KB  %.1fs" % ("OK" if ok else "FAIL", md_path.name,
          out_pdf.name, out_pdf.stat().st_size//1024 if ok else 0, time.time()-t0))
    return ok

if __name__ == "__main__":
    for a in sys.argv[1:]:
        build(a)