"""Markdown -> PDF via HTML + KaTeX + headless Chrome.  Usage: python3 tools/md2pdf.py in.md out.pdf
Supports: #/##/### headings, paragraphs, bullet and numbered lists (2-space nesting), tables,
inline `code`, **bold**, *italic*, $inline$ and $$display$$ math, ![caption](image.png), ---."""
import html, os, re, subprocess, sys, tempfile

src, dst = sys.argv[1], sys.argv[2]
base = os.path.dirname(os.path.abspath(src))
lines = open(src, encoding="utf-8").read().splitlines()

def inline(t):
    maths = []
    def stash(m): maths.append(m.group(0)); return f"\x00{len(maths)-1}\x00"
    t = re.sub(r"\$\$.+?\$\$|\$[^$\n]+?\$", stash, t)
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![\w\\])\*([^*]+)\*(?!\w)", r"<em>\1</em>", t)
    return re.sub(r"\x00(\d+)\x00", lambda m: html.escape(maths[int(m.group(1))], quote=False), t)

out, stack, i = [], [], 0
def close_lists():
    while stack: out.append(f"</{stack.pop()}>")
while i < len(lines):
    ln = lines[i]; s = ln.strip()
    if not s: close_lists(); i += 1; continue
    if s == "---": close_lists(); out.append("<hr>"); i += 1; continue
    m = re.match(r"^(#{1,4}) (.*)", s)
    if m:
        close_lists(); n = len(m.group(1)); out.append(f"<h{n}>{inline(m.group(2))}</h{n}>"); i += 1; continue
    m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
    if m:
        close_lists(); p = m.group(2)
        if not p.startswith(("http", "file:", "/")): p = "file://" + os.path.abspath(os.path.join(base, p))
        out.append(f'<figure><img src="{p}"><figcaption>{inline(m.group(1))}</figcaption></figure>'); i += 1; continue
    if s.startswith("$$") and s.endswith("$$"):
        close_lists(); out.append(f'<div class="disp">{html.escape(s, quote=False)}</div>'); i += 1; continue
    if s.startswith("|"):
        close_lists(); rows = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")]); i += 1
        out.append("<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in rows[0]) + "</tr></thead><tbody>")
        for r in rows[2:]: out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>")
        out.append("</tbody></table>"); continue
    m = re.match(r"^(\s*)([-*]|\d+\.) (.*)", ln)
    if m:
        depth = len(m.group(1)) // 2; tag = "ol" if m.group(2)[0].isdigit() else "ul"; body = m.group(3)
        while len(stack) > depth + 1: out.append(f"</{stack.pop()}>")
        if len(stack) < depth + 1:
            cls = ' class="checks"' if body.startswith("[ ] ") else ""
            out.append(f"<{tag}{cls}>"); stack.append(tag)
        if body.startswith("[ ] "): out.append(f'<li><span class="box">&#9744;</span>{inline(body[4:])}</li>')
        else: out.append(f"<li>{inline(body)}</li>")
        i += 1; continue
    close_lists(); para = [s]; i += 1
    while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||---|\$\$|!\[|\s*[-*] |\s*\d+\. )", lines[i]):
        para.append(lines[i].strip()); i += 1
    out.append("<p>" + "<br>".join(inline(p) for p in para) + "</p>")
close_lists()

CSS = """
@page { size: Letter; margin: 0.8in 0.85in; }
body { font-family: "Liberation Serif", "Times New Roman", serif; color:#1b1f24; background:#fff; font-size:10.8pt; line-height:1.42; }
h1 { font-family: "Liberation Sans", Arial, sans-serif; font-size:17pt; color:#1f4e79; margin:0 0 6pt; line-height:1.25; }
h1 + p { color:#5b6470; font-size:9.6pt; margin-top:0; }
h2 { font-family: "Liberation Sans", Arial, sans-serif; font-size:13pt; color:#1f4e79; margin:16pt 0 6pt; padding-bottom:2pt; border-bottom:1.2pt solid #1f4e79; break-after:avoid; }
h3 { font-family: "Liberation Sans", Arial, sans-serif; font-size:11pt; margin:11pt 0 4pt; break-after:avoid; }
hr { border:0; height:0; margin:4pt 0; }  p { margin:4pt 0 6pt; }
ul, ol { margin:3pt 0 6pt; padding-left:20pt; }  li { margin:2pt 0; }
ul.checks { list-style:none; padding-left:4pt; }  ul.checks li { padding-left:16pt; text-indent:-16pt; }
.box { display:inline-block; width:16pt; text-indent:0; font-size:11pt; color:#1f4e79; }
code { font-family:"Liberation Mono", monospace; font-size:8.9pt; background:#f3f6f9; padding:0 2pt; border-radius:2pt; }
table { border-collapse:collapse; width:100%; font-size:9.3pt; margin:5pt 0 9pt; font-family:"Liberation Sans", Arial, sans-serif; }
th, td { border:0.6pt solid #d5dae0; padding:3pt 5pt; text-align:left; vertical-align:top; }  th { background:#f3f6f9; }  tr { break-inside:avoid; }
.disp { margin:6pt 0 8pt; text-align:center; break-inside:avoid; }  .katex { font-size:1.02em; }  .katex-display { margin:0; }
em { color:#444; }
figure { margin:8pt 0 10pt; break-inside:avoid; text-align:center; }  figure img { max-width:100%; }
figcaption { font-size:8.8pt; color:#5b6470; margin-top:3pt; font-family:"Liberation Sans", Arial, sans-serif; text-align:left; }
"""
KATEX = """<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.11/katex.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.11/katex.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.11/contrib/auto-render.min.js"></script>
<script>document.addEventListener("DOMContentLoaded",function(){renderMathInElement(document.body,{delimiters:[{left:"$$",right:"$$",display:true},{left:"$",right:"$",display:false}],throwOnError:false});});</script>"""
doc = f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(os.path.basename(src))}</title>{KATEX}<style>{CSS}</style></head><body>{''.join(out)}</body></html>"
tmp = tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8"); tmp.write(doc); tmp.close()
subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer", "--virtual-time-budget=20000",
                f"--print-to-pdf={os.path.abspath(dst)}", "file://" + tmp.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
os.unlink(tmp.name); print("wrote", dst)
