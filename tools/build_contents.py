"""Build contents.html (same file in all 4 lesson repos), add a view switch to
every sitting page, and link the contents page from every index."""
import re, html, pathlib

DOCS = pathlib.Path.home() / "Documents"
LESSONS = ["01", "02", "03", "04"]
BASE = "https://setopy.github.io/qiskit-lesson{}-course/"
MARK = "<!-- view-switch v1 -->"

SNIPPET = MARK + r"""
<style>
.viewbar{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin:10px 0 18px;padding:8px 12px;
  border:1px solid rgba(127,127,127,.35);border-radius:8px;font-size:.95em}
.viewbar a{font-weight:600}
.viewbar button{font:inherit;padding:4px 10px;border-radius:6px;border:1px solid rgba(127,127,127,.6);
  background:transparent;color:inherit;cursor:pointer}
html.open-all .stepnav,html.open-all .dots,html.open-all .progress,html.open-all .stepbar .dots,
html.open-all .cp-controls,html.open-all .nav-status{display:none!important}
html.open-all mjx-container{position:relative;max-width:100%;overflow-x:auto;overflow-y:hidden}
html.open-all mjx-container:not([display="true"]){display:inline-block;vertical-align:middle}
</style>
<script>
(function () {
  var KEY = 'qiskit-course-show-all';
  var r = document.documentElement;
  var forced = /[?&]all\b/.test(location.search);
  var on = forced;
  try { if (!forced) on = localStorage.getItem(KEY) === '1'; } catch (e) {}
  var bar = document.createElement('div');
  bar.className = 'viewbar';
  bar.innerHTML = '<a href="contents.html">← All lessons: contents</a>' +
    '<button type="button"></button><span class="viewnote"></span>';
  var btn = bar.querySelector('button'), note = bar.querySelector('.viewnote');
  var h1 = document.querySelector('h1');
  if (h1 && h1.parentNode) h1.parentNode.insertBefore(bar, h1.nextSibling);
  else document.body.insertBefore(bar, document.body.firstChild);
  function apply() {
    if (on) {
      r.classList.remove('paced', 'js');
      r.classList.add('open-all');
      btn.textContent = 'Go back to step by step';
      note.textContent = 'All steps are open.';
      if (location.hash) {
        var t = document.getElementById(location.hash.slice(1));
        if (t) setTimeout(function () { t.scrollIntoView(); }, 50);
      }
    } else {
      btn.textContent = 'Show all steps';
      note.textContent = '';
    }
  }
  btn.addEventListener('click', function () {
    on = !on;
    try { localStorage.setItem(KEY, on ? '1' : '0'); } catch (e) {}
    if (on) { apply(); return; }
    location.href = location.pathname;   /* reload so the step gate starts again */
  });
  apply();
})();
</script>
"""

def text(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()

def steps_of(src):
    out = []
    for m in re.finditer(r'<section\b([^>]*)>', src):
        attrs = m.group(1)
        idm = re.search(r'\bid="([^"]+)"', attrs)
        if not idm:
            continue
        sid = idm.group(1)
        if not ('class="step' in attrs or 'class="finale' in attrs or sid in ("wrapup", "wrap", "consolidation", "finale")):
            continue
        h = re.search(r"<h2[^>]*>(.*?)</h2>", src[m.end():m.end() + 4000], re.S)
        out.append((sid, text(h.group(1)) if h else sid))
    return out

lessons = []
for L in LESSONS:
    d = DOCS / f"lesson{L}_sittings"
    idx = (d / "index.html").read_text()
    title = text(re.search(r"<h1[^>]*>(.*?)</h1>", idx, re.S).group(1))
    sittings = []
    for f in sorted(d.glob("sitting*.html")):
        src = f.read_text()
        h1 = text(re.search(r"<h1[^>]*>(.*?)</h1>", src, re.S).group(1))
        sittings.append((f.name, h1, steps_of(src)))
        if MARK not in src:
            src = src.replace("</body>", SNIPPET + "</body>", 1)
            f.write_text(src)
    lessons.append((L, title, sittings))
    if 'href="contents.html"' not in idx:
        idx = re.sub(r"(</h1>)", r'\1\n<p class="toc-link"><a href="contents.html"><strong>Contents of all four lessons</strong></a>: every sitting and step, open to jump to.</p>', idx, count=1)
        (d / "index.html").write_text(idx)

# ---------- contents.html ----------
parts = []
toc = []
for L, title, sittings in lessons:
    base = BASE.format(L)
    n = sum(len(s[2]) for s in sittings)
    toc.append(f'<li><a href="#lesson{L}">{html.escape(title)}</a></li>')
    items = []
    for fname, h1, steps in sittings:
        steplinks = "".join(
            f'<li><a href="{base}{fname}?all#{sid}">{html.escape(t)}</a></li>' for sid, t in steps)
        items.append(f'''<li class="sitting">
  <div class="srow"><a class="sname" href="{base}{fname}">{html.escape(h1)}</a>
  <span class="modes"><a href="{base}{fname}">step by step</a> · <a href="{base}{fname}?all">all steps open</a></span></div>
  <details><summary>{len(steps)} steps</summary><ol class="steps">{steplinks}</ol></details>
</li>''')
    parts.append(f'''<section class="lesson" id="lesson{L}">
<h2><a href="{base}">{html.escape(title)}</a></h2>
<p class="meta">{len(sittings)} sittings · {n} steps · <a href="{base}">lesson home page</a></p>
<ol class="sittings">{"".join(items)}</ol>
</section>''')

page = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Contents: Basics of Quantum Information, Lessons 1 to 4</title>
<style>
:root{{--bg:#fbfaf7;--fg:#1d1d1f;--muted:#5f6368;--accent:#7a1f2b;--card:#fff;--line:#e3e0d8}}
@media (prefers-color-scheme:dark){{:root{{--bg:#16171a;--fg:#e8e6e1;--muted:#a3a7ad;--accent:#f0a3ae;--card:#1f2125;--line:#33363c}}}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--fg);font:17px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:760px;margin:0 auto;padding:28px 18px 60px}}
a{{color:var(--accent)}}
h1{{font-size:1.7em;line-height:1.25;margin:0 0 6px}}
.lead{{color:var(--muted);margin:0 0 18px}}
nav.jump ol{{padding-left:1.4em;margin:0 0 20px}}
.lesson{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:0 0 20px}}
.lesson h2{{font-size:1.25em;margin:0 0 2px}}
.lesson h2 a{{text-decoration:none;color:var(--fg)}}
.meta{{color:var(--muted);font-size:.92em;margin:0 0 10px}}
ol.sittings{{padding-left:1.3em;margin:0}}
li.sitting{{margin:0 0 12px}}
.srow{{display:flex;flex-wrap:wrap;gap:2px 12px;align-items:baseline}}
.sname{{font-weight:600}}
.modes{{font-size:.88em;color:var(--muted)}}
details summary{{cursor:pointer;color:var(--muted);font-size:.9em}}
ol.steps{{margin:4px 0 0;padding-left:1.4em;font-size:.95em}}
.tools{{margin:0 0 22px}}
.tools button{{font:inherit;font-size:.9em;padding:4px 10px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}}
</style>
</head>
<body>
<main>
<h1>Basics of Quantum Information: contents</h1>
<p class="lead">All four lessons, every sitting and every step. Nothing here is locked. A sitting name opens it step by step. “All steps open” shows the whole sitting at once, and a step name jumps straight to that step.</p>
<nav class="jump" aria-label="Lessons"><ol>{"".join(toc)}</ol></nav>
<p class="tools"><button type="button" id="expand">Show every step</button> <button type="button" id="collapse">Hide steps</button></p>
{"".join(parts)}
<p class="meta">Based on John Watrous, <em>Basics of Quantum Information</em>, IBM Quantum Learning.</p>
</main>
<script>
document.getElementById('expand').onclick=function(){{document.querySelectorAll('details').forEach(function(d){{d.open=true}})}};
document.getElementById('collapse').onclick=function(){{document.querySelectorAll('details').forEach(function(d){{d.open=false}})}};
</script>
</body>
</html>
'''
for L in LESSONS:
    (DOCS / f"lesson{L}_sittings" / "contents.html").write_text(page)
for L, t, s in lessons:
    print(L, t, [(f, len(st)) for f, _, st in s])
