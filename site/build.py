"""Build the experiment notebook from the published research. Python 3.9+, no packages."""
import json
import re
import shutil
from collections import defaultdict
from html import escape
from pathlib import Path

import art
import diversity
import prior
import offline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "dist"
REPO = "https://github.com/sanjuhs/Neural-Forge"
SOURCE = REPO + "/blob/main/"
CAT = dict(zip(art.PALETTE, (
    "Neural", "Statistical", "Statistical", "Memory", "Memory", "Neural",
    "Symbolic", "Symbolic", "Memory", "Hybrid", "Neural", "Hybrid"
)))
SLUG = dict(zip(art.PALETTE, (
    "low-bit-attention", "context-mixing", "partial-matching", "story-counters",
    "finite-state-memory", "gated-delta-memory", "characters-and-roles",
    "phrase-templates", "binary-fingerprints", "confidence-and-coding",
    "cpu-pilot", "architecture-search"
)))
ICONS = {
    'right':'<path d="M4 12h16m-6-6 6 6-6 6"/>',
    'back':'<path d="M20 12H4m6-6-6 6 6 6"/>',
    'external':'<path d="M6 18 18 6M6 6h12v12"/>',
    'search':'<circle cx="10.7" cy="10.7" r="7.4"/><path d="m16.3 16.3 4.5 4.5"/>',
    'grid':''.join(f'<rect x="{x}" y="{y}" width="7" height="7" rx="1.2"/>' for x in (3,14) for y in (3,14)),
    'list':'<path d="M8 5h13M8 12h13M8 19h13M3 5h.5M3 12h.5M3 19h.5"/>',
    'github':'<path fill="currentColor" stroke="none" d="M12 .6a11.66 11.66 0 0 0-3.69 22.73c.58.11.8-.25.8-.56v-2.16c-3.25.71-3.94-1.38-3.94-1.38-.53-1.35-1.3-1.71-1.3-1.71-1.06-.73.08-.71.08-.71 1.18.08 1.8 1.2 1.8 1.2 1.04 1.8 2.74 1.28 3.41.98.1-.75.4-1.27.74-1.56-2.6-.3-5.33-1.3-5.33-5.78 0-1.28.46-2.33 1.2-3.15-.12-.3-.52-1.49.12-3.1 0 0 .98-.31 3.21 1.21a11.1 11.1 0 0 1 5.85 0c2.22-1.52 3.2-1.21 3.2-1.21.64 1.61.24 2.8.12 3.1a4.55 4.55 0 0 1 1.2 3.15c0 4.49-2.74 5.47-5.34 5.77.42.36.79 1.07.79 2.16v3.19c0 .31.21.68.81.56A11.66 11.66 0 0 0 12 .6Z"/>'
}


def icon(name, size=18):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8" aria-hidden="true">{ICONS[name]}</svg>')


def link(url, text):
    return f'<a class="out" href="{escape(url)}">{escape(text)} {icon("external",15)}</a>'


def page(route, title, description, body, section):
    nav = ''.join(f'<a href="{url}"'+(' aria-current="page"' if url==section else '')+f'>{name}</a>'
                  for url,name in [('/', 'Experiments'),('/runs/', 'All runs'),('/findings/', 'Findings')])
    html = f'''<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · Neural Forge</title>
<meta name="description" content="{escape(description)}">
<meta property="og:title" content="{escape(title)} · Neural Forge">
<meta property="og:description" content="{escape(description)}">
<link rel="icon" href="/assets/forge.svg" type="image/svg+xml">
<link rel="preload" href="/assets/inter.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="/assets/style.css"><script src="/assets/ui.js" defer></script>
</head><body>
<a class="skip" href="#main">Skip to content</a>
<header><div class="wrap mast">
<a href="/" class="logo"><img src="/assets/forge.svg" width="31" height="31" alt="">Neural Forge</a>
<nav aria-label="Main">{nav}</nav>
<a class="git" href="{REPO}" aria-label="Neural Forge on GitHub">{icon("github",19)}<span>GitHub</span>{icon("external",15)}</a>
</div></header>
<main id="main" class="wrap">{body}</main>
<footer><div class="wrap"><span><img src="/assets/forge.svg" width="20" height="20" alt="">Neural Forge</span>
<a href="/offline.html" download>Download offline</a><a href="/findings/">How to read the results</a>{link(REPO,'View on GitHub')}</div></footer>
</body></html>'''
    dest = OUT / route.strip('/') / 'index.html'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(html, encoding='utf-8')


def guide(fid):
    return f'/experiments/{SLUG[fid]}/'


def run(row):
    return '/runs/' + row['family'].lower() + '-' + re.sub('[^a-z0-9-]', '-', row['id'].lower()) + '/'


def fig(fid):
    return f'{list(art.PALETTE).index(fid)+1:02d}'


def paint(fid):
    bg,dot,ink,_,mid,dark = art.PALETTE[fid]
    return f'--paper:#{bg};--dot:#{dot};--ink:#{ink};--accent:#{dark};--mid:#{mid}'


def illustration(fid, alt=''):
    return f'''<div class="art"><span class="fig">FIG. {fig(fid)}</span>
        <img width="380" height="190" src="/assets/{fid}.svg" alt="{escape(alt)}"></div>'''


def search(what):
    return f'''<label class="search">{icon("search")}<input type="search" id="query" name="q"
        placeholder="{what}" aria-label="{what}" autocomplete="off" spellcheck="false"><kbd>/</kbd></label>'''


EMPTY = '<div id="empty" hidden><h2>No matches found</h2><p>Try a different name or a shorter search.</p><button id="reset">Clear filters</button></div>'


TERMS = {
    "P1":"quantization transformer KV cache",
    "P2":"statistical mixture skipped tokens",
    "P3":"ppm compression backoff",
    "P4":"frequency counting",
    "P5":"FSM learned finite state machines automata writecount keycount",
    "P6":"recurrent network Gated DeltaNet RNN",
    "P7":"neuro-symbolic entities roles dialogue",
    "P8":"trie phrase dictionary",
    "P9":"HDC hyperdimensional computing",
    "P10":"confidence gates lossless compression arithmetic coding",
    "A1":"CPU pilot byte delay",
    "A2":"D82 architecture search distillation knowledge teacher"
}


def home(families, groups):
    cats = ''.join(f'<button data-cat="{c}" aria-pressed="false">{c}</button>'
                   for c in dict.fromkeys(CAT.values()))
    body = f'''<div class="hero">
<div><div class="kicker">Research archive</div>
<h1>List of experiments run<span>.</span></h1>
<p>How well can a tiny chip predict the next word in a story? Explore {len(families)} ideas we tested on TinyStories under SKY130 hardware limits.</p></div>
<img src="/assets/terrain.svg" alt="" width="514" height="250"></div>
<div class="filters"><div class="categories" role="group" aria-label="Filter by approach">
<button data-cat="" aria-pressed="true">All <span>{len(families)}</span></button>{cats}</div>
<div class="tools">{search("Search experiments")}
<div class="views" role="group" aria-label="Layout"><button data-view="grid" aria-label="Grid view" aria-pressed="true">{icon('grid')}</button>
<button data-view="list" aria-label="List view" aria-pressed="false">{icon('list',19)}</button></div></div></div>
<div class="sr" id="count" role="status"></div><section id="cards" aria-label="Experiment guides">'''
    for fid, family in families.items():
        index = ' '.join([fid,TERMS[fid],SLUG[fid].replace('-',' '),*family['technical'],*family['simple'],family['finding'],
                          *(r['id'] for r in groups[fid])])
        body += f'''<a class="card" style="{paint(fid)}" href="{guide(fid)}"
            data-family="{fid}" data-kind="{CAT[fid]}" data-terms="{escape(index)}">
            {illustration(fid)}
            <div class="cardBody">
            <div class="meta"><span class="tag">{CAT[fid]}</span><b>·</b> {len(groups[fid])} runs</div>
            <h2>{escape(family['title'])} {icon('right',22)}</h2>
            <p>{escape(family['teaser'])}</p></div></a>'''
    body += '</section>'+EMPTY
    page('/', 'List of experiments run', 'Illustrated guides to the Neural Forge experiments in predicting TinyStories on a tiny chip.', body, '/')


def select(label, name, options):
    return (f'<select id="{name}" aria-label="{label}"><option value="">{label}</option>'
            + ''.join(f'<option value="{escape(key)}">{escape(value)}</option>' for key,value in options)+'</select>')


def table(rows, families, all_runs=False):
    options = [(k,v['title']) for k,v in families.items()]
    types = sorted(set(row['metric'] for row in rows))
    filters = select('All experiments','family',options) if all_runs else ''
    if len(types)>1:
        filters += select('All score types','metric',zip(types,types))
    body = f'''<div class="runfilters">{search("Search runs")}{filters}
        <span id="count" role="status">{len(rows)} runs</span></div>
        <div id="records" class="tablewrap"><table><thead><tr><th>Run ID</th><th>Experiment</th>
        <th>Type</th><th>Score type</th><th>BPC</th><th aria-label="Link"></th></tr></thead><tbody>'''
    for row in rows:
        fid, name = row['family'], escape(row['title'])
        score = '—' if row['score'] is None else f"{row['score']:.6f}"
        body += f'''<tr data-family="{fid}" data-metric="{escape(row['metric'])}"><td>
        <a href="{run(row)}">{escape(row['id'])}</a></td><td>{name}
        <small>{escape(families[fid]["title"])}</small></td><td>{escape(row["kind"])}</td>
        <td>{escape(row["metric"])}</td><td>{score}</td><td>{icon("right")}</td></tr>'''
    return body+'</tbody></table></div>'+EMPTY+'''<div class="paging" hidden>
        <button id="prev">Previous</button><span id="position"></span><button id="next">Next</button></div>'''


def paragraphs(items):
    return ''.join(f'<p>{escape(p)}</p>' for p in items)


def back(url, label):
    return f'<a class="back" href="{url}">{icon("back",16)}{escape(label)}</a>'


def family_page(fid, families, rows, next_id):
    f = families[fid]
    body = f'''{back('/', 'All experiments')}<article style="{paint(fid)}">
    <div class="intro"><div><div class="kicker">Experiment {fig(fid)} &nbsp; / &nbsp; {CAT[fid]}</div>
    <h1>{escape(f["title"])}</h1><p>{escape(f["teaser"])}</p>
    <a class="jump" href="#runs">Explore {len(rows)} runs ↓</a></div>
    <figure>{illustration(fid)}<figcaption>{escape(f["caption"])}</figcaption></figure></div>
    <div class="narrative">
    <section><h2>Explain it like I’m five</h2>{paragraphs(f["simple"])}</section>
    <section class="result"><h2>What we found</h2><p>{escape(f["finding"])}</p>
    <a href="/findings/#bpc">What does BPC mean?</a></section>
    <section><h2>How we built it</h2>{paragraphs(f["technical"])}
    <div class="links">{link(SOURCE+f["source"],"Read the source")}{link(SOURCE+("results/diversity/EXPERIMENTS.md" if fid.startswith("P") else f["source"]),"Research notes") if fid.startswith("P") else ""}</div></section>
    </div></article>
    <section id="runs"><h2>Runs in this experiment</h2>
    <p>Each run has its own settings and result. Compare scores of the same type on the same stories.</p>
    {table(rows,families)}</section>
    <a class="next" href="{guide(next_id)}">Next experiment <strong>{escape(families[next_id]["title"])} {icon("right")}</strong></a>'''
    page(guide(fid),f['title'],f['teaser'],body,'/')


def curve(points, proxy=False):
    if len(points)<2:
        return ''
    steps,vals = zip(*points)
    x0,x1,y0,y1 = min(steps),max(steps),min(vals),max(vals)
    if x0 == x1 or y0 == y1:
        return ''
    dots = [(72+396*(x-x0)/(x1-x0),32+117*(y1-y)/(y1-y0)) for x,y in points]
    svg = '<svg class="curve" viewBox="0 0 494 198" role="img" aria-label="Simulated development BPC over training steps">'
    for j in range(3):
        y = 32+58.5*j
        svg += f'<path d="M72 {y}H468" stroke="#ddd"/><text x="59" y="{y+4}" text-anchor="end">{y1+(y0-y1)*j/2:.4f}</text>'
    svg += f'<path d="{art.path(dots)}" fill="none" stroke="var(--accent)" stroke-width="2.6"/>'
    for (x,y),(step,bpc) in zip(dots,points):
        svg += f'<circle cx="{x}" cy="{y}" r="4" fill="var(--accent)"><title>Step {step:,} · {bpc:.6f} BPC</title></circle>'
    svg += f'<text x="72" y="178">{x0:,}</text><text x="468" y="178" text-anchor="end">{x1:,}</text><text x="270" y="178" text-anchor="middle">Training steps</text></svg>'
    rows = ''.join(f'<tr><td>{x:,}</td><td>{y:.6f}</td></tr>' for x,y in points)
    label = 'Quick check BPC' if proxy else 'Simulated dev BPC'
    if proxy:
        svg = svg.replace('Simulated development','Quick check')
        caption = 'The quick check resets memory at each chunk of a story. The reported development score keeps memory across chunks.'
    else:
        caption = 'Each point uses the better of the available raw and averaged checkpoints. Exported integer scores can differ.'
    return f'''<section class="plot"><h2>{label}</h2>{svg}
    <p>{caption}</p>
    <details><summary>View measurements</summary><table><thead><tr><th>Training step</th><th>{label}</th></tr></thead><tbody>{rows}</tbody></table></details></section>'''


def memory_bars(row):
    if "memory" not in row:
        return ""
    rom, sram = row["memory"]
    bars = '<div class="budgets"><h3>Share of the memory budget</h3>'
    for label, used, limit in [
        ("ROM", rom, 72 * 16384), ("SRAM", sram, 8 * 4096)
    ]:
        percent = 100 * used / limit
        over = " over" if used > limit else ""
        bars += (f'<div class="bar{over}" title="{used:,} of {limit:,} bytes">'
                 f'{label}<div><i style="width:{min(percent,100):.3f}%"></i></div>'
                 f'<span>{percent:.2f}%</span></div>')
    return bars + '<small>Estimated bytes before whole-bank rounding.</small></div>'


def run_page(row, f, parent, next_row):
    fid = row['family']
    score = '—' if row['score'] is None else f"{row['score']:.6f}"
    facts = ''.join(f'<dt>{escape(k)}</dt><dd>{escape(str(v))}</dd>' for k,v in row['facts'].items())
    parent_link = '' if not parent else f'<a href="{run(parent)}">Parent run · {escape(parent["id"])} {icon("right")}</a>'
    body = f'''{back(guide(fid)+"#runs", f["title"]+" runs")}
    <article style="{paint(fid)}" class="record">
    <div class="kicker">{escape(row["kind"])} &nbsp; / &nbsp; <span>{escape(row["id"])}</span></div>
    <h1>{escape(row["title"])}</h1>
    <div class="columns"><div>
    <section><h2>Explain it like I’m five</h2><p>{escape(row["simple"])}</p>
    <a href="{guide(fid)}">Read the experiment guide {icon('right',16)}</a></section>
    <section><h2>What we found</h2><p>{escape(row["finding"])}</p></section>
    <section><h2>Technical details</h2><p>{escape(row["technical"])}</p>
    <div class="links">{link(SOURCE+row["source"],"Original record")}{parent_link}</div></section>
    {curve(row.get('curve',[]))}{curve(row.get('proxy_curve',[]),True)}
    </div>
    <aside><a class="thumb" href="{guide(fid)}">{illustration(fid, f['title'])}</a>
    <div class="score"><span>{escape(row['metric'])}</span><b>{score}</b></div>
    <dl>{facts}</dl>{memory_bars(row)}<a class="metric" href="/findings/#bpc">How to read these scores {icon("right",16)}</a></aside></div></article>
    <a class="next" href="{run(next_row)}">Next in {escape(f['title'])} <strong>{escape(next_row['id'])} {icon("right")}</strong></a>'''
    page(run(row), row["id"]+' · '+row["title"], row["simple"], body, '/runs/')


def findings():
    body = f'''<div class="intro compact"><div><div class="kicker">Findings</div>
    <h1>What worked<span>.</span></h1>
    <p>The best model paired attention with a small memory for repeated phrases. It learned when to trust that memory.</p></div></div>
    <div class="narrative wide">
    <section><h2>A little memory helped a lot</h2>
    <p>Imagine reading “the red kite” near the start of a story. Much later, “the red” shows up again. One part of the model checks recent words. Another remembers matching phrases from further back. A small table looks at how close the top guesses are and decides how much that earlier clue should count.</p>
    <p>We locked the two new designs before measuring them on two untouched groups of stories. On the first group, the primary design used 4.51% fewer bits per character than D82. It improved on 1,884 of 2,000 stories.</p>
    <div class="tablewrap comparison"><table><thead><tr><th>Design</th><th>Dev · 192</th><th>Test · 2,000</th><th>Check · 1,000</th></tr></thead>
    <tbody><tr><td><a href="/runs/p1-d82/">D82 control</a></td><td>0.544922</td><td>0.563638</td><td>0.567892</td></tr>
    <tr><td><a href="/runs/p10-fx1k8w140/">Primary</a></td><td>0.519798</td><td>0.538237</td><td>0.541836</td></tr>
    <tr><td><a href="/runs/p10-gx0k6w124/">Economy</a></td><td>0.521560</td><td>0.539797</td><td>0.543202</td></tr></tbody></table></div>
    <p class="note">All values are bits per character. Each column uses the same stories for all three models. The earlier architecture search used different holdouts.</p>
    <a href="/experiments/confidence-and-coding/">Explore the winning approach {icon('right',16)}</a></section>
    <section id="bpc"><h2>What is BPC?</h2>
    <p>Bits per character measures how much information a predictor needs to encode a text. A confident, correct guess costs very little. A confident mistake costs a lot. <strong>Lower is better.</strong> The score measures prediction, so a low score alone can’t tell us whether the model can tell a good story.</p>
    <p>We add up −log₂ of the probability assigned to each actual next piece of text and divide by the number of original Unicode characters. The CPU pilot predicted one byte at a time. The later models predicted tokens, which can cover part or all of a word.</p>
    <p>The development set guided the search. The new test and confirmation stories gave us a separate check on the chosen designs. Small differences in development scores may disappear with a different seed or a different set of stories.</p></section>
    <section><h2>Which scores are comparable?</h2>
    <p><strong>Integer</strong> scores come from the software decoder using the arithmetic planned for the chip. <strong>Float, paged and shift-state</strong> scores still rely on floating-point operations. <strong>Gated pair and fixed mix</strong> scores combine several predictors in software. Compare designs using the same scoring method and split.</p>
    <p>A <a href="/runs/p10-pool-28/">28-predictor mixture</a> reached 0.509949 development BPC. It needed more storage than the chip could hold. An apparent 0.349250 from picking an expert after seeing the answer is unusable for prediction. Our 0.40 target remains open.</p></section>
    <section><h2>What fits on the chip?</h2>
    <p>We modeled a 10 mm² design using the SKY130 manufacturing process. Its memory budget allows 72 banks of 16 KiB read-only memory for the model and eight banks of 4 KiB working memory. We allowed up to 400,000 clocks per token at 40 MHz, enough for 100 tokens per second.</p>
    <p>Both finalists passed those estimates. Economy saves two working-memory banks and one compute engine. Its six banks have only 112 bytes left over. The confidence controller matched the reference on 841,728 outputs per finalist in isolation. Full-chip layout, speed and power still need physical verification.</p></section>
    <section><h2>What’s in the archive?</h2>
    <p>We grouped six CPU trials, 198 architecture-search records, 203 predictor-lab records, 24 expert pairs and one 28-way mixture into 12 guides. The 432 pages include training runs, configuration changes, controls and software comparisons. Some reuse the same trained weights.</p>
    <div class="links">{link(SOURCE+'lab/PROTOCOL.md','Evaluation protocol')}{link(SOURCE+'results/diversity/README.md','Full results')}{link(SOURCE+'lab/README.md','Reproduce the study')}</div></section></div>'''
    page('/findings/','What worked','Results on held-out stories, the scoring method and the hardware constraints.',body,'/findings/')


def build():
    families = {}
    for filename in ('p1-5','p6-10','prior'):
        for family in json.loads((HERE/'content'/f'{filename}.json').read_text(encoding='utf-8')):
            families[family['id']] = family
    rows = diversity.records()+prior.records()
    assert list(families)==list(art.PALETTE)
    assert len(set(map(run,rows)))==len(rows)==432
    for item in [*families.values(),*rows]:
        assert (ROOT/item['source'].split('#')[0]).is_file(), item['source']
    groups = defaultdict(list)
    for row in rows:
        groups[row['family']].append(row)
    assert groups.keys()==families.keys()
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(HERE/'static', OUT/'assets')
    art.generate(OUT/'assets')
    home(families,groups)
    for i,(fid,family) in enumerate(families.items()):
        peers = groups[fid]
        family_page(fid, families, peers, list(families)[(i+1)%len(families)])
        for j,row in enumerate(peers):
            parent = next((r for r in rows if r['family'][0]==fid[0] and r['id']==row.get('parent')),None)
            if row.get("parent"):
                assert parent, row['parent']
            run_page(row, family, parent, peers[(j+1)%len(peers)])
    page('/runs/','All runs','Browse every experiment record, from the CPU pilot to the final confidence gate.',
         f'''<div class="intro compact"><div><div class="kicker">Research archive</div>
         <h1>All runs<span>.</span></h1><p>Explore {len(rows)} training runs, replays and comparisons. A lower score in bits per character (BPC) means better prediction. <a href="/findings/#bpc">Read the scoring guide</a></p>
         </div></div>'''+table(rows,families,True),'/runs/')
    findings()
    offline.export(OUT, OUT/'offline.html')
    print(f'Built {len(families)} guides and {len(rows)} run pages in {OUT}')


if __name__=='__main__':
    build()
