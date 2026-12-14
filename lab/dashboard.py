"""Offline Neural Forge architecture dashboard.

Run `python -m lab.dashboard results/diversity` after the ranking is frozen.
Run it again after `lab.study compare` to include aggregate holdout effects.
Only ledger.jsonl, freeze.json and optional *_effects.json summaries are read.
No raw evaluation stories, decoder binaries, training software or server needed.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

LIMITS = dict(rom=72*16384, ram=8*4096, area=5.65, cycles=400_000, clock=40_000_000)
STORIES = dict(test=2000, confirm=1000)
LABELS = {
    'plain': 'Attention only', 'agecopy': 'Age + suffix', 'agecount': 'Age + frequency',
    'latch8': '8 learned latches', 'pair8': '8 paired latches', 'bank128': '128 learned latches',
    'counts': 'Token counts', 'keycount': 'Learned retrieval', 'writecount': 'Learned writes',
    'cast': 'Story roles', 'dialog': 'Speaker roles', 'margin': 'Margin gate',
    'clearance': 'Confidence gate', 'slow128': 'Slow bank', 'mixed128': 'Mixed bank',
    'slow8': 'Slow latches', 'slowpair8': 'Slow paired latches',
    'recurrent': 'Delta recurrence', 'hybrid': 'Delta hybrid', 'splice': 'Delta splice',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def label(value):
    require(isinstance(value, str) and re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', value),
            'Invalid model or variant identifier')
    return value


def finite(x):
    require(type(x) in (int, float) and math.isfinite(x), 'Expected a finite number')
    return x


def count(x):
    require(type(x) is int and x >= 0, 'Expected a nonnegative integer')
    return x


def row(item):
    """Whitelist only the fields needed for this dashboard."""
    key = label(item['id'])
    plan, cost = item['plan'], item['budget']
    variant = label(plan['variant'])
    rom, ram, cycles, engines = map(count, (cost['rom_bytes'], cost['sram_bytes'],
                                           cost['cycles'], cost['engines']))
    rb, sb = (rom+16383)//16384, (ram+4095)//4096
    area = finite(cost['macro_mm2'])
    require(rb == cost['rom_banks'] and sb == cost['sram_banks'] and
            math.isclose(area, (rb*220000*295000+sb*387870*306775)/1e12, abs_tol=1e-9),
            'Bank allocation mismatch for '+key)
    memory = 0 < rb <= 72 and 0 < sb <= 8 and area <= LIMITS['area']
    timing = 0 < cycles <= LIMITS['cycles']
    require(memory == cost['memory_ok'] and timing == cost['cycles_ok'],
            'Budget flags disagree for '+key)
    fit = memory and timing and 1 <= engines <= 4
    dev, train = None, None
    if item['eligible']:
        q = item['integer']
        dev = finite(q['bpc'])
        require(fit and q['split'] == 'dev' and q['stories'] == 192
                and q['chars'] == 149864 and q['targets'] == 40676
                and dev > 0 and math.isclose(dev*q['chars'], finite(q['bits']), rel_tol=1e-7),
                'Unexpected integer development score or cost for '+key)
    best = item.get('best')
    if best:
        train = finite(best['bpc'])
        require(train > 0, 'Invalid simulation score for '+key)
    parent = item.get('derived', {}).get('parent') or plan.get('parent') or plan.get('source')
    # Delta branches and standalone finite-state predictors have their own
    # cache geometry. The backbone's default KV precision is inapplicable.
    standard = not plan.get('solo') and variant not in ('recurrent','hybrid','splice')
    return dict(id=key, variant=variant, family=LABELS.get(variant,variant),
                relation=label(item['relation']), parent=label(parent) if parent else '',
                solo=bool(plan.get('solo')),
                context=count(item['config']['context']) if standard else None,
                kv=count(plan.get('kv',8)) if standard else None,
                scale=label(plan['scale']) if plan.get('scale') else '',
                seed=count(plan['seed']) if plan.get('seed') is not None else None,
                steps=count(item.get('steps',0)), step=count(best['step']) if best else 0,
                short=bool(item.get('shortened')), targets=count(item.get('targets',0)),
                rom=rom, ram=ram, rb=rb, sb=sb, area=area, engines=engines,
                cycles=cycles, fit=fit, dev=dev, train=train)


def decisions(records):
    """Independently recompute the two development ranking rules in lab.study."""
    ranked = sorted((r for r in records if r['dev'] is not None),
                    key=lambda r:(r['dev'], r['id']))
    require(any(r['id']=='D82' for r in ranked), 'Missing eligible D82 control')
    top = ranked[0]
    result = {'control':'D82', 'primary':top['id']}
    alternatives = [r for r in ranked if r['sb'] < top['sb'] and r['dev'] <= top['dev']+.003]
    if alternatives:
        result['economy'] = min(alternatives, key=lambda r:(r['sb'],r['dev'],r['id']))['id']
    return result


def comparison(split, effects, choices, hashes):
    """Only aggregate paired estimates enter the page. No per-story inputs."""
    require(set(effects)==set(choices)-{'control'}, 'Unexpected comparison roles for '+split)
    result = {}
    for kind, effect in effects.items():
        before, after = finite(effect['before_bpc']), finite(effect['after_bpc'])
        delta = finite(effect['delta_bpc'])
        lo, hi = map(finite, effect['delta_ci95'])
        require(effect['split']==split and count(effect['stories'])==STORIES[split]
                and effect['seed']==731 and effect['draws']==10000,
                'Unexpected bootstrap or split for '+split)
        require(before>0 and after>0 and lo<=hi
                and math.isclose(after-before,delta,abs_tol=1.e-10)
                and result.get('control',before)==before, 'Inconsistent scores for '+split)
        for key, digest in [('control',effect['before_sha256']), (kind,effect['after_sha256'])]:
            require(re.fullmatch('[a-f0-9]{64}',digest)
                    and hashes.setdefault(choices[key],digest)==digest, 'Inconsistent model identity')
        result['control'] = before
        result[kind] = dict(value=after,delta=delta,lo=lo,hi=hi)
    return result


def payload(ledger, lock, effects):
    """Validate the immutable ranking before pairing additional score reports."""
    sha = hashlib.sha256(ledger).hexdigest()
    require(lock['ledger']==sha, 'Ledger differs from freeze.json')
    raw = [json.loads(line) for line in ledger.splitlines() if line.strip()]
    rows = [row(item) for item in raw]
    require(len(set(r['id'] for r in rows))==len(rows), 'Duplicate trial ID')
    choices = decisions(rows)
    require(choices == {k:v['name'] for k,v in lock['choices'].items()},
            'Frozen selection differs from development ranking')
    fixed = {r['id']:r['integer'] for r in raw if r['eligible']}
    require(len({q['split_sha256'] for q in fixed.values()})==1, 'Development data mismatch')
    for q in fixed.values():
        digests = [q['rom_sha256'], q['split_sha256']]
        if q.get('side_sha256') is not None:
            digests.append(q['side_sha256'])
        require(all(isinstance(d,str) and re.fullmatch('[a-f0-9]{64}', d) for d in digests),
                'Malformed digest')
    # Paired estimates hash the concatenation of the backbone and side branch.
    # Only a backbone without a side image has its joint hash in the ledger.
    hashes = {key:q['rom_sha256'] for key,q in fixed.items() if not q.get('side_sha256')}
    checks = {k:comparison(k,effects[k],choices,hashes) for k in STORIES if k in effects}
    return dict(records=rows, chosen=choices, checks=checks, digest=sha, limits=LIMITS)


def campaign(root):
    root = Path(root)
    effects = {}
    for split in STORIES:
        file = root/(split+'_effects.json')
        if file.is_file():
            effects[split] = json.loads(file.read_bytes())
    return payload((root/'ledger.jsonl').read_bytes(), json.loads((root/'freeze.json').read_bytes()), effects)


def render(data):
    encoded = json.dumps(data, allow_nan=False, separators=(',',':')).replace('<', r'\u003c')
    return PAGE.replace('__LAB_DATA__', encoded)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, nargs='?', default=Path('results/diversity'))
    p.add_argument('--out', type=Path, help='HTML destination, defaults to <root>/dashboard.html')
    a = p.parse_args()
    out = a.out or a.root/'dashboard.html'
    if out.suffix.lower() != '.html':
        p.error('Expected an .html output file')
    data = campaign(a.root)
    out.write_text(render(data), encoding='utf-8')
    print(f"Wrote {out} with {len(data['records'])} architecture records and {len(data['checks'])} unseen splits.")


PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Predictor diversity · Neural Forge</title>
<style>
:root{--paper:#f6f7f4;--ink:#172f35;--sub:#50646a;--line:#dce3df;--sea:#026e62;--mint:#91e5c3;
 --navy:#14383d;--accent:#b15414;--dim:#bbcfce;--code:ui-monospace,"SFMono-Regular",Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;
 font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased}
h1,h2,h3,p{margin:0}h1,h2,h3{font-weight:640;letter-spacing:-.035em;line-height:1.2}
h1{font-size:clamp(29px,4vw,40px)}h2{font-size:24px}h3{font-size:17px}
a{color:inherit;text-underline-offset:4px}nav a{text-decoration:none}a:hover{text-decoration:underline}
button,input,select{font:inherit;color:inherit}button,select,summary,label:has(input[type=checkbox]){cursor:pointer}
button{border:0;background:transparent;padding:0}button:hover{color:var(--sea);text-decoration:underline;text-underline-offset:3px}
:focus-visible{outline:3px solid #3385d5;outline-offset:3px}section{scroll-margin-top:16px}
select,input[type=search]{font-size:14px;border:1px solid #c4d1cd;border-radius:7px;padding:7px 8px;
 background:white;min-width:0;max-width:100%;height:38px}
input[type=checkbox]{accent-color:var(--sea);width:16px;height:16px;margin:0}code{font:95% var(--code);overflow-wrap:anywhere}
.wrap{width:min(1220px,93vw);margin-inline:auto}.row{display:flex;align-items:center;gap:14px}.split{justify-content:space-between;flex-wrap:wrap}
header{background:#fff;border-bottom:1px solid var(--line)}header .wrap{min-height:66px}.brand{font-weight:700;letter-spacing:-.03em;font-size:18px;gap:9px}
.brand svg{width:30px;height:30px}.brand small{padding-left:14px;margin-left:6px;border-left:1px solid var(--line)}
nav{font-size:14px;color:var(--sub);font-weight:560}nav.row{gap:22px}
.eyebrow{font-size:11px;letter-spacing:.115em;text-transform:uppercase;font-weight:680}.sub,.note{color:var(--sub)}.note{font-size:13px}
.intro{margin:31px 0 23px}.intro p{margin-top:7px}.intro .stamp{font-size:13px;line-height:1.7;text-align:right}
.panel,.hero{border-radius:15px;overflow:hidden}.panel{background:#fff;border:1px solid var(--line)}
.hero{display:grid;grid-template-columns:41% 59%;color:white;background:var(--navy)}
.hero .note{color:var(--dim)}.hero .eyebrow{color:var(--mint)}.hero code{font-size:13px;color:white}
.hero>div{padding:26px clamp(20px,2.6vw,36px);min-width:0}.result{background:#102e34}
.scoreline{display:flex;align-items:baseline;gap:12px;line-height:1;margin:15px 0 10px}
.scoreline strong{color:white;font:570 clamp(38px,4vw,56px)/1 var(--code);letter-spacing:-.07em}
.scoreline span{font-size:18px;color:var(--dim)}.delta{color:var(--mint);font-weight:650}
.gauge{position:relative;background:#396066;height:6px;border-radius:5px;margin:24px 0 8px}
.gauge i{height:100%;display:block;background:var(--mint);border-radius:6px}.gauge i:after{content:"";float:right;
 width:12px;height:12px;position:relative;top:-3px;left:6px;background:var(--mint);border-radius:50%}
.result .identity{margin-top:16px;border-top:1px solid #345257;padding-top:13px;font-size:14px}
table{border-collapse:collapse;width:100%;font-size:13px;text-align:right}
th{font-weight:600}table td,table th{padding:9px 10px;border-bottom:1px solid var(--line)}
table :is(td,th):first-child{text-align:left}tbody tr:last-child :is(td,th){border-bottom:none}
#heldout :is(td,th){border-color:#35585c;padding:9px 0 9px 5px}#heldout :is(td,th):first-child{padding-left:0}
#heldout thead{color:var(--dim)}#heldout th span{display:block;font-weight:400;color:var(--dim);font-size:12px}
#heldout strong{font-family:var(--code);font-size:15px;font-weight:500}
#heldout .ci{display:block;font-size:11px;color:var(--dim)}#heldout .ci b{color:white;font-weight:500}
#heldout .ci span{white-space:nowrap}#heldout code{display:block;font-size:12px}#heldout{table-layout:fixed;margin:5px 0}
#heldout th:first-child{width:24%;overflow-wrap:anywhere}
#explore,#ledger{margin-top:32px}.heading{margin-bottom:13px}.heading p{margin-top:5px}.mode{
 display:inline-flex;gap:2px;padding:3px;border-radius:9px;background:#e5ebe7}
.mode button{white-space:nowrap;font-size:13px;font-weight:620;border-radius:7px;padding:7px 11px}
.mode [aria-pressed=true]{color:white;background:var(--navy)}
.filters{padding:17px 22px;display:grid;grid-template-columns:1.2fr 1fr 1fr auto auto;gap:16px;align-items:end;
 background:#fcfdfb;border-bottom:1px solid var(--line)}
.filters label:not(.check){display:grid;gap:5px;min-width:0;font-size:12px;font-weight:600;color:var(--sub)}
.filters select,.filters input{color:var(--ink);font-weight:400}.check,.reset{font-size:13px;display:flex;align-items:center;gap:7px;min-height:38px}
.reset,.link{color:var(--sea);font-weight:620}.workspace{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(0,1fr)}
.plot,.compare{min-width:0;padding:20px 22px}.plot{position:relative}.compare{border-left:1px solid var(--line)}
#chart{display:block;width:100%;height:298px;overflow:visible;touch-action:pan-y}
#chart text{font-size:12px;fill:var(--sub);font-family:var(--code)}
#chart .point{cursor:pointer}#chart .point:hover{stroke:#102e34;stroke-width:2.5}
.legend{font-size:12px;color:var(--sub);margin-bottom:10px;display:flex;flex-wrap:wrap;align-items:center;gap:7px 17px}
.legend span{display:inline-flex;align-items:center;gap:6px}.mark{display:inline-block;width:10px;height:10px;background:#93aca9;border-radius:50%}
.mark.a{background:var(--sea);border-radius:2px;transform:rotate(45deg)}.mark.b{background:var(--accent);border-radius:1px}
.mark.l{background:transparent;border-radius:0;border-top:2px dashed var(--sea);width:15px;height:0}
#tooltip{position:absolute;pointer-events:none;padding:8px 12px;border-radius:7px;color:white;max-width:240px;
 font-size:13px;background:#132e35;box-shadow:0 4px 16px #0002;z-index:1;overflow-wrap:anywhere}
#compareTable{table-layout:fixed;margin:12px 0}.compare th{font-weight:480;color:var(--sub)}
#compareTable :is(td,th){padding:6px 0 6px 6px;vertical-align:top;overflow-wrap:anywhere}
#compareTable tr>:first-child{padding-left:0;width:29%}#compareTable td:nth-child(2){font-weight:600}
#compareTable select{width:100%;font:13px var(--code);height:34px}
#compareTable .bar{display:block;height:4px;border-radius:3px;background:#e6ece9;overflow:hidden;margin:4px 0 0 8px}
#compareTable .bar i{display:block;height:100%;background:#4b9187}
#compareTable td:last-child .bar i{background:#d89d72}
#compareTable .bar.overflow i{background:#b94229!important}
#difference{line-height:1.55;font-size:13px;padding:10px 12px;background:#edf5f0;border-radius:8px}
#difference strong{color:var(--sea)}.tags{gap:7px;justify-content:flex-end;display:flex;flex-wrap:wrap}
.tags button{padding:5px 9px;border-radius:6px;background:#eaf4f0;font-size:12px;font-weight:620;color:var(--sea)}
#mechanism{margin-top:16px;padding-top:15px;border-top:1px solid var(--line);font-size:14px}
#mechanism b{font-family:var(--code);color:var(--sea);font-weight:600;overflow-wrap:anywhere}
#mechanism p{margin-top:5px;color:var(--sub)}
.scroll{overflow:auto;max-height:545px}#runs{white-space:nowrap}#runs thead{position:sticky;top:0;background:#f1f5f2}
#runs :is(th,td):first-child{padding-left:20px}#runs :is(th,td):last-child{padding-right:20px}
#runs :is(th,td):nth-child(2){text-align:left}#runs th{color:var(--sub);padding-block:12px}
#runs thead button{font-size:12px}#runs .link{font-size:13px;font-family:var(--code);text-align:left}
#runs .sub{font-size:12px;display:block}#runs tr.picked{background:#e8f5ee}#runs tbody tr:hover{background:#f1f7f5}
#runs .attention{color:#9d470d;font-weight:650}.ledgerTop{padding:15px 20px}.ledgerBottom{padding:13px 20px;border-top:1px solid var(--line)}
details{margin-top:24px;padding:18px 22px}summary{font-size:15px;font-weight:600}
details p{font-size:14px;color:var(--sub);margin-top:10px;max-width:96ch}footer{margin:18px 0 36px}
.noscript{padding:16px}#matches{font-size:13px;color:var(--sub)}
button:disabled{color:var(--sub);cursor:default;text-decoration:none;opacity:.7}
@media(max-width:1080px){
 .workspace{grid-template-columns:minmax(0,1.3fr) minmax(360px,1fr)}.filters{gap:12px}
 .hero>div{padding:21px}.compare,.plot{padding:17px}.intro .stamp{text-align:left}
}
@media(max-width:850px){
 .workspace,.hero{display:block}.compare{border-left:0;border-top:1px solid var(--line)}
 .filters{grid-template-columns:1fr 1fr 1fr;gap:8px 12px;padding:14px}.filters .check{grid-column:span 2}
 .filters .reset{justify-content:end}#chart{height:270px}.intro{margin:24px 0 16px}.intro .stamp{display:none}
 .hero code{font-size:13px}#heldout th:first-child{width:30%}#heldout .ci{font-size:12px}
}
@media(max-width:580px){
 .wrap{width:94%}.brand small,nav a:first-child{display:none}nav.row{gap:12px;font-size:13px}
 header .wrap{min-height:58px}.brand{font-size:16px}body{font-size:14px}.heading{gap:10px}.hero>div{padding:18px}
 #heldout th:first-child{width:27%}#heldout .ci{font-size:11px}#heldout .ci span{display:block;white-space:normal}
 #heldout strong{font-size:14px}.filters{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}
 .filters label:first-child{grid-column:span 2}.filters .check{grid-column:auto}.filters .reset{justify-content:start}
 .plot,.compare{padding:15px}.mode button{font-size:12px;padding:7px}.ledgerTop,.ledgerBottom{padding:13px}
 .tags{justify-content:start}.row.split{gap:9px}#heldout code{font-size:11px}#heldout{font-size:12px}
}
@media print{
 body{background:white}header,nav,.tags,.reset,.mode button[aria-pressed=false],#csv{display:none}
 .hero,.hero>div,.hero *{color:#102e34!important;background:white}.gauge{display:none}
 .hero{display:grid;border:1px solid #ccc}.hero>div{padding:15px}.hero,.compare,.plot,tr{break-inside:avoid}
 .scroll{max-height:none;overflow:visible}#runs{font-size:10px;white-space:normal}#runs td,#runs th{padding:3px!important}
 #runs thead{position:static}#runs .link,#runs thead button,#runs .sub{font-size:10px}
}
</style>
</head>
<body>
<header><div class="wrap row split">
 <div class="brand row">
  <svg viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" rx="8" fill="#14383d"/>
   <path d="M6 24V8l10 10V8h10M20 14h5" fill="none" stroke="#91e5c3" stroke-width="3" stroke-linejoin="round"/>
   <path d="M16 18v6" stroke="#fff" stroke-width="3"/>
  </svg>Neural Forge <small class="eyebrow sub">SKY130</small>
 </div>
 <nav class="row" aria-label="Page sections"><a href="#validation">Validation</a><a href="#explore">Explore</a><a href="#ledger">Ledger</a></nav>
</div></header>
<main class="wrap">
 <noscript><p class="panel noscript">Enable JavaScript to explore the embedded architecture results. This file runs offline.</p></noscript>
 <div class="intro row split">
  <div><h1>Predictor diversity</h1><p class="sub">TinyStoriesV2-GPT4 · SKY130 · Bits per character (BPC) · Lower is better.</p></div>
  <div id="stamp" class="stamp sub"></div>
 </div>
 <section class="hero" id="validation" aria-label="Frozen architecture choices">
  <div class="result">
   <h2 class="eyebrow">Best integer replay · 192 development stories</h2>
   <div class="scoreline"><strong id="score"></strong><span>BPC</span></div>
   <div id="gain"></div>
   <div class="gauge" aria-hidden="true"><i id="progress"></i></div>
   <div class="row split note"><span id="base"></span><span>Goal 0.400 BPC</span></div>
   <div class="note" id="gap"></div>
   <div class="identity" id="identity"></div>
  </div>
  <div>
   <h2 class="eyebrow">Unseen stories · frozen choices</h2>
   <table id="heldout" aria-label="Unseen BPC and change from D82 by split">
    <thead><tr><th>Model</th><th>Test <span>2,000 stories</span></th><th>Confirmation <span>1,000 stories</span></th></tr></thead>
    <tbody id="metrics"></tbody>
   </table>
   <p class="note" id="heldnote"></p>
  </div>
 </section>
 <section id="explore">
  <div class="heading row split">
   <h2>Quality vs. cost</h2>
   <div class="mode" role="group" aria-label="Development evaluation method">
    <button id="integer" aria-pressed="true">Integer replay</button>
    <button id="simulation" aria-pressed="false">Training simulation</button>
   </div>
  </div>
  <p class="sub" id="explain" style="margin-bottom:14px"></p>
  <div class="panel">
   <div class="filters">
    <label>Search<input type="search" id="search" placeholder="Trial, parent, branch or scale" autocomplete="off"></label>
    <label>Predictor branch<select id="branch"></select></label>
    <label>SRAM limit<select id="banks"></select></label>
    <label class="check"><input type="checkbox" id="frontOnly">Frontier only</label>
    <button class="reset" id="reset">Reset filters</button>
   </div>
   <div class="workspace">
    <div class="plot">
     <div class="row split">
      <h3>Development BPC</h3>
      <label class="row note">Cost axis<select id="axis">
       <option value="ram">SRAM (KiB)</option><option value="rom">ROM (KiB)</option>
       <option value="cycles">Clocks/token (k)</option><option value="area">Memory (mm²)</option>
      </select></label>
     </div>
     <svg id="chart" role="img" aria-label="Development scores by resource use. Select trials using the comparison controls or ledger."></svg>
     <div id="tooltip" hidden aria-hidden="true"></div>
     <div class="legend">
      <span><i class="mark"></i>Trial</span><span><i class="mark a"></i>Selected</span>
      <span><i class="mark b"></i>Reference</span><span><i class="mark l"></i>Frontier</span>
     </div>
     <label class="check"><input type="checkbox" id="focusBand">Only trials within 0.010 BPC of the filtered best</label>
     <p class="note" id="plotNote"></p>
     <div id="mechanism" hidden><b id="chosenName"></b><p id="branchNote"></p></div>
    </div>
    <div class="compare" id="compare">
     <div class="row split"><h3>Compare trials</h3><div id="shortcuts" class="tags"></div></div>
     <table id="compareTable" aria-label="Selected trial compared with a reference">
      <thead><tr><th>Trial</th>
       <th><label for="selected" style="color:var(--sea)">Selected</label><select id="selected"></select></th>
       <th><label for="ref" style="color:var(--accent)">Reference</label><select id="ref"></select></th>
      </tr></thead>
      <tbody id="specs"></tbody>
     </table>
     <p class="note" style="margin:0 0 10px">Bars show use against 32 KiB SRAM, 1,152 KiB ROM, 5.65 mm² of memory and 400k clocks per token.</p>
     <div id="difference" role="status"></div>
    </div>
   </div>
  </div>
 </section>
 <section id="ledger">
  <div class="heading row split">
   <h2>Architecture ledger</h2><span id="matches" role="status"></span>
  </div>
  <div class="panel">
   <div class="row split ledgerTop">
    <div class="mode" role="group" aria-label="Ledger grouping">
     <button id="leaders" aria-pressed="true">Branch leaders</button><button id="trials" aria-pressed="false">All trials</button>
    </div>
    <button class="link" id="csv">Export visible CSV ↓</button>
   </div>
   <div class="scroll" tabindex="0" aria-label="Scrollable trial results">
    <table id="runs" aria-label="Sortable ledger of visible trials"><thead id="fields"></thead><tbody id="entries"></tbody></table>
   </div>
   <p class="note ledgerBottom" id="tableNote"></p>
  </div>
 </section>
 <details class="panel">
  <summary>Scoring, selection and SKY130 assumptions</summary>
  <p><b>Metric.</b> Each story starts from an empty state. Every token after the start symbol contributes to the total negative log probability in bits. Divide by the number of Unicode code points across the split. This ideal score excludes file framing and padding. The 192 development stories contain 149,864 characters.</p>
  <p><b>Selection.</b> The primary is the eligible integer image with lowest development BPC. Ties break by trial ID. The economy option must save at least one SRAM bank and stay within 0.003 BPC of the primary. It minimizes bank count, then BPC, then ID. The unseen splits play no role in this selection.</p>
  <p><b>Uncertainty.</b> Each interval describes the paired change in BPC from D82 on one split. The bootstrap sampled whole stories 10,000 times with seed 731. An interval below zero favors the candidate. Results depend on the training runs and corpus.</p>
  <p><b>Hardware.</b> The screen allows 72 × 16 KiB ROM banks, 8 × 4 KiB SRAM banks, up to 5.65 mm² of memory outlines in a 10 mm² area, and four projection engines. A model must use at most 400,000 clocks per token with stalls at an assumed 40 MHz. This implies at least 100 tokens/s under the schedule assumptions. The arithmetic codec stays on the host. Physical timing, layout, energy and cost in dollars remain unverified.</p>
  <p><b>Scope.</b> The ledger covers architecture trials. Integer replay and checkpoint simulation use different arithmetic. Context gives the attention window in tokens and KV gives the bits per cached key or value component for the D82 family. A dash means unavailable or inapplicable. Cache changes and ablations reuse weights. Training effort, initial weights and seeds vary, so leader differences alone cannot establish which change caused a gain.</p>
  <p id="unscored" hidden></p>
  <p><b>Rebuild.</b> Run <code>python -m lab.dashboard results/diversity</code> in Neural Forge. The dashboard checks the ledger digest against <code>freeze.json</code> and reads available aggregate comparisons. It does not rerun inference.</p>
  <p>Ledger SHA-256 <code id="digest"></code></p>
 </details>
 <footer class="note">Neural Forge · Offline research snapshot · No external data requests</footer>
</main>
<script type="application/json" id="data">__LAB_DATA__</script>
<script>
(() => {
'use strict';
const $ = id => document.getElementById(id);
const data = JSON.parse($('data').textContent), rows = data.records;
const trial = new Map(rows.map(r => [r.id,r]));
const winner = trial.get(data.chosen.primary), control = trial.get(data.chosen.control);
const goal = .40, blank = '—', role = {primary:'Primary',economy:'Economy',control:'Control'};
const bpc = n => n.toFixed(6), number = n => n.toLocaleString('en-US');
const signed = (n,dec=6) => (n<0?'−':n>0?'+':'')+Math.abs(n).toFixed(dec);
const byName = (a,b) => a===b ? 0 : (a<b ? -1 : 1);
const axis = {
 ram:{unit:'KiB',div:1024,label:'SRAM',precision:2},rom:{unit:'KiB',div:1024,label:'ROM',precision:2},
 cycles:{unit:'k',div:1000,label:'Clocks/token',precision:2},area:{unit:'mm²',div:1,label:'Memory',precision:3}
};
const scoreSort = (a,b) => (a[score]-b[score]) || byName(a.id,b.id);
const kv = r => r.kv ? r.context+' / '+r.kv+'b' : blank;
const origin = r => r.relation+(r.parent?' · '+r.parent:'');
const splitRoles = ['primary','economy','control'].filter(k => data.chosen[k]);
let score = 'dev', group = true, sortKey = 'value', order = 1;
let visible = [], ranked = [], tableRows = [], frontier = new Set();

function describe(r){
 const notes = {
  plain:'Rolling multi-query attention uses a bounded cache of keys and values.',
  agecopy:'Four bits per candidate summarize recency and matches to the last one or two tokens. A learned table adjusts the score using this history.',
  agecount:'Four bits per candidate combine recency with a capped count. A learned table turns those signals into score adjustments.',
  counts:'One byte per token tracks occurrences in the story. A learned slope and bias convert each log count to a score adjustment.',
  latch8:'Each token can update or preserve eight independent memory bits. A weighted readout uses these bits to predict the next token.',
  pair8:'Eight learned memory bits interact with the latest token before the predictor reads them.',
  bank128:'A small network reads 128 learned memory bits, the latest token commands and their interactions with the previous state.',
  slow128:'Training encourages groups of the 128 memory bits to update at different rates.',
  mixed128:'Some of the 128 memory bits have explicit update budgets. The others learn their own update rates.',
  slow8:'Training limits how often some of the eight memory bits change.',
  slowpair8:'The input interacts with eight memory bits whose update rates are constrained during training.',
  cast:'A register tracks character associations so that names, partners and objects can affect later predictions.',
  dialog:'A speaker estimate helps the predictor retrieve words and addressees from earlier quoted speech.',
  keycount:'The latest token queries earlier contexts using four learned bits. Matching bits contribute to a capped count for each candidate.',
  writecount:'Each earlier context contributes a learned two-bit increment to a capped count for the token that followed.',
  margin:'A learned table adjusts suffix evidence according to how far each candidate trails the strongest neural prediction.',
  clearance:'The gap between the top two neural scores selects one of two tables for adjusting suffix evidence.',
  recurrent:'All five layers use a gated delta rule to update a fixed-size recurrent memory.',
  hybrid:'Three recurrent layers use a gated delta rule. Two layers keep local attention.',
  splice:'The middle layer uses a gated delta rule. The four remaining layers keep local attention.'
 };
 const scales = {
  rows:'Adaptation tunes row scales while keeping weight codes fixed.',
  recode:'Adaptation can change row scales and both 2-bit and 4-bit weight codes.',
  recode4:'Adaptation can change row scales and 4-bit codes while keeping 2-bit codes fixed.',
  sparse:'Each row allows at most one weight code edit.',
  swap:'Each row allows a balanced pair of weight code edits.'
 };
 $('mechanism').hidden=!r || !Object.hasOwn(notes,r.variant);
 if($('mechanism').hidden)return;
 $('chosenName').textContent=r.id+' · '+r.variant+(r.solo?' · standalone':'');
 $('branchNote').textContent=notes[r.variant]+(Object.hasOwn(scales,r.scale)?' '+scales[r.scale]:'');
}

function headline() {
 const diff = control.dev-winner.dev, gap = winner.dev-goal;
 const progress = control.dev>goal ? diff/(control.dev-goal)*100 : 100;
 $('score').textContent = bpc(winner.dev);
 $('gain').innerHTML = diff===0?'No gain over D82':
  '<span class="delta">'+(diff/control.dev*100).toFixed(2)+'% lower</span> than D82 · '+signed(-diff)+' BPC';
 $('progress').style.width = Math.max(0,Math.min(100,progress))+'%';
 $('base').textContent = 'D82 '+bpc(control.dev);
 $('gap').textContent = gap>0 ? bpc(gap)+' BPC to go · '+progress.toFixed(1)+'% of the gap closed' : 'Development target reached';
 $('identity').innerHTML = '<code>'+winner.id+'</code> · '+winner.family+
   '<div class="note">'+winner.sb+' SRAM banks · '+winner.rb+' ROM banks · '+number(winner.cycles)+' clocks/token</div>';
 const dev = rows.filter(r=>r.dev!==null).length, train = rows.filter(r=>r.train!==null).length;
 const notScored = rows.filter(r=>r.dev===null && r.train===null);
 $('integer').textContent += ' ('+dev+')';
 $('simulation').textContent += ' ('+train+')';
 $('simulation').disabled = train===0;
 $('stamp').innerHTML = '<b>'+rows.length+' architecture records</b> · '+new Set(rows.map(r=>r.variant)).size+
  ' branches<br>'+dev+' eligible integer replays'+(notScored.length?' · '+notScored.length+' unscored':'');
 if(notScored.length){
  $('unscored').hidden=false;
  $('unscored').textContent='The following records have no scores in either view and are excluded from comparisons. '+
   notScored.map(r=>r.id).join(', ')+'.';
 }
 $('digest').textContent = data.digest;
 function cell(split,k){
  const check = data.checks[split];
  if(!check) return '<td class="note">Pending</td>';
  if(k==='control') return '<td><strong>'+bpc(check.control)+'</strong></td>';
  const e = check[k];
  return '<td><strong>'+bpc(e.value)+'</strong><div class="ci"><b>'+signed(e.delta,5)+'</b> '+
    '<span>['+signed(e.lo,5)+', '+signed(e.hi,5)+']</span></div></td>';
 }
 $('metrics').innerHTML = splitRoles.map(k=>'<tr><th scope="row">'+role[k]+'<code>'+data.chosen[k]+
    '</code></th>'+cell('test',k)+cell('confirm',k)+'</tr>').join('');
 $('heldnote').textContent = Object.keys(data.checks).length ?
   'BPC, then change vs. D82 [paired 95% interval]. Negative changes favor the candidate.' :
   'No unseen scores are included in this snapshot. The choices above were frozen on development scores.';
}

// Any tied minima at the same cost remain on the frontier. A cheaper model
// with equal BPC dominates all more expensive models with that BPC.
function envelope(items,key) {
 const ordered = [...items].sort((a,b)=>a[key]-b[key] || scoreSort(a,b));
 let best = Infinity, cost = -Infinity;
 const keep = new Set();
 for(const r of ordered){
  if(r[score]<best) {best=r[score];cost=r[key];}
  if(r[key]===cost && r[score]===best) keep.add(r);
 }
 return keep;
}

function options(el,pairs,wanted) {
 const value = wanted===undefined ? el.value : wanted;
 el.replaceChildren(...pairs.map(([key,title])=>new Option(title,key)));
 el.disabled = pairs.length===0;
 if(pairs.some(([key])=>key===value)) el.value = value;
}
function filter(reset=false) {
 const int = score==='dev';
 $('integer').setAttribute('aria-pressed',int);
 $('simulation').setAttribute('aria-pressed',!int);
 $('explain').textContent = int ?
  'Fixed-point images that passed the SKY130 screen. Select a point or trial to compare it with any reference.' :
  'Best development checkpoints in training arithmetic. These estimates may exceed the chip limits and cannot determine the winner.';
 ranked = rows.filter(r=>r[score]!==null).sort(scoreSort);
 const variants = [...new Map(ranked.map(r=>[r.variant,r.family])).entries()].sort((a,b)=>byName(a[1],b[1]));
 options($('branch'),[['','All branches'],...variants]);
 const search = $('search').value.trim().toLowerCase().split(/\s+/);
 const match = r=>{
  const text = [r.id,r.variant,r.family,r.parent,r.relation,r.scale].join(' ').toLowerCase();
  return (!$('branch').value || r.variant===$('branch').value) && r.sb<=+$('banks').value && search.every(q=>text.includes(q));
 };
 const matches = ranked.filter(match), key = $('axis').value;
 const filtered = $('focusBand').checked ? matches.filter(r=>r[score]<=matches[0][score]+.010) : matches;
 frontier = envelope(filtered,key);
 visible = $('frontOnly').checked ? filtered.filter(r=>frontier.has(r)) : filtered;
 const list = items=>items.map(r=>[r.id,r.id+' · '+bpc(r[score])]);
 options($('selected'),list(visible),reset?'':undefined);
 const refDefault = int ? control.id : (ranked[1]||ranked[0]).id;
 options($('ref'),list(ranked),reset?refDefault:undefined);
 const buttons = int ? splitRoles.map(k=>[role[k],data.chosen[k]]) : [];
 $('shortcuts').innerHTML = buttons.map(([label,id])=>'<button data-pick="'+id+'">'+label+'</button>').join('');
 $('plotNote').textContent = visible.length ?
   'Lower left is better. '+frontier.size+' of '+filtered.length+' trials on the frontier. Each offers the best BPC at its cost or less. '+
    'Overlapping points are listed in All trials.' :
   'Change the filters to see matching scores.';
 redraw();
}
function reset(){
 $('search').value='';$('branch').value='';$('banks').value='Infinity';$('frontOnly').checked=false;$('focusBand').checked=false;
 filter(true);
}
function setMode(value){
 if(score===value) return;
 score=value;sortKey='value';order=1;reset();
}
function inspect(id,scroll=false){
 if(!visible.includes(trial.get(id))) reset();
 $('selected').value=id;
 redraw();
 if(scroll){
  $('compare').scrollIntoView({block:'nearest'});
  $('selected').focus({preventScroll:true});
 }
}
function redraw(){
 compare();plot();table();
}

function compare(){
 const a=trial.get($('selected').value), b=trial.get($('ref').value);
 describe(a);
 if(!a){
   $('specs').replaceChildren();$('difference').textContent='No trials match. Reset the filters to compare again.';return;
 }
 const fields = [
  ['Branch', r=>r.variant],[score==='dev'?'Dev BPC':'Sim. BPC',r=>bpc(r[score])],['Context / KV',kv],
  ['SRAM',r=>number(r.ram)+' B · '+r.sb+' banks','ram'],['ROM',r=>number(r.rom)+' B · '+r.rb+' banks','rom'],
  ['Memory',r=>r.area.toFixed(3)+' mm²','area'],['Clocks/token',r=>number(r.cycles),'cycles'],
  ['Engines',r=>r.engines],['Origin',origin],['Scale',r=>r.scale||blank]
 ];
 if(score==='train') fields.push(['Checkpoint',r=>number(r.step)+' / '+number(r.steps)],['Cost screen',r=>r.fit?'Fits':'Over budget']);
 function bar(r,key){
  if(!key)return '';
  const share=r[key]/data.limits[key]*100;
  return '<span class="bar'+(share>100?' overflow':'')+'" title="'+share.toFixed(2)+'% of the limit" aria-hidden="true">'+
    '<i style="width:'+Math.min(100,share)+'%"></i></span>';
 }
 $('specs').innerHTML = fields.map(([title,get,key])=>'<tr><th scope="row">'+title+'</th>'+
  [a,b].map(r=>'<td>'+get(r)+bar(r,key)+'</td>').join('')+'</tr>').join('');
 const change = a[score]-b[score];
 let summary = '<strong>'+signed(change)+' BPC</strong> · '+(a.sb===b.sb?'same SRAM bank count':
  Math.abs(a.sb-b.sb)+' '+(a.sb>b.sb?'more':'fewer')+' SRAM bank'+(Math.abs(a.sb-b.sb)===1?'':'s'))+' vs. '+b.id+'. ';
 if(score==='dev'){
  summary+=number(data.limits.ram-a.ram)+' B SRAM, '+number(data.limits.rom-a.rom)+' B ROM and '+
   number(data.limits.cycles-a.cycles)+' clocks left under the limits.';
 }else{
  summary+='Simulation only. '+number(a.targets)+' targets trained'+(a.short?' in a shortened run':'')+'.';
 }
 $('difference').innerHTML = a===b ? 'Same trial selected twice. Pick a different reference to compare.' : summary;
}

function extent(values,count,minimum){
 let lo=Math.min(...values),hi=Math.max(...values);
 if(hi===lo) {const w=Math.max(Math.abs(lo)*.02,minimum*2);lo-=w;hi+=w;}
 const raw=Math.max((hi-lo)/count,minimum/1000), unit=10**Math.floor(Math.log10(raw));
 const step=[1,2,2.5,5,10].find(f=>f*unit>=raw)*unit;
 const pad=(hi-lo)*.055, low=lo-pad, high=hi+pad;
 const ticks=[];
 for(let i=Math.ceil(low/step); i<=Math.floor(high/step);i++) ticks.push(i*step);
 const precision=Math.max(0,-Math.floor(Math.log10(step)))+(step/unit===2.5?1:0);
 return {ticks,label:x=>x.toFixed(Math.min(precision,7)),at:x=>(x-low)/(high-low)};
}
function plot(){
 $('tooltip').hidden=true;
 const svg=$('chart'), width=svg.clientWidth||600, height=svg.clientHeight||298;
 const left=65, right=width-26, bottom=height-39, top=23;
 svg.setAttribute('viewBox','0 0 '+width+' '+height);
 if(!visible.length){
  svg.innerHTML='<text x="50%" y="50%" text-anchor="middle">No matching scores</text>';return;
 }
 const key=$('axis').value, {div,unit,label,precision}=axis[key];
 const xv=extent(visible.map(r=>r[key]/div),Math.max(2,Math.floor((right-left)/80)),.01);
 const yv=extent(visible.map(r=>r[score]),5,.0001);
 const x=v=>left+xv.at(v)*(right-left), y=v=>bottom-yv.at(v)*(bottom-top);
 const px=r=>x(r[key]/div), py=r=>y(r[score]);
 const a=trial.get($('selected').value), b=trial.get($('ref').value);
 let out='';
 for(const t of yv.ticks){
  out+='<path d="M'+left+' '+y(t)+'H'+right+'" stroke="#dce5e2"/>'+
    '<text x="'+(left-10)+'" y="'+(y(t)+4)+'" text-anchor="end">'+yv.label(t)+'</text>';
 }
 for(const t of xv.ticks){
  out+='<path d="M'+x(t)+' '+top+'V'+bottom+'" stroke="#eaf0ec"/>'+
    '<text x="'+x(t)+'" y="'+(bottom+22)+'" text-anchor="middle">'+xv.label(t)+'</text>';
 }
 const path=[...frontier].map((r,i)=>i?'H'+px(r)+'V'+py(r):'M'+px(r)+' '+py(r)).join('');
 out+='<path d="'+path+'" stroke="#087766" stroke-width="1.6" stroke-dasharray="4 4" fill="none"/>';
 function point(r){
  const title=r.id+' · '+bpc(r[score])+' BPC · '+label+' '+(r[key]/div).toFixed(precision)+' '+unit;
  let shape;
  if(r===a) shape='<path d="M0 -9L9 0 0 9 -9 0Z" fill="#026e62"/>';
  else if(r===b) shape='<rect x="-7" y="-7" width="14" height="14" rx="2" fill="#b15414"/>';
  else shape='<circle r="5.3" fill="'+(frontier.has(r)?'#379686':'#829e9e')+'" opacity=".83"/>';
  return '<g class="point" data-id="'+r.id+'" data-title="'+title+'" transform="translate('+px(r)+' '+py(r)+')" stroke="white" stroke-width="1.4">'+
   shape+'<circle r="8" fill="transparent" stroke="none"/></g>';
 }
 out+=visible.filter(r=>r!==a&&r!==b).map(point).join('');
 if(b!==a && visible.includes(b))out+=point(b);
 out+=point(a);
 svg.innerHTML=out;
}
$('chart').addEventListener('pointermove',e=>{
 const tip=$('tooltip'),pt=e.target.closest('.point');
 tip.hidden=!pt;
 if(!pt) return;
 tip.textContent=pt.dataset.title;
 const parent=$('chart').parentElement.getBoundingClientRect();
 tip.style.left=Math.max(8,Math.min(parent.width-tip.offsetWidth-8,e.clientX-parent.left+10))+'px';
 tip.style.top=Math.max(0,e.clientY-parent.top-tip.offsetHeight-13)+'px';
});
$('chart').addEventListener('pointerleave',()=>{ $('tooltip').hidden=true; });
$('chart').addEventListener('click',e=>{
 const point=e.target.closest('.point');
 if(point)inspect(point.dataset.id,window.innerWidth<850);
});
function table(){
 const columns=[['id','Trial'],['variant','Branch'],['value',score==='dev'?'Dev BPC':'Sim. BPC'],['context','Context / KV'],['ram','SRAM (KiB)'],
   ['sb','SRAM banks'],['rom','ROM (KiB)'],['cycles','Clocks/token'],['steps','Updates'],['seed','Seed']];
 const counts=new Map();
 for(const r of visible) counts.set(r.variant,(counts.get(r.variant)||0)+1);
 const leaders=new Map();
 for(const r of visible) if(!leaders.has(r.variant)) leaders.set(r.variant,r);
 tableRows=group?[...leaders.values()]:[...visible];
 const get = r => sortKey==='value'?r[score]:r[sortKey]??-1;
 tableRows.sort((a,b)=>order*byName(get(a),get(b))||scoreSort(a,b));
 $('matches').textContent=visible.length+' of '+ranked.length+' '+(score==='dev'?'integer replays':'simulations')+' match · '+leaders.size+' branches';
 $('leaders').setAttribute('aria-pressed',group);$('trials').setAttribute('aria-pressed',!group);
 $('fields').innerHTML='<tr>'+columns.map(([key,label])=>{
  const on=key===sortKey, arrow=on?(order===1?' ↑':' ↓'):'';
  return '<th scope="col" aria-sort="'+(on?(order===1?'ascending':'descending'):'none')+
    '"><button data-sort="'+key+'">'+label+arrow+'</button></th>';
 }).join('')+'</tr>';
 $('entries').innerHTML=tableRows.map(r=>{
  const selected=r.id===$('selected').value, ref=r.id===$('ref').value;
  const detail=origin(r)+(ref?' · ref':'');
  const family=r.family+(group?' · '+counts.get(r.variant)+' total':'');
  const status=r.fit?'':'<span class="sub attention">Over budget</span>';
  const cells=[
   '<button class="link" data-pick="'+r.id+'" aria-label="Compare '+r.id+'">'+r.id+'</button><span class="sub">'+detail+'</span>',
   r.variant+'<span class="sub">'+family+'</span>','<b>'+bpc(r[score])+'</b>'+status,kv(r),
   (r.ram/1024).toFixed(2),r.sb,(r.rom/1024).toFixed(2),number(r.cycles),
   r.steps?number(r.steps)+(r.short?'*':''):blank,r.seed??blank
  ];
  return '<tr'+(selected?' class="picked"':'')+'>'+cells.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
 }).join('')||'<tr><td colspan="'+columns.length+'">No matching trials.</td></tr>';
 $('tableNote').textContent=(group?'Each branch shows the lowest BPC among its matching trials. ':'Showing all matching trials. ')+
  'Choose a trial ID to compare it. Cache changes and ablations reuse weights.'+(tableRows.some(r=>r.short)?' * Shortened training run.':'');
 $('csv').disabled=!tableRows.length;
}
function download(){
 const columns=['id','variant','relation','parent','seed','scale','steps','step','targets','short','context','kv','rom','rb','ram','sb','area','engines','cycles','fit',score];
 const header=['trial','variant','operation','parent','seed','scale','updates','best_step','train_targets','shortened','window','kv_bits',
  'rom_bytes','rom_banks','sram_bytes','sram_banks','memory_mm2','engines','clocks_per_token','screen_passed',
  score==='dev'?'dev_integer_bpc':'dev_simulation_bpc'];
 const csv=[header,...tableRows.map(r=>columns.map(k=>r[k]??''))].map(fields=>fields.join(',')).join('\r\n')+'\r\n';
 const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8'})), a=document.createElement('a');
 a.href=url;a.download='neural-forge-'+(score==='dev'?'integer':'simulation')+(group?'-leaders':'-trials')+'.csv';
 a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
$('integer').onclick=()=>setMode('dev');
$('simulation').onclick=()=>setMode('train');
$('reset').onclick=reset;
$('search').oninput=()=>filter();
for(const id of ['branch','banks','frontOnly','focusBand','axis']) $(id).onchange=()=>filter();
for(const id of ['selected','ref']) $(id).onchange=redraw;
$('csv').onclick=download;
$('leaders').onclick=()=>{group=true;table();};
$('trials').onclick=()=>{group=false;table();};
$('shortcuts').onclick=e=>{
 const id=e.target.dataset.pick;
 if(!id)return;
 if(!visible.includes(trial.get(id)))reset();
 if(id===$('ref').value) $('ref').value=id===control.id?winner.id:control.id;
 inspect(id);
};
$('entries').onclick=e=>{if(e.target.dataset.pick)inspect(e.target.dataset.pick,true);};
$('fields').onclick=e=>{
 const key=e.target.dataset.sort;
 if(!key)return;
 order=key===sortKey?-order:1;sortKey=key;table();
 $('fields').querySelector('[data-sort="'+key+'"]').focus({preventScroll:true});
};
window.addEventListener('resize',plot);
options($('banks'),[['Infinity','Any bank count'],...Array.from({length:8},(_,i)=>[String(8-i),'≤ '+(8-i)+(i===7?' bank':' banks')])]);
headline();reset();
})();
</script>
</body>
</html>
'''


if __name__ == '__main__':
    main()
