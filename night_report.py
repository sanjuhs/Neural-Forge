"""Build one offline development dashboard from the Neural Forge trial ledger.

The generator uses only Python's standard library. No evaluation text, models,
credentials, third-party scripts, or network calls are required.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re


# Story offsets refer to the trimmed nonempty V2-GPT4 validation records.
SPLITS = {
    "dev": (6200, 6392, 149864, 149912),
    "canonical": (10000, 15000, 3950544, 3952130),
    "fresh": (15000, 16000, 793258, 793580),
}
ROM_BANK, SRAM_BANK = 16384, 4096
ROM_MAX, SRAM_MAX, MACRO_MAX = 72, 8, 5.65
CLOCK, CYCLES = 40_000_000, 400_000
IDENTITY = ("fixed_sha256", "image_sha256", "selection_sha256", "decoder_sha256")
ROOT = Path(__file__).resolve().parent / "results" / "overnight"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(n):
    return type(n) in (int, float) and math.isfinite(n)


def natural(n):
    return type(n) is int and n > 0


def score(study, split):
    """Retain corpus ratios and intervals only. Never embed story-level results."""
    start, end, chars, size = SPLITS[split]
    require(study["split"] == split and study["range_nonempty"] == [start, end]
            and study["stories"] == end - start and study["chars"] == chars
            and study["bytes"] == size, f"Unexpected {split} story range or denominators")
    parity = study["parity"]
    require(parity["passed"] is True and (split != "dev" or parity["dev"]["passed"] is True),
            "Integer parity check failed")
    require(all(re.fullmatch(r"[0-9a-f]{64}", study[k]) for k in IDENTITY),
            "Missing or malformed ROM evidence")
    s = study["scores"]["selected"]
    bpc, bpb = s["bpc"], s["bpb"]
    require(number(bpc) and bpc > 0 and number(bpb) and bpb > 0
            and math.isclose(bpc * chars, bpb * size, rel_tol=1e-9), "Inconsistent BPC and BPB")
    ci = s["bpc_ci95"]
    require(len(ci) == 2 and all(number(x) and x >= 0 for x in ci) and ci[0] <= ci[1],
            "Invalid BPC confidence interval")
    return dict(bpc=bpc, bpb=bpb, ci=ci, stories=end-start)


def schedules(cost):
    require(cost["clock_hz"] == CLOCK and cost["cycle_limit"] == CYCLES,
            "Expected the 40 MHz, 400,000-cycle screen")
    rom, ram = cost["rom_bytes"], cost["sram_bytes"]
    require(natural(rom) and natural(ram) and number(cost["macro_mm2"]), "Invalid memory footprint")
    require(cost["rom_banks"] == math.ceil(rom / ROM_BANK)
            and cost["sram_banks"] == math.ceil(ram / SRAM_BANK), "Incorrect bank rounding")
    require(cost["memory_ok"] is True and cost["rom_banks"] <= ROM_MAX
            and cost["sram_banks"] <= SRAM_MAX and 0 < cost["macro_mm2"] <= MACRO_MAX,
            "Integer trial exceeds the memory screen")
    timings = {}
    for row in cost["schedules"]:
        n, cycles = row["engines"], row["scheduled_cycles"]
        require(natural(n) and natural(cycles) and n not in timings, "Invalid projection schedule")
        require(row["target_met"] is (cycles <= CYCLES), "Incorrect cycle pass flag")
        timings[n] = cycles
    first = min((n for n, cycles in timings.items() if cycles <= CYCLES), default=None)
    require(first is not None and first == cost["minimum_passing_engines"],
            "Incorrect minimum engine count")
    return first, dict(sorted(timings.items()))


def candidate(record, table_row):
    study, label = record["fixed"], record["id"]
    metrics = score(study, "dev")
    require(study["image_sha256"] == record["image_sha256"], f"Model mismatch in {label}")
    cost = study["decision"]["cost"]
    engines, timings = schedules(cost)
    require(abs(float(table_row["fixed_bpc"]) - metrics["bpc"]) <= 5.1e-9 and
            int(table_row["fixed_rom"]) == cost["rom_bytes"] and
            int(table_row["fixed_sram"]) == cost["sram_bytes"] and
            int(table_row["fixed_engines"]) == engines and
            int(table_row["fixed_cycles"]) == timings[engines],
            f"CSV and ledger disagree for {label}. Refresh both together.")
    cfg = study["config"]
    shape = {k: cfg[k] for k in ("width", "depth", "heads", "ff", "context", "vocab", "kv_dim")}
    require(all(natural(v) for v in shape.values()), "Bad model dimensions")
    bits = [cfg.get("attention_bits") or cfg["bits"], cfg["bits"],
            cfg.get("down_bits") or cfg["bits"], cfg["embed_bits"]]
    require(all(v in (2, 4) for v in bits), "Unexpected weight format")
    # Recreate the fixed promotion allowance from matrix row counts, keeping
    # this offline renderer independent of PyTorch and the training code.
    width, depth, heads = cfg["width"], cfg["depth"], cfg["heads"]
    output_rows = ((heads+2)*cfg["kv_dim"], width, cfg["ff"], width)
    slabs = (cfg["vocab"]+31)//32 + depth*sum((n+31)//32 for n in output_rows)
    extra = 9*slabs + (heads//4)*depth*(1+cfg["context"])
    stressed = {k:n+extra for k,n in timings.items()} if heads%4==0 and cfg["kv_dim"]==16 else {}
    parent = table_row["parent"]
    require(not parent or re.fullmatch(r"[A-Za-z0-9_.-]+", parent), "Invalid parent label")
    require(record["relation"] in ("train", "average", "resize"), "Unknown trial relation")
    seed = int(table_row["seed"])
    plain = study["scores"]["plain"]["bpc"]
    require(number(plain) and natural(cost["sram"]["cache"]), "Invalid decoder metrics")
    return dict(id=label, branch=label[0], relation=record["relation"], parent=parent,
                seed=seed, shape=shape, bits=bits, rom=cost["rom_bytes"], ram=cost["sram_bytes"],
                romBanks=cost["rom_banks"], ramBanks=cost["sram_banks"],
                area=cost["macro_mm2"], cache=cost["sram"]["cache"], min=engines,
                schedule=timings, stressed=stressed, plain=plain, copy=study["decision"]["copy"] is True,
                sha=study["fixed_sha256"], **metrics)


def check_frozen_report(report, decision, split):
    require(report['split_sha256'] == decision['holdout_sha256'][split],
            f'Unexpected {split} corpus digest')
    require(report['execution']['executable_sha256'] == decision['executable_sha256'],
            f'Unexpected {split} decoder executable')


def campaign(root, *, winner=None, canonical=None, fresh=None, spend=None):
    """Bind the optional post-freeze reports only after development ranking."""
    root = Path(root)
    ledger = (root / "ledger.jsonl").read_bytes()
    records = [json.loads(line) for line in ledger.splitlines() if line.strip()]
    ids = {r["id"] for r in records}
    require(len(ids) == len(records) and all(re.fullmatch(r"[A-Za-z0-9_.-]+", i) for i in ids),
            "Duplicate or invalid trial ID")
    with (root / "dev.csv").open(newline="", encoding="utf-8") as f:
        entries = list(csv.DictReader(f))
    table = {r["id"]: r for r in entries}
    fixed = {r["id"]: r for r in records if r.get("fixed")}
    require(fixed, "No integer development studies in this ledger")
    require(len(entries) == len(table) and set(table) <= ids and
            {r["id"] for r in entries if r["fixed_bpc"]} == set(fixed),
            "CSV and ledger have different integer trials")
    rows = sorted((candidate(r, table[name]) for name, r in fixed.items()),
                  key=lambda x: (x["bpc"], x["id"]))
    require(winner is None or winner in fixed, "Choose a winner with an integer development study")
    require(spend is None or number(spend) and spend >= 0, "Expected a nonnegative USD spend")
    final, reports = {}, {}
    for split, path in (("canonical", canonical), ("fresh", fresh)):
        if path is None:
            continue
        require(winner is not None, "Specify --winner to bind held-out scores")
        ref = fixed[winner]["fixed"]
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        stats = score(report, split)
        require(all(report[k] == ref[k] for k in IDENTITY) and report["config"] == ref["config"],
                f"Wrong fixed model or selection for {split}")
        final[split] = stats
        reports[split] = report
    chosen = {}
    economy = None
    if winner is not None and (root/'freeze.json').exists():
        lock = json.loads((root/'freeze.json').read_text())
        require(lock['ledger_sha256'] == hashlib.sha256(ledger).hexdigest()
                and lock['primary']['id'] == winner, 'Decision differs from the frozen ranking')
        for label in ('primary','economy'):
            decision = lock.get(label)
            if not decision:
                continue
            key = decision['id']
            ref = fixed[key]['fixed']
            require(all(decision[k]==ref[k] for k in IDENTITY),'Frozen asset identity mismatch')
            picked = dict(engines=decision['engines'],cycles=decision['stress_cycles'],role=label)
            row = next(r for r in rows if r['id'] == key)
            n = next((k for k,c in row['stressed'].items() if c<=CYCLES),None)
            require(n==picked['engines'] and row['stressed'][n]==picked['cycles'],
                    'Stall allowance differs from frozen choice')
            if label == 'primary':
                for split, report in reports.items():
                    check_frozen_report(report, decision, split)
            if label == 'economy':
                economy = key
                for split in final:
                    path = root/'economy'/(split+'.json')
                    require(path.exists(), f'Missing economy report for {split}')
                    other = json.loads(path.read_text())
                    require(all(other[k] == ref[k] for k in IDENTITY) and other['config'] == ref['config'],
                            'Mismatched alternative model')
                    check_frozen_report(other, decision, split)
                    picked[split] = score(other, split)['bpc']
            chosen[key] = picked
    return dict(rows=rows, winner=winner, final=final, spend=spend, records=len(records),
                chosen=chosen, economy=economy,
                trainings=sum(r["relation"] == "train" for r in records),
                ledger=hashlib.sha256(ledger).hexdigest(),
                clock=CLOCK, limit=CYCLES, romMax=ROM_MAX, ramMax=SRAM_MAX,
                romBank=ROM_BANK, ramBank=SRAM_BANK, areaMax=MACRO_MAX)


def render(data):
    # A JSON script still has an HTML end tag. Never allow literal markup in it.
    payload = json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return TEMPLATE.replace("__PAYLOAD__", payload)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT, help="Directory with ledger.jsonl and dev.csv")
    p.add_argument("--winner", help="Frozen trial ID. Required if a held-out report is supplied.")
    p.add_argument("--canonical", type=Path, help="Canonical fixed.study JSON for the winner")
    p.add_argument("--fresh", type=Path, help="Fresh fixed.study JSON for the winner")
    p.add_argument("--spend", type=float, help="Reported RunPod spend in USD")
    p.add_argument("--out", type=Path, required=True, help="Output .html file")
    args = vars(p.parse_args())
    out = args.pop("out")
    if out.suffix.lower() != ".html":
        p.error("Choose an .html output path")
    try:
        data = campaign(**args)
        html = render(data)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        p.error(str(exc))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    print(f"{len(data['rows'])} integer candidates, {len(data['final'])} held-out reports. Wrote {out}.")


TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Neural Forge · TinyStories on SKY130</title>
<style>
:root{
 color-scheme:light;--ink:#182b31;--muted:#52676e;--dim:#667980;--line:#dce3e2;
 --paper:#f4f6f4;--white:#fff;--teal:#056961;--sea:#dff4eb;--blue:#3a5cb4;
 --amber:#975212;--pale:#fff4df;--navy:#162e35;--radius:14px;
 --mono:ui-monospace,"Cascadia Code","SFMono-Regular",Consolas,"Liberation Mono",monospace;
}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--paper);
 font:15px/1.45 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
 font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased}
h1,h2,h3,p,dl,dd{margin:0}h1,h2,h3{line-height:1.18;letter-spacing:-.03em}
h1{font-size:clamp(29px,3vw,44px);font-weight:680}h2{font-size:22px;font-weight:650}
h3{font-size:16px}button,input,select{font:inherit;color:inherit}
label{font-size:13px;color:var(--muted);font-weight:570}
button,select,input[type=search]{background:white;border:1px solid #c1d0cf;min-height:36px;
 border-radius:8px;padding:6px 11px;font-size:13px;font-weight:550;min-width:0}
button,select,summary,[role=button],input[type=checkbox]{cursor:pointer}
button:hover,select:hover{background:#eef5f2;border-color:var(--teal)}
:focus-visible{outline:3px solid #c9741b;outline-offset:3px}
a{color:inherit}svg{display:block}small,.muted{color:var(--muted)}
.num,.id,code{font:500 1em/1.4 var(--mono);letter-spacing:-.025em}
.eyebrow{font-size:11px;letter-spacing:.105em;font-weight:700;color:var(--muted);text-transform:uppercase}
.pill{display:inline-flex;align-items:center;padding:4px 9px;border-radius:30px;color:var(--teal);
 background:var(--sea);font-size:12px;line-height:1.4;font-weight:630;white-space:nowrap}
.pill.alt{color:var(--blue);background:#e9eeff}
.bar{background:var(--navy);color:white}.wrap{width:min(1320px,94%);margin-inline:auto}
.flex{display:flex;gap:12px;align-items:center;flex-wrap:wrap}.spread{justify-content:space-between}
.bar .wrap{min-height:62px;gap:18px}.brand{font-weight:650;letter-spacing:-.02em;font-size:19px}
.bar .small{font-size:13px;color:#c5d8d7}.divider{border-left:1px solid #496167;padding-left:17px}
.skip{position:absolute;left:-9999px}.skip:focus{left:6px;top:6px;padding:10px;background:white;z-index:5}
nav{gap:20px!important}nav a{text-decoration:none}nav a:hover{text-decoration:underline;color:#fff}
main{padding:30px 0 44px}
.hero{display:grid;grid-template-columns:1.04fr 1fr;gap:20px;align-items:center;margin:0 0 26px}
.hero p{color:var(--muted);font-size:15px;margin-top:9px;max-width:520px}
.stats{display:grid;grid-template-columns:1.24fr .95fr 1fr;gap:10px}
.stat{border-left:1px solid #ccd7d6;padding-left:clamp(12px,1.5vw,24px)}
.stat strong{display:block;font-weight:650;font-size:clamp(23px,2.2vw,34px);letter-spacing:-.045em;margin:2px 0}
.stat small{font-size:13px}.stat:first-child strong{color:var(--teal)}
.card{min-width:0;background:white;border:1px solid var(--line);border-radius:var(--radius);
 box-shadow:0 2px 4px #142a2604}
.pad{padding:22px 24px}
.notice{padding:16px 22px;display:grid;grid-template-columns:1.2fr 1fr 1fr;gap:22px;align-items:center;
 color:#effcf9;background:var(--navy);border-radius:var(--radius);margin-bottom:18px}
.notice small,.notice .eyebrow{color:#bbd8d5}.notice b{font-size:23px;margin-right:10px}
.notice h2{font-size:18px;margin:3px 0}.notice h3{font:600 16px/1.4 system-ui,sans-serif}
.notice section+section{border-left:1px solid #496167;padding-left:22px}
[hidden]{display:none!important}
.toolbox{gap:10px;margin:0 0 14px}.toolbox label{display:flex;gap:8px;align-items:center}
#search{width:194px;padding-left:12px;font-weight:400}
.spacer{flex:1}input[type=checkbox]{accent-color:var(--teal);width:16px;height:16px;margin:0}
.workspace{display:grid;grid-template-columns:minmax(0,1.94fr) minmax(365px,1fr);gap:18px;align-items:stretch}
.workspace .card{padding:20px 22px}
.description{font-size:13px;color:var(--muted);margin-top:6px}
.tabs{gap:2px;background:#eff3f2;padding:3px;border-radius:9px}
.tabs button{color:var(--muted);min-height:31px;padding:5px 11px;border-radius:7px;border:1px solid transparent;background:transparent}
.tabs button:hover{color:var(--teal)}.tabs button[aria-pressed=true]{background:#fff;border-color:var(--line);
 box-shadow:0 1px 3px #132d3517;color:var(--ink)}
#chart{position:relative;margin-top:10px;min-height:304px}
#plot{display:block;width:100%;font-size:12px;color:var(--muted);touch-action:pan-y}
#plot text{fill:currentColor;pointer-events:none}
#plot .dot{outline:none}#plot .dot:focus-visible .mark{stroke:#9f4300;stroke-width:4}
#plot .dot:hover .mark{stroke:var(--navy);stroke-width:2.5}
#plot .grid{stroke:#e2e9e8;stroke-dasharray:2 3;vector-effect:non-scaling-stroke}
#plot .leader{font:600 12px var(--mono);fill:var(--ink);paint-order:stroke;stroke:white;stroke-width:5;stroke-linejoin:round}
#tip{position:absolute;z-index:2;pointer-events:none;background:var(--navy);color:white;padding:10px 14px;
 box-shadow:0 5px 16px #132d351e;border-radius:9px;font-size:12px;width:max-content;max-width:100%}
#tip strong{display:block;margin-bottom:3px;font-size:14px}
#tip small{color:#daf4f0;font-size:12px}
.legend{margin:2px 0 12px;gap:16px;color:var(--muted);font-size:12px;font-weight:560}
.legend span{display:inline-flex;align-items:center;gap:6px}
.legend i,.bullet{display:inline-block;width:10px;height:10px;border-radius:100%;background:var(--teal);flex-shrink:0}
.legend .square{border-radius:2px;background:var(--blue);transform:rotate(45deg)}
.legend .grey{background:#789195}.legend .line{width:19px;height:0;border-radius:0;border-top:2px dashed var(--teal);background:none}
#insight{border-top:1px solid var(--line);padding-top:13px;line-height:1.55;color:var(--muted);font-size:13px}
#insight b{color:var(--ink)}
#detail .eyebrow{color:var(--teal)}#pick{font:600 16px var(--mono)}
.big{font-size:34px;font-weight:650;letter-spacing:-.045em}
#detail .result{margin-top:9px;display:flex;align-items:baseline;gap:8px}
#detail .result small{font-size:13px}.shape{font-size:13px;color:var(--muted);margin-top:1px}
#detail .section{border-top:1px solid var(--line);padding-top:12px;margin-top:14px}
.capacity{margin-top:9px;font-size:13px}.capacity .flex{gap:4px}
.track{height:7px;background:#e6ecea;border-radius:8px;overflow:hidden;margin:6px 0}
.track span{height:100%;display:block;border-radius:inherit;background:var(--teal)}
.sched{display:grid;grid-template-columns: .9fr 1.25fr 1fr 1fr;gap:3px;padding:4px 7px;font-size:13px;
 border-radius:5px;color:var(--muted);text-align:right}.sched span:first-child{text-align:left}
.sched.active{font-weight:650;color:var(--teal);background:var(--sea)}
.sched.header{font-size:11px;padding-top:10px}.fail{color:var(--amber)}
details{font-size:13px;color:var(--muted);margin-top:13px}
summary{font-weight:600;color:var(--teal)}details p{margin-top:6px}
.foot{font-size:12px;color:var(--muted);margin-top:12px}
#compare,#rank{margin-top:18px;scroll-margin:16px}
#compare h2{font-size:20px}.versus{display:grid;grid-template-columns:1fr 1fr auto;align-items:center;gap:8px}
.versus select{font-family:var(--mono);width:100%}
.comparison{display:grid;grid-template-columns:repeat(5,1fr);margin-top:20px;gap:13px}
.twin{border-top:1px solid var(--line);padding-top:12px}
.twin .label{color:var(--muted);font-size:13px;font-weight:550}
.twin .numbers{display:flex;gap:7px;align-items:baseline;font-size:clamp(16px,1.4vw,21px);font-weight:650;
 letter-spacing:-.035em;margin-top:4px;color:var(--teal);flex-wrap:wrap}
.numbers span+span{color:var(--blue)}.numbers i{color:#a8b5b6;font-weight:400;font-style:normal}
.twin small{font-size:12px}
.compare-line{margin-top:16px;padding:11px 14px;border-radius:8px;background:#f0f5f4;font-size:13px}
.table-wrap{overflow:auto;max-height:490px;border-top:1px solid var(--line)}
#rank .pad{padding-bottom:17px}
table{border-collapse:separate;border-spacing:0;text-align:right;white-space:nowrap;width:100%;font-size:13px}
th,td{padding:10px 12px;border-bottom:1px solid #e8eded}
thead th{position:sticky;top:0;background:#f5f8f7;color:#455b61;z-index:2;font-weight:600}
thead button{padding:0;border:0;background:transparent;min-height:24px;border-radius:2px;font-size:12px}
thead button:hover{background:transparent;color:var(--teal);text-decoration:underline}
th[aria-sort]:not([aria-sort=none]) button{color:var(--teal)}
th:first-child,td:first-child{text-align:left;padding-left:22px;position:sticky;left:0;z-index:1;background:white}
thead th:first-child{z-index:3;background:#f5f8f7}td:last-child,th:last-child{padding-right:22px}
td button{min-height:28px;font-size:12px;padding:2px 9px}
td:first-child button{padding:0;display:flex;align-items:center;border:0;color:var(--ink);
 gap:9px;background:transparent;font:600 14px var(--mono)}
td:first-child button:hover{text-decoration:underline}
td:first-child .bullet{width:9px;height:9px;background:#acbcbd}
tr.current td,tr.current td:first-child{background:#eff9f5}tr.current td:first-child .bullet{background:var(--teal)}
tr.other td,tr.other td:first-child{background:#f2f5ff}tr.other td:first-child .bullet{background:var(--blue)}
tbody tr:hover td{background:#f2f5f5}tbody td:nth-child(2){font-weight:640}
#rank .foot{padding:0 22px 14px}
.method{display:grid;grid-template-columns:repeat(3,1fr);gap:26px;margin:25px 0 22px;color:var(--muted);font-size:13px}
.method h3{margin-bottom:7px;color:var(--ink);font-size:14px}
footer{font-size:12px;color:var(--muted);border-top:1px solid #d9e0df;padding-top:14px;overflow-wrap:anywhere}
.empty{padding:45px 16px;color:var(--muted);text-align:center}
@media(max-width:1110px){
 .workspace{grid-template-columns:minmax(0,1.55fr) minmax(340px,1fr);gap:14px}
 .hero{grid-template-columns:1fr 1fr}.workspace .card,.pad{padding:18px}
 .comparison{gap:8px}.twin .numbers{gap:4px}
}
@media(max-width:885px){
 .hero{grid-template-columns:1fr;margin-bottom:18px;gap:16px}.hero p{max-width:none}.stat:first-child{padding:0;border:0}
 .workspace{grid-template-columns:1fr}
 .workspace .card{padding:20px}.comparison{grid-template-columns:repeat(3,1fr)}
 .notice{grid-template-columns:1fr 1fr}.notice section:first-child{grid-column:1/-1}
 .notice section+section{padding-left:0;border:0}.method{grid-template-columns:1fr;gap:14px}
 .toolbox .spacer{display:none}.bar nav{display:none}.toolbox{gap:8px}
}
@media(max-width:580px){
 .wrap{width:94%}main{padding:20px 0 28px}.bar .wrap{gap:8px;min-height:52px}.bar .small{font-size:12px}
 .divider{padding-left:9px}.brand{font-size:17px;gap:7px}.brand svg{width:26px}
 .hero p{font-size:14px}.stat .eyebrow{font-size:10px;letter-spacing:.05em}
 .stat{padding-left:9px}.stat strong{font-size:23px}.stat small{font-size:11px}
 .stats{grid-template-columns:1.24fr 1fr 1fr;gap:5px}
 .notice{padding:14px 15px;gap:10px}.notice b{font-size:19px}.notice small{font-size:12px}.notice h3{font-size:14px}
 .workspace .card,.pad{padding:16px 14px}.workspace h2,h2{font-size:19px}
 .toolbox{display:grid;grid-template-columns:1fr 1fr;gap:8px}
 .toolbox label{display:flex;justify-content:space-between;font-size:12px}
 .toolbox select{flex:1}
 .toolbox{grid-template-columns:1fr 1.2fr}
 .toolbox .flags{grid-column:1/-1;gap:14px}
 .toolbox .flags label{gap:6px}.bar .wrap:has(#spend:not([hidden]))>.small:nth-child(2){display:none}
 #search{width:calc(100% - 94px);grid-column:1/-1;grid-row:1}
 #reset{grid-row:1;grid-column:2;justify-self:end}
 #detail .eyebrow{font-size:11px} #pick{font-size:14px}
 .toolbox label{gap:5px}.toolbox select{padding:6px 4px}
 #detail .flex.spread{gap:6px}
 .tabs{width:100%;flex-wrap:nowrap;gap:0}.tabs button{flex:1;padding:4px 6px;font-size:12px}
 #plot{font-size:11px}#plot .leader{font-size:11px}.legend{gap:9px}
 .comparison{grid-template-columns:1fr 1fr;gap:12px}.twin .numbers{font-size:16px}
 .versus{width:100%;grid-template-columns:minmax(0,1fr) minmax(0,1fr) auto}
 .versus select{font-size:12px;padding:7px 4px}
 #rank .foot{padding:0 14px 12px}th:first-child,td:first-child{padding-left:12px}th,td{padding:8px 9px}
}
@media print{
 body{background:white;font-size:10pt}.wrap{width:100%}main{padding-top:12px}
 .bar{background:white;color:var(--ink)}.bar .small{color:var(--muted)}
 .toolbox,nav,.tabs,#reset,#swap,td:last-child,th:last-child,#tip{display:none!important}
 .table-wrap{max-height:none;overflow:visible}th,td{font-size:8pt;padding:3px}thead button{font-size:8pt}
 .workspace{display:block}.card{break-inside:avoid;margin-bottom:10px}
 #rank{break-inside:auto}tr{break-inside:avoid}.notice{background:white;color:var(--ink);border:1px solid var(--line)}
 .notice small,.notice .eyebrow{color:var(--muted)}
}
</style>
</head>
<body>
<a class="skip" href="#explore">Skip to candidates</a>
<header class="bar">
 <div class="wrap flex">
  <div class="brand flex">
   <svg width="34" height="34" viewBox="0 0 36 36" fill="none" aria-hidden="true">
    <path d="M5 12V6h6M25 6h6v6M31 24v6h-6M11 30H5v-6" stroke="#82dec7" stroke-width="2.2"/>
    <path d="M11 24V12l14 12V12" stroke="white" stroke-linejoin="round" stroke-linecap="round" stroke-width="2.4"/>
    <circle cx="11" cy="12" r="2.3" fill="#82dec7"/><circle cx="25" cy="24" r="2.3" fill="#82dec7"/>
   </svg>Neural Forge
  </div>
  <span class="small divider">SKY130 research</span>
  <div class="spacer"></div>
  <nav class="flex small" aria-label="On this page"><a href="#explore">Explore</a><a href="#compare">Compare</a><a href="#rank">Results</a></nav>
  <span class="small divider" id="spend" hidden></span>
 </div>
</header>
<main class="wrap">
 <noscript>This offline file uses JavaScript to draw the chart and compare the models.</noscript>
 <section class="hero" aria-label="Development summary">
  <div>
   <h1>TinyStories on SKY130</h1>
   <p>Explore integer language models under a 10 mm² chip budget. Fewer bits per character (BPC) indicate better predictions.</p>
  </div>
  <div class="stats" id="stats"></div>
 </section>
 <div class="notice" id="final" hidden></div>
 <section class="flex toolbox" id="explore" aria-label="Development filters">
  <input type="search" id="search" aria-label="Find trial by ID or parent" placeholder="Find a trial or parent">
  <label>Branch <select id="branch"><option value="">All</option></select></label>
  <label>Schedule <select id="engines"><option value="-1">Stall test</option><option value="0">Nominal</option></select></label>
  <div class="flags flex">
   <label><input type="checkbox" id="only"> Frontier only</label>
   <label title="At most 0.01 BPC above the best overall integer development score"><input type="checkbox" id="near"> Within 0.01 of best</label>
  </div>
  <div class="spacer"></div>
  <button id="reset">Reset view</button>
 </section>
 <div class="workspace">
  <section class="card" aria-labelledby="trade">
   <div class="flex spread">
    <h2 id="trade">Quality and cost</h2>
    <div class="tabs flex" role="group" aria-label="Horizontal axis">
     <button data-axis="ram" aria-pressed="true">SRAM</button>
     <button data-axis="rom" aria-pressed="false">ROM</button>
     <button data-axis="cycles" aria-pressed="false">Cycles</button>
     <button data-axis="engines" aria-pressed="false">Engines</button>
    </div>
   </div>
   <p class="description" id="scope" aria-live="polite"></p>
   <div id="chart">
    <svg id="plot" role="group" aria-labelledby="plot-title" aria-describedby="insight"></svg>
    <div id="tip" role="tooltip" hidden></div>
   </div>
   <div class="legend flex">
    <span><i></i> Selected</span><span><i class="square"></i> Comparison</span>
    <span><i class="grey"></i> Other trial</span><span><i class="line"></i> Frontier</span>
   </div>
   <div id="insight"></div>
  </section>
  <section class="card" id="detail" aria-label="Selected design"></section>
 </div>
 <section class="card pad" id="compare" aria-labelledby="compareTitle">
  <div class="flex spread">
   <div><h2 id="compareTitle">Compare designs</h2><p class="description" id="compareCaption"></p></div>
   <div class="versus">
    <select id="first" aria-label="Selected design"></select>
    <select id="second" aria-label="Comparison design"></select>
    <button id="swap" aria-label="Swap selected and comparison designs">Swap</button>
   </div>
  </div>
  <div id="pair" aria-live="polite"></div>
 </section>
 <section class="card" id="rank" aria-labelledby="rankTitle">
  <div class="pad flex spread"><div><h2 id="rankTitle">Development results</h2>
   <p class="description">Select a trial ID to inspect its memory and schedule. Use Compare to place it beside the selected design.</p>
  </div><span class="pill" id="shown"></span></div>
  <div class="table-wrap" role="region" aria-label="Sortable development results" tabindex="0">
   <table>
    <thead id="headers"></thead><tbody id="rows"></tbody>
   </table>
  </div>
  <div class="foot">BPC and BPB are measured on the same text. ROM and SRAM are counted in whole banks. Timing uses a 40 MHz clock assumption.</div>
 </section>
 <section class="method" aria-label="How to interpret the results">
  <div><h3>Prediction quality</h3>
   <p>Each trial starts cold on each of the same 192 development stories. Total prediction loss in bits is divided by 149,864 Unicode code points for BPC or 149,912 UTF-8 bytes for BPB. These same stories guided model selection.</p></div>
  <div><h3>Memory screen</h3>
   <p>Up to 72 ROM banks of 16 KiB and 8 SRAM banks of 4 KiB can occupy 5.65 mm² of macro outlines. ROM includes the decoder and sampler. SRAM includes cache, copy history and scratch space.</p></div>
  <div><h3>Speed assumptions</h3>
   <p>The stall test charges nine clocks per projection slab and one per head tile and tile position. Nominal schedules omit these allowances. All estimates exclude boot, unplanned stalls, routing and power. Physical fit and clock speed remain unverified.</p></div>
 </section>
 <footer id="provenance"></footer>
</main>
<script id="data" type="application/json">__PAYLOAD__</script>
<script>
'use strict';
const D = JSON.parse(document.getElementById('data').textContent);
const $ = id => document.getElementById(id);
const byBPC = (a,b) => a.bpc-b.bpc || a.id.localeCompare(b.id);
const fmt = (n,d=0) => n.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d});
const f = bpc => fmt(bpc,6);
const signed = (n,d=0) => (n>0?'+':n<0?'−':'') + fmt(Math.abs(n),d);
const percent = (n,cap) => fmt(100*n/cap,1);
const option = (key,name,active) => `<option value="${key}" ${active?'selected':''}>${name}</option>`;
const leader = D.rows[0];
const initial = D.winner || leader.id;
const rel = {train:'Training',average:'Weight average',resize:'Cache resize'};
const sumStats = [
 ['Best dev BPC',f(leader.bpc),leader.id],
 ['Integer trials',D.rows.length,`of ${D.records} records`],
 [D.final.canonical?'Holdout gap':'Dev gap',signed((D.final.canonical?.bpc??leader.bpc)-.40,4),'0.40 BPC goal']
];
$('stats').innerHTML = sumStats.map(([a,b,c])=>`<div class="stat"><div class="eyebrow">${a}</div><strong>${b}</strong><small>${c}</small></div>`).join('');
if(D.spend!==null){
 $('spend').textContent = `$${fmt(D.spend,2)} spent`;
 $('spend').hidden=false;
}
if(D.winner){
 const reports = ['canonical','fresh'].map(k=>{
  const s=D.final[k];
  const alternative=D.chosen?.[D.economy]?.[k];
  const heading=k==='canonical'?'Canonical':'Fresh';
  return `<section><h3>${heading}</h3>${s?
   `<div><b>${f(s.bpc)}</b>BPC</div><small>${fmt(s.stories)} stories · 95% CI ${fmt(s.ci[0],4)}–${fmt(s.ci[1],4)}</small>
    ${alternative?`<div><small>${D.economy} · ${f(alternative)} BPC</small></div>`:''}`:
   '<small>No report supplied</small>'}</section>`;
 });
 $('final').innerHTML=`<section><div class="eyebrow">Held-out evaluation</div><h2>Frozen design · ${D.winner}</h2>
  <small>Excluded from development rankings. Intervals use whole-story bootstrap resampling.</small></section>${reports.join('')}`;
 $('final').hidden=false;
}
$('provenance').textContent=`Neural Forge · TinyStoriesV2-GPT4 · ${D.trainings} training runs among ${D.records} ledger records · ${D.rows.length} fixed-point studies · Ledger SHA-256 ${D.ledger.slice(0,16)}…`;
const axis = {
 ram:{title:'SRAM used (KiB)',val:r=>r.ram/1024,unit:'KiB',word:'SRAM'},
 rom:{title:'ROM used (KiB)',val:r=>r.rom/1024,unit:'KiB',word:'ROM'},
 cycles:{title:'Scheduled cycles per token (thousands)',val:r=>r.cycles/1000,unit:'k cycles',word:'cycles'},
 engines:{title:'Projection engines',val:r=>r.engines,unit:'engines',word:'engines'}
};
const branches=[...new Set(D.rows.map(r=>r.branch))].sort();
$('branch').innerHTML+=branches.map(k=>option(k,k,false)).join('');
const engines=[...new Set(D.rows.flatMap(r=>Object.keys(r.schedule).map(Number)))].sort((a,b)=>a-b);
$('engines').innerHTML+=engines.map(n=>option(n,n+' nominal',false)).join('');
const cols=[
 ['id','Trial'],['bpc','BPC'],['bpb','BPB'],['ramBanks','SRAM'],['romBanks','ROM'],
 ['engines','Engines'],['cycles','Cycles/token'],['tps','Tokens/s'],['context','Context'],
 ['width','Layers × width'],['vocab','Vocab'],['relation','Variant']
];
let current=initial, other=D.economy, xkey='ram', order='bpc', direction=1, view=[], frontier=[], activeRows=[];
function cheaper(a){
 const rest=view.filter(r=>r.id!==a.id);
 return rest.find(r=>r.engines<a.engines) || rest.find(r=>r.ramBanks<a.ramBanks) ||
   rest.find(r=>r.romBanks<a.romBanks) || rest[0];
}
function filtered(){
 const choose=+$('engines').value, branch=$('branch').value, query=$('search').value.trim().toLowerCase();
 activeRows=[];
 for(const r of D.rows){
  if(branch&&r.branch!==branch)continue;
  if($('near').checked && r.bpc>leader.bpc+.01)continue;
  if(query&&![r.id,r.parent].some(s=>s.toLowerCase().includes(query)))continue;
  const schedule=choose===-1?r.stressed:r.schedule;
  const n=choose===-1?engines.find(k=>schedule[k]<=D.limit):(choose||r.min), c=schedule[n];
  if(!c || c>D.limit)continue;
  const t={...r,schedule,engines:n,cycles:c,tps:D.clock/c,context:r.shape.context,width:r.shape.width,vocab:r.shape.vocab};
  t.x=axis[xkey].val(t);
  activeRows.push(t);
 }
 // Compare only the displayed horizontal cost and BPC. Preserve ties.
 frontier=activeRows.filter(r=>!activeRows.some(t=>t.x<=r.x && t.bpc<=r.bpc && (t.x<r.x||t.bpc<r.bpc)))
                    .sort((a,b)=>a.x-b.x);
 view=$('only').checked?[...frontier].sort(byBPC):activeRows;
 if(!view.some(r=>r.id===current))current=view[0]?.id;
 const a=view.find(r=>r.id===current);
 if(!view.some(r=>r.id===other)||other===current)other=a?cheaper(a)?.id:null;
 $('scope').textContent=`${view.length} of ${D.rows.length} integer trials · ${choose===-1?'With stalls':choose?choose+' nominal engine'+(choose===1?'':'s'):'Nominal minimum'} · Lower left is better`;
 $('shown').textContent=`${view.length} shown`;
 $('compare').hidden=view.length<2;
 $('tip').hidden=true;
 document.querySelectorAll('[data-axis]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.axis===xkey));
 update();
}
function setCurrent(id){
 if(id===other)other=current;
 current=id;
 update();
}
function setOther(id){
 if(id===current)current=other;
 other=id;
 update();
}
function drawDetails(r){
 const open=$('more')?.open;
 if(!r){
  $('detail').innerHTML='<div class="empty"><h3>No passing designs</h3><p class="description">Try more projection engines, a different branch or a broader search.</p></div>';
  return;
 }
 const cfg=r.shape;
 const meter=(name,n,count,size,cap)=>`<div class="capacity"><div class="flex spread"><b>${name} · ${count} / ${cap} banks</b>
  <span class="num">${fmt(n)} B</span></div><div class="track" title="${percent(n,cap*size)}% of the project limit">
  <span style="width:${100*n/(cap*size)}%"></span></div></div>`;
 const schedule=Object.entries(r.schedule).map(([en,c])=>
  `<div class="sched ${+en===r.engines?'active':''}"><span>${en}${+en===r.engines?' ✓':''}</span><span>${fmt(c)}</span><span>${fmt(D.clock/c,1)}</span><span class="${c>D.limit?'fail':''}">${signed(D.limit-c)}</span></div>`).join('');
 const pick=view.map(t=>option(t.id,t.id,t.id===current)).join('');
 $('detail').innerHTML=`
 <div class="flex spread"><h2 class="eyebrow">Selected design</h2><select id="pick" aria-label="Inspect a design">${pick}</select></div>
 <div class="result"><span class="big">${f(r.bpc)}</span><small>dev BPC</small></div>
 <p class="shape">${cfg.depth} layers × ${cfg.width} channels · ${cfg.context} tokens · ${fmt(cfg.vocab)} vocabulary</p>
 <div class="section"><div class="flex spread"><h3>Memory footprint</h3><small>${fmt(r.area,3)} mm² of macros</small></div>
 ${meter('SRAM',r.ram,r.ramBanks,D.ramBank,D.ramMax)}
 ${meter('ROM',r.rom,r.romBanks,D.romBank,D.romMax)}
 </div>
 <div class="section"><div class="flex spread"><h3>Cycle estimates</h3><small>40 MHz</small></div>
 <div class="sched header"><span>Engines</span><span>Cycles</span><span>Tokens/s</span><span>Margin</span></div>
 ${schedule}
 <p class="foot">Margin is the number of cycles left in the 400,000-cycle budget. Negative values fall below 100 tokens/s.</p></div>
 ${D.chosen?.[r.id]?`<p class="foot"><b>Frozen ${D.chosen[r.id].role} design</b> · ${D.chosen[r.id].engines} engines and ${fmt(D.chosen[r.id].cycles)} clocks including extra pipeline and memory stalls.${D.chosen[r.id].fresh && D.chosen[r.id].canonical ? ' Held-out BPC '+f(D.chosen[r.id].canonical)+' canonical, '+f(D.chosen[r.id].fresh)+' fresh.':''}</p>`:''}
 <details id="more" ${open?'open':''}><summary>Architecture and evidence</summary>
 <p>${rel[r.relation]}${r.parent?' from '+r.parent:''} · Seed ${r.seed}. ${cfg.heads} query heads, shared key/value width ${cfg.kv_dim}, feed-forward width ${cfg.ff}.</p>
 <p>Bit widths for attention, up, down and embedding weights are ${r.bits.join(' / ')}. Key/value cache uses ${fmt(r.cache)} SRAM bytes.</p>
 <p>Plain integer BPC ${f(r.plain)}. Calibration${r.copy?' and suffix copy':''} changed it by ${signed(r.bpc-r.plain,6)}. Selected BPB is ${f(r.bpb)}.</p>
 <p>95% whole-story bootstrap interval for dev BPC is ${f(r.ci[0])}–${f(r.ci[1])}. It excludes training-seed variation and selection bias.</p>
 <p>ROM SHA-256 <code>${r.sha.slice(0,16)}…</code></p></details>`;
 $('pick').onchange=e=>{setCurrent(e.target.value);$('pick').focus({preventScroll:true})};
}
function drawPair(a,b){
 if(!a||!b)return;
 for(const [el,chosen] of [['first',current],['second',other]]){
  $(el).innerHTML=view.map(t=>option(t.id,t.id,chosen===t.id)).join('');
 }
 const items=[
  ['Dev BPC',a.bpc,b.bpc,6,' BPC'],['SRAM banks',a.ramBanks,b.ramBanks,0,' banks'],
  ['ROM banks',a.romBanks,b.romBanks,0,' banks'],['Engines',a.engines,b.engines,0,' engines'],
  ['Cycles per token',a.cycles,b.cycles,0,' cycles']
 ];
 $('compareCaption').innerHTML=`<b style="color:var(--teal)">${a.id}</b> against <b style="color:var(--blue)">${b.id}</b> · Changes are measured from the first design to the second.`;
 const twins=items.map(([title,x,y,dec,unit])=>
  `<div class="twin"><div class="label">${title}</div><div class="numbers"><span>${fmt(x,dec)}</span><i>/</i><span>${fmt(y,dec)}</span></div>
   <small>${x===y?'Unchanged':signed(y-x,dec)+(Math.abs(y-x)===1?unit.replace(/s$/,''):unit)}</small></div>`).join('');
 const sa=b.ram-a.ram, ro=b.rom-a.rom, dt=b.tps-a.tps;
 $('pair').innerHTML=`<div class="comparison">${twins}</div><div class="compare-line"><b>${b.id}</b> relative to ${a.id} &nbsp;·&nbsp; ${signed(sa)} SRAM bytes &nbsp;·&nbsp; ${signed(ro)} ROM bytes &nbsp;·&nbsp; ${signed(dt,1)} modeled tokens/s.</div>`;
}
function drawTable(){
 $('headers').innerHTML='<tr>'+cols.map(([k,title])=>{
  const sort=order!==k?'none':direction===1?'ascending':'descending';
  return `<th scope="col" aria-sort="${sort}"><button data-sort="${k}">${title} ${order===k?direction===1?'↑':'↓':'↕'}</button></th>`;
 }).join('')+'<th scope="col">Comparison</th></tr>';
 const sorted=[...view].sort((a,b)=>{
  const n=typeof a[order]==='string'?a[order].localeCompare(b[order],'en',{numeric:true}):a[order]-b[order];
  return direction*n||byBPC(a,b);
 });
 $('rows').innerHTML=sorted.map(r=>`<tr class="${r.id===current?'current':r.id===other?'other':''}">
 <td><button data-select="${r.id}" aria-label="Inspect ${r.id}" aria-pressed="${r.id===current}"><span class="bullet"></span>${r.id}</button></td>
 <td>${f(r.bpc)}</td><td>${f(r.bpb)}</td><td>${r.ramBanks}</td><td>${r.romBanks}</td><td>${r.engines}</td>
 <td>${fmt(r.cycles)}</td><td>${fmt(r.tps,1)}</td><td>${r.context}</td><td>${r.shape.depth} × ${r.width}</td><td>${fmt(r.vocab)}</td><td>${rel[r.relation]}</td>
 <td>${r.id===current?'<span class="pill">Selected</span>':r.id===other?'<span class="pill alt">Comparing</span>':
 `<button data-other="${r.id}" aria-label="Compare ${r.id}">Compare</button>`}</td></tr>`).join('')||
 '<tr><td colspan="13"><div class="empty">No designs match these filters.</div></td></tr>';
}

function ticks(values,count,integer){
 const low=Math.min(...values),high=Math.max(...values);
 const span=high-low;
 const raw=(span||Math.max(Math.abs(low)*.01,.001))/count;
 const pow=10**Math.floor(Math.log10(raw));
 let step=([1,2,2.5,5,10].find(n=>n*pow>=raw)||10)*pow;
 if(integer)step=Math.max(1,Math.ceil(step));
 let first=Math.floor(low/step+1e-9),last=Math.ceil(high/step-1e-9);
 if(!span){first-=1;last+=1}
 const min=first*step,max=last*step;
 const division=Math.max(0,-Math.floor(Math.log10(step)))+(Math.abs(step/pow-2.5)<1e-6?1:0);
 return {min,max,points:Array.from({length:last-first+1},(_,i)=>(first+i)*step),
         fmt:n=>fmt(n,integer?0:Math.min(6,division))};
}
function drawChart(){
 const plot=$('plot'), tip=$('tip'), axisInfo=axis[xkey];
 const w=Math.max(210,Math.round($('chart').clientWidth)), small=w<520;
 const h=small?294:332, pad={t:24,r:22,b:51,l:small?50:58};
 const width=w-pad.l-pad.r,height=h-pad.t-pad.b;
 plot.setAttribute('viewBox',`0 0 ${w} ${h}`);
 plot.style.height=`${h}px`;
 tip.hidden=true;
 if(!view.length){
  plot.innerHTML=`<title id="plot-title">No results</title><text x="${w/2}" y="${h/2}" text-anchor="middle">No matching trials</text>`;
  $('insight').textContent='Reset the view to restore all passing candidates.';
  return;
 }
 const xt=ticks(view.map(r=>r.x),small?4:6,xkey==='engines');
 const yt=ticks(view.map(r=>r.bpc),5,false);
 const sx=x=>pad.l+width*(x-xt.min)/(xt.max-xt.min);
 const sy=y=>pad.t+height*(1-(y-yt.min)/(yt.max-yt.min));
 let markup=`<title id="plot-title">Development BPC versus ${axisInfo.word}. Use arrow keys to move and Enter to select.</title>
 <text x="0" y="12" style="font-weight:650">Dev BPC</text>`;
 for(const n of yt.points){
  const y=sy(n);
  markup+=`<line class="grid" x1="${pad.l}" x2="${w-pad.r}" y1="${y}" y2="${y}"/>
    <text x="${pad.l-9}" y="${y+4}" text-anchor="end">${yt.fmt(n)}</text>`;
 }
 for(const n of xt.points){
  const x=sx(n);
  markup+=`<line class="grid" x1="${x}" x2="${x}" y1="${pad.t}" y2="${h-pad.b}"/>
   <text x="${x}" y="${h-pad.b+19}" text-anchor="middle">${xt.fmt(n)}</text>`;
 }
 markup+=`<text x="${w/2}" y="${h-4}" text-anchor="middle" style="font-weight:580">${axisInfo.title}</text>`;
 for(const r of view){r.px=sx(r.x);r.py=sy(r.bpc)}
 const path=frontier.map((r,i)=>i?`H${r.px}V${r.py}`:`M${r.px},${r.py}`).join(' ');
 markup+=`<path d="${path}" fill="none" stroke="#16927e" stroke-width="1.7" stroke-dasharray="5 4"/>`;
 const emphasis=r=>r.id===current?2:r.id===other?1:0;
 const plotted=[...view].sort((a,b)=>emphasis(a)-emphasis(b));
 const taken=[];
 for(const r of plotted){
  const x=r.px,y=r.py,kind=emphasis(r);
  const color=kind===2?'#056961':kind===1?'#3a5cb4':'#68878d';
  const mark=kind===1?'<path class="mark" d="M0 -9L9 0L0 9L-9 0Z" stroke="white" stroke-width="1.8"/>':
    `<circle class="mark" r="${kind?7.5:4.6}" stroke="white" stroke-width="${kind?1.7:1}" opacity="${kind?1:.86}"/>`;
  const tooltip=`${r.id}, ${f(r.bpc)} BPC, ${r.ramBanks} SRAM banks, ${r.romBanks} ROM banks, ${r.engines} engines, ${fmt(r.cycles)} cycles`;
  markup+=`<g transform="translate(${x} ${y})" role="button" class="dot" data-id="${r.id}" aria-label="${tooltip}" tabindex="${kind===2?0:-1}" aria-pressed="${kind===2}" fill="${color}">
    <circle r="10" fill="transparent"/>${kind?`<circle r="10" stroke="${color}" fill="none" opacity=".55"/>`:''}${mark}</g>`;
 }
 for(const r of plotted.slice().reverse().filter(emphasis)){
  const x=r.px,y=r.py, left=x>w*.56;
  const anchor=left?'end':'start',d=left?-1:1;
  const x2=x+13*d, labelWidth=r.id.length*7.4;
  const box=left?[x2-labelWidth,x2]:[x2,x2+labelWidth];
  const offsets=y>h-pad.b-40?[-14,-37,16,37,-60]:[-14,19,-36,39,-57,60];
  const dy=offsets.find(k=>{
   const pos=y+k;
   return pos>12 && pos<h-pad.b+8 && !taken.some(b=>Math.abs(b[2]-pos)<17&&box[1]>=b[0]&&box[0]<=b[1]);
  });
  if(dy===undefined)continue;
  taken.push([...box,y+dy]);
  const ink=emphasis(r)===2?'#056961':'#3a5cb4';
  markup+=`<path d="M${x} ${y+(dy<0?-11:11)} L${x2} ${y+dy}" stroke="${ink}" stroke-width="1" opacity=".7" pointer-events="none"/>
  <text class="leader" style="fill:${ink}" x="${x2}" y="${y+dy+3}" text-anchor="${anchor}">${r.id}</text>`;
 }
 plot.innerHTML=markup;
 function show(dot){
  const r=view.find(r=>r.id===dot.dataset.id);
  tip.innerHTML=`<strong>${r.id} · ${f(r.bpc)} BPC</strong>
   <div>${fmt(r.ram/1024,2)} KiB SRAM · ${fmt(r.rom/1024,2)} KiB ROM</div>
   <small>${r.engines} engines · ${fmt(r.cycles)} modeled cycles</small>`;
  tip.hidden=false;
  tip.style.left=`${Math.max(0,Math.min(w-tip.offsetWidth,r.px-tip.offsetWidth/2))}px`;
  tip.style.top=`${r.py>tip.offsetHeight+14?r.py-tip.offsetHeight-14:r.py+14}px`;
 }
 const points=[...plot.querySelectorAll('.dot')];
 for(const dot of points){
  const id=dot.dataset.id;
  dot.addEventListener('pointerenter',()=>show(dot));
  dot.addEventListener('focus',()=>show(dot));
  dot.addEventListener('blur',()=>tip.hidden=true);
  dot.addEventListener('pointerleave',()=>tip.hidden=true);
  dot.addEventListener('click',()=>setCurrent(id));
  dot.addEventListener('keydown',e=>{
   if(e.key==='Escape'){tip.hidden=true;return}
   if(e.key==='Enter'||e.key===' '){
    e.preventDefault(); setCurrent(id); plot.querySelector('[tabindex="0"]').focus({preventScroll:true});return;
   }
   if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key))return;
   e.preventDefault();
   const i=view.findIndex(r=>r.id===id);
   const next=view[(i+view.length+(['ArrowLeft','ArrowUp'].includes(e.key)?-1:1))%view.length];
   points.find(p=>p.dataset.id===next.id).focus({preventScroll:true});
  });
 }
 const idx=axisInfo.word;
 const best=view[0], extra=best.bpc===leader.bpc?'':` (${signed(best.bpc-leader.bpc,5)} vs. the global best)`;
 $('insight').innerHTML=`<b>${best.id}</b> has the lowest visible BPC at <b>${f(best.bpc)}</b>${extra}. For the ${frontier.length} ${frontier.length===1?'design':'designs'} on the frontier, neither BPC nor ${idx} can improve without a trade-off in the filtered set. Select a point for its schedule.`;
}
function update(){
 const a=view.find(r=>r.id===current),b=view.find(r=>r.id===other);
 drawDetails(a);drawPair(a,b);drawChart();drawTable();
}
$('headers').addEventListener('click',e=>{
 const button=e.target.closest('button[data-sort]');if(!button)return;
 const k=button.dataset.sort;
 direction=order===k?-direction:1;order=k;
 drawTable();
 $('headers').querySelector('[data-sort="'+k+'"]').focus({preventScroll:true});
});
$('rows').addEventListener('click',e=>{
 const t=e.target.closest('button');if(!t)return;
 if(t.dataset.select){
  const id=t.dataset.select;setCurrent(id);
  $('detail').scrollIntoView({block:'nearest'});
  $('pick').focus({preventScroll:true});
 }else if(t.dataset.other){
  setOther(t.dataset.other);$('compare').scrollIntoView({block:'nearest'});
  $('second').focus({preventScroll:true});
 }
});
$('branch').onchange=filtered;$('engines').onchange=filtered;$('only').onchange=filtered;$('near').onchange=filtered;
$('search').oninput=filtered;
$('first').onchange=e=>setCurrent(e.target.value);$('second').onchange=e=>setOther(e.target.value);
$('swap').onclick=()=>setCurrent(other);
for(const b of document.querySelectorAll('[data-axis]')){
 b.onclick=()=>{xkey=b.dataset.axis;filtered()};
}
$('reset').onclick=()=>{
 $('branch').value='';$('engines').value='-1';$('only').checked=false;$('near').checked=false;$('search').value='';
 current=initial;other=D.economy;order='bpc';direction=1;xkey='ram';filtered();
};
filtered();
let frame;
window.addEventListener('resize',()=>{cancelAnimationFrame(frame);frame=requestAnimationFrame(drawChart)});
</script>
</body>
</html>
'''


if __name__ == "__main__":
    main()
