"""Record comparable logic area and timing with checked buffer loads."""
from collections import Counter
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from rtl.variants.report import block, sha


def sinks(top):
    net = json.loads(Path(top+".tree.json").read_text())["modules"][top]
    clock, = net["ports"]["clk"]["bits"]
    loads = Counter()
    for cell in net["cells"].values():
        for pin, bits in cell["connections"].items():
            if cell["port_directions"][pin] == "input":
                loads.update(n for n in bits if isinstance(n,int) and n!=clock)
    maximum = max(loads.values())
    if maximum > 8:
        raise ValueError("excessive non-clock load count")
    return dict(inserted_buffers=sum(k.startswith("nf_buf_") for k in net["cells"]),
                max_internal_pin_loads_excluding_clock=maximum)


def main():
    lib = Path(os.environ["LIB"])
    area = {}
    for section in lib.read_text().split('    cell ("')[1:]:
        value = re.search(r'^        area : ([0-9.]+);', section, re.M)
        if value:
            area[section.split('"',1)[0]] = Decimal(value[1])
    passes = [Path(k+".log").read_text().splitlines()[0] for k in ("rtl","gates")]
    if not passes[0].startswith("PASS ") or passes[0]!=passes[1]:
        raise ValueError("RTL and gate replay must agree")
    tops = ("nf_mul32x18","nf_helper","nf_attention","nf_attention_post")
    receipt = dict(scope="Isolated cells with ideal clocks and no extracted routing",
                   corner=lib.stem, period_ns=25, rtl_and_gates=passes[0],
                   stimulus=json.loads(Path("stimulus.json").read_text()),
                   liberty_sha256=sha(lib), vectors_sha256=sha("vectors.txt"),
                   table_sha256=sha("table.hex"),
                   source_sha256={p:sha(HERE/p) for p in [
                       "helpers.sv","check_tb.sv","fanout.py","map.sh","timing.tcl",
                       "capture.py","vectors.py"]},
                   units={t:dict(**block(t,area),**sinks(t)) for t in tops})
    Path("evidence.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    main()
