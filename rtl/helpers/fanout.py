"""Insert real HD buffers for high fanout, including DFFE enables outside ABC."""
from collections import defaultdict
import json
from pathlib import Path
import sys


def buffer_netlist(net, top, limit=8):
    module = net["modules"][top]
    cells = module["cells"]
    sinks = defaultdict(list)
    clock, = module["ports"]["clk"]["bits"]
    # Each cell has scalar ports. Pin directions are supplied by read_liberty.
    nets = []
    for cell in cells.values():
        for pin, bits in cell["connections"].items():
            n, = bits
            if not isinstance(n, int):
                continue
            nets.append(n)
            if n != clock and cell["port_directions"][pin] == "input":
                sinks[n].append(bits)
    next_net = max(nets) + 1
    initial_count = len(cells)
    for source, loads in sorted(sinks.items()):
        while len(loads) > limit:
            parents = []
            for start in range(0, len(loads), limit):
                n = next_net
                next_net += 1
                parent = [source]
                parents.append(parent)
                cells[f"nf_buf_{n}"] = dict(
                    type="sky130_fd_sc_hd__buf_2", hide_name=0, parameters={}, attributes={},
                    port_directions=dict(A="input", X="output"), connections=dict(A=parent, X=[n]))
                for leaf in loads[start:start+limit]:
                    leaf[0] = n
            loads = parents
    return len(cells)-initial_count


if __name__ == "__main__":
    top = sys.argv[1]
    net = json.loads(Path(top+".raw.json").read_text())
    print("Inserted", buffer_netlist(net, top), "HD buffers in", top)
    Path(top+".tree.json").write_text(json.dumps(net))
