"""Check the GAT1 RTL against the streaming C++ implementation."""
import argparse
from bisect import bisect_left
import json
from pathlib import Path
import re
import struct
import subprocess

from lab.rtl import vectors
from lab.rtl.report import require, sha
from lab.rtl.selected import select_story, trace


SRC = Path(__file__).resolve().parent
VARIANTS = ("margin", "clearance")
ALLOWANCE = {"margin": 21504, "clearance": 20864}
LENGTH = {"margin": 6160, "clearance": 6672}
EDGES = (0, 256, 512, 1024, 1792, 2816, 4096)


def deployment(folder):
    spec = json.loads((folder/"deployment.json").read_text())
    fixed = (folder/"fixed.bin").read_bytes()
    side = (folder/"side.bin").read_bytes()
    require(vectors.digest(fixed) == spec["rom_sha256"] and
            vectors.digest(side) == spec["side_sha256"], "Packed image SHA-256 mismatch")
    require(spec["kv"] in (4, 6, 8) and spec["variant"] in VARIANTS,
            "Expected margin or clearance with KV4, KV6 or KV8")
    cfg = spec["config"]
    header = struct.unpack_from("<16H", fixed)
    fields = ("width", "heads", "ff", "depth", "context", "embed_bits",
              "attention_bits", "bits", "down_bits")
    require(header[0] == 0x3146 and header[14] == cfg["vocab"] == 2048
            and header[1:10] == tuple(cfg[key] for key in fields) and cfg["kv_dim"] == 16,
            "Decoder geometry disagrees with deployment or RTL")
    expected = (b"GAT1", VARIANTS.index(spec["variant"]), 2048, 384, cfg["context"], 32, 9)
    require(len(side) == LENGTH[spec["variant"]] and struct.unpack_from("<4s6H", side) == expected,
            "Wrong side format, mode or context")
    return spec, side


def ledger(tokens, variant):
    """Recompute timing and transfer counts independently of the controller."""
    history = overwrites = latency = longest = reads = writes = 0
    row_count = 6 if variant == "clearance" else 8
    payload = 1280+32*row_count
    for token in tokens:
        require(0 <= token < 2048, "Illegal input token")
        if token and history == 384:
            overwrites += 1
        history = min(history+1, 384) if token else 0
        n = min(history, 382)
        # Header, state clear, append and scan, raw peak pass, table
        # and coefficient stream, launch and final writeback.
        elapsed = 44+256 + 6*bool(token) + 6*n + 1027 + payload*10 + 10
        latency += elapsed
        longest = max(longest, elapsed)
        reads += 3072 + history + bool(token) + n
        writes += 1280 + bool(token) + n
    steps = len(tokens)
    return dict(inputs=steps, logits=2048*steps, clocks=latency, max=longest,
                spacing=10, wraps=overwrites), dict(rom_reads=steps*(4+payload),
                ram_reads=reads, ram_writes=writes, max_issue_interval=longest+1)


def confidence(logits, variant):
    ties = high = visited = 0
    for raw in logits:
        values = struct.unpack("<2048h", raw)
        top = sorted(values, reverse=True)[:2]
        ties += top[0] == top[1]
        high += variant == "clearance" and top[0]-top[1] >= 512
        for x in values:
            visited |= 1 << bisect_left(EDGES, top[0]-x)
    return ties, high, visited


def compile_rtl(out):
    subprocess.run(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    SRC/"oracle.cpp", "-o", out/"oracle"], check=True)
    subprocess.run(["iverilog", "-g2012", "-Wall", "-s", "bench", "-o", out/"rtl",
                    SRC/"gate.sv", SRC/"bench.sv"], check=True)


def run(out, image, tokens, logits, tools):
    """Every frame holds one input ID and both vectors in testbench word order."""
    out.mkdir(exist_ok=True)
    raw = out/"image.bin"
    raw.write_bytes(image)
    variant = VARIANTS[image[4]]
    require(len(image) == LENGTH[variant], "Unexpected GAT1 ROM length")
    words = struct.unpack(f"<{len(image)//4}I", image)
    (out/"rom.hex").write_text("".join(f"{w:08x}\n" for w in words))
    stream = b"".join(struct.pack("<H", token)+x for token, x in zip(tokens, logits, strict=True))
    answers = subprocess.check_output([tools/"oracle", raw], input=stream)
    require(len(answers) == 4096*len(tokens), "Missing oracle outputs")
    frames = out/"vectors.dat"
    with frames.open("wb") as dest:
        for i, (token, x) in enumerate(zip(tokens, logits, strict=True)):
            dest.write(struct.pack(">I", token))
            dest.write(vectors.TB_BLOCK.pack(*vectors.BLOCK.unpack(x)))
            dest.write(vectors.TB_BLOCK.pack(*vectors.BLOCK.unpack_from(answers, i*4096)))
    sim = subprocess.run(["vvp", tools/"rtl", f"+n={len(tokens)}", f"+words={len(words)}"], cwd=out,
                         stdout=subprocess.PIPE, text=True)
    (out/"rtl.log").write_text(sim.stdout)
    require(sim.returncode == 0, sim.stdout[-500:])
    lines = re.findall(r"^PASS (.+)$", sim.stdout, re.M)
    require(len(lines) == 1, "Missing unique PASS")
    actual = dict(word.split("=") for word in lines[0].split())
    expected, traffic = ledger(tokens, variant)
    ties, high, visited = confidence(logits, variant)
    expected.update(ties=ties, highbank=high)
    require(int(actual["bins"], 16) == visited, "Deficit bin coverage mismatch")
    require(all(int(actual[k]) == val for k, val in expected.items()), "Timing ledger mismatch")
    require(traffic["max_issue_interval"] <= ALLOWANCE[variant], "Branch exceeds clock allowance")
    return dict(**traffic, side_sha256=vectors.digest(image), inputs_sha256=vectors.digest(stream),
                answers_sha256=vectors.digest(answers), vectors_sha256=sha(frames),
                steps=expected["inputs"], compared_logits=expected["logits"],
                latency_sum=expected["clocks"], max_latency=expected["max"],
                min_rom_spacing=expected["spacing"], overwrites=expected["wraps"],
                code_mask=actual["codes"], bin_mask=actual["bins"],
                tied_peaks=ties, high_bank_selections=high,
                outputs_at_high_limit=int(actual["high"]), outputs_at_low_limit=int(actual["low"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployment", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dev", type=Path, required=True, help="Development JSONL with ids")
    parser.add_argument("--story", type=int, help="Zero-based development record index")
    args = parser.parse_args()
    spec, side = deployment(args.deployment)
    data = args.dev.read_bytes()
    index, ids = select_story(data, args.story)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Choose a new or empty output directory")
    compile_rtl(out)
    logits = trace(args.deployment, out, spec, ids)
    replay = run(out, side, ids[:-1], logits, out)
    replay.update(source="dev", story=index, dev_sha256=vectors.digest(data),
                  variant=spec["variant"], kv=spec["kv"], context=spec["config"]["context"],
                  backbone_sha256=spec["rom_sha256"])
    sources = ["selected.py", "../rtl/selected.py", "../rtl/report.py", "../rtl/vectors.py",
               "gate.sv", "bench.sv", "oracle.cpp", "../gate.hpp",
               "../../fixed/decoder.cpp", "../kv.hpp"]
    result = dict(
        scope="Standalone GAT1 RTL against the C++ oracle on one development story.",
        deployment=spec["name"], deployment_sha256=sha(args.deployment/"deployment.json"),
        source_sha256={s: sha(SRC/s) for s in sources},
        stages=["RTL"], allowance=ALLOWANCE[spec["variant"]],
        compared_logits_per_stage=replay["compared_logits"],
        latency_sum_per_stage=replay["latency_sum"], max_issue_interval=replay["max_issue_interval"],
        runs={spec["name"]: replay})
    (out/"evidence.json").write_text(json.dumps(result, indent=2)+"\n")
    print(f'{spec["name"]} matched {replay["compared_logits"]:,} Q9 logits across {len(logits)} '
          f'inputs on development story {index}. See {out/"evidence.json"}.')


if __name__ == "__main__":
    main()
