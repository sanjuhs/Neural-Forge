"""Check the MEM1 RTL against the streaming C++ implementation."""
import argparse
import json
from pathlib import Path
import re
import struct
import subprocess

from lab.rtl import vectors
from lab.rtl.report import require, sha
from lab.rtl.selected import select_story, trace


SRC = Path(__file__).resolve().parent
VARIANTS = ("writecount", "keycount")
ALLOWANCE = 18954


def deployment(folder):
    spec = json.loads((folder/"deployment.json").read_text())
    fixed = (folder/"fixed.bin").read_bytes()
    side = (folder/"side.bin").read_bytes()
    require(vectors.digest(fixed) == spec["rom_sha256"] and
            vectors.digest(side) == spec["side_sha256"], "Packed image SHA-256 mismatch")
    require(spec["kv"] in (4, 6, 8) and spec["variant"] in VARIANTS,
            "Expected writecount or keycount with KV4, KV6 or KV8")
    cfg = spec["config"]
    header = struct.unpack_from("<16H", fixed)
    fields = ("width", "heads", "ff", "depth", "context", "embed_bits",
              "attention_bits", "bits", "down_bits")
    require(header[0] == 0x3146 and header[14] == cfg["vocab"] == 2048
            and header[1:10] == tuple(cfg[key] for key in fields) and cfg["kv_dim"] == 16,
            "Decoder geometry disagrees with deployment or RTL")
    expected = (b"MEM1", VARIANTS.index(spec["variant"]), 2048, 352, cfg["context"], 32, 9)
    require(len(side) == 7184 and struct.unpack_from("<4s6H", side) == expected,
            "Wrong side format, mode or context")
    return spec, side


def ledger(tokens):
    """Recompute timing and transfer counts from the causal inputs."""
    history = overwrites = latency = longest = reads = writes = rom = 0
    for i, token in enumerate(tokens):
        require(0 <= token < 2048, "Illegal input token")
        if token and history == 352:
            overwrites += 1
        history = min(history+1, 352) if token else 0
        n = min(history, 350)
        # Header, current action, optional cold predecessor action.
        prefix = 5 + (i == 0 and token != 0)
        # Scratch clear, append and two priming slots, n transitions,
        # 1,280 streamed words and the final writeback.
        elapsed = 11*prefix + 384 + 6*bool(token) + 10*n + 1280*10 + 10
        latency += elapsed
        longest = max(longest, elapsed)
        reads += 3072 + history + bool(token) + 2*n
        writes += 1408 + bool(token) + 2*n
        rom += 1280 + prefix
    steps = len(tokens)
    return dict(inputs=steps, logits=2048*steps, clocks=latency, max=longest,
                spacing=10, wraps=overwrites), dict(rom_reads=rom, ram_reads=reads,
                ram_writes=writes, max_issue_interval=longest+1)


def compile_rtl(out):
    subprocess.run(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    SRC/"oracle.cpp", "-o", out/"oracle"], check=True)
    subprocess.run(["iverilog", "-g2012", "-Wall", "-s", "bench", "-o", out/"rtl",
                    SRC/"memory.sv", SRC/"bench.sv"], check=True)


def run(out, image, tokens, logits, tools):
    """Every frame holds one input ID and both vectors in testbench word order."""
    out.mkdir(exist_ok=True)
    raw = out/"image.bin"
    raw.write_bytes(image)
    words = struct.unpack("<1796I", image)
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
    sim = subprocess.run(["vvp", tools/"rtl", f"+n={len(tokens)}"], cwd=out,
                         stdout=subprocess.PIPE, text=True)
    (out/"rtl.log").write_text(sim.stdout)
    require(sim.returncode == 0, sim.stdout[-500:])
    lines = re.findall(r"^PASS (.+)$", sim.stdout, re.M)
    require(len(lines) == 1, "Missing unique PASS")
    actual = dict(word.split("=") for word in lines[0].split())
    expected, traffic = ledger(tokens)
    require(all(int(actual[k]) == val for k, val in expected.items()), "Timing ledger mismatch")
    require(traffic["max_issue_interval"] <= ALLOWANCE, "Branch exceeds clock allowance")
    return dict(**traffic, side_sha256=vectors.digest(image), inputs_sha256=vectors.digest(stream),
                answers_sha256=vectors.digest(answers), vectors_sha256=sha(frames),
                steps=expected["inputs"], compared_logits=expected["logits"],
                latency_sum=expected["clocks"], max_latency=expected["max"],
                min_rom_spacing=expected["spacing"], overwrites=expected["wraps"],
                code_mask=actual["codes"], count_mask=actual["counters"],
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
               "memory.sv", "bench.sv", "oracle.cpp", "../memory.hpp",
               "../../fixed/decoder.cpp", "../kv.hpp"]
    result = dict(
        scope="Standalone MEM1 RTL against the C++ oracle on one development story.",
        deployment=spec["name"], deployment_sha256=sha(args.deployment/"deployment.json"),
        source_sha256={s: sha(SRC/s) for s in sources},
        stages=["RTL"], allowance=ALLOWANCE,
        compared_logits_per_stage=replay["compared_logits"],
        latency_sum_per_stage=replay["latency_sum"], max_issue_interval=replay["max_issue_interval"],
        runs={spec["name"]: replay})
    (out/"evidence.json").write_text(json.dumps(result, indent=2)+"\n")
    print(f'{spec["name"]} matched {replay["compared_logits"]:,} Q9 logits across {len(logits)} '
          f'inputs on development story {index}. See {out/"evidence.json"}.')


if __name__ == "__main__":
    main()
