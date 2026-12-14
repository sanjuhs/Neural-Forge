"""Replay one FastState deployment against a development story at RTL."""
import argparse
import json
from pathlib import Path
import struct
import subprocess

from . import report, vectors


SRC = Path(__file__).resolve().parent
VARIANTS = ("agecopy", "agecount")


def deployment(folder):
    spec = json.loads((folder/"deployment.json").read_text())
    fixed = (folder/"fixed.bin").read_bytes()
    side = (folder/"side.bin").read_bytes()
    if vectors.digest(fixed) != spec["rom_sha256"] or vectors.digest(side) != spec["side_sha256"]:
        raise ValueError("Packed image SHA-256 differs from deployment.json")
    if spec["kv"] not in (4, 6, 8) or spec["variant"] not in VARIANTS:
        raise ValueError("Expected agecopy or agecount with KV4, KV6 or KV8")
    cfg = spec["config"]
    header = struct.unpack_from("<16H", fixed)
    fields = ("width", "heads", "ff", "depth", "context", "embed_bits",
              "attention_bits", "bits", "down_bits")
    if (header[0] != 0x3146 or header[14] != 2048 or cfg["vocab"] != 2048
            or header[1:10] != tuple(cfg[key] for key in fields) or cfg["kv_dim"] != 16):
        raise ValueError("Decoder geometry disagrees with deployment.json or RTL")
    expected = (b"FST1", VARIANTS.index(spec["variant"]), 2048, 384, cfg["context"], 32, 9)
    if len(side) != 5136 or struct.unpack_from("<4s6H", side) != expected:
        raise ValueError("Wrong side format, mode or context")
    return spec, side


def select_story(data, selected):
    """Prefer the first ring overwrite. Shorter corpora still get a replay."""
    best = None
    for index, line in enumerate(data.splitlines()):
        if selected is not None and selected != index:
            continue
        ids = json.loads(line)["ids"]
        if (len(ids) < 2 or ids[0] != 0 or
                any(type(i) is not int or i <= 0 or i >= 2048 for i in ids[1:])):
            raise ValueError(f"Invalid development token sequence at row {index}")
        # Final ID is a target only. BOS does not enter the ring.
        if selected is not None or len(ids)-2 > 384:
            return index, ids
        if best is None or len(ids) > len(best[1]):
            best = index, ids
    if best is None:
        raise ValueError("Requested development story is absent")
    return best


def trace(folder, output, spec, ids):
    bits = spec["kv"]
    flags = [] if bits == 8 else [f"-DNF_KV{bits}"]
    subprocess.run(["g++", "-std=c++20", "-O3", *flags, SRC/"../../fixed/decoder.cpp",
                    "-o", output/"decoder"], check=True)
    src, masses, raw = (output/name for name in ("tokens.bin", "masses.bin", "trace.bin"))
    src.write_bytes(struct.pack(f"<I{len(ids)}H", len(ids), *ids))
    subprocess.run([output/"decoder", folder/"fixed.bin", src, masses, raw],
                   check=True, stdout=subprocess.PIPE)
    data = raw.read_bytes()
    # Each layer records 16 packed K entries, 16 V entries and two uint16 peaks.
    stride = (4*bits + 4)*spec["config"]["depth"] + 4096
    if len(data) != (len(ids)-1)*stride:
        raise ValueError(f"Unexpected KV{bits} decoder trace length")
    return [data[end-4096:end] for end in range(stride, len(data)+1, stride)]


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
    logits = trace(args.deployment, out, spec, ids)
    subprocess.run(["g++", "-std=c++20", "-O2", SRC/"oracle.cpp", "-o", out/"oracle"], check=True)
    vectors.emit(out/"oracle", out, side, ids[:-1], logits, dict(
        source="dev", story=index, dev_sha256=vectors.digest(data), variant=spec["variant"],
        kv=spec["kv"], context=spec["config"]["context"], backbone_sha256=spec["rom_sha256"]))
    subprocess.run(["iverilog", "-g2012", "-Wall", "-s", "bench", "-o", out/"rtl",
                    SRC/"faststate.sv", SRC/"bench.sv"], check=True)
    with (out/"rtl.log").open("w") as log:
        subprocess.run(["vvp", out/"rtl", f"+n={len(logits)}"], cwd=out, stdout=log, check=True)
    run = report.check_case(out, mapped=False, require_wrap=False)
    if run["rom_sha256"] != spec["side_sha256"]:
        raise ValueError("Tested side image mismatch")
    sources = ["selected.py", "report.py", "vectors.py", "faststate.sv", "bench.sv", "oracle.cpp",
               "../faststate.hpp", "../../fixed/decoder.cpp", "../kv.hpp"]
    result = dict(
        scope="Standalone FastState RTL against the C++ oracle on one development story.",
        deployment=spec["name"], deployment_sha256=report.sha(args.deployment/"deployment.json"),
        source_sha256={s: report.sha(SRC/s) for s in sources},
        stages=["RTL"], allowance=report.ALLOWANCE,
        compared_logits_per_stage=run["compared_logits"], latency_sum_per_stage=run["latency_sum"],
        max_issue_interval=run["max_issue_interval"], runs={spec["name"]: run})
    (out/"evidence.json").write_text(json.dumps(result, indent=2)+"\n")
    print(f'{spec["name"]} matched {run["compared_logits"]:,} Q9 logits across {len(logits)} inputs '
          f'on development story {index}. See {out/"evidence.json"}.')


if __name__ == "__main__":
    main()
