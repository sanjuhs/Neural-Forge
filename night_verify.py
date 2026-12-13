"""Recheck a published pair from saved evidence, without downloading data or running inference."""
import json
import math
from pathlib import Path
import torch

from fixed.banks import build
from fixed.study import prepare
from night_data import digest
from night_effect import paired, by_window
from night_final import summarize
from night_freeze import choose
from night_model import Student, pack
from night_report import ROOT, campaign, require


def read(path):
    return json.loads(path.read_text())


def match(actual, expected, where):
    """Check the named fields, tolerating only round-off in recomputed summaries."""
    if isinstance(expected, dict):
        for key, val in expected.items():
            match(actual[key], val, f"{where}.{key}")
    elif isinstance(expected, list):
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            match(a, b, f"{where}[{i}]")
    elif isinstance(expected, float):
        require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12), where)
    else:
        require(actual == expected and type(actual) is type(expected), where)


def verify(root=ROOT):
    root = Path(root)
    lock = read(root / "freeze.json")
    ledger = [json.loads(row) for row in (root / "ledger.jsonl").read_text().splitlines()]
    match(lock, choose(ledger), "decision")
    splits = ("canonical", "fresh")
    campaign(root, winner=lock["primary"]["id"],
             **{k:root / "primary" / (k+".json") for k in splits})
    rows = {}
    for label in ("primary", "economy"):
        decision = lock[label]
        trial = root / label
        data = root / f"v{decision['vocab']}"
        for path, key in [(trial/"model.bin", "image_sha256"), (trial/"fixed.bin", "fixed_sha256"),
                          (trial/"paged.json", "selection_sha256"), (data/"decoder.bin", "decoder_sha256")]:
            require(digest(path) == decision[key], f"{path} hash mismatch")
        cfg, rom, policy, meta, cost = prepare(trial, data, trial/"paged.json", trial/"fixed.bin")
        require(digest(data/"tokenizer.json") == meta["sha256"]["tokenizer.json"], "Tokenizer hash")
        if label == "primary":
            model = Student(cfg)
            model.load_state_dict(torch.load(trial/"weights.pt", map_location="cpu", weights_only=True))
            require(pack(model) == (trial/"model.bin").read_bytes(), "Checkpoint packing")
        banks, _ = build(rom, hex_words=True, engines=decision["engines"])
        require(banks == read(trial/"banks.json"), f"{label} bank replay")
        trace = read(trial/"image_check.json")
        rows_expected = sum(r for _, r, _, _ in cfg.matrices())
        require(trace["all_rows"] and trace["rows"] == rows_expected
                and trace["result"].startswith("PASS ")
                and trace["trace"]["prefix_parity"]["passed"]
                and trace["trace"]["fixed_sha256"] == decision["fixed_sha256"]
                and trace["trace"]["input_position"] == cfg.context, f"{label} projection trace")
        for split in ("dev", *splits):
            path = trial / ("fixed_dev.json" if split == "dev" else split + ".json")
            report = read(path)
            match(report, dict(split=split, split_sha256=meta["sha256"][split+".jsonl"],
                               fixed_sha256=decision["fixed_sha256"],
                               decision=dict(cost=cost, policy=policy["policy"])), path.name)
            match(report, summarize(report["per_story"]), path.name)
            if split == "dev":
                match(report["scores"]["selected"]["bpc"], decision["dev_bpc"], "development BPC")
            rows[label, split] = report
            print(decision["id"], split, f"{report['scores']['selected']['bpc']:.8f} BPC")
    for split in splits:
        left, right = rows["primary",split], rows["economy",split]
        match(read(root / (split+"_pair.json")), dict(paired(left, right),
              length_groups=by_window(left, right)), split)
    print("Verified ranking, images, checkpoint, bank layouts, trace metadata and loss summaries.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    verify()
