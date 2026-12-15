"""Build run pages from the released diversity study using only the standard library."""
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/diversity"

# A cache replay inherits the predictor under test. For a removal experiment
# the ledger says "plain", so the mechanism comes from the original model.
MODELS = {
    "plain": ("P1", "Attention only",
              "The model keeps the last part of the story in view to guess what comes next."),
    "counts": ("P4", "Token counts",
               "The model counts each word or word piece in the story and learns when to guess it again."),
    "latch8": ("P5", "Eight memory flags",
               "Every word piece can flip any of eight switches or leave them alone. The model reads the switches before its next guess."),
    "pair8": ("P5", "Paired memory flags",
              "The model checks how eight little switches line up with clues from the latest word piece. Then it updates the switches."),
    "slow8": ("P5", "Slow memory flags",
              "Six of eight flags have limits on how often tokens can change them. That gives older clues a chance to survive."),
    "slowpair8": ("P5", "Slow paired flags",
                  "The model compares the current token with eight stored flags. Training limits how often six flags change."),
    "bank128": ("P5", "128 memory flags",
                "A bank of 128 learned switches predicts the next token on its own. It starts empty at each story."),
    "slow128": ("P5", "96 slow flags",
                "The predictor uses 128 switches on its own. Training limits how often 96 of them can change."),
    "mixed128": ("P5", "32 slow flags",
                 "The predictor uses 128 switches on its own. Training reserves 32 for less frequent updates."),
    "agecopy": ("P5", "Suffix recall",
                "When a short phrase repeats, the model looks up what followed it earlier. Recent matches count more."),
    "agecount": ("P5", "Recent repeats",
                 "The model checks when each token last appeared and whether it occurred once, twice or more often."),
    "writecount": ("P5", "Learned writes",
                   "The model learns how much to count each occurrence. A cue like “named” could give the next token extra weight."),
    "keycount": ("P5", "Keyed recall",
                 "The model tags earlier events with short keys. A learned cue helps it decide which events matter now."),
    "recurrent": ("P6", "Five recurrent layers",
                  "All five layers store associations and correct them as the story unfolds. Each new story starts with empty memory."),
    "hybrid": ("P6", "Three recurrent layers",
               "Layers one, three and five update a memory of associations. The other two look directly at recent text."),
    "splice": ("P6", "One recurrent layer",
               "The middle layer updates a memory of associations. The other four look directly at recent text."),
    "cast": ("P7", "Character and object links",
             "Rules link characters to partners and objects. The network learns when those links help it guess the next token."),
    "dialog": ("P7", "Speaker and listener links",
               "The model tracks a likely speaker and the names mentioned in each quote. It learns when to reuse them."),
    "margin": ("P10", "Margin gate",
               "The model has a favorite guess. Before trusting a repeated phrase, it checks how far each other guess trails the favorite."),
    "clearance": ("P10", "Clearance gate",
                  "The model checks how far its top guess leads the others, especially its second choice, to decide when to trust a repeated phrase."),
}

# These trials have more informative controls than the original D82.
# Links to the actual source checkpoint are tracked separately.
CONTROLS = {
    "d4": "d4barek8w140", "d5": "d4barek8w140",
    "dj4": "dm1", "ej4": "em1",
    "ds0": "dm1", "ds2": "dm1", "ds4": "dm0", "ds6": "dm0", "fr0": "dm2", "fr1": "dm3",
    "es0": "em1", "es2": "em1", "es4": "em0", "es6": "em0", "gr0": "em2", "gr1": "em3",
    "az2": "d1", "az3": "d2", "dj6": "dj5", "dj7": "dj5", "ej6": "ej5", "ej7": "ej5",
    "fr4": "fr3", "gr4": "gr3", "dj1": "dj0", "ej1": "ej0", "fj5": "fj4",
    "dj3": "dj2", "ej3": "ej2", "cg1": "cg0", "cg2": "cg0", "ag0": "ag2", "ag1": "ag2",
    "fx1": "fx0", "gx0": "gx1", "fx0": "cg1",
    "fs3": "fs0", "fs4": "fs1", "fs5": "fs2", "gs3": "gs0", "gs4": "gs1", "gs5": "gs2",
    "fj6": "ds0", "gj0": "ds0", "gj6": "es0", "gj1": "es0",
}

SCALES = {
    "rows": "row and normalization gains",
    "recode4": "gains and 4-bit weight codes",
    "recode": "gains and both 2-bit and 4-bit weight codes",
    "sparse": "gains with at most one single-level code change per row",
    "swap": "gains with paired, opposite code changes that preserve each row sum",
}


def _read(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def _lines(name):
    with (DATA / name).open(encoding="utf-8") as file:
        yield from map(json.loads, file)


def _difference(score, reference, label):
    change = score - reference
    if abs(change) < 0.0000005:
        return f"level with {label} ({reference:.6f})"
    direction = "below" if change < 0 else "above"
    return f"{abs(change):.6f} {direction} {label} ({reference:.6f})"


def _cache(plan):
    return f"{plan.get('kv', 8)}-bit, {plan['context']} slots"


def _training_label(row, name, simple):
    """Name the varying treatment, with the cache separate from weight precision."""
    p = row["plan"]
    variant, scale = p["variant"], p.get("scale")
    slots = p["context"]
    window = f"{slots} slots"
    if p.get("solo") or variant in ("recurrent", "splice", "hybrid"):
        return f"{name} · {row['steps']:,} steps", simple
    if p.get("alpha"):
        return f"Teacher-guided suffix recall · {window}", simple + " A larger model helped teach this one."
    if p.get("freeze"):
        return f"{name} · {row['steps']:,} steps", simple + " The original network stayed fixed."
    if scale in ("sparse", "swap"):
        title = "Sparse weight edits" if scale == "sparse" else "Balanced weight swaps"
        return f"{title} · {window}", simple + " This run tested how much a few changes to the stored weights could help."
    if variant == "plain":
        if scale:
            label = {"rows": "Row gains", "recode4": "4-bit edits", "recode": "2-bit and 4-bit edits"}[scale]
            simple += " " + {
                "rows": "We let it turn a whole row of numbers up or down together.",
                "recode4": "We let it change some numbers one by one, while others could only change in groups.",
                "recode": "We let it change individual numbers in both the two-bit and four-bit parts of the model.",
            }[scale]
            return f"{label} · {window}", simple
        if not p.get("transfer"):
            return "Fresh attention model", simple + f" It learned from scratch for {row['steps']:,} updates."
        return f"Attention · {window} · {row['steps']:,} steps", simple
    if p.get("parent") or p.get("source"):
        simple += " This round continued from an earlier model."
    elif variant in ("agecopy", "agecount", "margin", "clearance"):
        simple += f" The network sees {slots} recent tokens directly and keeps a separate list of 384."
    elif variant in ("writecount", "keycount"):
        simple += " It stores the latest 352 tokens and their learned signals."
    elif variant in ("cast", "dialog"):
        simple += " It can keep 320 records at a time."
    elif variant == "counts":
        simple += " Each count stops at 255."
    if scale == "rows":
        suffix = "row gains"
    elif scale == "recode4":
        suffix = "4-bit edits"
    else:
        suffix = f"{row['steps']:,} steps"
    return f"{name} · {window} · {suffix}", simple


def _training(row, parent, family):
    p = row["plan"]
    if p.get("freeze"):
        method = f"The optimizer updated only the {p['variant']} module with D82 as the frozen backbone"
    elif p.get("solo"):
        method = "A 4-bit network read the 128 flags, current signs and signed previous flags"
    elif family == "P6":
        start = "compatible D82 weights" if parent else "random weights"
        method = f"Training began with {start} and used eight associative memory heads per recurrent layer"
    elif p.get("scale"):
        method = f"Starting from {parent}, the optimizer adjusted {SCALES[p['scale']]}"
        if p["variant"] != "plain":
            method += " alongside the memory readout"
    elif p.get("alpha"):
        method = f"A fresh student gave {p['alpha']:.0%} of its loss weight to an eight-layer teacher’s predictions"
    elif parent:
        method = f"Training adapted the low-bit network from {parent}"
        if p["variant"] != "plain":
            method += " together with its new memory"
    else:
        method = "Training started from random weights and gradually introduced low-bit rounding"
    steps = f"{row['steps']:,} updates on {p.get('crop', p['context'])}-token crops"
    if row["shortened"]:
        run = f"The time limit stopped training after {steps}, short of the planned {p['steps']:,} updates."
    else:
        run = f"Training ran for {steps}."
    if row["eligible"]:
        test = "The integer replay used the best simulated checkpoint and reset the model for each of 192 stories."
    elif family == "P6":
        test = "The 192-story simulation used low-bit weights with floating-point states and normalization."
    else:
        test = "The simulation used hardened weights and floating-point probabilities on 192 complete stories."
    return f"{method}. {run} {test}"


def _finding(row, rows, parent, score, facts):
    key = row["id"]
    if row["relation"] == "baseline":
        return f"The original decoder scored {score:.6f} BPC, the reference for this study’s 192 development stories."
    if row["plan"].get("solo"):
        replay = _read(f"bank/{key}/report.json")
        integer = replay["integer_bpc"]
        facts["Bank integer BPC"] = f"{integer:.6f}"
        reset = replay["reset_every_token_bpc"]
        return (f"The simulation scored {score:.6f} BPC and the standalone integer replay scored {integer:.6f}. "
                f"Clearing all flags before every input raised the replay score to {reset:.6f} BPC.")
    if not row["eligible"]:
        if not row["budget"]["memory_ok"]:
            overflow = row["budget"]["sram_bytes"] - 32768
            return (f"The simulation reached {score:.6f} BPC. This design exceeded the SRAM limit by "
                    f"{overflow:,} bytes and stayed outside the integer ranking.")
        # Compare recurrent designs to their other initialization, in simulation only.
        other = next(r for r in rows.values() if r["id"] != key and
                     r["plan"]["variant"] == row["plan"]["variant"])
        diff = _difference(score, other["best"]["bpc"], other["id"])
        return (f"The simulation scored {score:.6f} BPC, {diff}. "
                "The two runs used different starting weights, learning rates and update budgets.")
    reference = CONTROLS.get(key, parent or "D82")
    if not rows[reference]["eligible"]:
        reference = "D82"
    label = reference
    if key in CONTROLS:
        target = rows[reference]["plan"]["variant"]
        label = f"{reference} with {MODELS[target][1].lower()}"
        if key in ("dj6", "dj7", "ej6", "ej7"):
            label = f"continued row gains in {reference}"
    diff = _difference(score, rows[reference]["integer"]["bpc"], label)
    result = f"The integer decoder scored {score:.6f} BPC, {diff}."
    if row["relation"] == "ablation":
        result += " The increase measures how much this checkpoint relied on its memory."
    if row["relation"] == "cache":
        old = rows[parent]["budget"]["sram_banks"]
        new = row["budget"]["sram_banks"]
        if old != new:
            result += f" The modeled SRAM requirement moved from {old} banks to {new}."
    return result


def _ledger_record(line, row, rows, curves, finalists):
    key, plan, budget = row["id"], row["plan"], row["budget"]
    relation = row["relation"]
    parent = (row.get("derived", {}).get("parent") or plan.get("parent") or plan.get("source")
              or ("D82" if plan.get("transfer") else None))
    variant = rows[parent]["plan"]["variant"] if relation == "ablation" else plan["variant"]
    family, name, simple = MODELS[variant]
    score = row["integer"]["bpc"] if row["eligible"] else row["best"]["bpc"]
    facts = {
        "ROM": f"{budget['rom_bytes']:,} B",
        "SRAM": f"{budget['sram_bytes']:,} B · {budget['sram_banks']} banks",
        "Modeled clocks/token": f"{budget['cycles']:,}",
    }
    if not plan.get("solo") and family != "P6":
        facts["KV cache"] = _cache(plan)
    if relation == "baseline":
        title, kind = "Original attention decoder", "Control"
        simple = "The study first replayed the original model on the same stories as every new candidate."
        technical = ("Five attention layers used 4-bit projections, 2-bit feed-forward weights and a 144-slot cache. "
                     "The integer replay kept the original temperature and suffix-copy settings for all 40,676 targets.")
    elif relation == "ablation":
        title, kind = f"{name} removed · {plan['context']} slots", "Ablation"
        simple = f"This replay turned off the extra memory in {parent} to see how much the trained network depended on it."
        technical = (f"The decoder dropped the {variant} table and kept the trained matrices and cache unchanged. "
                     "The integer replay covered the same 192 development stories without retraining.")
    elif relation == "cache":
        title, kind = f"{name} · {_cache(plan)}", "Cache replay"
        previous = rows[parent]["plan"]
        simple += f" This replay changed the attention window from {previous['context']} to {plan['context']} tokens."
        old_kv, new_kv = previous.get("kv", 8), plan["kv"]
        precision = (f"kept {new_kv}-bit keys and values" if new_kv == old_kv else
                     f"changed the key and value precision from {old_kv} to {new_kv} bits")
        technical = (f"The replay reused the packed weights from {parent} and {precision}. "
                     "It rebuilt the rotary table")
        if variant != "counts":
            technical += " and adjusted the memory’s age threshold"
        technical += ". The integer decoder then scored 192 complete stories."
    else:
        best = row["best"]
        title, simple = _training_label(row, name, simple)
        kind = "Training"
        if plan.get("scale") in ("sparse", "swap"):
            family = "P1"
        technical = _training(row, parent, family)
        source = "averaged" if best["source"] == "avg" else "raw"
        facts["Training steps"] = f"{row['steps']:,}"
        facts["Best checkpoint"] = f"{best['step']:,} · {source}"
        facts["Seed"] = str(plan["seed"])
        side_lr = plan.get("side_lr", .003)
        if plan.get("freeze") or plan.get("solo"):
            facts["Peak learning rate"] = f"{side_lr:g}"
        elif family == "P6" or variant == "plain":
            facts["Peak learning rate"] = f"{plan['lr']:g}"
        else:
            facts["Network / memory LR"] = f"{plan['lr']:g} / {side_lr:g}"
    finding = _finding(row, rows, parent, score, facts)
    if key in finalists:
        role, test, confirm = finalists[key]
        facts["Test BPC · 2,000"] = f"{test:.6f}"
        facts["Confirm BPC · 1,000"] = f"{confirm:.6f}"
        if role != "control":
            title = f"{role.capitalize()} · {name.lower()}"
            if role == "primary":
                simple += " It earned the lowest eligible development score."
            else:
                simple += " It used two fewer SRAM banks than the primary model."
    record = dict(id=key, family=family, title=title, kind=kind, score=score,
                  metric="Integer dev BPC" if row["eligible"] else "Float dev BPC",
                  simple=simple, technical=technical, finding=finding, facts=facts,
                  memory=(budget["rom_bytes"], budget["sram_bytes"]),
                  source=f"results/diversity/ledger.jsonl#L{line}")
    if parent:
        record["parent"] = parent
    if key in curves:
        record["curve"] = curves[key]
    return record


EXPERTS = {
    "prior": ("P2", "Token frequencies",
              "The second predictor always uses the frequency of each token in the training text."),
    "mix128": ("P2", "128-token context mix",
               "Seven rules look for exact or partial matches in the last 128 tokens. Each rule gains weight when it predicts well."),
    "mix384": ("P2", "384-token context mix",
               "Seven rules look for exact or partial matches in the last 384 tokens. Each rule gains weight when it predicts well."),
    "ppm128": ("P3", "128-token partial matching",
               "The predictor searches the last 128 tokens for endings up to six tokens long. Shorter matches help when long ones are rare."),
    "ppm384": ("P3", "384-token partial matching",
               "The predictor searches the last 384 tokens for endings up to six tokens long. Shorter matches help when long ones are rare."),
    "entity": ("P7", "Name recall",
               "A set of rules tracks up to 16 recent names and predicts when they might reappear or how they might end."),
    "roles": ("P7", "Role rules",
              "Rules link characters to partners and possessions. A color or an owner can help the predictor recall a particular object."),
    "hdc128": ("P9", "128-bit fingerprints",
               "The predictor turns four recent tokens into a short pattern of bits. It looks for the four closest matches among 224 earlier patterns."),
    "hdc256": ("P9", "256-bit fingerprints",
               "The predictor turns four recent tokens into a longer pattern of bits. It looks for the four closest matches among 144 earlier patterns."),
    "phrase_tiny": ("P8", "Compact phrase table",
                    "A small dictionary stores 277 familiar endings and guesses which tokens usually follow them."),
    "phrase_full": ("P8", "Full phrase table",
                    "A dictionary stores 48,349 familiar endings up to eight tokens long and guesses what usually follows."),
    "phrase_class": ("P8", "Phrase templates",
                     "The dictionary keeps the last token exact and groups older tokens by the company they keep. This lets related phrases share predictions."),
}


def _pair(pair, line):
    base, expert = pair["base"], pair["expert"]
    family, label, simple = EXPERTS[expert]
    slots = {"D82": 144, "D82w108": 108}[base]
    dev, cost = pair["dev"], pair["cost"]
    score = dev["adaptive"]
    diff = _difference(score, dev["base"], "the network alone")
    if not cost["cycles_ok"]:
        screen = "The pair exceeded both the memory and clock limits."
    elif not cost["memory_ok"]:
        screen = "The pair exceeded the memory limit."
    else:
        screen = "The pair passed the modeled size and clock checks."
    record = dict(
        id=f"mix-{base}-{expert}", family=family, title=f"{label} · {slots} slots",
        kind="Expert pair", metric="Gated pair dev BPC", score=score,
        memory=(cost["rom_bytes"], cost["sram_bytes"]),
        simple=f"{simple} A gate combines this guess with a network that sees {slots} tokens.",
        technical=("The gate used the two predictors’ peak probabilities to select one of 64 mixing weights. "
                   "It learned those weights on 512 stories and ran in software on 192 development stories and 256 separate tuning stories. "
                   + screen),
        finding=(f"The gated pair scored {score:.6f} BPC, {diff}. "
                 f"The expert alone scored {dev['alone']:.6f} BPC."),
        facts={
            "Network": base,
            "Expert dev BPC": f"{dev['alone']:.6f}",
            "Fixed mix dev BPC": f"{dev['constant']:.6f}",
            "Gated tune BPC": f"{pair['tune']['adaptive']:.6f}",
            "Nonzero weights": f"{sum(w > 0 for w in pair['gate'])} of 64",
            "ROM": f"{cost['rom_bytes']:,} B",
            "SRAM": f"{cost['sram_bytes']:,} B",
            "Modeled clocks/token": f"{cost['cycles']:,}",
        },
        source=f"results/diversity/mix.json#L{line}",
    )
    if base == "D82":
        record["parent"] = base
    return record


def _pool():
    pool = _read("pool.json")["pool"]
    dev, tune = pool["scores"]["dev"], pool["scores"]["tune"]
    score = dev["constant"]
    return dict(
        id="pool-28", family="P10", title="28 predictors together", kind="Software ensemble",
        metric="Fixed mix dev BPC", score=score,
        simple=("The study combined 28 predictors to see whether their different mistakes could cancel out. "
                "The full collection requires far more storage than the chip allows."),
        technical=("The software fitted one weight per predictor on 512 stories and mixed probabilities in floating point. "
                   "An adaptive comparison updated weights after each observed token and reset them at the next story. "
                   "Both versions ran on 192 development and 256 tuning stories."),
        finding=(f"Fixed weights scored {score:.6f} BPC, {_difference(score, dev['adaptive'], 'the adaptive mixture')}. "
                 f"The hindsight score of {dev['oracle']:.6f} uses the answer to choose an expert and cannot predict or compress new text."),
        facts={
            "Predictors": str(len(pool["weights"])),
            "Fixed tune BPC": f"{tune['constant']:.6f}",
            "Adaptive dev BPC": f"{dev['adaptive']:.6f}",
            "Adaptive tune BPC": f"{tune['adaptive']:.6f}",
            "Hardware eligibility": "Exceeds ROM limit",
        },
        source="results/diversity/pool.json#L3",
    )


def records():
    """Return the 203 development trials, 24 fitted pairs and 28-predictor comparison."""
    rows = {r["id"]: r for r in _lines("ledger.jsonl")}
    curves = defaultdict(list)
    for point in _lines("curves.jsonl"):
        # Training loss is in nats per token. Only evaluations supply dev BPC.
        # Mirror lab/train.py by considering raw and averaged checkpoints.
        if "raw" in point:
            bpc = min(point["raw"], point.get("avg", point["raw"]))
            curves[point["id"]].append([point["step"], bpc])

    effects = [_read(f"{split}_effects.json") for split in ("test", "confirm")]
    finalists = {}
    for role, choice in _read("freeze.json")["choices"].items():
        model, field = ("primary", "before_bpc") if role == "control" else (role, "after_bpc")
        finalists[choice["name"]] = (role, *(item[model][field] for item in effects))

    result = [_ledger_record(n, row, rows, curves, finalists)
              for n, row in enumerate(rows.values(), start=1)]
    mix = (DATA / "mix.json").read_text(encoding="utf-8")
    starts = [n for n, line in enumerate(mix.splitlines(), start=1) if line.startswith('      "base":')]
    pairs = json.loads(mix)["pairs"]
    assert len(pairs) == len(starts)
    result.extend(_pair(pair, line) for pair, line in zip(pairs, starts))
    result.append(_pool())
    return result
