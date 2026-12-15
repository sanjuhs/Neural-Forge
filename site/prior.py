"""Build the two early experiment archives from their original JSONL ledgers."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PILOT = "results/cpu-pilot/trials.jsonl"
SEARCH = "results/overnight/ledger.jsonl"


def _ledger(path):
    return [json.loads(line) for line in (ROOT / path).read_text(encoding="utf-8").splitlines()]


def _memory(cost):
    banks = cost['sram_banks']
    return {
        "Packed ROM": f"{cost['rom_bytes']:,} bytes",
        "Estimated SRAM": f"{cost['sram_bytes']:,} bytes · {banks} {'bank' if banks == 1 else 'banks'}",
    }


def _difference(score, other):
    direction = "lower" if score < other else "higher"
    return f"{abs(score - other):.6f} BPC {direction}"


# Each child changes just one design choice. All six train from scratch.
_BYTE_TRIALS = {
    "trial-000": (
        "Three choices per weight",
        "This first model could add a signal, subtract it or ignore it. Four layers looked back one, two, four and eight steps to guess the next byte.",
        "Its 41,024-byte weight image was the smallest of the six.",
    ),
    "trial-001": (
        "Finer control over each signal",
        "We let the same four layers choose how strongly to add or subtract a signal. The model kept the same amount of history.",
        "The extra precision cost 8,192 bytes of ROM and left working memory unchanged.",
    ),
    "trial-002": (
        "A fifth layer with a longer delay",
        "We added a fifth layer that could reach back 16 steps. That gave the model access to an older clue every time it guessed a byte.",
        "The fifth layer added 1,024 bytes to the delay buffers.",
    ),
    "trial-003": (
        "Twice as many signals per layer",
        "Each layer could now carry 128 numbers about the text, up from 64. The layers still had only three choices for how to use each number.",
        "The wider model still fit one estimated SRAM bank.",
    ),
    "trial-004": (
        "The widest byte model",
        "We doubled the width again. Each layer could keep 256 numbers about a byte and combine them with clues from earlier in the story.",
        "It led all six trials and was the only one to need two SRAM banks.",
    ),
    "trial-005": (
        "A one-step delay at every layer",
        "We kept five layers and shortened every delay to one step. Older clues could still travel up the stack, one layer at a time.",
        "The shorter delays saved 1,664 bytes of SRAM at exactly the same ROM size.",
    ),
}


def _pilot(rows):
    scores = {r["id"]: r["bpc"] for r in rows}
    for line, r in enumerate(rows, 1):
        name, d = r["id"], r["design"]
        title, simple, takeaway = _BYTE_TRIALS[name]
        delays = [2**i if d["dilated"] else 1 for i in range(d["depth"])]
        mixer = "ternary" if d["bits"] == 2 else "signed four-bit"
        control = r["parent"] or ("trial-001" if name == "trial-000" else "trial-000")
        technical = (
            f"The {d['depth']}-layer network used {d['width']} channels, {mixer} mixer weights "
            "and eight-bit activations. Each trial trained from scratch for 400 CPU updates "
            "and predicted every byte in 192 development stories with a fresh history per story."
        )
        if name == "trial-004":
            technical += " An integer replay matched all 239,104 logits on the first story."
        yield {
            "id": name, "family": "A1", "title": title,
            "kind": "Training" if r["parent"] else "Control",
            "score": r["bpc"], "metric": "Byte model dev BPC",
            "simple": simple, "technical": technical,
            "finding": (
                f"It scored {r['bpc']:.6f} BPC, {_difference(r['bpc'], scores[control])} "
                f"than {control}. {takeaway}"
            ),
            "facts": {
                "Layers × width": f"{d['depth']} × {d['width']}",
                "Mixer": mixer.capitalize(),
                "Delays in steps": ", ".join(map(str, delays)),
                "Training bytes": f"{r['train_bytes']:,}",
                "Dev bits per byte": f"{r['bpb']:.6f}",
                **_memory(r),
            },
            "source": f"{PILOT}#L{line}",
            "memory": (r["rom_bytes"], r["sram_bytes"]),
            **({"parent": r["parent"]} if r["parent"] else {}),
        }


# What each independent training run was built to test. Derivative exports
# reuse these labels, while their descriptions and evidence come from the ledger.
_TRIALS = {
    "A0": ("Five layers with two-bit weights", "We packed each main weight into two bits so five layers could work with 1,024 intermediate signals apiece."),
    "A1": ("Six layers with 16 heads", "We gave each layer 16 ways to search the same short memory. Two bits per weight left room for six layers."),
    "A2": ("Six layers on the full corpus", "We trained a six-layer reader on the full collection of stories. Each layer could search 120 recent tokens in 12 different ways."),
    "A30": ("Two-bit expansion in five layers", "The network expands each token into 800 signals. We spent twice as many bits per weight when combining those signals again."),
    "A31": ("Five wide layers with compact weights", "We kept more detail when searching the story and used smaller numbers to process the clues. That made room for 928 intermediate signals per layer."),
    "A32": ("Two-bit expansion in six layers", "We squeezed six layers into the design by using 192 numbers per token. Each layer could expand those numbers to 800 and combine them again."),
    "A33": ("Six layers with 960 inner channels", "We used two bits per weight in both halves of the processing step. A layer could then expand 192 numbers to 960 before shrinking them back down."),
    "A40": ("A 4,096-piece vocabulary", "We gave the model 4,096 text pieces to choose from. To make room for the bigger dictionary, each of the six layers used just 480 intermediate signals."),
    "A41": ("Five layers and a large dictionary", "We paired a 4,096-piece dictionary with five layers. Each layer got 12 ways to search a memory of 144 tokens."),
    "A42": ("Cheaper expansion with a large dictionary", "We kept a large dictionary and used smaller weights when expanding each token. That let each layer work with 640 intermediate signals."),
    "A43": ("A two-bit dictionary", "Each number in the dictionary could take only four values. The model used that same dictionary both to read a piece of text and to guess the next one."),
    "A60": ("Wider layers for 4,096 pieces", "We widened each token to 224 numbers and kept the big dictionary. A shorter memory and a smaller middle step helped it fit."),
    "A61": ("More channels for 4,096 pieces", "We kept the big dictionary and used two bits per weight in the middle of each layer. That left room for 960 intermediate signals."),
    "A62": ("A seventh layer for 4,096 pieces", "We added one more layer to the large-dictionary model. Each layer could look at just 88 recent tokens."),
    "B0": ("Four layers with four-bit weights", "We gave each weight four bits and used four layers. Eight searches in each layer shared a memory of 128 tokens."),
    "B1": ("Sixteen heads over 160 tokens", "We doubled the number of ways each layer could search the story. The 16 searches all read the same 160-token memory."),
    "B2": ("A 176-token memory", "We trained a four-layer reader on the full collection. Its 16 searches per layer shared space for 176 recent tokens."),
    "B30": ("Six four-bit layers", "We tried a narrow model with six layers. Each layer searched 120 recent tokens and processed the clues using four bits per weight."),
    "B31": ("Five four-bit layers", "We tried five layers with 224 numbers per token. Each layer combined 12 views of the most recent 144 tokens."),
    "B32": ("Five wider four-bit layers", "This version held 256 numbers per token and expanded them to 448 inside each layer. It kept space for 128 recent tokens."),
    "B33": ("Six layers with eight heads", "We limited each layer to eight ways of searching the same text. That left room for six layers with 224 numbers per token."),
    "B60": ("A teacher from the first update", "From the first lesson, the small network saw the real next word piece and a larger model’s guesses. We gave both sources equal weight."),
    "B70": ("A teacher for five mixed-precision layers", "A large model helped a smaller one learn from the start of each training run. The student studied one story at a time and used especially compact weights inside each layer."),
    "C0": ("A narrow six-layer reader", "The model kept just 192 numbers per token. It used six layers to search the same 128-token span in different ways."),
    "C1": ("Six layers with two-bit weights", "Small weights let this narrow model expand each token to 1,024 signals and search 120 recent tokens in 16 ways per layer."),
    "C2": ("A narrow reader on the full corpus", "We gave the narrow six-layer design a longer course of training on the full story collection. Its memory still held 128 tokens."),
    "C30": ("Eight narrow layers", "We used only 160 numbers per token to make room for eight layers. Each layer saw a window of 96 tokens."),
    "C31": ("Seven layers with 12 heads", "We tried seven narrow layers with 12 ways of searching the story in each one. The model stored 96 recent tokens per layer."),
    "C32": ("A 544-channel middle step", "This six-layer network expanded 192 numbers into 544 at each step. We checked how much space and prediction quality that bought."),
    "C33": ("A 448-channel middle step", "We trimmed the middle of each layer to 448 signals and kept the 128-token memory. This tested how much the model needed the extra signals."),
    "C60": ("Six layers with 1,184 inner channels", "We spent most of each layer’s capacity on processing clues. Two bits per weight let 192 numbers expand into 1,184."),
    "C61": ("Six layers with 928 inner channels", "We gave each token 224 numbers and let each layer expand them to 928. We kept all training examples inside one story."),
    "C62": ("Six layers with 704 inner channels", "We gave each token 256 numbers to carry between layers. Each layer could look up 112 recent tokens and expand the clues to 704 signals."),
    "C63": ("Seven layers with two-bit expansion", "We used seven layers with room for 96 tokens each. The model spent twice as many bits per weight on shrinking the signals as on expanding them."),
    "C64": ("Five layers trained within stories", "This five-layer reader learned from one story at a time. We kept a 144-token memory and used four bits for every matrix weight."),
    "D0": ("A long window with eight heads", "We squeezed the clues for each token into shorter lists of numbers. That let eight searches per layer share a memory of 256 tokens."),
    "D1": ("A long window with 16 heads", "We kept the compact memory for 256 tokens and gave each layer 16 ways to search it. Each clue used only eight numbers for its key and eight for its value."),
    "D2": ("Long context on the full corpus", "We trained the four-layer reader with a 256-token memory on the full story collection. Each layer could search that memory 16 ways."),
    "D30": ("Four layers of fading memory", "Each layer kept a running summary of the story. Some parts of that summary faded quickly and others lingered for many words."),
    "D31": ("Two summaries and two searches", "Two layers kept fading summaries. The other two could look back at individual clues from the last 128 tokens."),
    "D32": ("Six layers of fading memory", "Six layers kept running summaries that faded at different speeds. Using two bits per main weight kept the model small."),
    "D33": ("Three summaries and three searches", "We alternated layers that kept fading summaries with layers that could search the last 128 tokens. The six layers shared the job evenly."),
    "D40": ("Six layers with a small dictionary", "A 1,024-piece dictionary took up less room for text entries. We tried spending that space on 736 intermediate signals in each of six layers."),
    "D41": ("Five layers with a small dictionary", "The model chose from 1,024 text pieces. Each of its five layers had room to look back across 144 tokens."),
    "D42": ("Four layers with a small dictionary", "We paired 1,024 text pieces with four wide layers. Each layer could search 176 recent tokens in 16 ways."),
    "D43": ("Two-bit expansion for 1,024 pieces", "We combined a small dictionary with compact weights. Each layer could expand 192 numbers into 928 before combining them again."),
    "D60": ("Four layers trained within stories", "We used a 176-token memory and four-bit weights throughout. Each training example came from a single story so the model could learn where stories begin."),
    "D61": ("Four layers with 1,152 inner channels", "We packed each processing weight into two bits to fit 1,152 intermediate signals in each layer. The model could still search 160 recent tokens."),
    "D62": ("Four layers with 288 channels", "We widened the path between layers to 288 numbers per token. The model kept four layers and 160 tokens of recent clues."),
    "D63": ("Five layers with 1,184 inner channels", "We gave five layers plenty of room to process clues and kept a 144-token memory. Each layer used twice as many bits per weight for searching as for processing."),
    "D64": ("Wide layers over 144 tokens", "Each token carried 256 numbers through five layers. We used two bits per processing weight and four bits per search weight."),
    "D65": ("Finer weights on the return path", "Each layer expanded 256 numbers to 608, then shrank them back down. We spent twice as many bits per weight on the way back."),
    "D70": ("A narrower five-layer reader", "We cut the number of signals passed between layers to 192 and kept 1,152 inside each layer. Each search still covered 144 recent tokens."),
    "D71": ("Four-bit weights over 152 tokens", "We gave each processing weight four bits. To fit a memory of 152 tokens, we used just 576 signals inside each layer."),
    "D72": ("Sixteen searches in five layers", "We gave each of five layers 16 ways to search a shared memory. Each layer could see 128 tokens and work with 1,056 intermediate signals."),
}


# Resuming a checkpoint and retraining its architecture are different operations.
_CONTINUATIONS = {
    "A2s": "Six layers on single stories",
    "A31ps": "Five mixed-precision layers on single stories",
    "A40ps": "Single stories with a large dictionary",
    "A80": "Large dictionary from a single checkpoint",
    "A81": "Large dictionary from averaged weights",
    "A82": "Large dictionary at a lower learning rate",
    "B2c": "Extra practice across story boundaries",
    "B2s": "Single stories with a 176-token window",
    "B31ps": "Five four-bit layers on single stories",
    "B60s": "Independent practice after teacher guidance",
    "B80": "Five wide layers from averaged weights",
    "B81": "Five wide layers from a single checkpoint",
    "B82": "Five wide layers at a lower learning rate",
    "C2s": "Six narrow layers on single stories",
    "C30ps": "Eight layers on single stories",
    "C80": "Six wide layers from averaged weights",
    "C81": "Six wide layers from a single checkpoint",
    "C82": "Six wide layers at a lower learning rate",
    "D2s": "Single stories with a 256-token window",
    "D41ps": "Single stories with a small dictionary",
    "D80": "Five layers from averaged weights",
    "D81": "Five layers from a single checkpoint",
    "D82": "The winning 144-token decoder",
}

# Short labels distinguish designs tested at the same window size.
_WINDOW_SOURCE = {
    "A0": "five two-bit layers",
    "A2s": "six two-bit layers",
    "A31psavg": "five averaged layers",
    "A40": "4,096 pieces",
    "A40p": "4,096 pieces after retraining",
    "A40pavg": "1,000-step weight average",
    "A40ps": "single stories and 4,096 pieces",
    "A40psavg": "320-step average, 4,096 pieces",
    "A41": "five layers and 4,096 pieces",
    "A42": "two-bit expansion, 4,096 pieces",
    "A80": "single checkpoint, 4,096 pieces",
    "A80avg": "averaged finish, 4,096 pieces",
    "A81": "averaged start, 4,096 pieces",
    "A81avg": "averaged start and finish, 4,096 pieces",
    "A82": "lower learning rate, 4,096 pieces",
    "A82avg": "600-step average, 4,096 pieces",
    "B0": "four layers and eight heads",
    "B2s": "four layers and 16 heads",
    "B31ps": "five four-bit layers",
    "B41plainavg": "480-step average without a teacher",
    "B60savg": "average after teacher guidance",
    "B80avg": "averaged start, width 256",
    "B81avg": "single starting checkpoint, width 256",
    "B82": "lower learning rate, width 256",
    "C0": "six four-bit layers",
    "C2s": "six layers on single stories",
    "D0": "eight-channel keys and values",
    "D63pavg": "750-step average, width 224",
    "D80avg": "averaged start, width 224",
    "D81avg": "single starting checkpoint, width 224",
    "D82": "winning weights",
}

# Design parents in campaign/A6.json and campaign/D7.json supplied the shape
# to mutate. Their weights never entered the new training run.
_BRANCHES = {
    "A60": "A40", "A61": "A40", "A62": "A40",
    "D70": "D63", "D71": "D63", "D72": "D63",
}

# Additional comparisons where an explicitly paired run exists.
_CONTROLS = {
    "B2s": "B2c", "B60": "B2", "B60s": "B2s",
    "B40kd": "B40plain", "B41kd": "B41plain",
    "B40kdavg": "B40plainavg", "B41kdavg": "B41plainavg",
    "D31": "D30", "D33": "D32", "C33": "C32", "C64": "B31",
}


def _parent(row):
    p, name = row["plan"], row["id"]
    if row["relation"] == "resize":
        return p["resize_parent"]
    if row["relation"] == "average":
        return p["average_parent"]
    if p.get("parent"):
        return Path(p["parent"]).parent.name
    if name.endswith("p"):
        return name[:-1]
    return _BRANCHES.get(name)


def _training(row, parent):
    p, name = row["plan"], row["id"]
    if name.endswith("p"):
        title = _TRIALS[parent][0] + " · longer training"
        simple = (
            f"We gave the design from {parent} a fresh start and {p['steps']:,} practice steps. "
            "It learned all its weights again from a new random starting point."
        )
        return title, simple, "Restart"
    if name in _TRIALS:
        title, simple = _TRIALS[name]
        return title, simple, "Distillation" if p.get("teacher") else "Training"
    if name.startswith(("B40", "B41")):
        guidance = bool(p.get("teacher"))
        title = "Teacher guidance" if guidance else "Practice without a teacher"
        lesson = ("gave equal weight to the real next token and a larger model’s guesses"
                  if guidance else "learned only from the actual next token")
        return (
            f"{title} · seed {p['seed']}",
            f"We gave two copies of {parent} the same examples. This copy {lesson}.",
            "Distillation" if guidance else "Control",
        )

    title = _CONTINUATIONS[name]
    if name == "B2c":
        simple = "The model had 5,000 more practice steps. An example could run from the end of one story into the start of the next."
    elif name == "B60s":
        simple = "A larger model helped this student learn its first lessons. For the last 5,000 steps it studied one story at a time on its own."
    elif name == "D82":
        simple = "We took a model that already knew how to search 144 recent tokens and let it make tiny adjustments. Its first update produced the version that won the search."
    elif name.endswith("s"):
        simple = (
            f"We gave the {p['config']['depth']}-layer model {p['steps']:,} more practice steps. "
            "Each example stayed inside one story, so a new opening could never be the answer to a different story’s ending."
        )
    elif name.endswith("2"):
        simple = f"We took the {p['config']['context']}-token model from {parent} and gave it {p['steps']:,} more chances to learn, with smaller adjustments each time."
    else:
        start = ("a blend of many snapshots" if parent.endswith("avg")
                 else "one snapshot that did well on a quick test")
        simple = (
            f"We started with {start} of the earlier model. "
            f"We gave it {p['steps']:,} more practice steps on one story at a time."
        )
    return title, simple, "Continuation"


def _describe(row, parent, by_id):
    p = row["plan"]
    if row["relation"] == "train":
        return _training(row, parent)

    base = by_id[parent]
    if row["relation"] == "average":
        title = _training(base, _parent(base))[0].removesuffix(" · longer training")
        simple = (
            f"We blended {p['average_samples']:,} snapshots from the training run behind {parent}, "
            "giving more weight to recent snapshots. The chip would still store just one model."
        )
        if row["id"] == "D82avg":
            title = "Late average of the 144-token decoder"
        else:
            title += " · averaged weights"
        return title, simple, "Weight average"

    old, new = p["trained_context"], p["config"]["context"]
    change = "shortened" if new < old else "extended"
    simple = (
        f"We kept everything {parent} had learned and {change} its attention window "
        f"from {old} to {new} tokens. Each layer could now search {abs(old-new)} "
        f"{'fewer' if new < old else 'more'} recent entries."
    )
    if row["id"] == "D82w108":
        title = "The six-bank economy decoder"
    else:
        title = f"{new}-token window · {_WINDOW_SOURCE[parent]}"
    return title, simple, "Window change"


def _measure(row):
    """Use the arithmetic and memory accounting of the same development pass."""
    if "fixed" in row:
        fixed = row["fixed"]
        return "Integer dev BPC", fixed["scores"]["selected"]["bpc"], fixed["decision"]["cost"]
    metric = "Shift-state dev BPC" if row["family"] == "ema" else "Paged dev BPC"
    return metric, row["screen"]["bpc"], row["screen"]


def _technical(row, parent):
    p, name = row["plan"], row["id"]
    c = p["config"]
    if row["relation"] == "resize":
        method = (
            f"We reused every matrix, scale and normalization parameter from {parent}. "
            f"We rebuilt the rotary position table for {c['context']} tokens and refitted the "
            "temperature and suffix-copy policy on 96 calibration stories."
        )
    elif row["relation"] == "average":
        method = (
            f"During fully quantized training of {parent}, we sampled the underlying floating-point "
            f"weights every {p['average_stride']} steps and at the last update. "
            f"We quantized the exponential average with a {p['average']:,}-step horizon for export."
        )
    else:
        if p.get("parent"):
            start = f"Starting from {parent}, we kept quantization active for"
        elif name in _BRANCHES:
            start = f"We modified the architecture of {parent} and trained from scratch for"
        else:
            start = "We phased in weight rounding during a fresh run of"
        sampling = "single-story crops" if p.get("stories") else "contiguous token sequences"
        method = f"{start} {p['steps']:,} updates on {sampling}."
        if p.get("teacher"):
            method += f" The fixed teacher supplied {p['alpha']:.0%} of the loss weight at temperature {p['temperature']:g}."
        elif row["family"] == "ema":
            method += " Eight channel groups used different decay rates in signed 16-bit accumulators."
        else:
            method += (
                f" Each layer shared a single {c['kv_dim']}-channel key and value pair "
                f"across {c['heads']} query heads."
            )
    if "fixed" in row:
        test = "The integer decoder scored all 192 development stories with a fresh cache for each."
    elif row["family"] == "ema":
        test = "The 192-story test used integer state updates and floating-point projections."
    else:
        test = "The 192-story test used packed weights, floating-point projections and paged rotary positions."
    return f"{method} {test}"


def _facts(row, cost):
    p = row["plan"]
    c = p["config"]
    facts = {
        "Layers × width": f"{c['depth']} × {c['width']}",
        "Feed-forward width": f"{c['ff']:,}",
        "Up / down weights": f"{c['bits']}-bit / {c.get('down_bits') or c['bits']}-bit",
        "Vocabulary": f"{c['vocab']:,} tokens",
    }
    if row["family"] == "ema":
        facts["Attention layers"] = str(len(c["attention"]))
    else:
        facts["Window"] = f"{c['context']} tokens"
    if row["relation"] == "resize":
        facts["Additional updates"] = "0"
    elif row["relation"] == "average":
        facts["Weight samples"] = f"{p['average_samples']:,}"
    else:
        facts["Selected update"] = f"{row['checkpoint']['step']:,} of {p['steps']:,}"
    return {**facts, **_memory(cost)}


def _finding(row, parent, by_id):
    name = row["id"]
    metric, score, cost = _measure(row)
    other = parent or _CONTROLS.get(name)
    if other:
        base = by_id[other]
        ref_metric, ref_score, ref_cost = _measure(base)
        if metric != ref_metric:
            # Some variants have an integer result while the original
            # parent has only a paged result. Compare the two paged scores.
            here, there = row["screen"]["bpc"], base["screen"]["bpc"]
            return (
                f"This design scored {score:.6f} BPC in integer replay. "
                f"With floating-point projections it scored {here:.6f} BPC, "
                f"{_difference(here, there)} than {other} ({there:.6f})."
            )
        result = (
            f"It scored {score:.6f} BPC, {_difference(score, ref_score)} "
            f"than {other} ({ref_score:.6f})."
        )
        if name == "D82":
            return result + " It led the eligible integer models and scored 0.561879 and 0.563378 BPC on the two holdouts."
        if name == "D82w108":
            return result + " The smaller cache saved two SRAM banks and scored 0.565989 and 0.567538 BPC on the two holdouts."
        if parent and name in _CONTROLS:
            control = _CONTROLS[name]
            _, comparison, _ = _measure(by_id[control])
            return result + f" It was {_difference(score, comparison)} than the matched {control} run ({comparison:.6f})."
        if name in ("D31", "D33"):
            return result + " The hybrid also used wider feed-forward layers, so the gap combines both changes."
        if name == "C64":
            return result + " Both used the same architecture and seed, but only this run kept each crop inside one story."
        if name == "C33":
            return result + f" Trimming the feed-forward layer saved {ref_cost['rom_bytes'] - cost['rom_bytes']:,} bytes of ROM."
        if row["relation"] == "resize":
            delta = cost["sram_bytes"] - ref_cost["sram_bytes"]
            banks = cost["sram_banks"] - ref_cost["sram_banks"]
            bank_change = f"from {ref_cost['sram_banks']} banks to {cost['sram_banks']}" if banks else f"still {cost['sram_banks']} banks"
            return result + f" Estimated SRAM {'fell' if delta < 0 else 'rose'} by {abs(delta):,} bytes ({bank_change})."
        if row["relation"] == "average":
            return result + " Both exports came from the same updates and used the same weight format."
        if row["relation"] == "train" and name.endswith("p"):
            return result + " The longer schedule also changed the seed."
        return result

    # Compare the selected policy with the same weights before calibration.
    if name == "A1":
        copy = next(v for v in row["paged"]["candidates"] if v["copy"])
        return (
            f"The eligible version scored {score:.6f} BPC. Suffix copying improved that to "
            f"{copy['bpc']:.6f} BPC but exceeded the schedule after activation conversion."
        )
    if "fixed" in row:
        plain = row["fixed"]["scores"]["plain"]["bpc"]
    elif "ema" in row:
        plain = row["ema"]["bpc"]
    else:
        plain = row["paged"]["plain_bpc"]
    return (
        f"With calibration and suffix copying it scored {score:.6f} BPC, "
        f"{_difference(score, plain)} than the same model with both turned off ({plain:.6f})."
    )


def _teacher(row):
    p = row["plan"]
    ref = row["reference"]
    score = ref["bpc"]
    return {
        "title": "A larger model to teach the students", "kind": "Teacher",
        "score": score, "metric": "Float dev BPC",
        "simple": (
            "A larger reader gave the smaller ones a list of likely next tokens. "
            "That way they could learn that several answers might make sense, even though the story only used one."
        ),
        "technical": (
            f"The eight-layer teacher trained for {p['steps']:,} updates without quantizing its weights or cache. "
            "We scored 192 development stories with FP32 projections and a rolling 256-token window. "
            "The reference used neither temperature calibration nor suffix copying."
        ),
        "finding": (
            f"The teacher reached {score:.6f} BPC. Even at 16 bits its weights would need "
            "20.1 MiB, far above the 1.125 MiB ROM limit, so it stayed outside the chip ranking."
        ),
        "facts": {
            "Parameters": f"{p['parameters']:,}",
            "Layers × width": "8 × 384",
            "Vocabulary": "2,048 tokens",
            "Window": "256 tokens",
            "FP16 weights": f"{ref['fp16_parameters_bytes']:,} bytes",
            "FP16 cache": f"{ref['fp16_cache_bytes']:,} bytes",
        },
    }


def _search(rows):
    by_id = {r["id"]: r for r in rows}
    for line, row in enumerate(rows, 1):
        record = {"id": row["id"], "family": "A2", "source": f"{SEARCH}#L{line}"}
        # This quick check resets context at chunk boundaries. Its measurements
        # are not the full-story development BPC used to compare designs.
        if "curve" in row:
            record["proxy_curve"] = [[point["step"], point["proxy_bpc"]] for point in row["curve"]]
        if row["family"] == "teacher":
            yield {**record, **_teacher(row)}
            continue
        parent = _parent(row)
        title, simple, kind = _describe(row, parent, by_id)
        metric, score, cost = _measure(row)
        yield {
            **record, "title": title, "kind": kind, "score": score, "metric": metric,
            "simple": simple, "technical": _technical(row, parent),
            "finding": _finding(row, parent, by_id), "facts": _facts(row, cost),
            "memory": (cost["rom_bytes"], cost["sram_bytes"]),
            **({"parent": parent} if parent else {}),
        }


def records():
    """Return one JSON-ready entry per source line, in original ledger order."""
    return [*_pilot(_ledger(PILOT)), *_search(_ledger(SEARCH))]
