"""Paired stimulus for projection_tb. Keep each word and its delayed expected result together."""
import hashlib
from itertools import pairwise


def row_major(lines):
    """Transpose each complete 16-slot group into consecutive words per row."""
    words = [line.split() for line in lines]
    if words[0][0] != "100" or any(w[0] != "000" for w in words[-6:]):
        raise ValueError("Expected one initial reset and six trailing clocks")
    result = [word[:3] for word in words]
    expected = [word[3] for word in words]
    start = 1
    while start < len(words) - 6:
        end = start
        for i in range(start, len(words) - 6, 16):
            first_flag = int(words[i][0], 16)
            last_word = bool(first_flag & 16)
            base_flags = 128 | (first_flag & 64) | ((i == start) << 5) | (last_word << 4)
            flags = [int(w[0], 16) for w in words[i:i+16]]
            if flags != [base_flags + slot for slot in range(16)]:
                raise ValueError("Incomplete 16-slot group")
            end += 16
            if last_word:
                break
        if not last_word:
            raise ValueError("Missing final word")
        order = [i for slot in range(16) for i in range(start+slot, end, 16)]
        result[start:end] = [words[i][:3] for i in order]
        expected[start+5:end+5] = [words[i+5][3] for i in order]
        start = end
    out = [" ".join(word + [y]) for word, y in zip(result, expected, strict=True)]
    if activity(lines)["word_result_sha256"] != activity(out)["word_result_sha256"]:
        raise ValueError("Word and result population changed")
    return out


def activity(lines):
    words = [line.split() for line in lines]
    # Bind each issued vector to the expected output five clocks later.
    pairs = [" ".join(w[:3] + [y[3]]) for w, y in zip(words[:-5], words[5:], strict=True)]
    counters = {}
    for i, field in enumerate(("flags", "packed_weights", "activations")):
        counters[field] = sum((a ^ b).bit_count() for a, b in pairwise(int(w[i], 16) for w in words))
    return {
        "word_result_sha256": hashlib.sha256("\n".join(sorted(pairs)).encode()).hexdigest(),
        "bus_bit_flips": counters,
    }
