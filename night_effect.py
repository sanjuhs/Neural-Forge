"""Paired whole-story uncertainty for two frozen, scored decoders."""
import argparse
import json
import math
from pathlib import Path
import numpy as np


def paired(before, after, seed=731, draws=10000):
    for key in ('split','range_nonempty','chars','bytes','stories'):
        if before[key] != after[key]:
            raise ValueError(f'Different {key}')
    if draws < 1:
        raise ValueError('Positive bootstrap count required')
    def parse(run):
        data = run['per_story']
        sizes = np.array([r['chars'] for r in data], dtype=np.int64)
        bits = np.array([r['selected_nats'] for r in data]) / math.log(2.)
        if (len(data)!=run['stories'] or sizes.sum()!=run['chars'] or
            sizes.min()<1 or not np.isfinite(bits).all()):
            raise ValueError('Invalid totals')
        return sizes, bits
    lengths, a = parse(before)
    sizes, b = parse(after)
    if not np.array_equal(lengths, sizes):
        raise ValueError('Mismatched story order or normalization')
    rng = np.random.default_rng(seed)
    changes = b-a
    sample = []
    for j in range(0,draws,128):
        ix = rng.integers(len(a),size=(min(128,draws-j),len(a)))
        sample.extend(changes[ix].sum(axis=1)/lengths[ix].sum(axis=1))
    return dict(split=before['split'], stories=before['stories'], seed=seed, draws=draws,
                before_sha256=before['fixed_sha256'],after_sha256=after['fixed_sha256'],
                before_bpc=a.sum()/lengths.sum(),after_bpc=b.sum()/lengths.sum(),
                delta_bpc=changes.sum()/lengths.sum(), delta_ci95=np.quantile(sample,[.025,.975]).tolist(),
                stories_improved=int((changes<0).sum()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before',type=Path)
    parser.add_argument('after',type=Path)
    args=parser.parse_args()
    print(json.dumps(paired(json.loads(args.before.read_text()),json.loads(args.after.read_text())),indent=2))
