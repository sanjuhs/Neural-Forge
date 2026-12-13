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


def by_window(before, after):
    """Descriptive breakdown by whole story length. No post-hoc model selection."""
    old, new = before['config'].copy(), after['config'].copy()
    long, short = old.pop('context'), new.pop('context')
    if old != new or not 0 < short < long or before['split_sha256'] != after['split_sha256']:
        raise ValueError('Need the same encoded stories and a shorter attention window')
    buckets = [(1, short), (short+1, long), (long+1, 2*long), (2*long+1, None)]
    groups = [dict(first_target_count=a, last_target_count=b, stories=0, chars=0,
                   plain_delta_bits=0., selected_delta_bits=0.) for a,b in buckets]
    for left, right in zip(before['per_story'], after['per_story'], strict=True):
        n = left['targets']
        if n <= 0 or any(left[k] != right[k] for k in ('targets','chars','bytes')):
            raise ValueError('Mismatched story length')
        bucket = groups[int(n>short)+int(n>long)+int(n>2*long)]
        bucket['stories'] += 1
        bucket['chars'] += left['chars']
        for arm in ('plain', 'selected'):
            key = arm+'_nats'
            bucket[arm+'_delta_bits'] += (right[key]-left[key])/math.log(2.)
    for group in groups:
        if group['stories']:
            for arm in ('plain', 'selected'):
                group[arm+'_delta_bpc'] = group[arm+'_delta_bits']/group['chars']
    return groups


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before',type=Path)
    parser.add_argument('after',type=Path)
    parser.add_argument('--by-window', action='store_true', help='Include descriptive attention-window groups')
    args = parser.parse_args()
    before, after = json.loads(args.before.read_text()), json.loads(args.after.read_text())
    result = paired(before, after)
    if args.by_window:
        result['length_groups'] = by_window(before, after)
    print(json.dumps(result, indent=2))
