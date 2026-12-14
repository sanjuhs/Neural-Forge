"""Secondary, descriptive paired comparison of the two originally frozen choices."""
from lab.study import OUT, check, paired, read, save


def compare(out):
    check(out)
    report={}
    for split in ['test','confirm']:
        primary=read(out/'primary'/(split+'.json'))
        economy=read(out/'economy'/(split+'.json'))
        if primary['split_sha256']!=economy['split_sha256']:
            raise ValueError('Mismatched evaluation streams')
        report[split]=paired(primary,economy)
    return report


if __name__=='__main__':
    save(OUT/'economy_vs_primary.json',compare(OUT))
