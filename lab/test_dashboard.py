"""Synthetic, in-memory checks for the offline architecture dashboard."""
import hashlib
import json
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

from budget import screen
from lab import dashboard


def fingerprint(name):
    return hashlib.sha256(name.encode()).hexdigest()


def trial(name, banks, dev, simulation=None):
    result = dict(id=name, relation='baseline' if name=='D82' else 'train',
                  config=dict(context=140), plan=dict(variant='plain'),
                  budget=dict(screen(1_170_000, 4096*banks, 390000), engines=4),
                  eligible=dev is not None)
    if dev is not None:
        result['integer'] = dict(split='dev', stories=192, targets=40676, chars=149864,
                                 bpc=dev, bits=dev*149864, split_sha256='0'*64,
                                 rom_sha256=fingerprint(name), side_sha256=None)
    if simulation is not None:
        result.update(steps=200, best=dict(step=100, bpc=simulation))
    return result


def comparison(split, name, bpc):
    return dict(split=split, stories=2000 if split=='test' else 1000, seed=731, draws=10000,
                before_sha256=fingerprint('D82'), after_sha256=fingerprint(name),
                before_bpc=.550, after_bpc=bpc, delta_bpc=bpc-.550,
                delta_ci95=[bpc-.555, bpc-.545])


class TestDashboard(TestCase):
    def setUp(self):
        self.trials = [trial('D82',8,.545), trial('b',8,.523,.51), trial('a',8,.523,.52),
                       trial('c',7,.524), trial('d',6,.525), trial('e',5,.527),
                       trial('too-large',9,None,.39)]
        self.names = dict(control='D82',primary='a',economy='d')
        self.effects = {s:dict(primary=comparison(s,'a',.535), economy=comparison(s,'d',.512))
                        for s in ('test','confirm')}

    def args(self):
        src = ('\n'.join(map(json.dumps,self.trials))+'\n').encode()
        lock = dict(ledger=hashlib.sha256(src).hexdigest(),
                    choices={k:dict(name=name) for k,name in self.names.items()})
        return src, lock

    def test_selection_is_independent_of_simulation_and_unseen_scores(self):
        data = dashboard.payload(*self.args(), self.effects)
        self.assertEqual(data['chosen'], self.names)
        self.assertFalse(data['records'][-1]['fit'])
        self.assertIsNone(data['records'][-1]['dev'])
        self.assertEqual(data['records'][-1]['train'], .39)
        for split in self.effects:
            self.assertEqual(data['checks'][split]['economy']['value'], .512)

    def test_cli_only_reads_summaries(self):
        src, lock = self.args()
        files = {'ledger.jsonl':src, 'freeze.json':json.dumps(lock).encode(),
                 'test_effects.json':json.dumps(self.effects['test']).encode()}
        with (patch.object(Path,'read_bytes',lambda p: files[p.name]),
              patch.object(Path,'is_file',lambda p:p.name in files),
              patch.object(Path,'write_text',autospec=True) as write,
              patch('sys.argv',['dashboard','synthetic']), patch('builtins.print')):
            dashboard.main()
        path, page = write.call_args.args
        self.assertEqual(path, Path('synthetic/dashboard.html'))
        data = json.loads(page.split('id="data">')[1].split('</script>')[0])
        self.assertEqual(set(data['checks']), {'test'})

    def test_effect_identity_for_models_with_a_side_image(self):
        model = self.trials[2]['integer']
        model.update(rom_sha256=fingerprint('core'),side_sha256=fingerprint('side'))
        dashboard.payload(*self.args(), self.effects)
        self.effects['confirm']['primary']['after_sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError,'identity'):
            dashboard.payload(*self.args(),self.effects)

    def test_fallback_missing_effects_and_untrusted_fields(self):
        self.names = dict(control='D82',primary='D82')
        self.trials = self.trials[:1]
        self.trials[0]['sensitive'] = '</script><b>not for export</b>'
        data = dashboard.payload(*self.args(),{})
        self.assertEqual(data['checks'], {})
        page = dashboard.render(data)
        self.assertNotIn('not for export',page)
        self.assertNotIn('__LAB_DATA__',page)
        self.assertEqual(page.count('</script>'),2)
        self.assertNotIn('<script src',page)
        self.assertNotIn('https://',page)
        self.trials[0]['plan']['variant'] = 'bad</script>'
        with self.assertRaisesRegex(ValueError,'identifier'):
            dashboard.payload(*self.args(),{})

    def test_reject_stale_ledger_or_choices(self):
        src, lock = self.args()
        with self.assertRaisesRegex(ValueError,'Ledger'):
            dashboard.payload(src+b'\n', lock,{})
        self.names['economy']='c'
        with self.assertRaisesRegex(ValueError,'selection'):
            dashboard.payload(*self.args(),{})

    def test_reject_wrong_split_budget_or_denominator(self):
        for part,key,value in [('integer','split','test'), ('integer','chars',149865),
                               ('budget','rom_banks',71), ('budget','cycles',400001),
                               ('budget','engines',5), ('integer','bpc',float('nan'))]:
            with self.subTest(key=key):
                item = trial('candidate',8,.520)
                item[part][key] = value
                with self.assertRaises(ValueError):
                    dashboard.row(item)

    def test_effect_consistency(self):
        underlying = self.effects['test']['primary']
        for field,value in [('after_sha256','b'*64), ('stories',1000), ('delta_bpc',.012),
                            ('split','confirm'), ('draws',100), ('delta_ci95',[.022,.011])]:
            with self.subTest(field=field):
                self.effects['test']['primary'] = {**underlying,field:value}
                with self.assertRaises(ValueError):
                    dashboard.payload(*self.args(),self.effects)


if __name__ == '__main__':
    main()
