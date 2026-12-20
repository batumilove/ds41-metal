"""Check coverage, accounting and corruption handling without a GPU or model."""
import importlib.util
from pathlib import Path
import tempfile
import unittest


def load(name):
    path = Path(__file__).resolve().parent/name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


paired = load('two_stream/summarize.py')
duplex = load('two_stream/duplex_summary.py')
prefill = load('prefill/summarize.py')
partition = load('partition/summarize.py')


class Diagnostics(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'trial.log'

    def validate(self, reader, lines, corruptions):
        good = '\n'.join(lines)+'\n'
        self.path.write_text(good)
        result = reader(self.path)
        for bad in ['\n'.join(lines[:-1]), good+lines[-1]+'\n', good+good,
                    *[good.replace(a, b) for a,b in corruptions]]:
            self.assertNotEqual(bad, good)
            with self.assertRaises((AssertionError, ValueError, IndexError, AttributeError)):
                self.path.write_text(bad)
                reader(self.path)
        return result

    def test_paired(self):
        lines = ['TEST layers=40 layout=0 seed=17 rounds=1 head=1']
        for a,b in paired.CONTEXTS:
            for reverse in (0,1):
                for x,y in paired.WIDTHS:
                    lines.append(f'PAIR 0 {reverse} {a} {b} {x} {y} 5 4 3 2')
        lines.append('VERIFIED layers=40 layout=0 steps=120 sentinels=8 rows=944 BF16=4833280 '
                     'logits=122040320 serial_ms=600 paired_ms=480 gpu_serial=360 gpu_paired=240')
        r=self.validate(paired.parse, lines, [
            (' 5 11 ', ' 6 10 '), (' 8 4 5 4 3 2', ' 7 5 5 4 3 2'), ('sentinels=8','sentinels=7'),
            ('gpu_paired=240','gpu_paired=nan'), ('gpu_serial=360','gpu_serial=361'),
            ('layout=0','layout=20'), ('PAIR 0 1','PAIR 0 0')])
        self.assertEqual((r['paired_steps'],r['gpu_time_ratio']), (120,1.5))

    def test_duplex(self):
        lines = ['TEST layers=40 count=12 seed=981147']
        for k in (0,1):
            lines += [f'INPUT scenario={k} rows=50,72',
                      f'PARITY scenario={k} joint=6 solo=5 commits=11,6']
            for order in (k,1-k):
                lines.append(f'PAIR {k} {order} 25 12 50 40 10 10 39.998 29.998')
        lines.append('VERIFIED duplex layers=40 emitted=74 joint=12 rejects=6 odd=3 BF16=409600 logits=10342400')
        r=self.validate(duplex.read,lines, [
            ('rows=50,72','rows=50,50'), ('solo=5','solo=6'), ('PAIR 0 0','PAIR 0 1'),
            ('odd=3','odd=0'), ('emitted=74','emitted=75'), ('25 12 50','26 12 50'),
            ('39.998','nan'), ('29.998','31'), ('BF16=409600','BF16=404480')])
        self.assertEqual((r['generated'],r['throughput_ratio']), (74,1.25))

    def test_partition(self):
        lines=['TEST partition layers=40 seed=60231 cut=14',
               'CUT prompt=127 plain_s=1.9 framed_s=2.3',
               'CUT prompt=258 plain_s=2.7 framed_s=3.2',
               'CUT prompt=1027 plain_s=4.7 framed_s=5.1',
               'FRAME rows=511 bytes=6890572 sha256='+'a'*64,
               'PREFIX rows=511 bytes=6890572 tail=257 BF16=701440 logits=1292800',
               'FRAME rows=1024 bytes=8536144 sha256='+'f'*64,
               'PREFIX rows=1024 bytes=8536144 tail=257 BF16=701440 logits=1292800',
               'VERIFIED partition layers=40 seed=60231 frames=33 bytes=63644580 '
               'BF16=7951360 logits=18616320 leaves=4,5 rollback=3,3']
        result=self.validate(partition.read,lines,[
            ('prompt=258','prompt=127'),('cut=14','cut=15'),('frames=33','frames=34'),
            ('leaves=4,5','leaves=5,4'),('63644580','63644581'),('3.2','0.0'),
            ('seed=60231 cut','seed=60232 cut'),('18616320','1861632'),
            ('rows=511','rows=512'),('8536144','8536143'),('701440','701441'),
            ('tail=257','tail=128'),('1292800','12928'),('layers=40','layers=4'),
            ('sha256=aaa','sha256=zbb')])
        self.assertEqual((result['cut'],result['frames']),(14,33))
        self.assertEqual([s['rows'] for s in result['prefix_trials']],[511,1024])
        reduced=[s.replace('layers=40','layers=4') for s in lines if not s.startswith(('PREFIX ','FRAME '))]
        self.assertEqual(self.validate(partition.read,reduced,[('layers=4','layers=40')])['prefix_trials'],[])

    def test_prefill(self):
        lines = ['TEST layers=40 seed=259763 repeats=4']
        for m in prefill.LENGTHS:
            for i in range(4):
                lines.append(f'PREFILL {m} {i} {i%2} 1.0 .5 2.0 1.6')
        words = (sum(prefill.LENGTHS)*4+48*28)*5120
        lines.append(f'VERIFIED prefill layers=40 pairs=48 BF16={words} logits={48*29*129280}')
        r=self.validate(prefill.read,lines, [
            ('PREFILL 17 ', 'PREFILL 18 '), ('PREFILL 16 ', 'PREFILL 17 '),
            ('PREFILL 64 2 0','PREFILL 64 2 1'), ('pairs=48','pairs=47'),
            ('1.0 .5','nan .5'), ('1.0 .5','1.0 0'), (f'BF16={words}',f'BF16={words+5120}')])
        self.assertEqual((r['pairs'],r['prefill_16_255']['paired_median']), (48,2.0))


if __name__=='__main__':
    unittest.main()
