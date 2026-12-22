"""Check coverage, accounting and corruption handling without a GPU or model."""
import importlib.util
from pathlib import Path
import re
import shutil
import subprocess
import sys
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
tree = load('two_stream/tree/summary.py')
query = load('two_stream/query/report.py')
prefill = load('prefill/summarize.py')
partition = load('partition/summarize.py')


class Diagnostics(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'trial.log'

    def test_independent_tree_accounting(self):
        for layout in (0,14,20):
            records,r=tree.expected(layout)
            self.assertEqual(tree.parse(records),r)
            self.assertEqual(len(records),500)
            self.assertEqual((r['reference_steps'],r['emitted'],r['evaluated']),(342,684,1378))
            self.assertEqual((r['joint'],r['solo'],r['oversize_fallbacks']),(56,116,28))
            self.assertEqual((r['pair_4_8'],r['pair_8_4'],r['pair_7_5'],r['pair_5_7']),(12,16,8,12))
            self.assertEqual(r['paired_hits']['both'],6)
            self.assertEqual(r['right_packed_hits'],18)
            self.assertEqual(r['leaf_hits'],92)
            self.assertEqual(r['pending'],684*40960)
            for bad in (records[:-1],records+[records[-1]],records[:8]+records[9:],
                        [s.replace('offset=8','offset=4') for s in records],
                        [s.replace('hit=2','hit=1') for s in records],
                        [s.replace('cache=','cache=0') for s in records]):
                self.assertNotEqual(records,bad)
                with self.assertRaises((ValueError, AssertionError)):
                    tree.parse(bad)

    def test_query_plan(self):
        directory=Path(__file__).resolve().parent/'two_stream/query'
        binary=self.path.parent/'check'
        subprocess.run(['c++','-std=c++20','-O2','-Wall','-Wextra','-Werror',
                        directory/'test_plan.cpp','-o',binary],check=True)
        output=subprocess.check_output([binary],text=True)
        self.assertEqual(output.strip(),'rotation plans 42048 invalid cases 218468')

    def test_query_log(self):
        query.test()

    def test_query_generator(self):
        directory=Path(__file__).resolve().parent/'two_stream/query'
        root=self.path.parent
        code="""from pathlib import Path
from prepare import generate, sources
from join import joined
root=Path(__import__('sys').argv[1])
(root/'base').mkdir()
generate(root/'base')
for driver in ('tree', 'measure'):
    sources(root/driver, driver)
    try:
        sources(root/driver, driver)
    except FileExistsError:
        continue
    raise AssertionError('Overwrote existing experiment')
"""
        subprocess.run([sys.executable,'-B','-c',code,root],cwd=directory,
                       check=True,stdout=subprocess.PIPE)
        base=(root/'base/engine.mm').read_text()
        tree_src=(root/'tree/engine.mm').read_text()
        self.assertEqual(tree_src,(root/'measure/engine.mm').read_text())
        for name in ('engine.hpp','fixture.hpp','state.inc','shortlist.inc','query_plan.hpp'):
            self.assertEqual((root/'tree'/name).read_bytes(),(root/'measure'/name).read_bytes())
        self.assertEqual((root/'tree/verify.mm').read_bytes(),(directory.parent/'tree/verify.mm').read_bytes())
        self.assertEqual((root/'measure/verify.mm').read_bytes(),(directory/'measure.mm').read_bytes())
        def serial(s):
            return s[s.index('int32_t DS41Engine::forward('):s.index('int32_t DS41Engine::paired(')]
        self.assertEqual(serial(base),serial(tree_src))
        self.assertEqual(tree_src.count('join_query ? base*32768u*2u : 0'),5)
        self.assertEqual(tree_src.count('join_query ? base*1280u*2u : 0'),1)
        self.assertEqual(tree_src.count('L.compress_ratio ? packed_comp : packed_swa'),1)
        self.assertEqual(tree_src.count('if (projections!=unsigned(join_query))'),1)

    def test_tree_generator_stays_separate(self):
        directory=Path(__file__).resolve().parent/'two_stream/tree'
        dest=self.path.parent/'new'
        dest.mkdir()
        # Generate sources only. No Metal device or checkpoint required.
        command="import build,pathlib,sys; build.generate(pathlib.Path(sys.argv[1]))"
        subprocess.run([sys.executable,'-B','-c',command,dest],cwd=directory,
                       check=True,stdout=subprocess.PIPE)
        self.assertEqual(sorted(p.name for p in dest.iterdir()),
                         ['engine.hpp','engine.mm','shortlist.inc'])
        s=(dest/'engine.mm').read_text()
        self.assertEqual(s.count('packed_base + trunk_len + alt_idx'),1)
        self.assertEqual(s.count('auto& shared_alt_comp_pos=alt_p[lane]'),1)
        self.assertEqual(s.count('lane?second_tree_kv:this->b_tree_comp_kv'),1)
        self.assertEqual(s.count('lane?second_tree_idx:this->b_tree_idx_k'),1)

    def test_production_pair_matches_generated(self):
        """Keep the production primitive synchronized with the verifier copy."""
        here = Path(__file__).resolve().parent
        root = self.path.parent
        (root/'src').symlink_to(here.parent/'src', target_is_directory=True)
        script = root/'tests/two_stream/generate.py'
        script.parent.mkdir(parents=True)
        shutil.copyfile(here/'two_stream/generate.py', script)
        subprocess.run([sys.executable, '-B', script, '--drafts'], check=True)
        generated = (root/'build/duplex/engine.mm').read_text()
        production = (here.parent/'src/engine.mm').read_text()
        ga = generated.index('int32_t DS41Engine::paired(')
        gb = generated.index('void DS41Engine::flush_mtp(', ga)
        pa = production.index('int32_t DS41Engine::paired(')
        pb = production.rindex('\n} // namespace ds41')
        generated_body = generated[ga:gb].strip().replace('cfg.test_layout==14', 'false')
        production_body = production[pa:pb].strip().replace('cfg.test_layout==14', 'false')
        self.assertEqual(generated.count('{'), generated.count('}'))
        self.assertEqual(generated.count('int32_t DS41Engine::paired('), 1)
        self.assertTrue(generated.rstrip().endswith('} // namespace ds41'))
        self.assertEqual(production_body, generated_body)

    def test_rollback_on_relocated_sources(self):
        """Exercise the emitted rollback logic with ordinary CPU buffers."""
        here = Path(__file__).resolve().parent
        root = self.path.parent
        (root/'src').symlink_to(here.parent/'src', target_is_directory=True)
        script = root/'tests/two_stream/generate.py'
        script.parent.mkdir(parents=True)
        shutil.copyfile(here/'two_stream/generate.py', script)
        subprocess.run([sys.executable, '-B', script, '--drafts'], check=True)
        engine = (root/'build/duplex/engine.mm').read_text()
        a = engine.index('void DS41Engine::rollback_r2_tail(')
        b = engine.index('void DS41Engine::commit_tree_alt(', a)
        # Replace the four Objective-C buffer accessors only. A complete
        # row has no partial-pair storage, so touching it fails the test.
        body, n = re.subn(r'\[([^\n;]+?) contents\]', r'\1.data()', engine[a:b])
        self.assertEqual(n, 4)
        # Include the server's actual rejection call. The first caller's
        # logical row zero follows the second caller's rows in the buffer.
        server = (here.parent/'src/server.mm').read_text()
        rollback, = re.findall(r'eng\.rollback_r2_tail\([^;]+\);', server)
        harness = r'''
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
struct Cell {
    bool valid = false;
    std::array<float,512> values{};
    float *data() { assert(valid); return values.data(); }
};
struct DS41Engine {
    struct { int num_layers = 4; } cfg;
    struct { bool is_kv_source = false; int compress_ratio = 0; } layers[40];
    struct { Cell comp_kv_st, comp_sc_st; } kv_caches[40];
    std::array<std::array<float,12*512>,3> b_r2_snap_kv{}, b_r2_snap_gt{};
    void rollback_r2_tail(uint32_t,bool);
};
''' + body + r'''
static void reject(DS41Engine& eng, unsigned verify_base, int accepted, unsigned pos) {
    ''' + rollback + r'''
}
int main() {
    DS41Engine e;
    e.layers[2] = {true,1};
    e.rollback_r2_tail(3,true);
    for (int slot : {2,8,14}) {
        const int idx = slot==2 ? 0 : slot==8 ? 1 : 2;
        e.cfg.num_layers = slot==2 ? 4 : 40;
        e.layers[slot] = {true,2};
        auto &c = e.kv_caches[slot];
        c.comp_kv_st.valid = c.comp_sc_st.valid = true;
        for (unsigned k=0;k<12*512;k++) {
            e.b_r2_snap_kv[idx][k]=float(1+k);
            e.b_r2_snap_gt[idx][k]=-float(1+k);
        }
        e.rollback_r2_tail(3,false);
        e.rollback_r2_tail(12,true);
        assert(c.comp_kv_st.values[0]==0 && c.comp_sc_st.values[0]==0);
        for (unsigned row=0;row<12;row++) {
            e.rollback_r2_tail(row,true);
            for(unsigned k=0;k<512;k++) {
                assert(c.comp_kv_st.values[k]==float(1+row*512+k));
                assert(c.comp_sc_st.values[k]==-float(1+row*512+k));
            }
        }
        for (unsigned base=0;base<12;++base) {
            for (unsigned accepted=0;accepted+base<12;++accepted) {
                c.comp_kv_st.values.fill(-42);
                c.comp_sc_st.values.fill(42);
                reject(e,base,accepted,8);
                assert(c.comp_kv_st.values[0]==-42 && c.comp_sc_st.values[0]==42);
                reject(e,base,accepted,9);
                for (unsigned k=0;k<512;++k) {
                    const float want=float(1+(base+accepted)*512+k);
                    assert(c.comp_kv_st.values[k]==want && c.comp_sc_st.values[k]==-want);
                }
            }
        }
    }
}'''
        exe = root/'check'
        subprocess.run(['clang++','-std=c++20','-x','c++','-','-o',exe],
                       input=harness, text=True, check=True)
        subprocess.run([exe], check=True, cwd=root)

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
