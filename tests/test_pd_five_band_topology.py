import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analyze_pd_five_band_topology.py"
spec = importlib.util.spec_from_file_location("five_band_topology", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class TopologyTests(unittest.TestCase):
    def make_source(self, home):
        source = home / "multilayer"
        source.mkdir()
        hashes = {}
        names = np.asarray([f"C{i:02d}" for i in range(16)])
        for g in mod.GROUPS:
            for task in mod.TASKS:
                layers = np.empty((5, 48, 48), dtype=np.float64)
                for band_id in range(5):
                    inter = .09 + band_id*.008 + (.005 if task == "pdfeedback" else 0)
                    intra = .22 + band_id*.015 + (.011 if task == "pdfeedback" else 0)
                    a = np.full((48, 48), inter, dtype=float)
                    for brain in range(3):
                        sl = slice(brain*16,(brain+1)*16)
                        a[sl, sl] = intra
                    np.fill_diagonal(a, 1.0)
                    layers[band_id] = a
                supra = np.zeros((240, 240), dtype=float)
                for b in range(5):
                    supra[b*48:(b+1)*48, b*48:(b+1)*48] = layers[b]
                fn = f"{g}_{task}_fiveband_mean_multiplex.npz"
                target = source / fn
                np.savez_compressed(target, layer_adjacencies=layers,
                    supra_block_diagonal=supra,
                    frequency_layers=np.asarray(mod.BANDS),
                    trial_ids=np.arange(1,41),
                    participant_ids=np.asarray([f"{g}S01",f"{g}S02",f"{g}S03"]),
                    channel_names=names)
                hashes[fn] = mod.sha256(target)
        overview = {
            "status": "EXPLORATORY_FIVE_FREQUENCY_LAYERS_NO_CROSS_FREQUENCY_EDGES",
            "groups": list(mod.GROUPS), "tasks": list(mod.TASKS),
            "frequency_layers": 5, "channel_set": "nonfrontal", "channels_per_brain": 16,
            "trials_per_group_task": 40,
            "inter_frequency_edges": "zero; not measured and not claimed absent physiologically",
            "npz_sha256": hashes,
        }
        (source / "overview.json").write_text(json.dumps(overview))
        return source

    def test_complete_uniform_graph(self):
        for n in (3, 16, 48):
            w = np.full((n, n), .4)
            np.fill_diagonal(w, 1)
            strength, clustering, efficiency = mod.graph_metrics(w)
            for value in (strength, clustering, efficiency):
                self.assertAlmostEqual(value, .4, places=10)

    def test_sparse_disconnected_graph(self):
        w = np.eye(4)
        w[0,1] = w[1,0] = .5
        w[2,3] = w[3,2] = .5
        strength, clustering, efficiency = mod.graph_metrics(w)
        self.assertAlmostEqual(strength, 1/6)
        self.assertEqual(clustering, 0)
        self.assertAlmostEqual(efficiency, 1/6)

    def test_bad_matrix_rejected(self):
        a = np.full((4,4), .2)
        np.fill_diagonal(a, 1.0)
        b = a.copy(); b[0,1] = .9
        with self.assertRaises(ValueError): mod.graph_metrics(b)
        b = a.copy(); b[0,1] = 1.2; b[1,0] = 1.2
        with self.assertRaises(ValueError): mod.graph_metrics(b)
        b = a.copy(); b[0,0] = 0
        with self.assertRaises(ValueError): mod.graph_metrics(b)

    def test_exact_signflip_and_holm(self):
        self.assertAlmostEqual(mod.exact_signflip_p(np.ones(11)), 2/2048)
        with self.assertRaises(ValueError): mod.exact_signflip_p(np.ones(10))
        corrected = mod.holm([.01,.04,.03,.02])
        self.assertEqual(corrected, [.04,.06,.06,.06])

    def test_full_pipeline_and_write_once(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            source = self.make_source(home)
            layers, persons = mod.read_source(source, mod.GROUPS)
            self.assertEqual((len(layers),len(persons)),(110,330))
            pair, stats = mod.paired_analysis(layers, mod.GROUPS)
            self.assertEqual((len(pair),len(stats)),(55,30))
            self.assertTrue(all(r['holm30_p'] >= r['exact_signflip_p_two_sided'] for r in stats))
            for r in stats:
                self.assertGreater(r['mean_delta'], 0)
            original_hash = mod.sha256(source / 'G01_pddecision_fiveband_mean_multiplex.npz')
            output = home / 'topology'
            mod.publish(output, source, mod.GROUPS, layers, persons, pair, stats)
            self.assertEqual(original_hash, mod.sha256(source / 'G01_pddecision_fiveband_mean_multiplex.npz'))
            with (output/'band_topology.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))),110)
            with (output/'participant_within_brain_topology.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))),330)
            with self.assertRaises(FileExistsError):
                mod.publish(output, source, mod.GROUPS, layers, persons, pair, stats)

    def test_source_tamper_detected(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d); source=self.make_source(home)
            with (source/'G01_pddecision_fiveband_mean_multiplex.npz').open('ab') as stream:
                stream.write(b'not original')
            with self.assertRaisesRegex(ValueError,'SHA256'):
                mod.read_source(source, mod.GROUPS)

    def test_cross_frequency_edge_detected_even_with_updated_hash(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d); source=self.make_source(home)
            fn='G01_pddecision_fiveband_mean_multiplex.npz'
            path=source/fn
            with np.load(path, allow_pickle=False) as npz:
                data={k:npz[k].copy() for k in npz.files}
            data['supra_block_diagonal'][0,48]=.8
            data['supra_block_diagonal'][48,0]=.8
            np.savez_compressed(path,**data)
            overview_path=source/'overview.json'
            meta=json.loads(overview_path.read_text())
            meta['npz_sha256'][fn]=mod.sha256(path)
            overview_path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, 'cross-frequency'):
                mod.read_source(source,mod.GROUPS)

    def test_incomplete_source_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d); source=self.make_source(home)
            (source/'G11_pdfeedback_fiveband_mean_multiplex.npz').unlink()
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                mod.read_source(source,mod.GROUPS)

if __name__ == '__main__':
    unittest.main()
