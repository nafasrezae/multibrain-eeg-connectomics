"""Synthetic-only tests of five-layer PLV multiplex assembly."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_pd_five_band_multilayer as multi


class MultiLayerTests(unittest.TestCase):
    def make_fixture(self, home: Path, *, group="G01", trials=4):
        manifest = home / "manifest" / group
        manifest.mkdir(parents=True)
        (manifest / f"{group}_provisional_manifest.json").write_text('{"synthetic":true}\n')
        manifest_sha = multi.sha256_file(manifest / f"{group}_provisional_manifest.json")
        names = [f"E{i:02d}" for i in range(16)]
        old, new = home / "old", home / "new"
        for task in multi.TASKS:
            for i, band in enumerate(multi.BANDS):
                root = new if band in ("delta", "gamma") else old
                directory = root / group
                directory.mkdir(parents=True, exist_ok=True)
                stem = f"{group}_{task}_{band}_nonfrontal_matched3s"
                matrices = np.zeros((trials, 48, 48), dtype=np.float64)
                for trial in range(trials):
                    off_intra = .20+.01*i+.005*trial+(.01 if task == "pdfeedback" else 0)
                    off_inter = .09+.005*i+.002*trial+(.005 if task == "pdfeedback" else 0)
                    matrices[trial] = off_inter
                    for brain in range(3):
                        sl = slice(brain*16, (brain+1)*16)
                        matrices[trial, sl, sl] = off_intra
                    np.fill_diagonal(matrices[trial], 1.0)
                intra = np.empty((trials, 3))
                inter = np.empty((trials, 3))
                for trial in range(trials):
                    intra[trial] = matrices[trial, 0, 1]
                    inter[trial] = matrices[trial, 0, 17]
                npz = directory / f"{stem}.npz"
                np.savez_compressed(npz, supra=matrices, trial_ids=np.arange(1,trials+1),
                                    channel_names=np.asarray(names),
                                    participant_ids=np.asarray([f"{group}S0{j}" for j in (1,2,3)]),
                                    mean_intra_per_trial=intra, mean_inter_per_trial=inter,
                                    choice_patterns=np.asarray(["C"+str(j) for j in range(trials)]))
                meta = {
                    "status": multi.NEW_STATUS if band in ("delta", "gamma") else multi.OLD_STATUS,
                    "group": group, "task": task, "band": band, "band_hz": list(multi.BAND_HZ[band]),
                    "channel_set": "nonfrontal", "provisional_ica_policy": multi.POLICY,
                    "provisional_ica_manifest_sha256": manifest_sha,
                    "trial_count": trials, "n_brains": 3, "n_channels_per_brain": 16,
                    "epoch_length_samples":900, "phase_filtering_applied_after_matching": True,
                    "sample_level_synchronization_verified": False,
                    "surrogates_performed": False,
                    "window_equivalent_in_event_time": False,
                    "matching": {"start_sample_inclusive":300 if task == "pddecision" else 0,
                                 "selected_samples":900, "window_seconds":3.0},
                    "chosen_channels": names, "network_sha256": multi.sha256_file(npz),
                }
                (directory / f"{stem}.json").write_text(json.dumps(meta))
        return old, new, home / "manifest"

    def calculate(self, home, **kwargs):
        return multi.compute(old_root=home / "old", extra_root=home / "new",
                             manifest_root=home / "manifest", groups=("G01",),
                             n_trials=4, channel_set="nonfrontal", **kwargs)

    def test_expected_five_bands_and_sizes(self):
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            self.make_fixture(home)
            networks, nodes, changes, matrices = self.calculate(home)
            self.assertEqual((len(networks),len(nodes),len(changes),len(matrices)),(10,480,240,2))
            self.assertEqual({r['band'] for r in networks},set(multi.BANDS))
            self.assertEqual({r['task'] for r in networks},set(multi.TASKS))
            self.assertTrue(all(r['trial_count']==4 for r in networks))
            self.assertAlmostEqual(networks[0]['intra_mean'],.2075)
            self.assertAlmostEqual(networks[0]['inter_mean'],.093)
            self.assertAlmostEqual(nodes[0]['within_brain_mean_plv'],.2075)
            self.assertAlmostEqual(nodes[0]['between_brain_mean_plv'],.093)
            self.assertAlmostEqual(changes[0]['delta_intra_node_strength'],.01)
            self.assertAlmostEqual(changes[0]['delta_inter_node_strength'],.005)

    def test_multilayer_has_no_imagined_cross_frequency_edges(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d)
            self.make_fixture(home)
            _,_,_,matrices=self.calculate(home)
            layers, supra, ids, persons, names = matrices[("G01", "pddecision")]
            self.assertEqual(layers.shape,(5,48,48))
            self.assertEqual(supra.shape,(240,240))
            self.assertEqual(len(ids),4)
            self.assertEqual(len(persons),3)
            self.assertEqual(len(names),16)
            for i in range(5):
                sl=slice(i*48,(i+1)*48)
                np.testing.assert_allclose(supra[sl,sl],layers[i])
                for j in range(5):
                    if i!=j:
                        self.assertTrue(np.array_equal(supra[sl,j*48:(j+1)*48],np.zeros((48,48))))

    def test_write_once_and_read_only_sources(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d)
            self.make_fixture(home)
            source = home / "old/G01/G01_pddecision_theta_nonfrontal_matched3s.npz"
            original_sha=multi.sha256_file(source)
            metrics, nodes, changes, matrices = self.calculate(home)
            output=home/"results"
            multi.write_output(output_dir=output,network_rows=metrics,node_rows=nodes,
                               node_deltas=changes,matrices=matrices,groups=("G01",),
                               channel_set="nonfrontal",n_trials=4,
                               old_root=home/"old",extra_root=home/"new")
            self.assertEqual(multi.sha256_file(source),original_sha)
            with np.load(output / "G01_pddecision_fiveband_mean_multiplex.npz",allow_pickle=False) as z:
                self.assertEqual(z['supra_block_diagonal'].shape,(240,240))
            with (output/"node_strengths.csv").open(newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))),480)
            self.assertEqual(json.loads((output/"overview.json").read_text())['inter_frequency_edges'],
                             'zero; not measured and not claimed absent physiologically')
            with self.assertRaises(FileExistsError):
                multi.write_output(output_dir=output,network_rows=metrics,node_rows=nodes,
                                   node_deltas=changes,matrices=matrices,groups=("G01",),
                                   channel_set="nonfrontal",n_trials=4,
                                   old_root=home/"old",extra_root=home/"new")

    def test_missing_file_never_produces_output(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d)
            self.make_fixture(home)
            (home/"new/G01/G01_pddecision_delta_nonfrontal_matched3s.npz").unlink()
            with self.assertRaises(FileNotFoundError):
                self.calculate(home)
            self.assertFalse((home/"results").exists())

    def test_tampered_source_hash_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d)
            self.make_fixture(home)
            path=home/"old/G01/G01_pdfeedback_alpha_nonfrontal_matched3s.npz"
            with path.open('ab') as f:
                f.write(b'tampered')
            with self.assertRaisesRegex(ValueError,'SHA256'):
                self.calculate(home)

    def test_cross_band_trial_alignment_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d)
            self.make_fixture(home)
            path=home/"new/G01/G01_pddecision_gamma_nonfrontal_matched3s.npz"
            with np.load(path,allow_pickle=False) as z:
                content={k:z[k] for k in z.files}
            content['trial_ids'] = content['trial_ids']+100
            np.savez_compressed(path,**content)
            meta=path.with_suffix('.json')
            doc=json.loads(meta.read_text())
            doc['network_sha256']=multi.sha256_file(path)
            meta.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError,'Misaligned'):
                self.calculate(home)

    def test_cross_band_behavior_patterns_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d)
            self.make_fixture(home)
            path=home/"new/G01/G01_pddecision_gamma_nonfrontal_matched3s.npz"
            with np.load(path,allow_pickle=False) as z:
                content={k:z[k] for k in z.files}
            content['choice_patterns']=np.asarray(['different']*4)
            np.savez_compressed(path,**content)
            meta=path.with_suffix('.json')
            doc=json.loads(meta.read_text())
            doc['network_sha256']=multi.sha256_file(path)
            meta.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError,'Misaligned'):
                self.calculate(home)

    def test_cross_task_channel_alignment_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d)
            self.make_fixture(home)
            path=home/"old/G01/G01_pdfeedback_theta_nonfrontal_matched3s.npz"
            with np.load(path,allow_pickle=False) as z:
                content={k:z[k] for k in z.files}
            changed=content['channel_names'].copy()
            changed[[1,2]]=changed[[2,1]]
            content['channel_names']=changed
            np.savez_compressed(path,**content)
            meta=path.with_suffix('.json')
            doc=json.loads(meta.read_text())
            doc['chosen_channels']=list(changed)
            doc['network_sha256']=multi.sha256_file(path)
            meta.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError,'Misaligned'):
                self.calculate(home)


if __name__ == '__main__':
    unittest.main()
