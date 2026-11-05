"""Synthetic-only, real-source-contract tests for the 5-band group BCI."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
sys.path.insert(0, str(HERE / "tests"))
import test_pd_five_band_multilayer as test_multi
import build_pd_five_band_multilayer as multi
import run_pd_five_band_transformer as run
from multibrain_eeg_connectomics.models.frequency_tokens import (
    FEATURE_DIM, TrainOnlyStandardizer, behavior_labels, mask_view, plv_to_tokens,
)
from multibrain_eeg_connectomics.models.single_layer_encoder import (
    FlattenedLinearBaseline, SingleLayerFrequencyTransformer,
)


class GroupTransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_five_band_token_contract_and_ablations(self):
        x = np.full((2, 5, 48, 48), .2)
        for person in range(3):
            s = slice(person*16, (person+1)*16)
            x[..., s, s] = .6
        for j in range(48):
            x[..., j, j] = 1.0
        tokens = plv_to_tokens(x)
        self.assertEqual(tokens.shape, (2, 5, FEATURE_DIM))
        np.testing.assert_allclose(tokens[..., :48], .6, atol=1e-6)
        np.testing.assert_allclose(tokens[..., 48:96], .2, atol=1e-6)
        np.testing.assert_allclose(tokens[..., 96:99], .6, atol=1e-6)
        np.testing.assert_allclose(tokens[..., 99:], .2, atol=1e-6)
        np.testing.assert_array_equal(mask_view(tokens, "full"), tokens)
        self.assertTrue(np.all(mask_view(tokens, "within")[..., 48:96] == 0))
        self.assertTrue(np.all(mask_view(tokens, "within")[..., 99:] == 0))
        self.assertTrue(np.all(mask_view(tokens, "inter")[..., :48] == 0))
        self.assertTrue(np.all(mask_view(tokens, "inter")[..., 96:99] == 0))
        self.assertFalse(np.shares_memory(tokens, mask_view(tokens, "inter")))

    def test_invalid_plv_fails_closed(self):
        x = np.ones((3, 5, 48, 48))
        x[0, 0, 0, 1] = 1.5
        with self.assertRaises(ValueError):
            plv_to_tokens(x)
        x[0, 0, 0, 1] = .5
        with self.assertRaises(ValueError):
            plv_to_tokens(x)

    def test_original_choices_no_invented_group_outcome(self):
        np.testing.assert_array_equal(behavior_labels(["CCC", "CCD", "DCC", "CDC", "CDD", "DDC", "DCD", "DDD"]),
                                      [1, 1, 1, 1, 0, 0, 0, 0])
        for bad in (["C0D"], ["CD"], ["CCC", ""], []):
            with self.assertRaises(ValueError):
                behavior_labels(bad)

    def test_fixed_split_all_leave_one_group_out_disjoint(self):
        for test in run.GROUPS:
            tr, val, te = run.fixed_group_split(test)
            self.assertEqual(len(tr), 9)
            self.assertEqual(len(set(tr) | {val, te}), 11)
            self.assertNotIn(te, tr)
            self.assertNotIn(val, tr)
            self.assertNotEqual(val, te)

    def test_train_only_normalization_does_not_peek_test(self):
        train = np.ones((5, 5, FEATURE_DIM), dtype=np.float32)
        train[1:] *= 2
        test = np.ones((4, 5, FEATURE_DIM), dtype=np.float32)*1000
        scale = TrainOnlyStandardizer().fit(train)
        old_mean = scale.mean.copy()
        out = scale.transform(test)
        self.assertTrue(np.array_equal(old_mean, scale.mean))
        self.assertTrue(np.all(np.abs(out) <= 8))
        self.assertAlmostEqual(float(scale.mean[0, 0]), 1.8, places=4)
        with self.assertRaises(RuntimeError):
            TrainOnlyStandardizer().transform(test)

    def test_original_token_encoder_layers_and_backward(self):
        model = SingleLayerFrequencyTransformer(hidden=32, heads=4, dropout=0)
        self.assertEqual(len(model.encoder.layers), 1)
        self.assertEqual(tuple(model.position_embedding.shape), (1, 5, 32))
        x = torch.randn(3, 5, FEATURE_DIM)
        logits, embedding = model(x, return_embedding=True)
        self.assertEqual(tuple(logits.shape), (3, 2))
        self.assertEqual(tuple(embedding.shape), (3, 32))
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 0])).backward()
        self.assertIsNotNone(model.input_projection.weight.grad)
        self.assertIsNotNone(model.encoder.layers[0].self_attn.in_proj_weight.grad)
        self.assertIsNotNone(model.position_embedding.grad)
        model.eval()
        attn = model.attention_maps(x)
        self.assertEqual(tuple(attn.shape), (3, 5, 5))
        np.testing.assert_allclose(attn.sum(dim=-1).numpy(), np.ones((3, 5)), atol=1e-5)
        baseline = FlattenedLinearBaseline()
        self.assertEqual(tuple(baseline(x).shape), (3, 2))
        with self.assertRaises(ValueError):
            model(torch.zeros(2, 4, FEATURE_DIM))

    def test_one_class_train_is_rejected(self):
        x = np.zeros((10, 5, FEATURE_DIM), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "one class"):
            run.train_one(train_x=x, train_y=np.zeros(10, dtype=int),
                          val_x=x, val_y=np.zeros(10, dtype=int),
                          test_x=x, model_name="transformer", seed=2026, epochs=1)

    def test_auroc_and_single_class_reporting(self):
        m = run.metrics(np.array([0, 1, 0, 1]), np.array([.2, .8, .3, .7]))
        self.assertEqual(m["auroc"], 1)
        self.assertEqual(m["balanced_accuracy"], 1)
        m = run.metrics(np.array([1, 1]), np.array([.5, .9]))
        self.assertIsNone(m["auroc"])
        self.assertIsNone(m["balanced_accuracy"])

    @staticmethod
    def make_fixture(home: Path, count: int = 11, trials: int = 4):
        helper = test_multi.MultiLayerTests()
        groups = run.GROUPS[:count]
        for g in groups:
            helper.make_fixture(home, group=g, trials=trials)
            for task in multi.TASKS:
                for band in multi.BANDS:
                    root = home / ("new" if band in ("delta", "gamma") else "old")
                    path = root / g / f"{g}_{task}_{band}_nonfrontal_matched3s.npz"
                    with np.load(path, allow_pickle=False) as archive:
                        arrays = {k: archive[k] for k in archive.files}
                    # C/D behavioral labels have both classes for every group.
                    arrays["choice_patterns"] = np.asarray(["CCC", "DDD", "CCD", "DDC"][:trials])
                    np.savez_compressed(path, **arrays)
                    meta_path = path.with_suffix(".json")
                    meta = json.loads(meta_path.read_text())
                    meta["network_sha256"] = multi.sha256_file(path)
                    meta_path.write_text(json.dumps(meta))
        return {g: run.load_group(group=g, task="pddecision", old_root=home/"old",
                                  extra_root=home/"new", manifest_root=home/"manifest",
                                  n_trials=trials) for g in groups}

    def test_verified_trial_level_loader_and_hash_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            samples = self.make_fixture(home, count=1)
            s = samples["G01"]
            self.assertEqual(s.features.shape, (4, 5, 102))
            np.testing.assert_array_equal(s.labels, [1, 0, 1, 0])
            self.assertEqual(len(s.hashes), 6)
            original = home / "old/G01/G01_pddecision_theta_nonfrontal_matched3s.npz"
            with original.open("ab") as f:
                f.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                run.load_group(group="G01", task="pddecision", old_root=home/"old",
                               extra_root=home/"new", manifest_root=home/"manifest", n_trials=4)

    def test_two_models_end_to_end_fold_and_write_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            samples = self.make_fixture(home)
            out = home / "results"
            source = home / "old/G01/G01_pddecision_alpha_nonfrontal_matched3s.npz"
            sha = multi.sha256_file(source)
            scores = run.run_fold(samples=samples, heldout="G01", output_root=out,
                                  models=("linear", "transformer"), views=("full",),
                                  seed=77, epochs=2, patience=2, batch_size=16,
                                  learning_rate=.002)
            self.assertEqual(len(scores), 3)
            folder = out / "heldout_G01"
            manifest = json.loads((folder / "manifest.json").read_text())
            self.assertEqual(manifest["locked_test_group"], "G01")
            self.assertEqual(manifest["validation_group"], "G02")
            self.assertNotIn("G01", manifest["train_groups"])
            self.assertNotIn("G02", manifest["train_groups"])
            with (folder / "test_predictions.csv").open(newline="") as f:
                predictions = list(csv.DictReader(f))
            self.assertEqual(len(predictions), 12)
            self.assertEqual(set(r["heldout_group"] for r in predictions), {"G01"})
            self.assertEqual(multi.sha256_file(source), sha)
            agg = run.summarize(root=out, require_complete=False)
            self.assertEqual(len(agg), 3)
            with np.load(folder / "attention_full.npz", allow_pickle=False) as z:
                self.assertEqual(z["attention"].shape, (4, 5, 5))
                np.testing.assert_array_equal(z["band_names"], multi.BANDS)
            with self.assertRaises(FileExistsError):
                run.run_fold(samples=samples, heldout="G01", output_root=out,
                             models=("linear",), views=("full",), seed=77,
                             epochs=1, patience=1, batch_size=16, learning_rate=.002)


if __name__ == "__main__":
    unittest.main()
