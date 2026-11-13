"""Regression tests for five independent, group-held-out frequency-only runs."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_pd_singleband_transformer as sb
from run_pd_five_band_transformer import GroupTrials, fixed_group_split
from multibrain_eeg_connectomics.models.frequency_tokens import BANDS, FEATURE_DIM, VIEWS


def samples_fixture(n_trials=4):
    rng = np.random.default_rng(112)
    result = {}
    for i, group in enumerate(sb.GROUPS):
        features = rng.normal(0, 0.3, (n_trials, 5, FEATURE_DIM)).astype(np.float32)
        # Make every band discriminative but not perfectly separated.
        y = np.array([0, 1] * (n_trials // 2) + ([0] if n_trials % 2 else []), dtype=np.int64)
        features[:, :, :48] += y[:, None, None] * .25
        result[group] = GroupTrials(group=group, task="pddecision",
            ids=tuple(range(1,n_trials+1)), choices=tuple("CCD" if v else "CDD" for v in y),
            features=features, labels=y, hashes={"synthetic": {"group": group}})
    return result


class SingleBandTransformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_only_one_band_nonzero_all_five(self):
        rng = np.random.default_rng(10)
        x = rng.normal(size=(7, 5, FEATURE_DIM)).astype("f")
        old = x.copy()
        for band in BANDS:
            for view in VIEWS:
                result = sb.isolate_band(x, band, view)
                self.assertEqual(result.shape, x.shape)
                j = BANDS.index(band)
                np.testing.assert_array_equal(result[:, np.arange(5) != j], 0)
                if view == "full":
                    np.testing.assert_array_equal(result[:, j], x[:, j])
                if view == "inter":
                    self.assertTrue(np.all(result[:, j, :48] == 0))
                    self.assertTrue(np.all(result[:, j, 96:99] == 0))
                if view == "within":
                    self.assertTrue(np.all(result[:, j, 48:96] == 0))
                    self.assertTrue(np.all(result[:, j, 99:] == 0))
        np.testing.assert_array_equal(x, old)

    def test_bad_band_and_shape_fail(self):
        with self.assertRaises(ValueError):
            sb.isolate_band(np.ones((3, 5, FEATURE_DIM)), "unknown")
        with self.assertRaises(ValueError):
            sb.isolate_band(np.ones((3, 3, FEATURE_DIM)), "theta")
        bad = np.ones((2, 5, FEATURE_DIM)); bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            sb.isolate_band(bad, "theta")

    def test_train_only_normalizer_masked_other_bands(self):
        x = np.zeros((20, 5, FEATURE_DIM), dtype=np.float32)
        x[:, 2, :] = np.arange(20)[:, None]
        norm = sb.TrainOnlyStandardizer().fit(x)
        z = norm.transform(x)
        sb._verify_masked(z, "alpha", "full")
        self.assertTrue(np.all(norm.mean[np.arange(5) != 2] == 0))
        z[0, 0, 0] = 5
        with self.assertRaisesRegex(RuntimeError, "Other frequency"):
            sb._verify_masked(z, "alpha", "full")
        within = sb.isolate_band(x, "alpha", "within")
        norm = sb.TrainOnlyStandardizer().fit(within)
        sb._verify_masked(norm.transform(within), "alpha", "within")

    def test_original_transformer_architecture_and_gradient_retained(self):
        from multibrain_eeg_connectomics.models.single_layer_encoder import SingleLayerFrequencyTransformer
        net = SingleLayerFrequencyTransformer()
        self.assertEqual(len(net.encoder.layers), 1)
        x = torch.randn(4, 5, FEATURE_DIM)
        x[:, :2, :] = 0; x[:, 3:, :] = 0
        out = net(x)
        self.assertEqual(out.shape, (4, 2))
        torch.nn.functional.cross_entropy(out, torch.tensor([0, 1, 1, 0])).backward()
        self.assertIsNotNone(net.encoder.layers[0].self_attn.in_proj_weight.grad)

    def test_all_splits_group_isolated(self):
        for g in sb.GROUPS:
            train, val, test = fixed_group_split(g)
            self.assertEqual(len(train), 9)
            self.assertNotIn(val, train)
            self.assertNotIn(test, train)

    def test_real_training_fold_replay_and_no_overwrite(self):
        samples = samples_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            result = sb.run_fold(samples=samples, heldout="G01", band="gamma",
                                 output_root=output, models=("transformer",), views=("full",),
                                 epochs=2, patience=2, batch_size=8, learning_rate=.002)
            self.assertEqual(len(result), 2)
            fold = output / "gamma" / "heldout_G01"
            conf = sb._configuration(task="pddecision", band="gamma", models=("transformer",),
                                     views=("full",), seed=2026, epochs=2, patience=2,
                                     batch_size=8, lr=.002)
            scores, preds = sb.verify_fold(folder=fold, samples=samples, band="gamma",
                                            config=conf, expected_models=("transformer",),
                                            expected_views=("full",))
            self.assertEqual(len(preds), 8)
            self.assertEqual(len(scores), 2)
            self.assertEqual({r["model"] for r in preds}, {"transformer", "train_prior"})
            with np.load(fold / "normalizer_full.npz") as z:
                self.assertEqual(str(z["active_band"]), "gamma")
                self.assertTrue(np.all(z["mean"][:4] == 0))
            manifest = json.loads((fold / "manifest.json").read_text())
            self.assertEqual(manifest["train_groups"], list(fixed_group_split("G01")[0]))
            with self.assertRaises(FileExistsError):
                sb.run_fold(samples=samples, heldout="G01", band="gamma",
                            output_root=output, models=("transformer",), views=("full",),
                            epochs=1)

    def test_detect_modified_source_and_prediction(self):
        samples = samples_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            sb.run_fold(samples=samples, heldout="G01", band="delta",
                        output_root=output, models=("linear",), views=("within",),
                        epochs=1, patience=1)
            fold = output / "delta" / "heldout_G01"
            conf = sb._configuration(task="pddecision", band="delta", models=("linear",),
                                     views=("within",), seed=2026, epochs=1,
                                     patience=1, batch_size=64, lr=.001)
            original = samples["G03"].hashes
            samples["G03"].hashes["synthetic"]["group"] = "injected"
            with self.assertRaisesRegex(ValueError, "provenance"):
                sb.verify_fold(folder=fold, samples=samples, band="delta", config=conf,
                               expected_models=("linear",), expected_views=("within",))
            samples["G03"].hashes["synthetic"]["group"] = "G03"
            with (fold / "test_predictions.csv").open("a") as f:
                f.write("tampering\n")
            with self.assertRaisesRegex(ValueError, "Tampered"):
                sb.verify_fold(folder=fold, samples=samples, band="delta", config=conf,
                               expected_models=("linear",), expected_views=("within",))

    def test_summary_requires_all_eleven_folds(self):
        samples = samples_fixture()
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            sb.run_fold(samples=samples, heldout="G01", band="theta", output_root=output,
                        models=("linear",), views=("full",), epochs=1)
            with self.assertRaises(FileNotFoundError):
                sb.make_summary(task_root=output, samples=samples, bands=("theta",),
                                models=("linear",), views=("full",),
                                config_values=dict(task="pddecision", models=("linear",),
                                                   views=("full",), seed=2026, epochs=1,
                                                   patience=8, batch_size=64, lr=.001))

    def test_all_five_bands_full_aggregate_and_resume(self):
        samples = samples_fixture(n_trials=40)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            models, views = ("linear",), ("full",)
            for band in BANDS:
                for heldout in sb.GROUPS:
                    sb.run_fold(samples=samples, heldout=heldout, band=band,
                                output_root=output, models=models, views=views,
                                epochs=1, patience=1, batch_size=64)
            conf = dict(task="pddecision", models=models, views=views, seed=2026,
                        epochs=1, patience=1, batch_size=64, lr=.001)
            table = sb.make_summary(task_root=output, samples=samples, bands=BANDS,
                                    models=models, views=views, config_values=conf)
            self.assertEqual(len(table), 6)  # train prior + five separate band runs
            self.assertEqual({r["band"] for r in table if r["source"] == "single_band"}, set(BANDS))
            self.assertTrue(all(r["n_test"] == 440 for r in table))
            self.assertTrue(all(r["groups_with_two_classes"] == 11 for r in table))
            comparison = output / "aggregate" / "single_band_comparison.csv"
            prediction = output / "aggregate" / "single_band_predictions.csv"
            self.assertTrue(comparison.exists())
            with prediction.open(newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 5 * 440)
            sb.make_summary(task_root=output, samples=samples, bands=BANDS,
                            models=models, views=views, config_values=conf)
            self.assertRaises(ValueError, sb.make_summary, task_root=output,
                              samples=samples, bands=BANDS, models=models, views=views,
                              config_values={**conf, "seed": 1000})

    def test_plot_reads_actual_predictions_and_requires_complete_groups(self):
        import plot_pd_singleband_transformer as plotting
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            comparison = root / "comparison.csv"
            predictions = root / "predictions.csv"
            with comparison.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["source", "band", "model", "view", "accuracy", "balanced_accuracy"])
                writer.writeheader()
                for band in BANDS:
                    writer.writerow(dict(source="single_band", band=band, model="transformer",
                                         view="full", accuracy=".7", balanced_accuracy=".6"))
            with predictions.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["band", "model", "view", "heldout_group",
                                                          "true_majority_C", "predicted_majority_C"])
                writer.writeheader()
                for band in BANDS:
                    for group in sb.GROUPS:
                        for trial in range(40):
                            writer.writerow(dict(band=band, model="transformer", view="full",
                                                 heldout_group=group, true_majority_C=trial % 2,
                                                 predicted_majority_C=trial % 2))
            figures = plotting.plot_results(comparison=comparison, predictions=predictions,
                                            outdir=root / "figures")
            self.assertEqual(len(figures), 2)
            self.assertTrue(all(p.exists() and p.stat().st_size > 0 for p in figures))
            self.assertTrue(all(p.with_suffix(".svg").exists() for p in figures))

    def test_pooled_vs_one_class_macro_and_original_metrics(self):
        rows=[]
        for i, group in enumerate(sb.GROUPS):
            y = [0, 1, 0, 1] if i < 7 else [1, 1, 1, 1]
            for t, actual in enumerate(y):
                rows.append(dict(heldout_group=group, true_majority_C=str(actual),
                                 probability_majority_C=str(.8 if actual else .2)))
        with self.assertRaisesRegex(ValueError, "Expected 440"):
            sb._summary_row(source="test",band="theta",model="transformer",view="full", rows=rows)
        rows=[]
        for group in sb.GROUPS:
            for t in range(40):
                label = 1 if group in ("G02", "G04", "G07", "G10") else t % 2
                rows.append(dict(heldout_group=group, true_majority_C=str(label),
                                 probability_majority_C=str(.9 if label else .1)))
        summary = sb._summary_row(source="test",band="theta",model="transformer",view="full", rows=rows)
        self.assertEqual(summary["correct"], 440)
        self.assertEqual(summary["groups_with_two_classes"], 7)
        self.assertEqual(summary["balanced_accuracy"], 1)


if __name__ == "__main__":
    unittest.main()
