"""Synthetic-fixture validation; NO real EEG or model results embedded."""
import csv
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT=Path(__file__).resolve().parents[1]/"scripts"/"plot_pd_fiveband_results.py"
spec=importlib.util.spec_from_file_location("pd_figures",SCRIPT)
plot=importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)


def write_csv(path,rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def fixtures(root):
    rng=np.random.default_rng(56)
    models=root/"pddecision"
    for i,g in enumerate(plot.GROUPS):
        f=models/f"heldout_{g}";f.mkdir(parents=True)
        true=np.array([1]* (20+(i%4)*5)+[0]*(20-(i%4)*5))
        choices=["CCC" if y==1 else "DDD" for y in true]
        rows=[]
        for model,view in plot.ARMS:
            for j,y in enumerate(true):
                if model=="train_prior":p=.82
                elif model=="transformer":p=.93 if y==1 else .07
                else:p=.65 if y==1 else .35
                # Add a couple of errors on heldout groups; retain ROC 2-class
                if model=="transformer" and j%25==0:p=1-p
                rows.append({"heldout_group":g,"trial_id":j+1,"choice_pattern":choices[j],
                             "model":model,"view":view,"true_majority_C":int(y),
                             "predicted_majority_C":int(p>=.5),"probability_majority_C":p})
        file=f/"test_predictions.csv";write_csv(file,rows)
        (f/"manifest.json").write_text(json.dumps({"locked_test_group":g,"test_predictions_sha256":plot.sha256(file)}))
        np.savez_compressed(f/"attention_full.npz",attention=np.full((40,5,5),.2),
                            trial_ids=np.arange(1,41),band_names=np.asarray(plot.BANDS))
    others=root/"other"
    control=[{"arm":name,"rep":n,"pooled_balanced_accuracy":val}
             for name,rep_vals in {"original_transformer_full":[.93],"original_transformer_inter":[.91],
                                   "shuffled_labels_transformer_full":[.58,.6,.55],
                                   "shuffled_labels_transformer_inter":[.61,.57,.63],
                                   "trial_index_only":[.50]}.items()
             for n,val in enumerate(rep_vals)]
    write_csv(others/"controls.csv",control)
    null=[];summ=[]
    for view in ("full","inter"):
        for method in ("within_group_permutation","within_group_nonzero_circular_shift"):
            vals=rng.normal(.62,.04,150)
            null.extend({"view":view,"method":method,"pooled_balanced_accuracy":float(v)} for v in vals)
            summ.append({"view":view,"method":method,"observed_pooled_balanced_accuracy":.92,
                         "null_q95_pooled_balanced_accuracy":float(np.quantile(vals,.95))})
    write_csv(others/"alignment"/"alignment_null_distributions.csv",null)
    write_csv(others/"alignment"/"alignment_summary.csv",summ)
    plv=[];topology=[]
    for g in plot.GROUPS:
        for band in plot.BANDS:
            plv.append({"group":g,"band":band,"delta_intra":.006,"delta_inter":-.002})
            topology.append({"group":g,"band":band,"delta_mean_brain_strength":.006,
                             "delta_triad_mean_strength":.004})
    write_csv(others/"plv"/"triad_paired_deltas.csv",plv)
    write_csv(others/"topology"/"paired_triad_topology_deltas.csv",topology)
    return models,others


class FiguresTests(unittest.TestCase):
    def test_roc_perfect_and_imbalanced(self):
        fpr,tpr,auc=plot.roc_points(np.array([1,1,0,0]), np.array([.9,.8,.2,.1]))
        self.assertAlmostEqual(auc,1)
        self.assertEqual(fpr[0],0)
        self.assertEqual(tpr[-1],1)
        y=np.array([1,1,1,0]);p=np.array([.8,.8,.8,.8])
        self.assertAlmostEqual(plot.summary(y,p)["balanced_accuracy"],.5)

    def test_missing_input_fails_not_faked(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                plot.load_predictions(Path(tmp))

    def test_end_to_end_and_source_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);models,others=fixtures(root)
            src=models/"heldout_G01"/"test_predictions.csv"
            h=plot.sha256(src)
            dest=root/"figures"
            files,skipped=plot.generate(models,dest,
                                        controls=others/"controls.csv",
                                        alignment=others/"alignment",
                                        plv=others/"plv",topology=others/"topology")
            self.assertEqual(len(files),10)
            self.assertFalse(skipped)
            for name in files:
                self.assertGreater((dest/name).stat().st_size,4000)
                self.assertTrue((dest/name.replace(".png",".svg")).is_file())
            manifest=json.loads((dest/"figures_manifest.json").read_text())
            self.assertEqual(manifest["n_heldout_trial_predictions"],440)
            self.assertEqual(plot.sha256(src),h)
            with self.assertRaises(FileExistsError):
                plot.generate(models,dest)

    def test_source_hash_tamper_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);models,others=fixtures(root)
            file=models/"heldout_G01"/"test_predictions.csv"
            file.write_text(file.read_text().replace("0.93","0.92",1))
            with self.assertRaisesRegex(ValueError,"checksum"):
                plot.load_predictions(models)

    def test_optional_data_may_be_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);models,_=fixtures(root)
            files,skipped=plot.generate(models,root/"images",
                controls=root/"missing_controls.csv",alignment=root/"missing_alignment",
                plv=root/"missing_plv",topology=root/"missing_topology")
            self.assertEqual(len(files),6)
            self.assertEqual(len(skipped),4)


if __name__=="__main__":unittest.main()
