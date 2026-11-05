"""Synthetic read-only regression checks for the pre-ICA review queue."""
from __future__ import annotations

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'triage_pd_preica_flags.py'
spec = importlib.util.spec_from_file_location('triage_pd_preica_flags', SCRIPT)
assert spec and spec.loader
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def row(channel, *, d='', f='', flat_d=0, flat_f=0, ext_d=0, ext_f=0):
    a, b = mod._parts(d), mod._parts(f)
    return {
        'group': 'G01', 'person': 'G01S01', 'channel': channel,
        'decision_flags': d, 'feedback_flags': f,
        'recurring_both_tasks': ';'.join(sorted(a & b)),
        'as_loaded_flags_either_task': ';'.join(sorted(s for s in a|b if s.endswith('_as_loaded'))),
        'after_average_reference_flags_either_task': ';'.join(sorted(s for s in a|b if not s.endswith('_as_loaded'))),
        'decision_median_ptp_as_loaded_uv_provisional': '123.2',
        'feedback_median_ptp_as_loaded_uv_provisional': '120.0',
        'decision_n_flat_trials_as_loaded': str(flat_d),
        'feedback_n_flat_trials_as_loaded': str(flat_f),
        'decision_n_extreme_trials_as_loaded': str(ext_d),
        'feedback_n_extreme_trials_as_loaded': str(ext_f),
    }


class PreIcaTriageTests(unittest.TestCase):
    def test_frontal_amplitude_does_not_become_bad_channel(self):
        r = row('Fp1', d='persistent_extreme_as_loaded', f='persistent_extreme_as_loaded', ext_d=40, ext_f=39)
        queue, summary = mod.triage([r])
        self.assertEqual(queue[0]['review_priority'], 2)
        self.assertIn('frontal_ocular_or_muscle_confound_possible', queue[0]['reason_tags'])
        self.assertIn('NOT_BAD_CHANNEL_CLASSIFICATION', summary['status'])

    def test_flat_signal_prioritized_over_reference_only(self):
        rows = [row('C3', d='persistent_near_flat_as_loaded', f='persistent_near_flat_as_loaded', flat_d=35),
                row('Fz', d='across_channel_amplitude_anomaly_after')]
        queue, _ = mod.triage(rows)
        self.assertEqual([x['channel'] for x in queue], ['C3', 'Fz'])
        self.assertEqual([x['review_priority'] for x in queue], [1, 4])

    def test_nonfrontal_extreme_priority(self):
        queue, _ = mod.triage([row('O1', d='persistent_extreme_as_loaded', ext_d=25)])
        self.assertEqual(queue[0]['review_priority'], 1)
        self.assertIn('nonfrontal_signal_requires_visual_review', queue[0]['reason_tags'])

    def test_read_rejects_duplicate_and_incorrect_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rows.csv'
            rows = [row('C3'), row('C3')]
            with path.open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader(); w.writerows(rows)
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                mod.read_audit(path, require_complete=False)
            rows = [row('C3', d='persistent_extreme_as_loaded')]
            rows[0]['as_loaded_flags_either_task'] = ''
            with path.open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader(); w.writerows(rows)
            with self.assertRaisesRegex(ValueError, 'raw flags'):
                mod.read_audit(path, require_complete=False)

    def test_full_audit_incomplete_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rows.csv'
            rows = [row('C3')]
            with path.open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader(); w.writerows(rows)
            with self.assertRaisesRegex(ValueError, 'Expected every group'):
                mod.read_audit(path)


if __name__ == '__main__':
    unittest.main()
