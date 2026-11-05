# Five-band exploratory EEG multiplex: Delta, Theta, Alpha, Beta, Gamma

This **does not fit/apply ICA**, recompute PLV, or overwrite earlier results. It reads the already saved, equal-length 3-second PLV networks:

- `outputs/plv_ica_provisional/v1_eye0_p95_provisional_matched3s/` — Theta, Alpha, Beta (66 matrices across groups/tasks)
- `outputs/plv_ica_provisional/v1_eye0_p95_provisional_matched3s_delta_gamma/` — Delta, Gamma (44 matrices across groups/tasks)
- `data/derivatives/pd_ica_provisional/v1_eye0_p95_provisional/` — per-group provenance manifests

## Run in the existing project root (macOS zsh)

```bash
unzip ~/Downloads/pd_five_band_multilayer.zip -d .
PYTHONPATH=src:. python3 -m unittest discover -s tests -p test_pd_five_band_multilayer.py -v
PYTHONPATH=src python3 scripts/build_pd_five_band_multilayer.py
```

**Defaults:** 11 groups × 2 tasks, 40 trials, 3 participants × 16 retained channels, and five frequency layers. No input data or approvals are modified. Existing destination causes an error (no overwrite). The script computes and checks all data before writing its own files.

## Outputs

`outputs/multilayer_ica_provisional/v1_eye0_p95_provisional_matched3s_5band_nonfrontal/`

- `Gxx_pddecision_fiveband_mean_multiplex.npz` and `Gxx_pdfeedback_fiveband_mean_multiplex.npz`: **22 files**. Each has `layer_adjacencies` `(5,48,48)`, `supra_block_diagonal` `(240,240)`, and matching trial, participant and channel identifiers. Each layer adjacency is the average of 40 trial-level PLV matrices. **All inter-frequency blocks are zero because they have not been measured, not because real cross-frequency coupling is absent**. There is no arbitrary omega/interlayer coupling.
- `band_network_metrics.csv`: 110 rows (group × task × band), comparing descriptive intra-/inter-brain mean PLV.
- `node_strengths.csv`: 5,280 rows (group × task × band × 48 nodes). Each node's within-brain and between-brain strength sums and **normalized mean PLV** (15 same-brain neighbours vs 32 other-brain neighbours). Self-connections are excluded.
- `paired_node_deltas.csv`: 2,640 rows (group × band × 48 nodes) of Feedback−Decision changes in normalized node strength, **descriptive, no node-level statistical testing**.
- `overview.json`: source paths, hashes of generated NPZs, band definitions and methodological warnings.

The program validates **all 110 network files** against stored SHA256 hashes, checks source ICA manifest hash, metadata/provisional status, matrix dimensions/ranges/symmetry, channel order, trial and participant identifiers, and reproduces stored intra/inter means from adjacencies. Failure stops before publishing output.

## Scientific scope and limitations

- The representation is a **five-frequency-layer multiplex** with three-brain 48-node PLV networks within each frequency layer. An identity coupling (same EEG sensor across frequency layers) would be a **model assumption**; true cross-frequency coupling is **not measured** by same-frequency PLV. No such coupling is fabricated here.
- Full dense weighted PLV adjacency ≠ binary density, independent neural edges or inferred causal links. Raw PLV contains a nonzero finite-window bias.
- Delta 1–4 Hz has only **1 second effective Hilbert phase** after edge trimming on the matched 3-second epoch; 1 Hz high-pass also affects Delta. Treat it as exploratory/fragile.
- Gamma 30–45 Hz is susceptible to residual EMG; ICA exclusions were provisional, not manually approved.
- Three different acquisition devices' sample-accurate synchronization, event alignment, physical amplitude scaling, and control of common stimulus or volume conduction remain unverified. Do not interpret this multiplex as confirmed neural inter-brain synchronization.
- Statistical comparisons of all five bands should use the **triad as the independent unit (n=11)**, not the 40 trials or 48 nodes as independent samples. The source exploratory signflip/Holm-10 analysis exists separately; this package does **not** perform additional tests.

The 8 dedicated tests and 51 total local tests passed on **synthetic fixtures / code in the creation environment**. Real 110-network output can only be verified after running on the computer hosting the generated PLV files.
