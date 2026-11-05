# Exploratory weighted five-band topology (11 triads)

This package uses **only** the 22 pre-existing `*_fiveband_mean_multiplex.npz` files. It does not run ICA, Hilbert/PLV, change source files, or create any inter-frequency edge. Inputs must come from the 40-trial, 3-second matched exploratory branch, **16 EEG channels × 3 brains × 5 bands**.

Run from the repository root on the Mac:

```bash
unzip ~/Downloads/pd_five_band_topology.zip -d .
PYTHONPATH=src:. python3 -m unittest discover -s tests -p test_pd_five_band_topology.py -v
PYTHONPATH=src python3 scripts/analyze_pd_five_band_topology.py
```

Source (read-only):

`outputs/multilayer_ica_provisional/v1_eye0_p95_provisional_matched3s_5band_nonfrontal/`

Destination (new, cannot overwrite):

`outputs/topology_ica_provisional/v1_eye0_p95_provisional_matched3s_5band_nonfrontal_weighted_topology_v1/`

## Output files

- `band_topology.csv` — 110 rows (`group × task × band`) with **three 48-node triad metrics** and **three mean-within-brain metrics**.
- `participant_within_brain_topology.csv` — 330 rows (`group × task × band × brain`) with individual 16-channel within-brain topology; these are **not 33 statistically independent triads**.
- `paired_triad_topology_deltas.csv` — 55 rows (`group × band`) of Feedback minus Decision differences for six metrics.
- `exploratory_topology_signflip_holm30.csv` — 30 exploratory tests: 5 bands × 6 metrics, **exact, two-sided, paired sign-flip at n=11 triads**, Holm correction across all 30 comparisons.
- `overview.json` — source provenance, metric definitions, caveats.

### Precisely defined graph metrics

PLV edge weights `w` are in `[0,1]`; diagonal entries are excluded. No binary sparsification and no arbitrary PLV threshold are used. Each frequency layer is a fully/near-fully connected **weighted** graph (nominal node density is therefore uninformative).

- **Mean strength**: average over nodes of `sum_{j != i} w_ij / (N - 1)`. On an undirected graph, this equals mean off-diagonal PLV.
- **Onnela weighted clustering**: for each node, the sum of the cube roots `(w_ij w_ik w_jk)^(1/3)` over ordered closed-neighbor pairs, divided by `k_i(k_i-1)`, then averaged over all nodes. PLV weights already lie in `[0,1]`. Zero-weight edges are treated as absent. Weighted clustering is **not a weight-independent measure of segregation** in these dense graphs.
- **Weighted global efficiency**: average reciprocal weighted shortest-path length over ordered distinct pairs; edge length `1/w` for positive PLV and infinite otherwise. Disconnected pairs contribute zero. This statistic may be very similar to mean PLV when the graph is dense.

Whole-triad 48-channel graph metrics include cross-brain PLV edges; average-within-brain metrics use only each subject's 16×16 block and average the three subject values *within each triad* before inferential tests. This separates the two scopes without claiming that subjects/nodes/trials are independent.

All metrics are evaluated on **mean 40-trial adjacency matrices**. Because clustering/efficiency are nonlinear, these differ from metrics averaged across per-trial networks; interpret as mean-network topology.

### Interpretation limits

- **Exploratory only:** provisional ICA exclusions, no final manual approval; Delta may be unreliable (short effective phase), Gamma susceptible to EMG, sample-accurate inter-device synchronization and common-event-clock alignment unverified.
- PLV strength, weighted clustering and weighted efficiency **all change with the global weight distribution**. A significant result does **not** alone show topology-specific segregation/integration. For topology beyond mean PLV, weighted null controls/surrogates should be a separate predefined follow-up.
- Five frequency layers remain block diagonal with **no observed cross-frequency links**; never measure global efficiency or clustering of the 240×240 block-diagonal supra matrix as if it represented measured cross-band interactions.
- This analysis does not test individual node locations for statistical significance or make causal claims.

## Integrity checks

The script checks the source overview and all 22 NPZ hashes, exact layer count, node counts, band ordering, trial/participant/channel metadata, matrix symmetry, valid PLV ranges, diagonal, and that the 240×240 supra has **zero unmeasured interlayer blocks**. It refuses existing destination and writes only after all calculations complete.

Eight new synthetic/contract tests and 59 current project tests passed on the artifact-creation environment. The **real data** can only be analyzed on the user's computer where the saved multilayer NPZs reside.
