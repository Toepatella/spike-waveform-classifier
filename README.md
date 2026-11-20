# Spike waveform classifier

Data live outside the repo, in `C:\Users\tonyt\spike-data` or the folder named by the
`SPIKE_DATA_DIR` environment variable (`DATA_DIR` in `load_data.py`). Each session is a folder
named as in `sessions.py`, with one subfolder per probe holding `Postcuration_Analyzer.zarr`,
`quality_metrics.csv`, `Anatomical_limits.pkl` and `Broadband_rec.zarr`.

`uv run main.py` runs every step on every session listed in `sessions.py`. Each step reads the
outputs of the steps before it. For each session, in order (`uv run <script>.py <session>` runs one
step alone):

1. `provenance.py`: every processing step recorded in the data files, saved as `outputs/processing_<session>.txt`.
2. `good_cells.py`: picks good cells, saves `outputs/good_cells_<session>.csv` and metric histograms.
3. `plot_waveforms.py`: sparse waveform plots of good, upward, rejected and flagged units.
4. `features.py`: waveform features of every unit, saved as `outputs/features_<session>.csv`, with waveform vectors and QC figures.
5. `firing.py`: firing rate and LvR outside the artifact windows, saved as `outputs/firing_<session>.csv`.
6. `report.py`: narrow shares per area for every version, saved as `outputs/narrow_shares_<session>.csv`.
7. `reliability.py`: split-half reliability of each feature per area, saved as `outputs/feature_reliability_<session>.csv`.

Then, for the listed sessions together (`uv run <script>.py` runs one step alone):

8. `chain_check.py`: the processing chain of each session listed after the first, against the first session's.
9. `classes.py`: the fits, their readings, each unit's class, the model file and the figures.
10. `class_outside.py`: how the classes differ in rate, LvR, SNR, the nine waveform features listed in `methods.md` and position along the probe; the axon-like units in PFC; how far the two analyses agree.
11. `held_out.py`: each session left out in turn.
12. `results.py`: the results as one table and in words.

`methods.md` gives the rules of the class analysis. `uv run pytest` runs the tests in `tests/` on
synthetic waveforms, spike trains and units; they need no recordings and take a few minutes.
`uv run checks.py` compares the outputs with the reviewed copies and recounts them independently,
printing PASS, FAIL or SKIP for each check.

`outputs/` and `reference/` are not tracked by git, except `outputs/class_calibration.csv` and the cell
files in `outputs/class_calibration/`: the class steps read that table, and remaking it takes about
309 process-hours. The folder named by `REVIEWED_DIR` in `checks.py`
holds the tables as they were last reviewed. `checks.py` compares them byte for byte with `outputs/`;
a table that is meant to change gets a new copy there.

## Good-cell rule

A good cell should give a clean average waveform from one neuron:

- contamination (`rp_contamination`, Llobet et al. 2022) below 0.5;
- more than 500 spikes (the average waveforms use up to 500 random spikes);
- SNR at least 3, or a largest deflection of the average template above 30 µV (the
  `amplitude_median` column), so big units on noisy channels still count;
- not a split copy of another unit: two units are taken to be one neuron when their templates are
  more than 0.95 similar and they fire within 1 ms of each other less than 0.3 times as often as
  at lags beyond 10 ms (with at least 2 spikes per 1 ms bin there); of such a group, a piece that
  passes the rule is kept, one passing the strict cut first, then the one with most spikes.

These cuts were recommended with the sorted data. `rp_contamination` compares a unit's spike
pairs 0.2–1 ms apart (`rp_violations`; closer pairs were removed as duplicates) with the number
expected if spikes from other neurons arrived at a steady rate, independent of the unit. When
they rise and fall with the unit's own firing, the score reads high. The expected number grows
with the square of the firing rate, so a unit below about 0.7 Hz passes only with no such pairs.

`rp_contamination_lower` is the lower end of a 95% confidence interval for `rp_contamination`:
the lowest Poisson mean of `rp_violations` consistent with the count (Garwood's exact interval),
put through the same formula. It is not part of the rule; the narrow-share report uses it. A unit
with `rp_contamination` below 0.5 can have `rp_contamination_lower` above 0.20 only with many spikes: about 7,600 or more (2.4 Hz) in
the 52-minute 2026-07-21 session.

`acg_gap` (pairs under 1 ms apart relative to 10–25 ms apart, from the autocorrelogram) and
`nn_hit_rate` (separation from neighbouring units in PCA space, which falls with spike size) are
in the table but not used in the rule.

Positive-going (upward) spikes are likely axonal, so they stay in the table but are left out of
the main analysis. Units with `presence_ratio` below 0.5 (`low_presence`: silent for long
stretches, not just slow) are kept; no version uses the flag.

`near_wm_limit` marks units outside the white matter within 100 µm above its top. The area limits
are estimates, so these may be white-matter units. It is not part of the rule.

The main analysis and two checks are columns in `outputs/good_cells_<session>.csv`:

| Version | Units | Column |
|---|---|---|
| Main | good and downward | `main_analysis` |
| Strict check | as main, but contamination at most 0.1 | `main_analysis_strict` |
| SNR-only check | as main, but SNR at least 3, without the 30 µV clause | `main_analysis_snr_only` |

Each version keeps one piece of each split neuron. The main version was fixed before the
waveform-feature analysis. The narrow-share report gives every version; the class analysis fits the
main and strict versions.

Figure titles show two IDs. `unit` is SpikeInterface's unit ID and `Phy` is the cluster ID
in the Phy files. They differ for about half the units.

## Waveform features

`features.py` measures each downward unit's stored average template (the mean of up to 500
random spikes) on its channel with the largest |value|. The template is first interpolated ×10,
assuming it holds no frequencies above half its sampling rate: SciPy's `resample_poly(trace, 10, 1,
window=("kaiser", 10), padtype="edge")`, a 201-tap filter spanning 10 original samples on each side,
holding the template's end values beyond its ends. The trough is sought around the sorted spike time (the time the
sorter gave the spike, 2.0 ms into each stored template); the other times are measured from the
trough.

- trough: the minimum within 0.3 ms of the sorted spike time;
- baseline: the median of the template's first 0.5 ms. The trace is scaled so the baseline is 0
  and the trough −1;
- post-trough peak: the maximum 0.1–1.5 ms after the trough. Its time is the centre (mean time) of
  the samples in that window at or above 90% of the maximum;
- `trough_to_peak_ms`, and `peak_trough_ratio` (the peak's height over the trough's depth);
- `peak_decay_ms`: from the peak time to the first fall to half the peak's height after its top;
- `repolarization_ms`: from the peak time to the steepest descent after the peak's top, before
  the trace first returns to the baseline;
- `half_width_ms` (width at half the trough depth), and `falling_phase_ms` and `rising_phase_ms`
  (from and to 10% of the trough depth);
- slopes in trough depths per ms: `fall_slope` (steepest descent in the 0.5 ms before the trough),
  `rise_slope` (steepest rise between the trough and the peak) and `recovery_slope` (the steepest
  descent where `repolarization_ms` ends);
- `pre_peak_ratio` and `pre_peak_width_ms`: the largest value in the 1 ms before the trough, and
  its width at half its height.

A landmark that isn't found leaves its features empty and names the reason in `missing`; nothing
is filled in. The exception is `pre_peak_ratio`, which is kept when the trace stays at or below
the baseline before the trough; only `pre_peak_width_ms` is then empty. The codes are `no_trough`,
`no_half_width`, `no_fall_start`, `no_rise_end`, `no_pre_peak`, `no_positive_peak`,
`peak_at_window_start` and `peak_at_window_end` (the peak's top reaches 0.1 or 1.5 ms after the
trough, so part of it may lie outside the search), `decay_outside_window` and `positive_spike`
(upward units, not measured). `channel` is the measured
channel's position in the analyzer's channel list.

`bombcell_non_somatic` marks the non-somatic shape defined by Bombcell (a unit-curation toolbox for
Neuropixels data), with its thresholds converted from samples to ms: a pre-trough peak narrower
than 0.15 ms, at least 0.2 of the trough and 3 times the post-trough peak, before a trough with a
half-width under 0.2 ms.

`outputs/waveform_vectors_<session>.npz` holds each unit's scaled trace from 0.5 ms before to
1.5 ms after the trough, on a 10 µs grid (rows of NaN for upward units).
`outputs/features_<session>_<probe>_<area>.png` shows the trough-to-peak distribution of the
main-analysis units and 12 of their traces with the landmarks marked.

### Slope names

The three slopes are named by where they lie on a downward spike. Other sources name the same
stretches differently, and "repolarization" is used for two different stretches:

| Stretch | `features.py` | Ye et al. 2025, Allen Institute pipeline, SpikeInterface | Trainito et al. 2019, Ardid et al. 2015 | Recording lab's drawing (2026-11-09) |
|---|---|---|---|---|
| Descent into the trough | `fall_slope`, `falling_phase_ms` | no measure | no measure | not drawn |
| Rise from the trough to the peak | `rise_slope`, `rising_phase_ms` | repolarization slope | part of trough-to-peak | depolarization slope (D) |
| Decay after the peak | `recovery_slope`, `peak_decay_ms`, `repolarization_ms` | recovery slope | repolarization time | repolarization slope (R) |

`features.py` takes the steepest point of each stretch on the scaled trace, in trough depths per
ms. The other sources fit a line over a window on the voltage (Ye et al.: 0.3 ms from the trough
and from the peak; SpikeInterface: from the trough to the first sample at or above zero, and
0.7 ms from the peak), so their values are not comparable with these.
`uv run slope_names.py <session>` draws the three stretches on one broad unit of the first
analysed area (`outputs/slope_names_<session>.png`).

## Firing statistics

`firing.py` leaves out the spikes inside the stretches replaced around artifact events (in
2026-07-21: 640 events, ±5 ms each) and the time those stretches cover. `spikes_in_windows` counts
the spikes left out and `time_outside_windows_s` the time outside the stretches. `rate_hz` is the
remaining spikes over that time. `lvr` is the local variation with refractoriness (Shinomoto et al.
2009) over pairs of consecutive intervals, leaving out intervals that span a replaced stretch: near
1 for random firing, lower for regular firing and higher for bursty firing; R = 5 ms is its
refractoriness constant. `lvr_pairs` is the number of interval pairs. The unit table's
`firing_rate` covers the whole session. `outputs/firing_<session>.png` plots LvR against rate for
the main-analysis units.

## Narrow shares

`report.py` gives the share of narrow units (trough-to-peak below 0.40 ms, provisional) per probe
and area, among units with a trough-to-peak, for six versions: the main analysis, the strict
check, the SNR-only check, and the main analysis without the units with `rp_contamination_lower`
above 0.20, without the `near_wm_limit` units, and without the `bombcell_non_somatic` units.
Columns: `units`, `no_ttp` (units without a trough-to-peak), `narrow`, and `narrow_share` (narrow
over units with a trough-to-peak).

## Classes by spike shape

The class analysis runs on every session listed in `sessions.py`, and `methods.md` gives its rules.
Its tables, in `outputs/`:

| File | One row per | Holds |
|---|---|---|
| `class_fits.csv` | analysis, area, version and number of classes | units, units lacking a feature, parameters, log-likelihood, BIC, ICL, smallest class, whether the fit converged, and the numbers of classes BIC and ICL choose |
| `class_readings.csv` | analysis, area and version (main or strict) | the two readings, the condition a third component did not meet, `settings_two_classes`, the numbers behind the readings, the dip test, the calibration's detection rates (`detect_...`) and the sizes they come from (`calibrated_units_...`) |
| `class_units.csv` | analysis and main unit | its class, the probability of that class, and `uncertain` (that probability is under 0.9) |
| `class_summary.csv` | analysis, area and class | units, share with an exact 95% interval, trough-to-peak range, units marked `uncertain` (`uncertain_units`), units under 0.40 ms (`narrow_units`), units with a trough half-width under 0.2 ms (`narrow_trough_units`, the only ones Bombcell's non-somatic rule can flag) and units with that shape (`non_somatic_units`), medians of the features, rate, LvR and SNR, and members by session |
| `class_model.json` | | the sessions, the scaling and every fitted mixture of the main and strict versions |
| `class_differences.csv` | analysis, area and variable | rate, LvR or SNR: the fit's number of classes, the test across them (Mann-Whitney with two, Kruskal-Wallis with more) and its p; narrowest against broadest class: units, medians, AUC with its 95% interval |
| `class_features.csv` | analysis, area and waveform feature | whether the fit was made on the feature; narrowest against broadest class: units, medians, AUC with its 95% interval |
| `class_depth.csv` | analysis, area, session and probe | the area's stretch on that probe in that session, from its limits (`area_from_um`, the upper limit of the area below, empty for the lowest area; `area_to_um`, the area's upper limit), and the areas the limits put below and above it (`area_below`, `area_above`, empty where they name none); the units' estimated position along the probe (`depth_um` in `good_cells_<session>.csv`, µm: the y coordinate of the sorting's `unit_locations`, larger further from the tip and so shallower), narrowest against broadest class among the units of that session and probe: units, medians, AUC with its 95% interval, and each class's 25th and 75th percentiles (`low_quartile_1`, `high_quartile_1`, `low_quartile_2`, `high_quartile_2`, empty where that class has no unit there; the medians, the AUC and its interval are empty where either class has none) |
| `class_footprint.csv` | analysis and class, in PFC | units, footprints measured, median decay length, axon-like units and their share |
| `class_agreement.csv` | area where both analyses found two or more classes | units in both fits, each fit's number of classes, units given the same class (where the numbers are equal; classes paired by their number from the narrowest), adjusted Rand index |
| `held_out.csv` | analysis, area and left-out session | units and class shares, fitted and left out; the two-over-one gain with its 95% interval |
| `objective1_results.csv` | analysis and area | the readings, class sizes and shares, differences in rate, LvR and SNR, and axon-like shares above, side by side, with the lowest feature reliability |
| `objective1_results.md` | | the results in words |

Figures: `class_map_<analysis>_<area>.png` (features, classes, BIC and ICL, waveforms),
`waveform_pca.png` and `class_firing.png` (LvR against rate).

`class_calibration.py` is not part of `main.py`. `uv run class_calibration.py all <features>
<processes>` runs the rules on simulated units, and `uv run class_calibration.py summary` writes
`outputs/class_calibration.csv`, with one row per cell and setting. `classes.py` stops if that table
was made with another version of `mixture.py` or `class_rules.py`.

## Processing chain

`chain_check.py` compares the processing record of every later session (every session listed after
the first in `sessions.py`, which lists them in the order they were received, not recorded) with that
of the first session listed, and writes `outputs/class_chain_<later session>_against_<first session>.csv`: one row per
probe and fact that differs, with `reference` (the first session's value), `new` (the later
session's) and `blocking`. A table without rows says that nothing differs.

- A blocking difference makes the later session a different chain: a sampling rate more than 1 Hz
  away, a filtering or re-referencing step that only one session has or that comes in another order,
  a setting of the high-pass step or of the reference step, the probe's own built-in filter or
  reference, the cap on spikes drawn per unit for the stored waveforms and templates and the method
  of drawing them, the window they were cut over, the method that estimated the units' positions
  (`unit_locations`, from which their areas are assigned), the kind of sorting, or a sorting property or metric
  column that the first session has and the later one lacks (one that only the later session has does
  not block). The session stays in the analysis: the difference is printed and stated in
  `objective1_results.md`, and `checks.py` fails.
- Of the properties saved with a sorting, those named like a column of the session's metrics table
  are left out of the comparison. They hold metric values saved with the sorting at its curation,
  which may carry more or fewer of them; the analysis reads the metrics from the table, whose own
  columns are compared.
- A setting that only one of the two sessions' files record also counts as a difference, and blocks
  unless it is one of those listed only.
- Listed only, never blocking: the saved results, the gain, the probe, the number of artifact events,
  and a step that neither filters nor re-references. Of the settings of the steps other than the
  high-pass and the reference, only the number of artifact events is read. A probe that the later
  session lacks is listed only too; one that only the later session has cannot be compared, and
  blocks.
- The sorter and the state of curation are judged from the recording lab's statements, recorded in
  `sessions.py`. The stored sorting keeps part of its own history (which of Phy's cluster labels were
  left out, the removal of duplicate spikes); that history is not compared.

## Manual review

`curation/manual_review_<session>.csv` holds verdicts on listed units. There is no routine review;
the file records one-off exclusions. The 2026-07-21 list holds the units that an earlier rule
(contamination at most 0.1, or a clean autocorrelogram) kept only because of their autocorrelogram.
Its 20 `keep` verdicts apply the rule that units below 0.5 are good, without a check by eye; the 5
units at 0.5 or above have no verdict and show as `pending`.

Verdicts (`keep`, `exclude` or `unsure`, with an optional `note`) go in the `verdict` column and
take effect on the next run. How verdicts are used was fixed before the review:

- `exclude` removes a unit from every version (the main analysis and every check).
- `keep` and `unsure` leave it in.
- A review can never add a unit.

The file uses Phy IDs, and each one is checked against its unit ID, so a mixed-up ID
stops the run instead of excluding the wrong unit.

## Data provenance

Sorting and preprocessing of the 2026-07-21 session, as recorded in the analyzer and broadband
recording files (listed in full by `provenance.py`):

- Units: Phy "good" clusters only (noise and MUA excluded). Spikes closer than 0.2 ms within a unit were removed.
- Probes: Neuropixels 1.0 NHP at 30 kHz, with the probe's built-in 300 Hz filter off (`Broadband_rec.zarr`, saved after the phase shift, centring, channel selection and artifact interpolation below).
- Before waveforms: ADC phase-shift correction; each channel centred on its median; channel selection; ±5 ms around 640 events replaced by cubic interpolation; 300 Hz 2nd-order Butterworth high-pass (its direction isn't saved; SpikeInterface's default runs it forward and backward, zero-phase); global median reference; motion correction (kriging). No whitening.
- Waveforms: up to 500 random spikes per unit, from 2 ms before to 2 ms after the sorted spike time.
- Unit positions: SpikeInterface's `unit_locations`, by monopolar triangulation; `depth_um` is their y coordinate.
- Areas: estimated upper boundary of each area on the probe (`Anatomical_limits.pkl`). "PFC" is area 8/46.
