# Spike waveform classifier

Data live outside the repo, in `C:\Users\tonyt\spike-data` or the folder named by the
`SPIKE_DATA_DIR` environment variable (`DATA_DIR` in `load_data.py`). Each session is a folder
named as in `sessions.py`, with one subfolder per probe holding `Postcuration_Analyzer.zarr`,
`quality_metrics.csv`, `Anatomical_limits.pkl` and `Broadband_rec.zarr`.

`uv run main.py <session>` runs every step for one session. Each step reads the outputs of the
steps before it, and also runs on its own with the same argument:

1. `uv run provenance.py <session>`: every processing step recorded in the data files, saved as `outputs/processing_<session>.txt`.
2. `uv run good_cells.py <session>`: Task 0. Picks good cells, saves `outputs/good_cells_<session>.csv` and metric histograms.
3. `uv run plot_waveforms.py <session>`: Task 1. Sparse waveform plots of good, upward, rejected and flagged units.
4. `uv run features.py <session>`: Task 2. Waveform features of every unit, saved as `outputs/features_<session>.csv`, with waveform vectors and QC figures.
5. `uv run firing.py <session>`: firing rate and LvR outside the artifact windows, saved as `outputs/firing_<session>.csv`.
6. `uv run report.py <session>`: Task 2. Narrow shares per area for every version, saved as `outputs/narrow_shares_<session>.csv`.

`uv run pytest` runs the tests of the measurement and class code in `tests/` on synthetic
waveforms, spike trains and units; they need no recordings and take a few minutes.
`uv run checks.py <session>` checks a session's outputs against reference copies and independent
recounts, printing PASS, FAIL or SKIP for each check; with the first and the last session of the
pool it checks each session of the pool, its chain tables, the class tables of the pooled
analysis and of each refitted fold, the analysis frozen for the prospective fold, and the rows
of the folds with their summary. The checks of the class tables and of the folds print SKIP and
count as passed while their tables have not been written, but a later session of the pool without
its chain table fails the chain tables check; once the rows of the folds exist, the folds check
fails if any table of the pooled analysis or of a refitted fold, or the summary of the folds, is
missing. Rules fixed before later analyses are in `analysis_plan.md`.

`outputs/` is not tracked by git, and the scripts recreate everything in it. `reference/` (also
not tracked) holds copies that `checks.py` compares the current tables against: in `0cb6002/` the
unit table and metric histograms made with that commit, and in `05a67d1/` the unit, feature,
firing and narrow-share tables and the processing record as they were before the class code.

## Good-cell rule

A good cell should give a clean average waveform from one neuron:

- contamination (`rp_contamination`, Llobet et al. 2022) below 0.5;
- more than 500 spikes (the average waveforms use up to 500 random spikes);
- SNR at least 3, or median amplitude above 30 µV, so big units on noisy channels still count;
- not a split-off copy of another unit (near-identical template, and the two never fire
  within 1 ms of each other).

These cuts were recommended with the sorted data. `rp_contamination` compares a unit's spike
pairs 0.2–1 ms apart (`rp_violations`; closer pairs were removed as duplicates) with the number
expected if spikes from other neurons arrived at a steady rate, independent of the unit. When
they rise and fall with the unit's own firing, the score reads high. The expected number grows
with the square of the firing rate, so a unit below about 0.7 Hz passes only with no such pairs.

`rp_contamination_lower` is the lower end of a 95% confidence interval for `rp_contamination`:
the lowest Poisson mean of `rp_violations` consistent with the count (Garwood's exact interval),
put through the same formula. It is not part of the rule; the narrow-share report and the
intermediate-class check in `analysis_plan.md` use it. A unit with `rp_contamination` below 0.5 can
have `rp_contamination_lower` above 0.20 only with many spikes: about 7,600 or more (2.4 Hz) in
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
waveform-feature analysis. Results are reported for every version, and for the main version
without the likely-contaminated or near-white-matter units. The version without the
Bombcell-flagged units is still computed but, since 2026-11-16, is no longer a sensitivity (see
Narrow shares).

Figure titles show two IDs. `unit` is SpikeInterface's unit ID and `Phy` is the cluster ID
in the Phy files. They differ for about half the units.

## Waveform features

`features.py` measures each downward unit's stored average template (the mean of up to 500
random spikes) on its channel with the largest |value|. The template is first interpolated ×10,
assuming it holds no frequencies above half its sampling rate: SciPy's `resample_poly(trace, 10, 1,
window=("kaiser", 10))`, a 201-tap filter spanning 10 original samples on each side, with zeros
beyond the template's ends. The trough is sought around the sorted spike time (the time the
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

The version without the `bombcell_non_somatic` units is no longer a sensitivity (the re-check was
revisited on 2026-11-16; see `analysis_plan.md`). It is still computed and its rows stay in the
tables. No reading, statement or held-out test uses it, and its outside-check marks do not count
("met" is judged on main), but a fit of it that does not converge still holds the freeze and the
verdicts (rule 4).

## Classes by spike shape

These scripts ask whether the main units of an area form classes by spike shape. Their rules are
in `analysis_plan.md` ("Objective 1: classes"). They were fixed before any class was fitted, and
on 2026-11-14, after two rounds had been seen, the rounds were replaced by one pooled analysis
(the dated note there). `main.py` does not run them.

The *pool* is every session listed in `sessions.py` that is not marked as a different chain, in the
order listed. `chain_check.py`, the class scripts (`classes.py`, `intermediate_check.py`,
`class_statements.py`, `class_outside.py`), `freeze.py` and `replication.py` take the whole pool,
named on the command line by its first and its last session (`<first> <last>`; a pool of one session
by that session, which `replication.py` refuses). The class scripts name their outputs after the
session for one session, or `pooled_<first>_to_<last>` for several; they and `replication.py` stop
rather than write under the name of an analysis frozen in `models/`. `chain_check.py` names its
tables by both sessions it compares.

1. `uv run reliability.py <session>`: how repeatable each feature is, per area.
2. `uv run class_calibration.py all <features> <processes>`, then `uv run class_calibration.py summary`: the rules applied to simulated units.
3. `uv run chain_check.py <first> <last>`: every later session's processing chain against the first session's ("The pool and its chain check" below).
4. `uv run classes.py <first> <last>`: the fits, each unit's class, the model file and the figures.
5. `uv run intermediate_check.py <first> <last>`: whether a class between the narrowest and the broadest could come from units that picked up another neuron's spikes. It has rows only where a fit has three or more classes by BIC and by ICL.
6. `uv run class_statements.py <first> <last>`: what each fit shows, as two readings.
7. `uv run class_outside.py <first> <last>`: how the classes differ in things that did not form them.
8. `uv run replication.py <first> <last>`: each session of the pool held out in turn ("Freezing and the folds" below).

Step 4 makes the fits that give the units their classes and saves them in the model file; steps 5, 6
and 7 read every version's classes from that file. The rule code behind a statement (step 6) fits
the model file's mixtures again from the same seeds, and a reading whose fits choose another number
of classes than the model file fails. Each test by simulation also makes fits of its own, with 5
starts, of the units and of every simulated data set alike. Step 8 makes the refitted folds with the
code of steps 4 to 6, then tests each held-out session on its fold. Steps 2, 6 and 8 run several
processes at once and can take hours. The fits are small, so the steps above that fit (2, 4, 5, 6
and 8) and `checks.py` each use one thread, in their own process and in each process they start:
that is faster, and a fit gives the same numbers in every process. If step 6 cannot replace a table
(it is open in another program, say), the table is written beside it with `.unsaved.csv` in place of
`.csv` and the run ends with an error; if that is the statements table, `freeze.py` refuses the
analysis until the file is renamed or removed. `freeze.py` also refuses an analysis whose model file
was written after its statements table: step 6 is then run again. An interrupt of step 6 lets the
readings that have started finish and writes no table. Step 8 runs the code of steps 4, 5 and 6 one
fold after another, and each writes its tables as it does when run alone: a table of steps 4 and 5
that cannot be replaced ends the run with an error and is not written under another name, and a
fold's table of step 6 goes to `.unsaved.csv` and ends the run before the next fold. An interrupt of
step 8 keeps the tables of the folds made before it and those that steps 4 and 5 had written for the
fold being made; that fold's tables of step 6 are not written. Step 8's own two tables are written
once every fold has been tested; one that cannot be replaced goes to `.unsaved.csv` and ends the run
with an error, and `freeze.py` refuses the analysis until it is renamed or removed.

The intermediate-class check (step 5; its rule is in `analysis_plan.md` under "Intermediate-class
check") is made on the fit that a claim of more than two classes would be about: the main fit
with the smaller of the numbers of classes by BIC and by ICL, when that is three or more.
`outputs/class_intermediate_<name>.csv` has one row for each class of that fit other than the
narrowest and the broadest:

- `broken`: whether the class is gone, has moved by 33 µs or more, or has changed its share by 10
  points or more, in the fit without the likely contaminated units (`refit_...`, `moved_us`,
  `share_change_points`, `rand_index`);
- `break_rate`: the share of 200 fits that break it when as many randomly drawn testable units
  that are not likely contaminated are left out instead (`random_refits`, `random_breaks`). A
  unit is *testable* if it has enough spikes that it could be flagged as likely contaminated and
  still pass the good-cell rule; the others are *slow*;
- `enriched`: whether its testable members have a higher `rp_contamination` than the testable
  members of the other classes (`enriched_p`, one-sided; needs 3 testable members);
- `slow_members`, and, where the class is not broken and not enriched, the blends: nearby
  narrowest-class and broadest-class units mixed 75 to 25 on the host's channel and classified
  (`blends`, `blend_share`), and whether the slow members are too many to be such blends
  (`too_many_p`, `too_many`);
- rate and LvR between the classes of the fit without the likely contaminated units
  (`refit_rate_...`, `refit_lvr_...`);
- `reading`: `possibly contaminated` (broken while under 5% of the random fits break it, or
  enriched), `unstable` (broken, and the random fits break it too), `passes`, or `partly checked`
  (the slow members could be blends). No reading means that contamination is ruled out.

A fit with a class that reads `possibly contaminated` or `unstable` cannot read `more than two
classes (candidate)`; until the check has run on a fit, that reading carries `intermediate-class
check pending`. `checks.py` recounts the table except the random fits and the blends themselves.

### Analyses, fits and versions

| Analysis | Features | Units for two classes | For three |
|---|---|---|---|
| `two_feature` | `trough_to_peak_ms`, `peak_decay_ms` | 33 | 51 |
| `four_feature` | `trough_to_peak_ms`, `half_width_ms`, `peak_trough_ratio`, `recovery_slope` | 87 | 132 |
| `nine_feature` | those four, `peak_decay_ms`, `falling_phase_ms`, `rising_phase_ms`, `fall_slope`, `rise_slope` | 327 | 492 |
| `width` (side check, no statement) | `trough_to_peak_ms` | 15 | 24 |

- Each feature enters as its log10 (the log10 of its size for the two downward slopes), then as a
  z-score with the mean and SD of the main units of the analysed areas of the sessions fitted
  together (for the pooled analysis, every session of the pool), saved with the model. The
  constants change when a session is added.
- A *fit* is one analysis in one area. The fit named `all_areas` holds every analysed area and is
  descriptive only, because area and probe cannot be told apart. A unit is in an area's fit only
  where its own session analyses that area (the areas listed for its probe in `sessions.py`).
- The model is a Gaussian mixture in which each class has its own centre and its own spread in
  every direction (a full covariance). A number of classes from 1 to 5 is *eligible* when the units
  number at least 3 per free parameter. An analysis starts in an area once two classes are
  eligible there; before that its row reads `not yet estimable`. A unit that lacks a feature of an
  analysis is left out of its fits; where more than 5% of a fit's main units lack one, the
  analysis is not fitted there and its row reads `stopped: units lack a feature`, whether or not
  two classes would be eligible.
- An analysis with statements is fitted only once the calibration has adopted a setting for its
  number of features. Until then the rows of its fits that could otherwise be made read `waiting:
  no calibration setting` (a fit that is stopped or not yet estimable keeps that status); the
  other analyses go on. No class is fitted, the side check included, before some number of
  features has an adopted setting.
- `classes.py` prints the fits that did not converge within 1,000 iterations, if any; the fits
  table has the mark (`converged`). `checks.py` fails an analysis that holds one: the rules say
  that such an analysis is not frozen until a dated note in `analysis_plan.md` settles it.
- A fit is the best of 20 starts, and each start ends when a step gains less than 1e-5 per unit
  in log-likelihood. That is not always the highest fit that other seeds or other ways of
  starting reach, and a start can end on a slow stretch below its maximum. With other seeds of
  the same start method, and with the iterations continued, the first round's exceeded fits all
  had three or more classes and no choice changed; in the pooled analysis of two sessions
  two-class fits are exceeded that way too, and two choices change. Other ways of starting
  exceed two-class fits in both and change the numbers of classes by BIC or by ICL in more
  versions, though no reading under the rules changes (rule 4 of `analysis_plan.md` has the
  numbers).
- *BIC* scores a fit by its likelihood with a penalty per parameter; lower is better. The number
  of classes is the eligible one with the lowest BIC, among the fits whose smallest class has 5
  units or more. *ICL* is BIC with a further penalty for units that sit between classes.
- Classes are numbered by their members' mean trough-to-peak, class 1 the narrowest. They are
  named by shape (narrow-, intermediate-, broad-waveform), not by cell type. The unit table, the
  summary and the outside checks use the number of classes chosen by BIC; whether those are
  shown to be separate classes is what the statements say.
- The *versions* are the six of the narrow-share report. The strict and SNR-only versions decide
  their own eligible numbers of classes; the other three use the main version's. One of those
  three left with fewer units than the largest of these numbers is not fitted and reads `not yet
  estimable`.

### Statements

Each analysis, area and version (main, strict, SNR-only) gets two readings.

- *Test by simulation* of K against K + 1 classes: both are fitted, with 5 starts, and the *gain*
  is twice the difference in their log-likelihoods. The same is done to 999 data sets drawn from
  the K-class fit. p is the share of those with a gain at least as large as the units', counting
  the units' own. The test rejects K classes when p is at or below the test level. The test's
  fits are its own: where its fit with K + 1 classes ends below the 20-start fit that gives the
  classes, its gain is the smaller one and its p depends on the seed. The statements table gives
  both gains (`gain_...` of the test, `fits_gain_...` between the fits that give the classes).
- *Valley ratio* of two classes: along the line of highest density joining their centres, the
  lowest density between the two peaks over the lower peak. 1 means there is no dip. Two classes
  have a valley when the ratio is below the valley limit; under a limit of 1.0 any dip counts.
- *Stable*: in 200 random subsets of 80% of the units, at least 80% choose that many classes or
  more, and each class reappears with a mean Jaccard overlap (units in both versions of the class
  over units in either) of at least 0.75.
- Reading 1: `not testable` where two classes are not eligible; `no classes shown` (BIC chooses
  one class, or the test of 1 against 2 does not reject); `two classes` (the two-class fit has a
  valley and is stable); otherwise `two components, not shown to be separate classes`. Each
  reading is the first in its list that applies.
- Reading 2: `not run` after `no classes shown`; `not testable` where three classes are not
  eligible; `no third component shown` (BIC chooses fewer than three, or the test of 2 against 3
  does not reject); `more than two classes (candidate)` when BIC and ICL both choose three or
  more, every pair of classes has a valley, the fit is stable and the intermediate-class check
  does not object (`..., intermediate-class check pending` until that check has run); otherwise `a
  third component, not shown to be a class`, with the first condition that failed.
- A candidate is counted as support for more than two classes only after a later session
  confirms it.
- A main reading is *fragile* when the strict or SNR-only version reads differently although the
  classes the reading is about are eligible in both versions (two classes for reading 1, three
  for reading 2).
- Both readings are `no claim`, with the reason in `failed_condition`, where a feature of the
  analysis has a reliability below 0.8 in that area over the sessions fitted together, where no
  session has 10 or more main units in the area, or where the fit has more than twice the units
  of the largest size at which the calibration has run. The sessions are asked together: the
  correlations between the halves of the sessions with 10 or more main units in the area are
  averaged, weighted by the units measured in both halves, and then corrected to a full
  template. (A held-out session's own test uses that session's value alone.) The unit table and the
  outside checks of such a fit are still written; they describe the classes BIC chose and
  support no statement. A version whose reading could not be computed reads `error`, and the run
  ends with an error.

`class_calibration.py` applies these rules to simulated units with one class, two classes and
more, some skewed or with scattered units added. A *cell* is one such truth at one number of
units. The test level and the valley limit (the *setting*) are the first of five listed pairs
under which every cell of the smallest two sizes, 300 simulated sets each, gives at most 21 false
calls. `outputs/class_calibration.csv` has one row per cell and setting: the readings' counts, the
false calls with their exact 95% interval, whether the cell passes, and whether its rows were made
with the current `mixture.py` and `class_rules.py` (`code_matches`). A change to either file means
the calibration is run again. The table also shows how often real classes are found: the
statements carry those rates (`detect_...` columns), each at the size nearest to the fit's among
the sizes the calibration runs that truth at. A rate is empty while that cell has not finished.

### Class outputs

| File in `outputs/` | One row per | Holds |
|---|---|---|
| `feature_reliability_<session>.csv` | area and feature | the Spearman correlation between the feature measured on the odd and on the even stored spikes, that correlation corrected to a full template (`reliability`), and the share of broad units whose trough-to-peak moves by 0.1 ms or more between the halves |
| `class_fits_<name>.csv` | analysis, fit, version and number of classes | units, units lacking a feature, parameters, log-likelihood, BIC, ICL, the smallest class, which number BIC chooses (`chosen`) and which ICL would (`chosen_by_icl`), and Hartigan's dip test of the version's trough-to-peak (`dip`, `dip_p`; a small p speaks against a single peak) |
| `class_units_<name>.csv` | analysis, fit and main unit | its class, its probability of each class, its distance to each class in units of that class's spread, `uncertain` (probability of its class under 0.9) and `unmatched` (farther from every class than the threshold in the model file) |
| `class_summary_<name>.csv` | analysis, fit and class | units, share with its exact binomial 95% interval (the classes taken as given), range of trough-to-peak, the units marked uncertain (`uncertain_units`), medians of the features, rate and LvR, areas, and sessions (`by_session`: every session fitted, in the order listed, zeros included); for the side check, its boundaries in ms (`width_boundaries_ms`): the trough-to-peak at which the most probable class changes, between the centres of the narrowest and the broadest class |
| `class_model_<name>.json` | | the sessions fitted, the scaling constants, and per analysis and fit the mixture of every eligible number of classes, the number chosen and the unmatched threshold of the main version, and the mixtures and chosen number of each other version (`other_versions`) |
| `class_statements_<name>.csv` | analysis, fit and tested version | the numbers behind the readings (`gain_one_two` and `p_one_two` of the test, `fits_gain_one_two` between the fits that give the classes, `two_valley`, `two_share`, `two_overlap`, the same for two against three, and `many_...` for the claim of more than two), how many simulated data sets and subsets they rest on (`drawn_...`, `subsets`; empty where none was drawn), the dip test on trough-to-peak, the two readings, the failed condition, what an extra class is called, the detection rates and the fragile marks |
| `class_versions_<name>.csv` | analysis, fit and version | the classes chosen, their shares, and the adjusted Rand index against the main version (1 for the same classes, about 0 for chance agreement) |
| `class_agreement_<name>.csv` | fit and pair of analyses | the adjusted Rand index between the two analyses' classes |
| `class_outside_<name>.csv` | analysis, fit, version and variable | the narrowest class against the broadest: units, medians, the AUC (the chance that a unit of the first has the higher value, a tie counting as half; 0.5 is no difference) with its interval, and for rate and LvR a test across the classes; in rows with fit `CA3 against PFC`, the broadest classes of the two fits |
| `class_outside_by_class_<name>.csv` | analysis, fit, version and class | medians of rate, LvR, SNR, amplitude, spike count, contamination and depth, the units with the Bombcell flag, the footprint, the members by session (as in the summary), and the correlation of rate and of LvR with trough-to-peak inside the class (`..._trend_rho`; `..._trend_p` is its p by the t approximation, which is rough for a class of a few units; a class with fewer than 3 measured units gets neither) |

The statements, versions, agreement and outside-check tables hold each area's fit only; the fit
of all areas, which is descriptive, is in the fits, unit and summary tables, the model file and
the class maps.

Figures: `class_map_<name>_<analysis>_<fit>.png` (the classes on trough-to-peak against each other
feature; the trough-to-peak histogram by class with the 0.40 ms cut and, beside it, the boundary
that trough-to-peak alone gives in the same fit; BIC and ICL; and each class's mean waveform),
`waveform_pca_<name>.png` (the waveform vectors' first two components by area, by session, and by
each unit's class in the two-feature fit of its own area, where the class numbers of two areas
are not the same classes; no fit uses the components) and `class_outside_<name>.png` (LvR against
rate by class).

`checks.py` recounts these tables from the unit, feature and firing tables and the saved model,
with its own code and its own copies of the rules' numbers:

- which fits, versions and rows there must be, why a version was not fitted, and that every fit
  converged;
- the eligible and chosen numbers of classes;
- the model's sessions and scaling: that it names exactly the sessions checked, in their order,
  and that its scaling is the mean and SD of each feature's log10 over the main units of the
  analysed areas of those sessions;
- for every version: each saved mixture's likelihood, ICL and smallest class, each unit's class,
  the class shares and the agreement with the main version;
- the summary and the side check's boundary;
- the unmatched threshold, by fitting its ten folds again from its seed, which must be the
  fit's seed plus 5000;
- each statement: its readings from its numbers, the valley ratios, the gains between the saved
  fits and the names of extra classes from the saved mixtures, that the tests drew 999 data sets
  and the stability 200 subsets, the reason of a `no claim`, the fragile marks and the detection
  rates;
- the outside checks of all six versions (AUCs pair by pair, the tests, the Holm correction, the
  footprint from the stored templates);
- the intermediate-class check: which classes it must hold, each one's members, share and name,
  the fit without the likely contaminated units, which units are testable, the enrichment test,
  that blends were made where the rule calls for them, and each reading from its row;
- the calibration: every cell's counts, false calls and interval under the adopted setting (a
  cell that is still running and has gained repeats since the summary was written is counted,
  not recounted: nothing reads an unfinished cell);
- the folds of a pool: one row per held-out session, analysis with statements and area, in that
  order, each naming the training analysis that rule 14 gives its fold (a refitted fold with
  all eight of its tables in `outputs/`); a row not tested reads its reason and holds nothing
  else; a tested row's training classes and readings, its class counts, the p of the shares,
  the unmatched units and their p, the held-out gains, the classifier's balanced accuracy (run
  again on the same units, the training units first, from the fold's seed plus 200), the
  agreement of the training and the pooled labels (each model in its own constants), the marks
  of a testable fold, the held-out session's own numbers of classes by BIC and by ICL, its
  valleys, the gain between its fits of two and three classes, the classes it claims and its
  Rand index (fitted again from the seed in the table, which must be the fold's seed plus 1000:
  `REPLICATION_SEED` plus the training sessions' seed of the fit), its two readings with the
  condition that failed, its verdict, and that it rests on 999 data sets, 200 subsets, 1,999
  shuffles and 10 repeats; a row that ended in an error fails; and the summary, both verdicts
  included, from the rows;
- the chain tables: that every later session of the pool has its table against the first
  session, that each row's blocking mark follows from its own fact and values, and that no row
  blocks;
- a frozen analysis: that it is frozen whole (its model and statements, and from two sessions on
  the two tables of its folds), the SHA-256 of each file in `analysis_plan.md`, and that the
  files equal those in `outputs/`;
- for a pool, the class tables of each refitted fold, as those of the pooled analysis (the outside
  checks apart), and the analysis frozen for the prospective fold: each of its files in
  `models/`, the SHA-256 of each in `analysis_plan.md`, and a model of exactly the pool's other
  sessions;
- each session's reliability table, from the stored spikes (the features of each half are
  measured by `features.py`).

It cannot recount what needs the simulations or the shuffles run again: the p-values and stability
numbers of the statements (it checks that they are there, that the p-values and the shares lie on
the grid of 999 data sets or 200 subsets and each overlap between 0 and 1, and that they give the
readings), the p and the stability numbers behind a held-out session's own readings (it checks
that the p-values and the shares lie on those grids and each overlap between 0 and 1, that both
readings and the condition that failed are those that the session's p, its recounted classes and
valleys and its written shares and overlaps give, and that the second test and the stabilities
were run where the rules run them), and the classifier's p (the mark of sessions that differ is
checked only against the written p). The tests' own gains are not recounted either (they could
be, from each test's own fits of the units, without the simulations; a gain is required wherever
its test was run), nor are the random fits and the blends of the intermediate-class check. An
interval from resampling (of an AUC, of a held-out gain)
and a p from shuffles are compared with the check's own resamples, within the range in which two
such estimates differ: an interval of a level between about 89% and 98.5% passes as 95% for an AUC,
between about 92% and 98% for a gain. An empty detection rate is accepted only while its
calibration cell is unfinished (the check's own rate is then empty too; counted as pending), or in
a frozen analysis and in each refitted fold of a frozen pool, which is never frozen itself but
whose tables `replication.py` writes no more (counted as kept empty by the freeze); elsewhere an
empty rate whose cell has finished fails, and the table is written again. Rule 11 keeps an empty
rate only in an analysis frozen before its cell finished: `freeze.py` reads no rate, and it is run
after `checks.py` has passed. Likewise a `no claim` that names a smaller
calibrated size than today's is accepted if the fit had more than twice that many units: the
calibration has gone on since. The facts of the chain table come from the recording files and are
not recounted.

### Outside checks

`class_outside.py` uses the classes chosen by BIC.

- Three directions were stated before any fit, but after the first session's unit table, narrow
  shares, trough-to-peak histograms and rate–LvR figure had been seen: rate is higher in the
  narrowest class than in the broadest in PFC and in CA3, and LvR is lower in the narrowest class
  in CA3. `met` needs a one-sided p of 0.05 or less after the Holm correction over the three, read
  in the main version. LvR in PFC has no stated direction. A pooled analysis that includes the
  session the directions were stated after does not test them cleanly (rule 12).
- The one-sided p of a stated direction is a Mann–Whitney test of the narrowest class against the
  broadest, whatever the number of classes. In a fit with three or more classes the classes
  between them are left out of it; `test` and `p` are then the Kruskal–Wallis test across all
  the classes.
- The Mann–Whitney p is SciPy's default: exact when a class has 8 or fewer units and no value is
  tied, otherwise the normal approximation with the corrections for ties and continuity. The
  tests and the AUC are made on ranks, so they are the same for the rate and for its log10; the
  medians are in Hz. Each end of an AUC's interval comes from 2,000 resamples in which the units
  of each of the two classes are drawn again, with replacement, at the class's own size.
- The broadest class of CA3 against the broadest class of PFC (rows with fit `CA3 against PFC`:
  units, medians, the AUC and its interval, no test) is written only for a version in which both
  fits have two classes or more; a fit with one class has no broad class.
- A feature that formed an analysis's classes is not tested in that analysis. The other reliable
  features get an AUC only.
- The footprint decay length is the distance along the feature channel's column of sites at which
  the peak-to-peak amplitude falls to 1/e of that channel's. Under 30 µm is called an axon-like
  footprint. It is read on the PFC probe only (the other probe's columns are 103 µm apart), and it
  changes no unit's inclusion or class.

### The pool and its chain check

`chain_check.py` compares the processing record of every later session of the pool with that of
the first session of the pool (rule 14), and writes
`outputs/class_chain_<later session>_against_<first session>.csv`: one row per probe and fact
that differs, with `reference` (the first session's value), `new` (the later session's) and
`blocking`. A table without rows says that nothing differs.

- A blocking difference stops the run, after every table is written, and names each session it
  makes a different chain: a sampling rate more than 1 Hz away, a filtering or re-referencing
  step that only one session has or that comes in another order, a setting of the high-pass step
  or of the reference step, the probe's own built-in filter or reference, the cap on spikes drawn
  per unit for the stored waveforms and templates and the method of drawing them, the window
  they were cut over, the kind of sorting, or a sorting property or metric column that the first
  session has and the later one lacks (one that only the later session has does not block).
- Of the properties saved with a sorting, those named like a column of the session's metrics
  table are left out of the comparison. They hold metric values saved with the sorting at its
  curation, which may carry more or fewer of them; the analysis reads the metrics from the
  table, whose own columns are compared.
- A setting that only one of the two sessions' files record also counts as a difference, and
  blocks unless it is one of those listed only.
- Listed only, never blocking: the saved results, the gain, the probe, the number of artifact
  events, and a step that neither filters nor re-references. Of the settings of the steps other
  than the high-pass and the reference, only the number of artifact events is read. A probe that
  the later session lacks is listed only too; one that only the later session has cannot be
  compared, and blocks.
- The sorter and the state of curation are judged from the recording lab's statements, which
  are recorded in `sessions.py` (rule 14). The stored sorting keeps part of its own history
  (which of Phy's cluster labels were left out, the removal of duplicate spikes); that history
  is not compared.

A session stopped in this way gets `"different_chain": True` in its entry in `sessions.py`; it
is then left out of the pool. `classes.py` stops before fitting anything if a session it is
given, other than the first session of the pool, has no table or one with a blocking row.
`replication.py` stops before any fold if a session of the pool, other than the first, has no
table or one with a blocking row. The table's name holds both sessions, so a table made against
another first session is not read.

### Freezing and the folds

A session is opened only after the pooled analysis of the sessions before it is frozen:
`uv run freeze.py <first> <last>` copies `class_model_<name>.json` and
`class_statements_<name>.csv`, and from two sessions on `class_replication_<name>.csv` and
`class_replication_summary_<name>.csv`, to `models/` (tracked by git; they hold no recordings)
and prints the SHA-256 of each, which is written in `analysis_plan.md`. A pool's name holds
only its first and its last session, so `freeze.py` refuses a model saved with other sessions
than the pool. It also refuses an analysis whose statements hold a reading that failed or a
reading 2 whose intermediate-class check is pending, whose folds hold a row that ended in an
error, one of whose tables is missing or went to `.unsaved.csv`, or whose statements were
written after a table of its folds (`replication.py` is then run again). It does not read two
conditions of rule 14's *Freezing* bullet, which are settled before it is run: a dated decision
in `analysis_plan.md` on each row of the folds whose `sessions_differ` is true, and a dated note
revisiting each re-check row that the pool's sessions reopened. Nor does it read the fits tables
or the detection rates: by rule 4 an analysis that holds a fit marked as not converged is not
frozen until a dated note settles it, and by rule 11 an empty rate is kept only by an analysis
frozen before its calibration cell finished; `checks.py`, which is run first, fails such a fit in
the pooled analysis and in each refitted fold, and an empty rate whose cell has finished.
Since 2026-11-16 a third session also waits for the parts of the blend and injection re-checks
that `analysis_plan.md` binds to it, and a part left waiting for hosts holds the freeze of the
first pooled analysis that has them ("Re-checks on the next session"); no script checks either.

`replication.py` makes one fold per session of a pool of two or more sessions (rule 14):

- The newest session, the last of the pool, is held out on the analysis frozen for exactly the
  other sessions (the *prospective fold*), read from `models/`. Where `models/` holds none of
  that analysis's files (from two sessions on, the two tables of its folds among them) and
  `analysis_plan.md` names none, the run says `no prospective fold` and the newest session gets a
  refitted fold like the others. Where one of them is there or named, the run stops before any
  fold if a file is missing, its SHA-256 is not in `analysis_plan.md`, or the model is not of
  those sessions in their order.
- Every other session is held out on a *refitted fold*: steps 4, 5 and 6 run on the other
  sessions, by the same code and with the same seeds as a run of those sessions alone, and write
  their tables under `<the pool's name>_without_<session>`.

In each fold the held-out session is tested on the fold's training analysis: its units and the
training units are scaled with the training model's constants, and each seed is
`REPLICATION_SEED` plus the seed of the training sessions' fit, with 100 and the number of
classes added for the gains, 200 for the classifier and 1000 for the refit. The run stops before
any fold if the pool's own analysis is frozen in `models/`, or if the pooled analysis's model or
statements are not in `outputs/`, its model is not of the pool's sessions in their order, or a
reading of its statements failed. `outputs/class_replication_<pool>.csv` has one row per held-out
session, analysis with statements and analysed area of the pool:

- A row is not tested, and holds only its reason, where the area is not analysed in the training
  sessions, the training analysis has no fit there, or the held-out session has fewer than 10
  main units there, more than 5% of them without a feature, or no claim (rules 13 and 11).
- Every other row holds the training analysis's classes and main readings; the training model's
  classes of the training and the held-out units, with the p of their shares; the unmatched units
  and their p (the threshold depends on the seeded shuffle that splits the training units into its
  10 folds, so the p moves with that shuffle); the held-out gains of two classes over one and of
  three over two (the mean over the held-out units of the difference in log-density between the
  training mixtures), each with its 95% interval and one-sided p from 9,999 resamples of the units,
  and the share of the summed gain that the five units with the largest gains contribute
  (`..._share_of_largest`: empty where the summed gain is not positive, above 1 where the other
  units together lose); the classifier that tells the held-out units from the training units
  (`sessions_differ` at a p of 0.05 or less; the pooled analysis is frozen only after a dated
  decision on each such row, rule 14); the agreement of the training model's and the pooled
  analysis's labels of the training units with two and with three classes, each model's labels taken
  in its own constants; the marks of a testable fold for two classes and for three
  (`testable_three` is written on every tested row by the one definition, but only the
  prospective fold's mark enters the verdict on more than two classes: a refitted fold's is
  reported beside it and counts toward no third class); and the detection rates at the
  calibrated size nearest the held-out session's.
- Where two classes are eligible in the held-out session alone, the row also holds the session
  fitted on its own: its readings under the training statements' setting, with the first
  condition that failed where reading 2 is `a third component, not shown to be a class`
  (`held_out_failed_condition`, as rule 10 names it); its numbers of classes by BIC and by ICL;
  the numbers behind its readings, each computed where the conditions before it hold at the
  loosest setting (a test level of 0.05 and a valley limit of 1.0), whatever the training
  statements' setting, and empty elsewhere (the first test's p, data sets and gain, and the
  two-class valley; where BIC chooses two or more and the first test rejects at 0.05, the
  two-class share and overlap if that valley is below 1 and, with three classes eligible, the
  second test's p, data sets and gain, with the gain between the fits of two and three classes
  beside it; and, where BIC and ICL both choose three or more and the second test rejects at
  0.05, the classes claimed with their largest valley ratio and, if that ratio is below 1, their
  share and overlap), so that under a stricter setting some of them stand beside a reading they
  do not enter, such as `no third component shown`; the seed of its fits; and the Rand index of
  its two classes against the training two-class mixture.
- Its verdict says whether the fold replicates the pooled two classes: `replicated`, `not
  replicated` with the first of rule 14's four conditions that failed, `refit not run`, or why
  it is not a testable fold.

`outputs/class_replication_summary_<pool>.csv` has one row per analysis and area: the pooled
analysis's readings beside the prospective fold's frozen readings; the folds, the testable
folds and the replicated folds, written `m of k testable folds (of n)`; the verdict on the
pooled two classes (`replicated` when a fold is testable and every testable fold replicates
them, `not replicated` once one does not, `not tested by leaving sessions out` when none is
testable, `nothing to replicate` for another pooled reading); the verdict on more than two
classes (`no third class to replicate` unless the pooled or the prospective fold's frozen
reading 2 is a candidate; `not yet held out` without a prospective fold, or where its frozen
reading 2 is not a candidate or it is not testable for three; `replicated in this animal`, only
on the prospective fold, where the pooled reading 2 is a candidate too, the held-out gain of three
classes over two has a p of 0.05 or less and the frozen and the pooled three-class labels of the
training units agree at an adjusted Rand index of 0.8 or more; otherwise `not replicated`); each
fold's verdict; and
each tested fold's rates of calling two classes 3, 4 and 5 SD apart at the calibrated size
nearest its own. Where the pooled reading 1 is `two classes`, a row that ended in an error
leaves the two-class verdict waiting; where no row did, so does a fit of the same analysis and
area marked as not converged, in any version, in the fits table of the pooled analysis or of a
refitted fold, whether that fold is tested there or not, unless a testable fold that rests on no
such fit (neither its training analysis's nor the pooled analysis's) has failed: the verdict is
then `not replicated`. The verdict on more than two waits while the pooled or the prospective
fold's frozen reading 2 has the intermediate-class check pending; where one of them is a
candidate and neither is pending, a row that ended in an error, or such a fit of the pooled
analysis, leaves it waiting too. The verdicts are printed with each fold's verdict, units,
detection rates, unmatched units with their p and, where a row is marked, `sessions differ` with
the classifier's p, and with the sentence that the unmatched p
moves with the shuffle behind its threshold and rule 14's sentences on what the folds share (until
the next build, in the wording of 2026-11-14, which rule 14 corrected on 2026-11-16), on one
animal and, for a pool of two, on the pooled readings not being tested out of sample.
`outputs/class_replication_<pool>.png` draws, one panel per tested row, the held-out units over
the training classes.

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
- Areas: estimated upper boundary of each area on the probe (`Anatomical_limits.pkl`). "PFC" is area 8/46.
