# Methods of Objective 1

Objective 1 asks how many spike-shape classes the neurons of an area form, and how those classes
differ. Area 8/46 ("PFC") is the area of interest; CA3 and the dentate gyrus (DG) are analysed beside
it. `uv run main.py` runs the analysis on every session listed in `sessions.py`, and
`outputs/objective1_results.md` gives the results in words.

The analysis is exploratory. These rules, the held-out check among them, were settled with the
results of 2026-07-21 and 2026-07-20 known. An earlier design, with rules frozen before each new
session, is kept at commit `837b5b1`, with its `analysis_plan.md` (which comments
in `class_rules.py` and `class_calibration.py` still cite) and the intermediate-class check.
`models/` holds the analysis of 2026-07-21 frozen under that design. No code reads it.

## Units and features

- **Main units** are good, downward units of an analysed area: `rp_contamination` below 0.5, more
  than 500 spikes, SNR at least 3 or a largest deflection of the average template above 30 µV, and
  not a split copy of another unit. **Strict units** meet the same rule with `rp_contamination` at
  most 0.1. One refractory-period pair gives a slow unit a contamination of 0.5 or more (below about
  0.7 Hz in a 52-minute recording, at lower rates in longer ones), so a slow main unit has no pair
  and is strict too: the strict units are slower as well as cleaner. The README gives the details.
- **Two analyses** are run and reported in full: `two_feature` (`trough_to_peak_ms`,
  `peak_decay_ms`) and `four_feature` (`trough_to_peak_ms`, `half_width_ms`, `peak_trough_ratio`,
  `recovery_slope`).
- Each feature enters as the log10 of its size, then as a z-score with the mean and SD of the main
  units of the analysed areas of all listed sessions. A unit lacking a feature of an analysis is left
  out of that analysis and counted.

## Classes

- Each area is fitted separately, on main units and on strict units, with Gaussian mixtures of full
  covariance: the best of 20 starts, 0.001 added to each variance, a tolerance of 1e-5 and at most
  1,000 iterations.
- A number of classes from 1 to 5 is eligible with at least 3 units per free parameter. Two classes
  need 33 units with two features and 87 with four; three classes need 51 and 132. An analysis is not
  fitted where two classes are not eligible, and reads `not testable`.
- BIC chooses the number of classes among those whose smallest class has at least 5 units. ICL is
  reported beside it. Classes are numbered from the narrowest mean trough-to-peak and named by shape,
  not by cell type. Each unit in the fit of the main units takes its most probable class under the
  mixture that BIC chose there, and is counted as uncertain where that probability is under 0.9;
  the fits of the strict units give readings, not classes.
- Every fit starts from k-means, as in the calibration. Other kinds of start can find higher fits.
  Checked on 2026-11-19 with 2026-07-21 and 2026-07-20 listed, they were higher by at most 1.2 in
  log-likelihood with two classes in the fits of each area (1.7 in one held-out fit, given under
  "Sessions left out"), but by up to 12 with three or more classes. With a three-class fit 7.1
  higher, BIC would choose three classes for the strict two-feature CA3 units (465.5 against
  468.2), though two of its three classes have no valley between them, so no third class would be
  claimed. In every other fit BIC's choice stayed the same.

## Readings

- **Test by simulation** of K against K + 1 classes: the gain is twice the difference in
  log-likelihood (5 starts). The same gain is computed on 999 data sets drawn from the K-class fit.
- **Valley ratio** of two classes: the lowest density between their two peaks over the lower peak,
  along the line of highest density joining their centres. Below 1 means there is a dip.
- **Stable**: of 200 random subsets of 80% of the units, at least 80% choose that many classes or
  more, and each class reappears with a mean Jaccard overlap of at least 0.75.
- **Reading 1** is `no classes shown` if BIC chooses one class or the test of 1 against 2 does not
  reject; `two classes` if the two-class fit also has a valley and is stable; otherwise `two
  components, not shown to be separate classes`.
- **Reading 2** is `not run` where reading 1 is `no classes shown`; otherwise `not testable` where
  three classes are not eligible; otherwise `no third component shown` if BIC chooses fewer than
  three or the test of 2 against 3 does not reject. A third component becomes a candidate class only
  if ICL also chooses three or more, every pair of classes has a valley and the fit is stable;
  otherwise it reads `a third component, not shown to be a class`, with the first of these
  conditions, in this order, that it does not meet. A candidate reads `more than two classes
  (candidate), intermediate-class check pending`: the check at commit `837b5b1` is brought back
  before any third class is claimed.
- **Dip test**: Hartigan's test of one peak in trough-to-peak, in ms (not its log10, on which the
  classes are fitted), reported beside the readings. No reading uses it.

## Calibration

`class_calibration.py` applied these rules to simulated units (309 process-hours; the results are in
`outputs/class_calibration.csv`, and any change to `mixture.py` or `class_rules.py` invalidates them).
A setting is a test level and a valley limit; the five listed settings are (0.05, 1.0), (0.05, 0.9),
(0.05, 0.8), (0.02, 0.8) and (0.01, 0.8). The first under which every gating cell gave at most 21
false calls in 300 simulated sets was adopted: level 0.05, valley limit 1.0, so that any dip counts.
All five passed, so `settings_two_classes` reports how many of them give "two classes". Where the
test of one class against two rejects at 0.01, the five differ only in their valley limit: a fit
that meets the other conditions then gives 5 with a valley ratio under 0.8, 2 with one from 0.8 to
under 0.9, and 1 with one from 0.9 to under 1.0. The calibration used 99 simulated data sets per
test, stopping once 5 reached the observed gain, and 50 subsets; the recorded units use 999 and 200.

Under the adopted setting the gating cells (the cases without an extra class at the two smallest
sizes of each analysis) made 5 false calls in 7,200 data sets (0.07%), where the gate allowed up to
21 in each cell of 300. The price is power: with two features, two classes 4 SD apart read "two
classes" in 28% of data sets at 51 units and 71% at 100. A third class holding a fifth of the units,
4 SD from its neighbours, reads "more than two classes" in 0 of 100 data sets at 51 units, 2 at 100,
41 at 217 and 97 at 450 with two features, and in 0, 0 and 3 of 100 at 100, 217 and 450 units with
four. With two features no size between 217 and 450 units was run, so the size from which such a
class is shown in most data sets lies between them; with four features no size run shows it in more
than 3 of 100. A third class 3 SD from its neighbours is shown in 1 of 100 data sets at 450 units
and 3 of 50 at 900 with two features, and in none of 100 with four. The classes of these simulated
truths are round and equal in spread. `objective1_results.md` gives these rates at the calibrated
sizes on either side of each fit's units; the tables give them at the nearest calibrated size.

## Sessions left out

Each listed session is left out in turn. In each area, for both analyses, one-class and two-class
mixtures are fitted to the main units of the other sessions, scaled by the main units of all analysed
areas of those sessions, and applied to the left-out session's main units. `held_out.csv` reports the
share of units in each class, fitted and left out, and the mean difference in log-density between the
two-class and the one-class mixture over the left-out units (the gain), with a 95% interval from 9,999
resamples of those units. A row is omitted where the other sessions have too few units to fit two
classes or the left-out session has no such units. The numbers are described and carry no pass or fail
rule. The 95% interval resamples the left-out units with both fitted mixtures held fixed, so it leaves
out the uncertainty of the fits, which can be larger than the uncertainty it includes. A positive
gain shows that the shape of the fitted units recurs in the left-out session; one skewed population
without classes can also give one.

These rows depend on the fit's start where two solutions are close. Checked on 2026-11-18 with other
kinds of start: for DG fitted on 2026-07-20, a two-class fit about 0.2 higher in log-likelihood moves
class 1 from 71% to 84% of the fitted units and from 51% to 92% of the left-out units, and the gain
from +0.14 to -0.10. For CA3 fitted on 2026-07-21, a fit about 1.7 higher moves the gain from -0.10 to
-0.12. In the other four rows the gain changes by 0.002 or less.

## What the classes differ in

Firing rate, LvR and SNR are compared in each main fit with two or more classes. The p comes from a
test across the classes (Mann-Whitney with two classes, Kruskal-Wallis with more), and the p values
are not adjusted for the number of tests, three in each such fit. The narrowest and the broadest
class are those with the lowest and the highest mean trough-to-peak; a class can hold units on both
sides of the usual 0.40 ms cut, and the results give how many of each class's units are under it.
The AUC is the chance that a unit of the narrowest class has a higher value than a unit of the
broadest, with a 95% interval from 2,000 resamples of each class's units, the classes held fixed:
the interval leaves out the uncertainty of the classes, has no width where the two classes do not
overlap, and its ends change slightly with the resampling seed, which differs from fit to fit. SNR
is included because `recovery_slope` follows the noise left in a template: the lower the SNR, the
steeper (more negative) it reads.

The same AUC, with its interval and without a test, compares the narrowest and the broadest class
in each of nine waveform features defined in the README ("Waveform features"): the four of
`four_feature`, and `peak_decay_ms`, `falling_phase_ms`, `rising_phase_ms`, `fall_slope` and
`rise_slope`. The features a fit was made on separate its classes partly because the classes were
formed from them, and the other features are measured on the same templates, so some of them follow
the fitted ones. Two of the other features are measured on the same rise from the trough to the
peak as trough-to-peak: `rising_phase_ms`, the time from the trough until the trace is back to 10%
of the trough depth, and `rise_slope`, the steepest slope of that rise. In `two_feature`, where
`half_width_ms` is not fitted, the part of the half-width after the trough lies on that rise too.
In `four_feature`, where `half_width_ms` is fitted, its part before the trough lies on the fall into
the trough, on which `falling_phase_ms` (from 10% of the trough depth down to the trough) and
`fall_slope` (the steepest descent in the 0.5 ms before the trough) are measured, so those two
follow it in part. The three slopes are in trough depths per ms, on the template scaled so that
its baseline is 0 and its trough −1; the two downward ones, `fall_slope` and `recovery_slope`, are
negative, so for them a higher value is a shallower descent.

Position along the probe (`depth_um`: the y coordinate, in µm in the probe's frame, of the unit's
position as estimated by SpikeInterface's `unit_locations` and saved with the session's sorting;
larger is further from the tip, so shallower) is compared among the units of one probe in one
session, because each probe has its own frame and, in each session, its own area limits; there the
AUC is the chance that a unit of the narrowest class sits further from the tip. The areas are
assigned from these positions and the recording lab's estimated limits, each the top of its area.
The results give the medians and quartiles of the narrowest and the broadest class's positions
beside the area's stretch on that probe and the areas its limits put below and above it: a class
gathered near a limit may hold units of the neighbouring area, and its other differences may then
come from where it was recorded. Only rate, LvR and SNR get a test across the classes, and no AUC
interval is adjusted for the number of comparisons.

In PFC, units whose footprint decay length is under 30 µm, a round number chosen for this project
and not a published threshold, are counted as axon-like. The decay length is the distance, along
the unit's own column of sites, at which the peak-to-peak amplitude of its template first falls
below 1/e of that on the channel where the spike is largest, interpolated linearly between the
first site below that level and the site before it, and averaged over the directions up and down
the probe that reach that level within its stored channels; a unit that reaches it in neither
direction has no measured footprint. The footprint is read in PFC only, a choice made for the
probes of 2026-07-21 and 2026-07-20: on the hippocampal probe the two columns of sites are 103 µm
apart, against 32 µm on the prefrontal one, so a hippocampal unit between them can lie about 50 µm
from either column, which lengthens its decay along a column whatever kind of unit it is.

The results count each class's units with Bombcell's non-somatic shape: a pre-trough peak narrower
than 0.15 ms, at least 0.2 of the trough's depth and 3 times the post-trough peak, before a trough
with a half-width (`half_width_ms`) under 0.2 ms (README, "Waveform features"). The rule flags no
unit with a wider trough, so the count is given among the class's units with a trough half-width
under 0.2 ms. That shape and the footprint rest on different signs of a non-somatic unit, one in
the shape of the spike on the channel where it is largest and the other in how fast the spike fades
along the probe, so they need not flag the same units.

In each area where both analyses were fitted and both found two or more classes, the results give
how many units both put in the same class, where both choose the same number of classes (classes
paired by their number, counted from the narrowest), and the adjusted Rand index between the two
sets of classes (1 when they group the units alike, near 0 when they agree no more than by chance).
Both analyses use trough-to-peak, so their agreement is partly built in and does not check the
classes independently.

## What is reported and does not stop the analysis

Each result shows the units lacking a feature, the lowest split-half reliability in any session of
the analysis's features (and, beside their AUCs, of the other waveform features), and the
calibrated sizes used. A feature's split-half reliability in an area and session is the Spearman
correlation, across the area's main units, between the feature measured on the average of each
unit's odd-numbered stored spikes and on the average of its even-numbered ones, corrected to a
template of all of them as 2r / (1 + r). SpikeInterface keeps the stored spikes in time order, so
the two halves alternate through the recording, and a change of the spike over the recording
affects both alike and does not show in the reliability. Nor does a bias that follows the unit's
noise, which both halves carry alike: `recovery_slope` reads steeper the lower the SNR, so the
agreement of its halves partly follows the units' SNR. `chain_check.py` compares the processing
chain of each session listed after the first in `sessions.py` with that of the first; sessions are
listed in the order they were received, which need not be the order they were recorded. A session
with a difference that makes it a different chain (README, "Processing chain") stays in the
analysis; the difference is printed and stated with the results, and `checks.py` fails on it.
Other differences, such as the gain or a step that neither filters nor re-references, are only
listed in `chain_check.py`'s table.

A result is about units of the animals that the listed sessions come from (`animal` in
`sessions.py`); 2026-07-21 and 2026-07-20 come from one animal. The units of sessions whose probes
were inserted anew (`insertion` "acute" in `sessions.py`, as for those two) are taken to be
different neurons.
