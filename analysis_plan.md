# Analysis plan

Rules fixed before the analyses they govern. Each rule changes only with a dated note saying why.
Objective 1 is the classification of the monkey neurons by spike shape; Objective 2 is the
comparison of iPSC-derived neurons with those classes.

## Waveform features

The definitions in the README's "Waveform features" section, as measured by `features.py`, will be
fixed, together with the feature set Objective 1 uses, before its clustering. Split-half
reliability in the 217 main units of PFC, CA3 and DG of the 2026-07-21 session (templates rebuilt
from odd and even stored spikes, Spearman correlation projected to full templates): 0.87–1.00 for
every feature except `repolarization_ms` (0.40).

Decided on 2026-11-06:

- The baseline (the median of the template's first 0.5 ms), the interpolation filter (Kaiser
  window, β 10) and the peak-time rule (the centre of the samples at or above 90% of the maximum)
  stay as defined in the README.
- The intermediate-class check's blends are measured on the feature channel (step 5 below).
- `repolarization_ms` stays in the feature table but is not in the clustering feature set: with a
  split-half reliability of 0.40, it mostly measures noise on 500-spike templates.

Decided on 2026-11-10: the feature sets Objective 1 uses are those of its rule 2 below, and the
features' reliability is measured on each session before any fit; rule 13 says what a round
does with it.

## Objective 1: classes

Fixed on 2026-11-10, before any class was fitted to recorded units. The rules do not depend on the
number of units. They say when a fit can be made, and every analysis applies them unchanged. The
*pooled analysis* is one fit of all the sessions in `sessions.py` that are not marked different
chain, made again whole each time a session is added; rule 14 says how each of its sessions is
then left out in turn. (Reworded on 2026-11-14 by the note below; until then a *round* was one
pass over all the sessions received so far, ending in a frozen model.)

*Changed on 2026-11-14 by the student's decision, after round 1 was frozen (2026-11-10) and
round 2 was run and reviewed (2026-11-13).* The rounds are replaced by the usual design for several sessions: one pooled
analysis of every session not marked different chain, with the scaling taken over all of them (rule 3),
and each session left out in turn (rule 14). The reasons: it is the standard design, no session's
units set the scaling or the order in which sessions are tested, and it is easier to defend.
What changes, and what was known when it changed:

- *Seen before the change.* Round 1 (2026-07-21) was frozen. Round 2 tested 2026-07-20 against
  it, then fitted the two sessions together in 2026-07-21's constants.
  - Two-feature CA3, not replicated: 2026-07-20 alone read "two components, not shown to be
    separate classes", with an adjusted Rand index of 0.754 against round 1's labels, a held-out
    gain of two classes over one of −0.10 (p 0.78) and 9 of 77 units unmatched (p 0.048).
  - Two-feature DG, not replicated: 2026-07-20 alone read "no classes shown", with an adjusted
    Rand index of 0.31 and 8 of 51 units unmatched (p 0.019).
  - Two-feature PFC: refit not run (24 units; two classes need 33). Round 1 had chosen one class
    there. Its two-class mixture gave a held-out gain over its one-class mixture of 0.21 (95%
    interval −0.005 to 0.40, one-sided p 0.0275). A held-out session that holds only one of two
    classes can give such a gain too.
  - Four-feature CA3: refit not run (77 units; 87 needed). The classifier told the sessions apart
    (p 0.016), so the row marked "sessions differ".
  - The two sessions together read "two classes / no third component shown" in two-feature PFC
    (fragile), CA3 and DG (fragile) and in four-feature CA3, and "two classes / not testable" in
    four-feature DG.
  - Every table of round 2 and its review were seen. Rule 12 on the two sessions together:
    with two features no stated direction was met (PFC rate and CA3 LvR one unit from met,
    Holm 0.0545), and CA3's rate ran against it (two-sided p 0.007, mostly from 2026-07-20);
    with four, CA3 LvR was met and CA3's rate also ran against the direction (two-sided p
    0.038). CA3's choice of two components over three rested on the k-means starts (one unit
    flips the main choice), and four "no third component shown" readings came with a test of
    two against three that rejected. 57 of 178 pooled two-feature CA3 units were uncertain (10
    of 101 in round 1). PFC's stability was 0.89 at the rule's seed
    (0.80 to 0.91 over 21 seeds). CA3's unmatched p of 0.048 was 0.08 to 0.48 under ten other
    fold shuffles (DG 0.009 to 0.23). The curation counts under rule 14 and the rows reopened
    under "Re-checks on the next session" were seen too.
  - The planning of this change also computed, from those outputs: the pooled valleys
    (two-feature CA3 0.939 against 0.554 in 2026-07-21 alone, four-feature CA3 0.797 against
    0.387, two-feature DG 0.307 against 0.112); the pooled classes' members by session
    (four-feature CA3: class 1 holds 30 units of 2026-07-21 and 28 of 2026-07-20, class 2 holds
    71 and 49; Fisher p 0.42); and the log10 constants (SDs: trough-to-peak 0.212 pooled
    against 0.215 in 2026-07-21 alone; half-width 0.179 pooled against 0.160, and 0.203 in
    2026-07-20 alone; peak/trough ratio 0.154 against 0.142, with mean −0.620 pooled against
    −0.604 in 2026-07-21 and −0.642 in 2026-07-20; recovery slope 0.174 against 0.177).
- *What two sessions can show.* With these two sessions no verdict of rule 14 can read
  "replicated", whatever the new numbers show. Two-feature CA3 and DG fail in the fold that
  leaves out 2026-07-20, which is round 2's test. PFC and the four-feature analyses have no
  testable fold (PFC 24 units against 33; four-feature 77, 65 and 51 against 87). No third class
  can be replicated, because round 1 has no candidate. The fold that leaves out 2026-07-21 adds
  numbers, not verdicts. It rests on the same two sessions in swapped roles, and its training
  analysis fits 2026-07-20 alone again, in that session's own constants and seeds, so its
  reading can differ from round 2's refit (rule 3). Whatever it reads, the fold that leaves out
  2026-07-20 has failed wherever this one is testable (two-feature CA3 and DG), and a verdict
  needs every testable fold. All of this holds also if a revisit of a reopened re-check row
  changes a rule that changes the per-session tables but no area's main units: round 2's test
  then stays the fold of 2026-07-20 in the verdicts of the two sessions (rule 14, *Freezing*).
  A change of the main units, for example by the injection re-check, would reopen it. Which
  verdict each analysis gets ("not replicated", "not tested by leaving sessions out" or nothing
  to replicate) waits for the pooled readings, which the new scaling can move (rule 3). The
  verdict rules apply from two sessions on; with these units, only from the third session can a
  verdict read "replicated". Every fold of a pool of two trains on one session, so the pooled
  readings get no test on units outside them.
- *Given up.* Pooling no longer waits for a held-out test. The scaling constants change when a
  session is added, so analyses made at different times are compared by their labels, not by
  their saved numbers. The approved decision that "every new session is first a held-out test
  of the model frozen before it, then pooled" keeps its test and loses its order. A two-class
  "replicated" no longer needs a prospective test: it can rest on refitted folds alone, whose
  models are fitted after their held-out sessions were seen; for 2026-07-21 and 2026-07-20,
  the rules that judge those folds were also written with both sessions seen.
- *Kept.* The pooled analysis is frozen before each new session is opened, and the newest
  session is tested on the frozen files (rule 14). A third class needs that test, so a third
  class still counts only after a later session confirms it. The consequence of "sessions
  differ" is kept: an analysis is frozen only after a dated decision on each such row, round
  2's included. The chain check's comparisons are unchanged; rule 14 adds a definition of the
  state of curation, written after round 2's review (see there), and says the chain rule changes
  only for every session at once.
- *Still not symmetric.* The chain check compares every later session with the first session of
  the pool. The good-cell thresholds, the re-checks, rule 12's directions, the clustering feature
  set (`repolarization_ms` left out on its reliability there) and rule 13's pooling (chosen by
  simulations from its values) were set or scored on 2026-07-21.
- *Power.* A held-out session holds 24 to 101 main units in an area here. At those sizes two real
  classes 4 SD apart read "two classes" in 28% of runs at 51 units and 71% at 100 with two
  features, and in 1% at 100 with four (rule 11; 32% at 217). Each added session adds a fold
  whose own refit must read "two classes" at one session's size, so "not replicated" is weak
  evidence that the classes are absent.
- *Unchanged.* The features, the three analyses and the side check, the content of rules 4 to
  13 apart from the changes marked there, and the calibration: `mixture.py` and `class_rules.py`
  are as they were. The calibration cannot tell two classes from two sessions whose units are
  offset, so each pooled reading is printed beside its classes' members by session.
- *Records.* Round 2 is not frozen. Round 1's and round 2's outputs stay in `outputs/` and were
  copied, with the SHA-256 of each file's bytes, to a folder that git ignores
  (`reference/round_design_3a6df21/`; the SHA-256 of the bytes of its list `sha256.csv` is
  `806d152ae13c6ba60256def25f9cdd3831ea6a932b22ae0303e0c37c87d4f84a`). The text each change
  replaces is under "Superseded: the round design" at the end of this objective.
- *Reading older text.* In the dated notes and history lines kept as written, "round" keeps its
  old meaning where it records what was done. Where such text still says how a step is made (the
  decision of 2026-11-10 under "Waveform features", the note of 2026-11-12 under rule 3, note (7)
  of the intermediate-class check, the first note of 2026-11-10 under "Re-checks on the next
  session"), "round" in any form ("a round", "the round's", "that round", "no round") reads
  "pooled analysis or fold" (the pooled analysis, or a refitted fold of rule 14). In dated text,
  "the reference session" is 2026-07-21.

Terms:

- *Test by simulation* of K against K + 1 classes: the test fits both mixtures to the units with
  5 starts and takes the gain, twice the difference in log-likelihood. It draws data sets of the
  same size from its K-class fit (each unit drawn independently, so the class sizes vary) and
  computes the gain of each in exactly the same way. p = (1 + the simulated gains at least as
  large as the observed one) / (1 + the data sets drawn). A test rejects when p is at or below
  the level. The test's fits are its own, so that the units and the simulated data sets are
  treated alike: its gain can differ from the difference between the 20-start fits that give the
  classes, and it is reported beside them (`gain_...` and `fits_gain_...` in the statements
  table).
- *Valley ratio* of two classes: the density of those two classes alone (weights rescaled to sum
  to 1) is followed along the ridgeline between their centres (Ray & Lindsay 2005) at 201 evenly
  spaced points, the two centres included. A peak is a point higher than the point before it and
  not lower than the point after it; the two ends count. The ratio is the lowest density between
  the first and the last peak over the lower of those peaks, and 1 when there is a single peak. A
  *valley* counts when the ratio is below the valley limit.
- *Stable*: each random subset holds the nearest whole number to 80% of the units, drawn without
  replacement, and chooses among the numbers of classes eligible in the full fit, by BIC with its
  own number of units. At least 80% of subsets must choose the claimed number of classes or more.
  Each subset is also fitted with the claimed number of classes; each class of the full fit is
  matched with the class of that fit it overlaps most (Jaccard overlap on the subset's units), and
  the overlaps are averaged over the subsets. The lowest of these class means must be at least
  0.75.
- *Setting*: a test level and a valley limit, adopted per number of features by rule 11.

Rules:

1. **Units and fits.** Main-analysis units of every session in the pool (rule 14; reworded on
   2026-11-14). One fit per analysed area,
   each with statements: the prefrontal fit tests Hypothesis 1 (more than two classes, some of
   intermediate width); the CA3 and DG fits are reference fits, read descriptively. A fit of all
   areas together is descriptive only (the number of classes by BIC and ICL, the class-by-area
   table, figures; no tests and no statement), because area is confounded with probe. A unit
   missing a feature of a set is left out of that set's fits and counted; an analysis stops in a
   fit where that is more than 5% of the fit's main units, and goes on in the other fits. The
   stop comes before rule 5: such a fit is stopped whether or not two classes would be eligible.
   A unit belongs to an area's fit, and to the fit of all areas, only where its own session
   analyses that area.
2. **Three analyses, declared in advance, each fitted in its own features, and one side check.**
   - Two features: `trough_to_peak_ms`, `peak_decay_ms`.
   - Four features: `trough_to_peak_ms`, `half_width_ms`, `peak_trough_ratio`, `recovery_slope`.
     If the project's supervision names another slope as the fourth feature, this analysis is
     rerun with it and the change is dated.
   - Nine features: those four and `peak_decay_ms`, `falling_phase_ms`, `rising_phase_ms`,
     `fall_slope`, `rise_slope`.
   - Side check: `trough_to_peak_ms` alone: the number of classes by BIC, the boundary in ms, and
     the agreement with the analyses. No statement.
   - An analysis starts in an area in the first pooled analysis where two classes are eligible
     there (rule 5), and in a fold of rule 14 where they are eligible on the fold's own units
     (reworded on 2026-11-14). Each analysis makes its own statement. The summary says where the
     analyses agree; a class seen with one feature set and not another is reported as such.
3. **Transform and scaling.** log10 of the durations, of the ratio and of the size of each slope,
   then z-scores with the means and SDs (divisor n, a missing value left out) of the main units
   of the analysed areas of the sessions fitted, saved with the model. The pooled analysis takes
   them over all its sessions, a refitted fold of rule 14 over its training sessions, and a
   frozen analysis keeps its own. Held-out units, in the transfer, the held-out gain, the
   classifier and the refit of rule 14, are transformed with the constants of the model they are
   tested on, and an adjusted Rand index between two models labels the units with each model's
   own constants. The constants change when a session is added. An exact
   full-covariance mixture would not depend on them; this code's fits do a little, through the
   k-means starts, the 0.001 added to each variance, the simulated data sets and the
   classifier's penalty, so a reading can move when a session is added, even in an area whose
   units did not change. *(Rewritten on 2026-11-14; until then the constants were those of
   2026-07-21's main units, read from its frozen model in every later round.)*
4. **Model.** A Gaussian mixture with a full covariance per class (scikit-learn's
   `GaussianMixture`), 0.001 added to each variance (`reg_covar`), tolerance 1e-5 (`tol`), at most
   1,000 iterations, fixed seeds. Each start is a k-means partition of the units (scikit-learn's
   default) and the start with the highest likelihood is kept. 20 starts for every fit that gives
   classes; 5 starts for every fit inside a test by simulation or a stability subset, in the
   calibration and on recorded units alike. One class is fitted by formula: the mean, and the
   covariance with divisor n plus the 0.001. The log-likelihood is computed from the fitted
   weights, means and covariances. Classes are numbered by their members' mean trough-to-peak in
   ms, narrowest first. A fit that stops at the 1,000 iterations without having converged is
   marked in the table of fits; a pooled analysis or fold that holds one is not frozen, and no
   verdict of rule 14 on that analysis and area rests on it, until a dated note here says what
   is done with it. *(Changed on 2026-11-14: a refitted fold of rule 14 is never frozen, so the
   old guard alone, "a round that holds one is not frozen", would hold nothing back there.)*
   *Noted on 2026-11-10, from the review of the first round; nothing was changed.* The best of
   20 starts is not always the highest fit that other seeds reach, and a start can end on a slow
   stretch below its maximum, where a step gains less than the tolerance. Of the 184 fits with
   two or more classes in the first round, 32 are exceeded by 20-start fits from other seeds and
   39 gain more than 0.01 when the iteration is continued; all of these have three or more
   classes. No number of classes chosen by BIC or by ICL changes with the best fits found, in
   any of the 59 fitted versions. The 5 starts inside a test by simulation can likewise end
   below the 20-start fit: the test's gain is then the smaller one, and its p depends on the
   seed (two of the five tests of two against three in the first round: DG main, 17.9 against
   26.0, and CA3 strict, 14.3 against 20.7). The calibration of rule 11 measured the rules with
   these properties.

   *Noted on 2026-11-16, from the review of the pooled analysis of 2026-07-21 and 2026-07-20 as
   run on 2026-11-15 and 16, and from the checks of 2026-11-16, made before its freeze; nothing
   was changed.*
   - *The search of 2026-11-10.* That note searched with the rule's own start method (20-start
     fits from other seeds) and by continuing the iterations. Searched that way, the pooled
     analysis, unlike the first round, also has two-class fits exceeded: one from other seeds
     (four-feature DG without the Bombcell units, by 1.62 log-likelihood units), and 21 by 0.010
     to 0.091 when the iterations are continued. Two choices change by continuing the
     iterations, both in versions without statements. No reading changes.
   - *A search with other starting points.* The review of the pooled analysis also searched
     each of the 65 fitted versions, for each number of classes, with 20 k-means, 100 k-means++
     and 100 random-from-data fits from one start each (k-means++ and random-from-data are two
     other ways scikit-learn's mixture can choose where a fit starts). It took the best of these
     and the rule's own fit.
     - It exceeds most fits, two-class fits included (31 of the 65 two-class fits by more than
       0.01).
     - With the highest fit found for each number of classes, the choice by BIC or ICL changes
       in 7 versions:
       - strict two-feature CA3 (BIC, two to three);
       - the two-feature fit of all areas without the likely contaminated units (BIC, two to
         three, by 0.13);
       - the side check's ICL in DG main, SNR-only, without near white matter and without the
         Bombcell units (two to three);
       - the side check's ICL in PFC strict (two to one).
     - The count is that search's; other searches in the same review found fewer. Only strict
       two-feature CA3 has statements.
     - Searched the same way on 2026-11-16, first-round two-class fits are exceeded too, in 9 of
       the first round's 18 two-feature area versions. In CA3 main the excess is 1.69
       log-likelihood units, with classes of 44 and 57 units against the rule's 31 and 70; the
       pool's CA3 main fit hardly moves. With the highest fits found, the choice by BIC or ICL
       changes in 3 of the first round's 24 two-feature versions (each by BIC), one of them a
       version with statements, DG SNR-only (one search, not repeated).
   - *Strict two-feature CA3.*
     - The other starts reach a three-class fit 7.06 log-likelihood units above the rule's
       (classes of 12, 31 and 70 units; mean trough-to-peak 0.24, 0.47 and 0.76 ms). With it,
       BIC chooses three, as ICL already does with the rule's fits.
     - No k-means start tried reaches it: 300 fits from one start each, and 20 other seeds of 20
       starts, end at the rule's fit, a local maximum.
     - With the other starts in the test's own fits too, the test of two against three would
       reject (p 0.004), and reading 2 would be "a third component, not shown to be a class"
       (classes 2 and 3 have no valley between them). That would make the main reading 2
       fragile. With them in the 20-start fits only, the test keeps p 0.189 and no reading
       changes.
     - The fit gains its likelihood from a thin class: the 12 units lie almost on a line
       (smallest variance 0.0025 in scaled units, against the 0.001 added to each variance).
       With 0.005 added, BIC prefers two classes to three again, by about 5.8.
   - *Two-feature CA3, main and SNR-only.* Both still choose two classes by BIC, but by 2.6 and
     0.8 with the highest fits found (15.1 and 13.1 with the rule's). Their highest three-class
     fits hold a thin class of 16 units of the same kind.
   - *What this leaves.*
     - No reading under this rule as written changes, and no verdict of rule 14.
     - The numbers of starts and the tolerance stay as they are; here, more k-means starts or
       iterations would not reach the better fit.
     - The calibration of rule 11 measured the rules with the k-means starts and the 0.001.
       Another start method or another amount added is a change of `mixture.py`.
5. **Eligible numbers of classes.** K from 1 to 5, as long as the units number at least 3 times
   the free parameters of the mixture, (K − 1) + K·d + K·d(d + 1)/2 for d features. Two classes
   need 33 units with two features, 87 with four and 327 with nine; three classes need 51, 132 and
   492. This is decided once per fit of each analysis (the pooled analysis, or a fold of rule
   14), on the main version, and reused for that fit's subsets, simulated data sets, the three
   "main without" versions and every refit of the intermediate-class check (reworded on
   2026-11-14). The strict and SNR-only versions decide their own. In every fit and
   refit, a K whose best solution has a class of fewer than 5 units (each unit counted in its most
   probable class) is not chosen, by BIC or by ICL; its fit still enters the tests and the valley
   ratios. Three units per parameter is a convention; rule 11 is what measures how often a fit of
   a given size is misread.
6. **Number of components.** The eligible K with the lowest BIC (−2 × log-likelihood + free
   parameters × ln(units)). ICL (BIC plus a penalty for units that sit between classes: −2 times
   the sum of the log of each unit's probability of its most probable class) is reported beside
   it, and the number of classes by ICL is the eligible K with the lowest ICL.
7. **Tests and versions.** For each analysis, in the main, strict and SNR-only versions: the test
   by simulation of 1 against 2 classes, and of 2 against 3 only if BIC chooses two or more, the
   first test rejects at 0.05 and three classes are eligible, each with 999 simulated data sets.
   All six versions get the number of classes by BIC, the class shares and the adjusted Rand
   index against main. The tests, valleys and stability stop at three versions to limit cost.
8. **Dip test** (Hartigan) on untransformed trough-to-peak: reported with every fit, not used in
   the statements, because its power is low at these sizes.
9. **Stability** uses 200 subsets.
10. **Statements**, per analysis, fit and version, as two readings.
    - *Reading 1.* "Not testable": two classes are not eligible, which can happen in the strict
      or SNR-only version of an analysis that has started; reading 2 is then "not testable" too.
      "No classes shown": BIC chooses one class, or the test of 1 against 2 does not reject.
      Otherwise "two classes" if the two-class fit has a valley and is stable; otherwise "two
      components, not shown to be separate classes" (a skewed or continuous distribution fits as
      well). The two-class fit is used here whatever BIC chooses.
    - *Reading 2.* "Not run" when reading 1 is "no classes shown". "Not testable": three classes
      are not eligible. "No third component shown": BIC chooses fewer than three, or the test of
      2 against 3 does not reject. "More than two classes (candidate)": BIC and ICL both choose
      three or more; the test rejects; in the fit with the smaller of those two numbers of
      classes, every pair of classes has a valley and the fit is stable; and no class other than
      the narrowest and the broadest reads "possibly contaminated" or "unstable" in the
      intermediate-class check. While the other conditions hold and that check has not been run
      on the fit, the reading is "more than two classes (candidate), intermediate-class check
      pending". Otherwise "a third component, not shown to be a class", naming the first
      condition that failed, in this order: ICL, valley, stability, intermediate-class check.
    - The extra class is called intermediate-width only if its mean trough-to-peak is at least a
      quarter of the gap from both the narrowest and the broadest class. Otherwise it is "an
      additional narrow-side (or broad-side) class", which does not support Hypothesis 1.
    - Each reading is printed with the detection rate of rule 11 at the nearest size: "two
      classes" at 3, 4 and 5 SD beside any weaker reading 1; a 20% third class at 3 SD beside any
      weaker reading 2. The nearest size is taken among the sizes of rule 11's table for that
      truth (the smaller of two equally near), and the rate stays empty until that cell has
      finished its repeats.
    - *Fragile*: the strict or SNR-only reading differs although the classes that reading is
      about are eligible in both versions (two classes for reading 1, three for reading 2). Where
      they are not eligible in the strict or SNR-only version, the main reading is not fragile.
    - *No claim*: both readings of a fit that rule 11 makes wait or rule 13 excludes, with the
      reason.
    - Each reading is the first that applies, in the order written here. (Clarified on
      2026-11-10, after the first round; it changed no reading.)
    - A candidate becomes "replicated in this animal" only through rule 14. The number of classes
      is looked at again whenever a session is added, so a candidate alone is not reported as
      support for Hypothesis 1 (reworded on 2026-11-14).
11. **Calibration on simulated units**, before the first fit to recorded units with a given number
    of features. The statements of rule 10, stability included (50 subsets, computed only when the
    claim's other conditions hold; 99 simulated data sets per test, the drawing stopped once 5
    simulated gains have reached the observed one), are applied to simulated units. Every class is
    round with SD 1 in every feature and its centre lies on the first axis. A skewed class has its
    first coordinate drawn from a skew-normal distribution with shape 4 (−4 when its tail must
    point at the other class), shifted and scaled to mean 0 and SD 1. Scatter is 10% of the units
    drawn from a round Gaussian at the overall mean with SD 3.

    | Truth | Classes (weight at centre) | Counts as a false call |
    |---|---|---|
    | one class; one skewed class; one class with scatter | 1.0 at 0 | reading 1 "two classes", or reading 2 "more than two classes" |
    | two classes; two with the larger skewed towards the smaller; two with scatter | 0.35 at 0, 0.65 at 4 | reading 2 "more than two classes" |
    | two classes at other distances | 0.35 at 0, 0.65 at 2, 2.5, 3 or 5 | (detection of "two classes") |
    | third class, 20% | 0.28 at 0, 0.20 at d, 0.52 at 2d, for d = 3 and d = 4 | (detection of "more than two classes") |
    | third class, 10% | 0.315 at 0, 0.10 at 4, 0.585 at 8 | (detection of "more than two classes") |
    | four classes as read from Fig. 1C of Trainito et al. 2019 (two features only), drawn in ms and passed through rule 3 with their own means and SDs | weights 0.078, 0.108, 0.123, 0.691; centres (0.18, 0.05), (0.27, 0.08), (0.39, 0.17), (0.63, 0.21) ms; SDs (0.02, 0.01), (0.025, 0.015), (0.035, 0.03), (0.085, 0.035) ms; correlations 0.4, 0, 0.5, 0.45 | (not a gate: figure-read values from another recording chain) |

    | Features | Gating sizes (300 repeats of the first two rows) | Other sizes (100 repeats) | Gating sizes finished |
    |---|---|---|---|
    | 2 | 51, 100 | 217, 450; the third-class and four-class truths also at 900 (50 repeats); the four-class truth at 2,207 (20 repeats) | before the first fit |
    | 4 | 100, 217 | 450 | before the first fit |
    | 9 | 350, 500 | 900 | before the nine-feature analysis starts |

    - The truths with two classes at other distances and with a third class are also run at
      the gating sizes, 100 repeats each: rule 10's detection rates come from those cells.
    - A gating cell (one truth at one size) passes with 21 or fewer false calls of 300.
    - Only the gating cells must have finished before the first fit: they alone decide the
      setting. The other cells change no rule and may finish later. Until a cell has finished,
      the detection rate that rule 10 takes from it stays empty and its size does not count as
      calibrated. An analysis frozen before then keeps the empty rate (reworded on 2026-11-14).
    - Settings are tried in this order, as (test level, valley limit): (0.05, 1.0), (0.05, 0.9),
      (0.05, 0.8), (0.02, 0.8), (0.01, 0.8). For each number of features, the first setting under
      which every gating cell passes is adopted for both tests and recorded here with each cell's
      rate and its exact 95% interval. If none passes, no fit is made until the rule is revised
      with a dated note.
    - A fit of more than twice the largest calibrated size of its number of features waits until
      the largest calibrated size is at least half the fit's size. The largest calibrated
      size is the largest at which every truth without an extra class has finished its repeats.
      The fit of all areas makes no statement and does not wait. *(Changed on 2026-11-14 to
      match the code, which has always waited only while a fit is more than twice the largest
      calibrated size; the replaced words, "until the truths have been run at a size at least as
      large as that fit", asked more. No reading changes: the largest area fit so far has 178
      units, and fits of up to 900 units can make claims.)*
    - No analysis with statements is fitted to recorded units while its number of features has no
      adopted setting. Until then the rows of its fits that could otherwise be made read
      "waiting", in the fit of all areas too. The other analyses go on, and so does the side
      check once some number of features has an adopted setting: before that no class is fitted.
    - The table of results also gives, for each truth, the valley ratio of the true density
      (truths without a valley are not separate classes under these rules at any size), and for
      each third-class truth the smallest size with 80% detection.
    - If more than two classes are called in fewer than half of the 2,207-unit runs of the
      four-class truth, a class under these rules is recorded as stricter than that paper's.
    - The calibration is tied to the code that produced it: each run records the SHA-256 of
      `mixture.py` and `class_rules.py`, and a change to either means the calibration is run again.

    **Adopted on 2026-11-10**, from the 24 gating cells of two and of four features (300 repeats
    each), before any class was fitted to recorded units: test level 0.05 and valley limit 1,
    the first setting tried, for two features and for four. False calls of 300 under it (the
    limit is 21):

    | Features | Units | One class | One skewed class | One class with scatter | Two classes | Two, the larger skewed | Two with scatter |
    |---|---|---|---|---|---|---|---|
    | 2 | 51 | 0 | 0 | 0 | 1 | 0 | 0 |
    | 2 | 100 | 0 | 2 | 0 | 0 | 0 | 0 |
    | 4 | 100 | 0 | 0 | 2 | 0 | 0 | 0 |
    | 4 | 217 | 0 | 0 | 0 | 0 | 0 | 0 |

    Exact 95% intervals: 0 of 300 is a rate of 0.000 (0.000 to 0.012); 1 of 300 is a rate of 0.003 (0.000 to 0.018); 2 of 300 is a rate of 0.007 (0.001 to 0.024).

    In the same runs, how often two classes that were there (35% and 65% of the units, 4 SD
    apart in one feature) read "two classes":

    | Features | Units | Two classes | Two, the larger skewed | Two with scatter |
    |---|---|---|---|---|
    | 2 | 51 | 83 (28%) | 150 (50%) | 53 (18%) |
    | 2 | 100 | 212 (71%) | 279 (93%) | 128 (43%) |
    | 4 | 100 | 4 (1%) | 20 (7%) | 9 (3%) |
    | 4 | 217 | 95 (32%) | 247 (82%) | 149 (50%) |

    The rows were made with `mixture.py` fdef920b711073c7… and `class_rules.py` d0d26ba825d5621a… (SHA-256 of the text;
    the full values are in every row of `outputs/class_calibration/`). The cells with nine
    features have not been run: the nine-feature analysis waits. The other cells of two and four
    features go on; their counts are in `outputs/class_calibration.csv` as they finish.
12. **Outside checks**, for every analysis and all six versions; "met" is judged on main.
    - log10 firing rate and LvR by class (Mann–Whitney for two classes, Kruskal–Wallis for more;
      the AUC with a bootstrap 95% interval). Every unit counts in its most probable class; a
      unit whose probability of that class is under 0.9 is marked uncertain. The classes are
      those of the number chosen by BIC. The AUC is that of the narrowest class against the
      broadest; its interval is the 2.5th to 97.5th percentile over 2,000 resamples of each
      class's units.
    - Directions, stated after the unit table, the narrow shares, the trough-to-peak histograms
      and the rate–LvR figure of the first session had been seen: rate is higher in the narrowest
      than in the broadest class in the prefrontal fit and in CA3; LvR is lower in the narrowest
      class in CA3. Met: that sign with a one-sided p of 0.05 or less, Holm-corrected over the
      three; a direction that cannot be tested, because its fit has one class or the analysis has
      not started there, still counts as one of the three. LvR in the prefrontal fit has no
      stated direction (published results conflict, and 9 of the 21 narrow main units of the
      first session are known to be bursty): two-sided, with the distributions shown. The
      broadest class of CA3 against the broadest class of the prefrontal fit is descriptive: the
      AUC and its interval, no test.
    - The pooled analysis includes 2026-07-21, the session the directions were stated after, so
      its test of them is not cleanly confirmatory. From three sessions on, the same tests are
      also reported on the units of the other sessions alone (added on 2026-11-14).
    - The Spearman correlation of rate and of LvR with trough-to-peak inside each class.
    - Each remaining reliable feature's AUC between classes. `pre_peak_ratio` and
      `pre_peak_width_ms` are reported, not interpreted (a zero-phase high-pass filter makes a
      lobe before the trough). No test is run on a feature that formed the classes.
    - By class: SNR, amplitude, spike count, contamination, depth, session, the share with the
      Bombcell flag, and the footprint decay length with the share under 30 µm, called an
      axon-like footprint. The decay length is the distance from the feature channel, along its
      own column of sites, at which the peak-to-peak amplitude first falls below 1/e of that
      channel's (on the straight line between the two sites either side), averaged over the
      upward and downward directions that reach it within the unit's stored channels. The
      footprint is read in the prefrontal fit only: on the hippocampal probe the columns are
      103 µm apart. Expected: axon-like units concentrate in the narrowest class. It changes no
      unit's inclusion or class.
    - *Clarified on 2026-11-10, after the review of the first round; no number and no mark
      changed.* The one-sided p of a stated direction is that of a Mann–Whitney test of the
      narrowest class against the broadest, whatever the number of classes; in a fit with three
      or more classes the classes between them are left out of it, and the test across the
      classes is Kruskal–Wallis. A Mann–Whitney p is exact when a class has 8 or fewer units and
      no value is tied, and otherwise the normal approximation with the corrections for ties and
      continuity. In the AUC a tied pair counts as half. The tests and the AUC are made on
      ranks, so they are the same for the rate and for its log10; the medians are given in Hz.
      The broadest classes of CA3 and of the prefrontal fit are compared only where both fits
      have two classes or more. The correlation inside a class is given for classes of 3 or
      more units, with its p by the t approximation.
13. **Reliability gate**, measured on every session before its units are fitted (measurement
    only). Split-half reliability of each feature within each area's main units: the features are
    measured on the average of the odd-numbered and of the even-numbered stored spikes, and the
    Spearman correlation r between the halves is corrected to a full template as 2r / (1 + r). The
    pooled analysis asks all its sessions together, and a refitted fold of rule 14 its training
    sessions: for each feature and area, r is averaged over the sessions that have 10 or more main
    units in the area (the number rule 14 needs to test a held-out session there), weighted by the
    units measured in both halves, and then corrected. If that is below 0.8 for a feature of an
    analysis, the analysis makes no claim for that area in that pooled analysis or fold; nor does
    it where no session has 10 main units in the area. A held-out session's test under rule 14 is
    gated by that session's own values. A session in which fewer than two units have
    the feature in both halves has no correlation and carries no weight in the average
    (clarified on 2026-11-10, before a second session was opened; the case has not arisen).
    *(Reworded on 2026-11-14 for the pooled analysis; the gate is unchanged.)*
    *Changed on 2026-11-10, before any class was fitted and before a second session was opened.*
    The gate first asked each session alone (with two or more main units). Simulations on made-up
    half-template values, with the first session's values taken as the truth, showed that a
    session of the first session's size would then read below 0.8 by chance in about 15% of
    sessions for peak decay in DG and 10% for recovery slope in PFC, and that one such session
    would silence the area in every later round. Asked together, a round reads below 0.8 by
    chance in about 3% of cases after one added session and less after more.
    First session, PFC / CA3 / DG: trough-to-peak 1.00 / 0.98 / 0.98; half-width
    1.00 / 1.00 / 0.99; peak/trough ratio 0.98 / 0.96 / 0.96; peak decay 0.92 / 0.88 / 0.85;
    recovery slope 0.87 / 0.92 / 0.91; falling phase 0.99 / 0.98 / 0.97; rising phase 1.00 / 0.99 /
    0.99; fall slope 0.99 / 0.99 / 0.97; rise slope 0.99 / 0.96 / 0.95. No analysis is held back.
14. **Each session is left out in turn.** *(Rewritten on 2026-11-14 by the note at the top of
    this objective; the text it replaces is under "Superseded: the round design". The two dated
    notes of 2026-11-13 below stay as written.)*
    - *The pool* is every session in `sessions.py` not marked different chain, in the order the
      sessions were received. That order fixes the order of the units, and with it the k-means
      starts, the threshold folds and the resamples; a new session is added at the end.
    - *Chain.* The processing record of every later session of the pool is compared with that of
      the first. A difference in sampling rate, in the high-pass filter's corner, order or
      direction, in the reference, in the template window or the cap on spikes per template, in
      the sorter or the state of curation, or a missing metric column, makes the later session
      "different chain": it is neither tested nor pooled. Gain, probe serial and the number of
      events are recorded only. Two sampling rates count as the same within 1 Hz, because each
      probe's clock is calibrated
      and the stored rates differ after the decimal point. A filtering or re-referencing step that
      only one of the two sessions has is a difference in the filter or the reference; any other
      difference in the list of steps is recorded only. The sorted files do not name the
      sorter: what is compared is the kind of saved sorting and the properties saved with it,
      and the sorter's name and version are recorded from whoever sorted the data. Every stored
      setting of the high-pass step and of the reference step is compared, and so are the order
      of those steps and the probe's own built-in high-pass filter and reference as stored with
      the recording: a difference in any of them is a difference in the filter or the reference.
      A probe that the later session lacks is recorded only. A probe that only the later session
      has cannot be compared and makes it a different chain. A session found to be a different
      chain is marked as such in `sessions.py` and left out of the pool. This rule changes only
      by a dated note, for every session at once.
      (Dated note, 2026-11-13, the student's decision after this comparison stopped round 2 and
      the recording lab's answer, before any class was fitted on the new session: of the
      properties saved with a sorting, those named like a column of the session's metrics table
      are left out of the comparison. They are copies of the metrics, which a curation may or may
      not export to Phy; the analysis reads the metrics from the table, whose columns are
      compared in their own right. The PFC sorting of 2026-07-20 lacks 20 such copies, because
      fewer metrics were exported for its curation; its quality_metrics.csv holds all 31 columns,
      filled for all 409 curated units. Without the copies, the four sortings of the two sessions
      hold the same nine properties.)
      (Dated correction, 2026-11-13, after the review of round 2; the decision and its code are
      unchanged: the properties left out are metric values saved with the sorting at its
      curation, not copies of the table, whose values they do not equal for most units in any of
      the four sortings. The PFC metrics table of 2026-07-20 holds all 31 columns for all 409
      curated units, and the nine columns the analysis reads have no empty cell; eight other
      columns are partly empty, as in the other sortings. The recording lab gave the missing
      properties' cause as probable, not certain.)
    - *State of curation*: the procedure applied after sorting, meaning who curated, with which
      tool, which steps (merges, splits, labels) and which automatic settings. Sessions curated by
      the same procedure are in the same state, however many merges or splits it led to. The
      recording lab's statement decides; until it is given, results that use the session are
      provisional and shown to no one. (Added on 2026-11-14. Round 2's review had noticed that the
      curation of 2026-07-20's PFC probe made fewer new clusters than the other sortings, 0.33
      per final unit against 1.15 to 1.75, with 1 of its 24 main units a merge or split product
      against 18 of 51 on 2026-07-21. The definition counts the procedure, not those numbers. It
      was written with them known, and knowing that the pooled PFC reads "two classes" only with
      these 24 units (2026-07-21 alone: "no classes shown"). The lab was not asked about those
      numbers. Its one statement was made on 2026-11-13, after the chain comparison had stopped
      round 2 and before any class was fitted on 2026-07-20. It answered whether the probe was
      sorted and curated the same way, with the metrics just not saved: "It is likely, I
      probably changed them to avoid measuring all these quality metrics that are time consuming
      and I still did not use". The student replied that day that 2026-07-20 would be used as the
      second session. For 2026-07-20, both probes, that statement is taken as the lab's
      statement, by the student's decision of 2026-11-14, made with these numbers and the pooled
      PFC reading known and resting on the reply of 2026-11-13; the decision takes the change the
      lab names, fewer metrics computed for that probe's export, as no different state of
      curation. The lab has not been asked about the procedure as defined here. The sorter's
      name and version are not yet given for either session.)
    - *Freezing.* A session is opened (its per-session steps are run) only after the pooled
      analysis of the sessions before it is frozen: its model, its statements table and, from two
      sessions on, the two tables of its folds (the rows below and their summary) are copied to
      `models/`, and the SHA-256 of each file's text (with Unix line endings) is recorded below.
      (Added on 2026-11-16: a third session is also opened only after the parts of the blend and
      injection re-checks that the note "Decided on 2026-11-16" under "Re-checks on the next
      session" binds to it have run, and a part that note leaves waiting for hosts is run before
      the first pooled analysis that has them is frozen.)
      An analysis is frozen only after a dated decision on each of its "sessions differ" rows,
      only after each re-check row that its sessions reopened has been revisited with a dated
      note ("Re-checks on the next session"), and only when no row of its folds ended in an error
      and no reading 2 has the intermediate-class check pending. A frozen analysis stays as a
      record, and tests no further session, if one of its sessions is later marked different
      chain, or if a rule that changes the per-session tables changes after it was frozen; the
      pool is then frozen again before the next session is opened. A prospective fold that has
      been run stays the fold of its held-out session, as run, in the verdicts of the pool it was
      run for, also when
      that pool is made again under a changed rule; the held-out session then also gets a
      refitted fold, and both count. It stays reported, as run, beside every later verdict on its
      analysis and area.
    - *Folds.* In a pool of two or more sessions each session is held out in turn. The newest
      session, the last of the pool, is tested on the frozen analysis of exactly the other
      sessions that was frozen before the newest session was opened (its freeze committed before
      the commit that adds the session to `sessions.py`), read from `models/` and checked against
      its SHA-256 lines below: the *prospective* fold. Of two such freezes, the later is used.
      Its numbers are fixed by the frozen files, the held-out session's tables and the seeds, so
      a run that computes it again gives the numbers of its first run; for 2026-07-20 those are
      round 2's test, kept in `reference/round_design_3a6df21/`. Where there is no such frozen
      analysis, the run says "no prospective fold", and the newest session is tested like the
      others. Where the SHA-256 lines below record that analysis and one of its files is missing
      or does not match them, the run stops; it never falls back to a refitted fold. Every other
      session is tested on a *refitted fold*: the pooled analysis of the other sessions, made by
      the same code, with the same seeds as a run of those sessions alone.
    - *Rows.* One per held-out session, analysis with statements and area. A row is not tested,
      and holds only its reason, where the training analysis has no fit there, the area is not
      analysed in the training sessions, the held-out session has fewer than 10 main units there
      or more than 5% of them lack one of the analysis's features (rule 1), or rule 13 or rule 11
      excludes the held-out units. Every other row holds what follows; the refit is left out
      where two classes are not eligible in the held-out session alone. A row whose training
      analysis makes no claim there holds the same, and is not a testable fold.
    - *Transfer*: the training model labels the held-out units. Class shares are compared with
      the training units' (Fisher's exact test for two classes; for more, the chi-square
      statistic of the sessions-by-classes table against 9,999 seeded shuffles of which units are
      held out). A unit is *unmatched* if its distance to the nearest class is above the
      threshold: the k-th smallest of the n such distances of the training model's own units,
      each scored by a model fitted without it (10-fold), with k the smallest whole number at or
      above 0.95 × (n + 1). The share unmatched is tested one-sided against the beta-binomial
      distribution that allows for the threshold having been estimated from n units.
    - *Refit*: the held-out session fitted on its own, in the training model's constants, read
      under the setting of the training statements. The adjusted Rand index is between its own
      two-class labels and the training two-class mixture's labels of the same units. (The text of 2026-11-10 also named "the
      transferred labels"; those come from the chosen mixture, which can have more than two
      classes, and the code has always used the two-class mixture.)
    - *Held-out gain*: the mean, over the held-out units, of the difference in log-density
      between the training two-class and one-class models, and between the training three-class
      and two-class models where three were eligible; with a 95% interval (the 2.5th to 97.5th
      percentile) and a one-sided p from 9,999 resamples of the units, p = (1 + resampled means at
      or below 0) / (1 + 9,999), and the share of the summed gain that the five units with the
      largest gains contribute.
    - *Held-out session against the training sessions*: the balanced accuracy of a logistic
      regression with balanced class weights on the analysis's scaled features (stratified
      10-fold, repeated 10 times) and its p from 1,999 shuffles of the session labels. It is a
      lower bound on session-to-session variation on one track. If p is 0.05 or less, the row
      marks "sessions differ" (see *Freezing*).
    - Sessions differ, pooled_2026-07-21_to_2026-07-20, four_feature, CA3, 2026-07-20 held out:
      decided on 2026-11-16, the student's decision, made with every output of the pooled
      analysis and its folds, and their review, seen.
      - The row is that of the prospective fold (2026-07-20 held out on round 1's frozen
        analysis). It is round 2's test, kept in `reference/round_design_3a6df21/`, so this is
        also the decision on round 2's row: balanced accuracy 0.591, p 0.016.
      - The other five classifier rows of the two folds have p 0.13 to 0.67.
      - The fold is not testable (77 held-out units; 87 needed), so no verdict rests on it.
      - The chain check found no difference in any fact it compares.
      - Counted after the run, outside these rules and descriptive:
        - the difference sits mostly in pooled four-feature CA3's first class, which holds 25
          of its 30 units of 2026-07-21 under 0.40 ms and 11 of its 28 of 2026-07-20; the broad
          class's median half-width also differs (0.248 against 0.275 ms);
        - classifiers on subsets of the features reach the full accuracy only with half-width
          and peak/trough together, and do not need recovery slope;
        - the CA3 main units of 2026-07-20 are smaller (median amplitude 36.5 against
          56.8 µV), with no clear difference in SNR.
      - *Decided.* The pooled analysis is frozen with the row as it stands. It is the analysis on
        which the next session is tested.
        - The difference is treated as variation between sessions on one track, of which the
          classifier is a lower bound. Its cause is not known, and a later session can show
          whether it recurs.
        - The recording lab is asked about the hippocampal probe as it was on 2026-07-20. The
          day it is asked, and its answer or that none had come, are recorded with the freeze.
        - Wherever pooled four-feature CA3 is reported, its first class's members by session
          and this row are given beside it.
    - *A testable fold* for two classes: the training analysis makes a claim in the area (two
      classes eligible, not stopped, no "no claim"), and the held-out session passes the gates
      of *Rows* and has two classes eligible on its own. In a testable fold the pooled two
      classes are *replicated* when the training reading 1 is "two classes", the refit's reading
      1 is "two classes", the refit's adjusted Rand index is 0.8 or more, and the adjusted Rand
      index between the training model's and the pooled analysis's two-class labels of the
      training units is 0.8 or more. Otherwise they are *not replicated*, naming the first of
      these conditions that failed.
    - *The verdict*, where the pooled reading 1 is "two classes": "replicated" when at least one
      fold is testable and every testable fold replicates; "not replicated" when a testable fold
      does not; "not tested by leaving sessions out" when no fold is testable. It is printed as
      "m of k testable folds (of n)", with each fold's reason and the detection rates of rule 10
      at the held-out session's size. Any other pooled reading has nothing to replicate; its
      folds are reported.
    - *More than two classes (replicated in this animal)*, where the pooled reading 2 or the
      prospective fold's frozen reading 2 is a candidate (elsewhere there is no third class to
      replicate). A candidate here is rule 10's "more than two classes (candidate)"; a reading
      with the intermediate-class check pending gives no third-class verdict until the check has
      run. The prospective fold is *testable for three* when its training analysis has
      three classes eligible and makes a claim, and the held-out session passes the gates of
      *Rows*; three classes need not be eligible in the held-out session alone. "Replicated in
      this animal": the pooled reading 2 is a candidate, the prospective fold is testable for
      three, its frozen reading 2 is a candidate, the held-out gain of the three-class over the
      two-class mixture has a p of 0.05 or less, and the adjusted Rand index between the frozen
      and the pooled three-class labels of the training units is 0.8 or more. "Not yet held out":
      there is no prospective fold, its frozen reading 2 is not a candidate, or it is not
      testable for three. Otherwise "not replicated". The other folds are reported beside it.
    - A row that ended in an error leaves no verdict, for two classes or for more, until it is run
      again. A verdict that rests on a fit marked as not converged (rule 4: the pooled analysis's
      fit of that analysis and area, or a training analysis's) waits for the dated note of rule 4.
      The held-out session's refit has no table of fits and is not marked, as in the round
      design.
      A two-class verdict is still "not replicated" once a testable fold that rests on no such fit
      has failed.
    - Printed with the verdicts: the folds' results are not independent, and no correction is
      made across them. (Corrected on 2026-11-16, after the review of the pooled analysis of
      2026-07-21 and 2026-07-20: the text of 2026-11-14 read "Printed with every verdict: the
      folds share training units and seeds", which is false for a pool of two, whose folds
      share no training unit, and the code prints the sentence once, after the verdicts. Until
      the code's next build, `replication.py` prints the text of 2026-11-14.)
      - Every fold is compared with the same pooled analysis.
      - The folds use the same seeds wherever their training sessions list the same analysed
        areas in the same order, as in every pool so far: a fit's seed is set by its place in
        that list.
      - From three sessions on, any two folds also share training units. In a pool of two, each
        fold's held-out units are the other fold's training units.
      - Each added session adds a fold whose own refit must read "two classes" at one session's
        size, so "not replicated" is weak evidence that the classes are absent.
    - *Reported in this order*: the prospective fold as run, and every earlier prospective fold as
      run (from the frozen tables of its analysis; the one of 2026-07-20 against round 1 is round
      2's test, kept in `reference/round_design_3a6df21/`); the pooled readings, each with its classes' members by session and the classifiers'
      rows, marked "not tested out of sample" while every fold trains on a single session; the
      refitted folds.
    - If the area limits are relabelled, the analyses already made stay as fitted, and a second
      analysis, marked with the date of the relabelling, is reported beside the current one.
    - Sessions from one animal on one track replicate across units, not across animals.
    - The order of a run: the chain check, the fits, the intermediate-class check, the
      statements, the outside checks, the folds with their tests, and the checks.
15. **Names.** Narrow-, intermediate- and broad-waveform classes, with the number of members that
    have an axon-like footprint. No cell-type names. The 0.40 ms cut of the narrow-share report
    stays; the fitted boundary is printed beside it. (Clarified on 2026-11-10, after the review
    of the first round: the fitted boundary is the one the side check finds on trough-to-peak
    alone; it is in the class summary and is drawn beside the cut in every class map.)

Frozen analyses (rule 14; the heading read "Frozen rounds" until 2026-11-14), each with the
SHA-256 of its files' text (the model and the statements; from two sessions on also the two fold
tables):

- Round 2026-07-21 (one session), frozen on 2026-11-10 after an independent review of its
  outputs:
  - `models/class_model_2026-07-21.json`:
    `36531b6e6972da4eff5f268e19621fdd49f3f684b281b12d06729f71899f8e67`
  - `models/class_statements_2026-07-21.csv`:
    `3744efc3e8435bf52adeb8f242bcd88151552482f73ab8d22771506fbacadd53`
- Round 2026-07-21 to 2026-07-20 (two sessions) was run and reviewed on 2026-11-13 and not
  frozen; the rounds were replaced on 2026-11-14 (the note at the top of this objective).

Three points differ from the project proposal's Objective 1:

- No contest between feature sets by the consistency of their classes over random subsets:
  stability rewards the smallest set and the two-way split, and choosing by it and then reporting
  it is circular. The three feature sets are declared in advance and each is fitted in full; the
  consistency of each set's classes across left-out sessions is reported from two sessions on
  (rule 14; reworded on 2026-11-14).
- A class needs a test, a valley and stability, not only the score. Overlapping groups are
  reported as components however many units there are.
- A difference in firing rate or regularity between classes is a supporting check: any cut of a
  continuum gives one.

The test is in area 8/46, where the recordings were made, not the proposal's 9/46. Objective 2
reuses these rules and their code, not the models: by the rule under "Comparing cultured and
monkey neurons", the model is fitted again on monkey waveforms rebuilt through the dish chain.


### Superseded: the round design

*Kept word for word on 2026-11-14, when the pooled analysis replaced the rounds (the note at
the top of this objective). Nothing in this section is in force.*

The definition, under the heading of this objective (its last two sentences):

> They say when a fit can be made, and every round applies them unchanged. A *round* is one pass over all the sessions received so far, ending in a frozen model.

Rule 1, its first sentence:

> Main-analysis units of every session received.

Rule 2, the first sentence of its fifth item:

> An analysis starts in an area in the first round where two classes are eligible there (rule 5).

Rule 3:

> 3. **Transform and scaling.** log10 of the durations, of the ratio and of the size of each slope,
> then z-scores with the means and SDs of the main units of the reference session (2026-07-21,
> all analysed areas together), saved with the model. A full-covariance fit does not depend on
> these constants; they stay fixed so that distances and saved models are comparable between
> rounds: once the reference session's own round is frozen, every later round reads them from
> its frozen model.

Rule 4, its last sentence:

> A fit that stops at the 1,000 iterations without having converged is marked in the table of fits; a round that holds one is not frozen until a dated note here says what is done with it.

Rule 5, its third sentence:

> This is decided once per fit and round, on the main version, and reused for that fit's subsets, simulated data sets, the three "main without" versions and every refit of the intermediate-class check.

Rule 10, its last item:

> - A candidate becomes "replicated in this animal" only through rule 14. The number of classes
> is looked at again every round, so a candidate alone is not reported as support for
> Hypothesis 1.

Rule 11, the last sentence of its third item and the first sentence of its fifth:

> A round frozen before then keeps the empty rate.
>
> A fit of more than twice the largest calibrated size of its number of features waits until the truths have been run at a size at least as large as that fit.

Rule 13, as rewritten on 2026-11-10 (its dated note and the first session's values stay in
the rule):

> 13. **Reliability gate**, measured on every session before its units are fitted (measurement
> only). Split-half reliability of each feature within each area's main units: the features are
> measured on the average of the odd-numbered and of the even-numbered stored spikes, and the
> Spearman correlation r between the halves is corrected to a full template as 2r / (1 + r). A
> round asks its sessions together: for each feature and area, r is averaged over the sessions
> that have 10 or more main units in the area (the number rule 14 needs to test a session
> there), weighted by the units measured in both halves, and then corrected. If that is below
> 0.8 for a feature of an analysis, the analysis makes no claim for that area in that round;
> nor does it where no session has 10 main units in the area. The test of a new session under
> rule 14 is gated by that session's own values. A session in which fewer than two units have
> the feature in both halves has no correlation and carries no weight in the average
> (clarified on 2026-11-10, before a second session was opened; the case has not arisen).

Rule 14, without its two dated notes of 2026-11-13, which stay in the rule:

> 14. **Every new session is tested before it is pooled.** A session is opened only after the round
> before it is frozen: its model and its statements table are copied to `models/`, and the
> SHA-256 of each file's text (with Unix line endings) is recorded below.
> - The session's processing record is compared with the reference session's. A difference in
> sampling rate, in the high-pass filter's corner, order or direction, in the reference, in
> the template window or the cap on spikes per template, in the sorter or the state of
> curation, or a missing metric column, makes the session "different chain": it is neither a
> replication nor pooled. Gain, probe serial and the number of events are recorded only.
> Two sampling rates count as the same within 1 Hz, because each probe's clock is calibrated
> and the stored rates differ after the decimal point. A filtering or re-referencing step that
> only one of the two sessions has is a difference in the filter or the reference; any other
> difference in the list of steps is recorded only. The sorted files do not name the
> sorter: what is compared is the kind of saved sorting and the properties saved with it,
> and the sorter's name and version are recorded from whoever sorted the data. Every stored
> setting of the high-pass step and of the reference step is compared, and so are the order
> of those steps and the probe's own built-in high-pass filter and reference as stored with
> the recording: a difference in any of them is a difference in the filter or the reference.
> A probe that the new session lacks is recorded only. A probe that only the new session has
> cannot be compared and makes it a different chain. A session found to be a different chain
> is marked as such in `sessions.py` and left out of every later round.
>
> - Transfer, in each area with at least 10 main units, for each analysis that had started: the
> frozen model labels the new units. An analysis is not tested in an area where more than 5%
> of the new session's main units lack one of its features (rule 1), and makes no claim
> where rule 13 or rule 11 excludes the new session's units. Class shares are compared with the earlier sessions'
> (Fisher's exact test for two classes; for more, the chi-square statistic of the
> sessions-by-classes table against 9,999 seeded shuffles of which units are new). A unit is
> *unmatched* if its distance to the nearest class is above the threshold: the k-th smallest
> of the n such distances of the frozen model's own units, each scored by a model fitted
> without it (10-fold), with k the smallest whole number at or above 0.95 × (n + 1). The share
> unmatched is tested one-sided against the beta-binomial distribution that allows for the
> threshold having been estimated from n units.
> - Refit, where two classes are eligible in the new session alone: frozen "two classes" and
> the new session "two classes" with an adjusted Rand index of 0.8 or more against the
> transferred labels is *replicated*; frozen "two classes" and anything else is *not
> replicated*, printed with the detection rate at that size; frozen anything else is *nothing
> to replicate*. The new session is read under the setting of the frozen round. The adjusted
> Rand index is between the new session's own two-class labels and the frozen two-class
> mixture's labels of the same units.
> - Held-out gain: the mean, over the new units, of the difference in log-density between the
> frozen two-class and one-class models, and between the frozen three-class and two-class
> models where three were eligible; with a 95% interval (the 2.5th to 97.5th percentile) and a
> one-sided p from 9,999 resamples of the units, p = (1 + resampled means at or below 0) /
> (1 + 9,999), and the share of the summed gain that the five units with the largest gains
> contribute.
> - Session against the earlier sessions: the balanced accuracy of a logistic regression with
> balanced class weights on the analysis's scaled features (stratified 10-fold, repeated 10
> times) and its p from 1,999 shuffles of the session labels. It is a lower bound on
> session-to-session variation on one track. If p is 0.05 or less, the replication table marks
> "sessions differ" and the next round's model is not named the reference without a dated
> decision.
> - The next round fits all sessions together by the same rules, with a class-by-session table.
> It is fitted only when every session after its first has been tested in this way.
> Analyses that have become eligible start there. From three sessions on, each analysis is
> also fitted with each session left out in turn, and the left-out session's transferred
> labels are compared with its own fit (adjusted Rand index).
> - "More than two classes (replicated in this animal)": a candidate in the frozen model of one
> round, a held-out gain p of 0.05 or less on the next session, and an adjusted Rand index of
> 0.8 or more between the next round's labels and the frozen three-class labels. A class first
> seen in a round is "not yet held out".
> - If the area limits are relabelled, the frozen models stay as fitted and a second model,
> marked with the date of the relabelling, is reported beside the current round's.
> - Sessions from one animal on one track replicate across units, not across animals.

The heading of the frozen models:

> Frozen rounds (rule 14), each with the SHA-256 of its two files' text:

The first point that differs from the proposal, its last clause:

> the consistency of each set's classes across left-out sessions is reported from three sessions on.

The intermediate-class check's reading "Passes":

> Passes: not broken, not enriched, and step 5 finds the slow members too many to be blends (or there are none). Reported as "not explained by detectable contamination or by 25% blends", still a one-session pilot.

## Intermediate-class check

Notes of 2026-11-10, made before any class was fitted. (1) The check runs on every class that is
neither the narrowest nor the broadest by mean trough-to-peak; the quarter-gap definition below
still decides whether such a class is called intermediate-width. (2) Its refits use the numbers
of classes eligible in the main fit (Objective 1, rule 5), and a refit does not choose a K whose
best solution has a class of fewer than 5 units. (3) It is not run on the fit of all areas
together, which makes no claim. (4) "The scaling fitted on the main set" is the scaling of
Objective 1, rule 3. (5) Class means are the members' mean trough-to-peak in ms. (6) The check is
made on the fit that a claim of more than two classes is about (Objective 1, rule 10): the main
version's fit with the smaller of the numbers of classes chosen by BIC and by ICL, when that is
three or more. The strict and SNR-only statements of that fit use the main version's reading of
the check.

Notes of 2026-11-10 (evening), made when the check was built and before it was run on recorded
units. They say how the steps below are carried out where their wording leaves a choice.
(7) The refit of step 1 is the version "main without likely contaminated" of the round's fits:
the same units, 20 starts. In every refit of steps 1 and 2 the number of classes is chosen as the
fit under check was: the smaller of the numbers by BIC and by ICL. (8) In a refit, the class
compared with the class under check is the one nearest in mean trough-to-peak among the refit's
classes that are neither its narrowest nor its broadest; a refit with fewer than three classes
breaks the class. (9) Step 2 leaves out as many units as there are likely contaminated units in
the fit. If the fit holds fewer testable units that are not likely contaminated than that, no
random refit can be made: a class that step 1 breaks then reads "unstable", with an empty break
rate, because it is not shown to be contamination. (10) Step 5: the two units of a pair are of
one session; the trough depth is the baseline of `features.py` minus the trace's lowest sample;
a shifted trace is filled with its end value; a direction is also skipped if the donor's trace
does not go below its baseline on the host's channel, or if the blend lacks a feature of the
analysis; without any blend the slow members count as unresolved ("partly checked"). (11) Step 6
uses the code of Objective 1's outside checks on the classes of the refit of step 1. (12) A
fit's reading, for rule 10 of Objective 1, is "possibly contaminated" or "unstable" if one of
its checked classes reads so.

Fixed on 2026-11-05, before any clustering. A unit that has picked up another neuron's spikes
averages to a blended waveform, which can sit between narrow and broad. The check asks whether an
intermediate-width class could come from such units.

Terms:

- *Likely contaminated*: `rp_contamination_lower` above 0.20.
- *Testable*: a unit with enough spikes that it could be flagged as likely contaminated while
  still passing the 0.5 cut. With the largest whole number of refractory pairs that keeps
  `rp_contamination` below 0.5, `rp_contamination_lower` is above 0.20 (worked out with the
  formulas in `good_cells.py` and each probe's length and sampling rate). Pair counts are whole
  numbers, so this is not a single cut: in the 2026-07-21 session (both probes), units with
  7,577–7,726, 7,914–8,210, or 8,237 or more spikes are testable. Other units are *slow*: they
  can't be flagged, however contaminated.
- *Intermediate class*: in a fit with at least 3 classes, a class whose mean trough-to-peak lies
  between the narrowest and broadest classes' means, and at least a quarter of that gap from
  each. Each intermediate class is checked separately. If Objective 1 freezes its own definition
  first, that one is used.
- A refit *breaks* a class if it has no intermediate class, or if its intermediate class nearest
  in mean trough-to-peak has moved by 33 µs (one sample at 30 kHz) or more, or its share of units
  has changed by 10 points or more.

Fits: PFC, CA3 and DG each on its own, and the three pooled, whichever of these Objective 1 makes;
OFC and white-matter units are in no fit. Every fit uses the same features, the scaling fitted on
the main set (not re-estimated on a subset), the same score for choosing the number of classes,
at least 20 initializations and fixed random seeds.

Steps, for each fit whose main-set version has an intermediate class (if none has one, the check
stops and says so):

1. Refit without the likely-contaminated units, choosing the number of classes again. Report the
   number of classes, whether the class breaks, the shift of its mean trough-to-peak (µs), the
   change in its share of units (points), and the adjusted Rand index between the two fits on the
   units in both (the agreement of their class labels: 1 when identical, about 0 by chance).
2. Refit 200 times with the likely-contaminated units kept in, each time leaving out instead the
   same number of randomly drawn testable units that aren't likely contaminated, and choosing the
   number of classes again. If there are fewer than 200 possible choices, use each once. The share
   of these refits that break the class is the break rate.
3. If at least 3 members of the class are testable, compare their `rp_contamination` with that of
   the testable members of all other classes: a one-sided Mann–Whitney test (higher in the class),
   where p < 0.05 means the class is enriched. A class with fewer than 3 testable members counts as
   not enriched. Report per class: members, testable members, likely-contaminated members, and the
   median `rp_contamination` of the testable members.
4. Report the share of the class's members that are slow.
5. If step 1 doesn't break the class, step 3 doesn't find it enriched, and the class has slow
   members: take every pair of a narrowest-class member and a broadest-class member on the same
   probe whose unit locations (x, y) are at most 100 µm apart, neither of them likely
   contaminated. In both directions, make the blend 0.75 × host + 0.25 × donor on the host's
   feature channel (its largest |value| channel, as in `features.py`), and skip the pair if the
   donor's template isn't stored on that channel (it isn't one of the donor's sparse channels).
   The donor's trace is first shifted by the whole-sample lag within ±0.3 ms that gives the
   largest dot product with the host's, then scaled so its trough depth equals the host's.
   Measure the blends with the same feature code as the fit and classify them with the main fit's
   model. With s the share of blends assigned to the class, the slow members are too many to be
   blends if P(Binomial(slow units in the fit, s) ≥ slow members of the class) < 0.05.
6. Repeat Objective 1's comparison of firing rate and regularity (LvR) between classes on the
   refit from step 1.

Reading, for each fit on its own, with no correction across tests:

- Possibly contaminated: step 1 breaks the class and fewer than 5% of the random refits do, or
  step 3 finds the class enriched. The class isn't claimed.
- Unstable: step 1 breaks the class, 5% or more of the random refits do, and step 3 doesn't find
  it enriched. Not shown to be contamination, and not robust; the break rate is reported.
- Passes: not broken, not enriched, and step 5 finds the slow members too many to be blends (or
  there are none). Reported as "not explained by detectable contamination or by 25% blends", still
  a pilot until the class is replicated in this animal (Objective 1, rule 14; reworded on
  2026-11-14).
- Partly checked: not broken and not enriched, but the slow members could be blends. Reported as
  "fast members pass; slow members unresolved".
- No result reads "contamination ruled out". In the 2026-07-21 session PFC has one
  likely-contaminated main unit, so step 1 there only leaves out one unit, and a PFC result rests
  mainly on steps 3 and 5.
- DG results note that the contamination estimate hasn't been calibrated on DG units.
- A class that is lost in the strict-check fit is not evidence of contamination.
- A class that appears only in a refit is reported as a sensitivity result, not a finding.

## Comparing cultured and monkey neurons

Fixed on 2026-11-05. No comparison between iPSC-derived and monkey neurons uses the stored monkey
templates. Before any such comparison, the monkey waveforms are rebuilt from the broadband
recording through the dish system's own filtering, sampling rate, spike detection and alignment.
In a review of the preprocessing on 2026-11-05 (not in the repository), dish-like signal chains
moved monkey trough-to-peak by −56 µs (12.5 kHz) and −88 µs (20 kHz), and detected narrow units at
0.27 times the odds of broad units at the same SNR.

## Re-checks on the next session

Thresholds set on the 2026-07-21 session, the test that reopens each on a new session, and what
reopening changes. The first-session figures in brackets are the review's own measurements, made
with its feature code (cubic-spline interpolation, peak time at the maximum); `features.py` gives
slightly different values, so each test is repeated with it.

Notes of 2026-11-10, made before any class was fitted:

- "Peak decay and the other features": no feature-set stability step is run (Objective 1 declares
  its feature sets in advance). The row's test is the reliability gate of Objective 1, rule 13:
  the reliability is measured on every session and asked of a round's sessions together; a
  feature below 0.8 in an area leaves the analyses that use it without a claim there in that
  round.
- "Peak time": measured with the same odd and even halves, as the share of broad units
  (trough-to-peak of 0.40 ms or more on the full template), over the analysed areas together,
  whose trough-to-peak differs by 0.1 ms or more between the halves. First session: 7 of 152
  (PFC 1 of 30, CA3 2 of 76, DG 4 of 46).
- The two re-checks that blend or inject spikes (the first two rows) are deferred until after the
  first replication. Any intermediate-class reading is provisional until the blend re-check has
  run.
- For each replication the unit rule is the frozen one, whatever the other re-checks show. A
  threshold that is reopened is revisited afterwards, with a dated note.

*Noted on 2026-11-14, when Objective 1's rounds were replaced (the note at the top of that
objective).*
- "The first replication" is the first pooled analysis of two or more sessions with its folds
  (Objective 1, rule 14): that of 2026-07-21 and 2026-07-20. The two re-checks that blend or
  inject spikes are therefore due. Neither has code yet, and any intermediate-class reading stays
  provisional until the blend re-check has run. They hold a freeze only once they have run and
  reopened a row (rule 14, *Freezing*). "Each replication" is each new session's prospective
  fold.
- 2026-07-20 reopens the "Peak time" row: 11 of its 111 broad units (9.9%) move by 0.1 ms or more
  between halves, against 7 of 152 (4.6%) in the first session.
- 2026-07-20 also reopens the Bombcell row when it is counted as for the first session: every
  downward unit, white matter against grey matter more than 200 µm from every area limit. White-
  matter units are then flagged 0.92 times as often (3 of 71 against 19 of 414). Counted over
  main units (3 of 27 against 10 of 191) the ratio is 2.1, which does not reopen it. The first
  session's way of counting is kept; it was chosen with both counts known.
- The pooled analysis of the two sessions is made on the current rules. Both reopened rows are
  revisited, with dated notes, before that analysis is frozen: a rule changed after a freeze
  would leave the frozen analysis measured under other rules than the next session. If a revisit
  changes a rule that changes the per-session tables, the pooled analysis is made again under it
  before the freeze, and round 1's frozen files then test no further session (Objective 1, rule
  14). The prospective fold already run, round 2's test, then stays the fold of 2026-07-20, as
  run, in the verdicts of the two sessions, and 2026-07-20 also gets a refitted fold.

*Revisited on 2026-11-16, before the pooled analysis of 2026-07-21 and 2026-07-20 was frozen
(Objective 1, rule 14, Freezing); the student's decisions, made with both sessions' outputs and
the review of their pooled analysis seen.*
- "Peak time": the rule is kept.
  - The counts, recounted with independent code: 7 of 152 broad units of 2026-07-21 (PFC 1 of
    30, CA3 2 of 76, DG 4 of 46) and 11 of 111 of 2026-07-20 (PFC 0 of 16, CA3 4 of 66, DG 7 of
    29) have a trough-to-peak that differs by 0.1 ms or more between the odd and even halves.
    That is 18 of 263 together; Fisher p 0.14 between the sessions.
  - 17 of the 18 movers have a wide or split top: the samples at 90% of the peak or more span a
    median 0.305 ms (0.200 ms in the other broad units), and form two to four separate
    stretches in 14 of them. The other, 2026-07-21 DG unit 828, has a single top of 0.193 ms.
  - The top tenth of the peak is about as tall as the noise of a 250-spike half: a median 1.16
    standard errors of a half's mean, against 1.69 in the other broad units. In each half the
    top tenth is a tenth of that half's peak height in µV, and the standard error is the SD over
    the half's spikes divided by the square root of 250, the median over the recording's 30 kHz
    samples 0.1 to 1.5 ms after that half's trough; the ratio is averaged over the two halves.
    In these two sessions no unit moves where it is 2.5 or more (0 of 70). Noise decides where
    the top's centre falls.
  - The plain maximum, the centre at 95% or more and the middle of the unbroken stretch around
    the maximum move more units in both sessions.
  - The centre at 80% or more moves fewer (6 and 4). Its split-half reliability is within 0.0032
    of this rule's, higher in some areas and lower in others. It is not adopted, having been
    found after both sessions were seen.
  - Trough-to-peak's split-half reliability stays 0.98 or more in every area.
  - Labelled by the pooled two-feature mixtures of two classes, 1 of the 18 movers takes a
    different class in its two halves, against 10 of the 245 other broad units.
  - The row stays as it is. Over both sessions 6.8% of broad units move, above its mark, so
    later sessions will probably reopen it; each is revisited again.
- "Bombcell non-somatic sensitivity": the row says "Drop the sensitivity".
  - Counted the first session's way (every downward unit; white matter against grey matter more
    than 200 µm from every area limit; the flag of the features table):
    - 2026-07-21: white-matter units are flagged 3.18 times as often (6 of 58 against 15 of 461;
      95% interval 1.30 to 7.50). The 3.7 in the table below came from the review's own feature
      code.
    - 2026-07-20: 0.92 times (3 of 71 against 19 of 414; 0.29 to 2.78).
    - Over both sessions: 1.80 (0.89 to 3.56).
  - White-matter units lie on the prefrontal probe only, and 16 of 2026-07-20's 19 grey-matter
    flags are on the hippocampal probe. With the prefrontal probe's grey matter alone,
    2026-07-20 gives 1.83.
  - From 2026-11-16 the version "main without Bombcell non-somatic" is no longer a sensitivity:
    no reading, and no results note or README section written from then on, reads its rows as
    one; earlier notes stay as written. Rules 7 and 12 still compute them, as later pooled
    analyses will, and a fit of the version that does not converge still counts in rule 4's
    guard.
  - That it is still computed departs from the row's word "Drop" in that one respect. Removing it
    from the code would change each session's narrow-share table, and would set off what rule
    14's Freezing bullet and the notes of 2026-11-14 fix for a rule that changes the per-session
    tables.
    Nothing that the frozen analysis or the next session is measured with changes.
  - The version was not inert. Without its units the two-feature splits of CA3 and DG move
    (adjusted Rand index against main 0.79 and 0.73), and its outside checks read "met" where
    main's do not (two-feature PFC rate and two-feature CA3 LvR). "Met" is judged on main.
  - The flag stays a column, counted by class (rule 12).
  - The row is closed: later sessions do not count it. This reading of "Drop the sensitivity" is
    for this row; the near-white-matter row is read when its test reopens it.

*Decided on 2026-11-16, before the pooled analysis of 2026-07-21 and 2026-07-20 was frozen; the
student's decision.*
- The blend re-check, and the injection re-check in each area whose hosts the dated notes of the
  next bullet allow, are run on 2026-07-21 and 2026-07-20 before a third session is opened.
- Their tests are settled first by dated notes, written before they run:
  - which pairs the blend re-check counts;
  - for the injection re-check, which units are hosts, whether CA3 is injected (the row names PFC
    and DG), and whether its errors are means, as the row says, or medians, as the review of
    2026-11-05 used.
- The host counts are known when these notes are written: over the two sessions PFC has 12 strict
  and 28 main units firing at 2 Hz or more (the review of 2026-11-05 took strict units at 2 Hz or
  more as its hosts), and the row asks for 20.
- A part left waiting for more hosts (the injection re-check in an area whose hosts the dated
  notes do not allow on 2026-07-21 and 2026-07-20) holds neither a freeze nor the opening of a
  session while it waits. It runs on the first pooled analysis that has enough hosts there,
  before that analysis is frozen; for such a part this replaces the sentence of 2026-11-14 above,
  "They hold a freeze only once they have run and reopened a row".
- If either re-check reopens a row and its revisit changes a rule that changes the per-session
  tables, the pooled analysis is made again and frozen again before a third session is opened,
  after dated notes on how the pool made again is named and where the changed rule is recorded.
  Whether or not the main units change, rule 14's Freezing bullet decides the folds of
  2026-07-20.

| Threshold | Test on the new session | Reopened if | Then |
|---|---|---|---|
| Likely contaminated: `rp_contamination_lower` above 0.20 | Blend nearby narrow and broad units at 20%, the donor scaled to the host's trough depth | Trough-to-peak moves by 33 µs or more in at least half of the nearby narrow–broad pairs (38% in the first session) | Reconsider the 0.20 threshold |
| `rp_contamination` as stored (stray spikes assumed steady) | Inject spikes of real neighbouring units into PFC hosts (at least 20) and, for the first time, DG hosts | An estimator that follows the unit's firing rate has a mean absolute error at least 0.05 lower, or an area's mean bias exceeds 0.05 | Report it and revisit the rule; the rule keeps the stored `rp_contamination` until then |
| `rp_contamination` below 0.5 | Narrow shares with and without the likely-contaminated units | They differ by 5 points or more in an area | Revisit the cut |
| More than 500 spikes | Narrow share of units with 100–500 spikes that pass everything else, against the main set (Fisher's exact test) | They differ by 10 points or more, with p < 0.05 | Revisit the floor |
| SNR at least 3, or above 30 µV | Narrow shares with SNR ≥ 3 alone (the SNR-only check) against the main set | Reported every session, not a trigger | The gate stays unless a gate is shown not to select on spike width |
| Peak time: the centre of the samples at 90% of the peak or more | Templates rebuilt from random halves of each unit's spikes | 5% or more of broad units' peak times move by 100 µs or more | Revisit the rule |
| Peak decay and the other features | Objective 1's feature-set stability step | That step drops a feature | The feature leaves the clustering set |
| Bombcell non-somatic sensitivity | How often white-matter and grey-matter units are flagged | White-matter units are flagged less than twice as often (3.7 times in the first session) | Drop the sensitivity |
| Near-white-matter sensitivity | The recording lab's estimate of the limits' uncertainty | The limits are confirmed | Drop the sensitivity |
