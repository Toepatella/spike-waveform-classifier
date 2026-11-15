"""The intermediate-class check of analysis_plan.md. A unit that has picked up another neuron's
spikes averages to a blended waveform, which can sit between narrow and broad. The check is made
on the fit that a claim of more than two classes would be about: an area's main fit with the
smaller of the numbers of classes chosen by BIC and by ICL, when that is three or more. Of each
class of that fit other than the narrowest and the broadest it asks whether such units could have
made the class. The classes are those saved in the model file of the pooled analysis or fold. One
row per class goes to outputs/class_intermediate_<name>.csv, where class_statements.py reads the
readings."""

import itertools
import math

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

import classes
from class_outside import FIRING, class_differences
from class_statements import extra_class_name
from features import baseline_level, waveform_features
from good_cells import MAX_CONTAMINATION, contamination_from_pairs, contamination_lower_bound
from load_data import OUTPUT_DIR, load_analyzer
from mixture import N_INIT, choose_class_count, class_sizes, hard_labels, icl, lowest_score
from report import LIKELY_CONTAMINATED, versions
from sessions import dataset_name, pool_from_command_line

REFIT_VERSION = "main without likely contaminated"  # the version of the fits that is step 1's refit
RANDOM_REFITS = 200  # step 2: refits that leave out randomly drawn testable units instead
MOVED_MS = 0.033  # a refit breaks a class whose mean trough-to-peak moves by this much (one sample at 30 kHz)...
SHARE_CHANGED = 0.10  # ...or whose share of the units changes by this much
FEW_RANDOM_BREAKS = 0.05  # a break is laid to the contaminated units if under this share of random refits break the class
MIN_TESTABLE_MEMBERS = 3  # step 3 needs this many testable members
ENRICHED_BELOW = 0.05  # step 3: the class is enriched at a one-sided p under this
NEARBY_UM = 100.0  # step 5: the two units of a blend lie at most this far apart
HOST_SHARE = 0.75  # step 5: a blend is this much of the host's waveform...
DONOR_SHARE = 0.25  # ...and this much of the donor's
MAX_LAG_MS = 0.3  # step 5: the donor is shifted by at most this to line up with the host
TOO_MANY_BELOW = 0.05  # step 5: the slow members are too many to be blends at a p under this
RANDOM_SEED = 7000  # the random refits use the main fit's seed plus this, and 10 more per refit
FIRING_SEED = 6900  # step 6 uses the main fit's seed plus this
COLUMNS = [
    "analysis", "fit", "class", "called", "classes", "units", "members", "mean_trough_to_peak_ms", "share",
    "likely_contaminated_units", "refit_units", "refit_classes", "broken", "moved_us", "share_change_points",
    "rand_index", "random_refits", "random_breaks", "break_rate", "testable_members",
    "likely_contaminated_members", "median_contamination_testable", "enriched_p", "enriched", "slow_members",
    "slow_share", "slow_units", "blends", "blends_skipped", "blend_share", "too_many_p", "too_many",
    "refit_rate_p", "refit_rate_auc", "refit_lvr_p", "refit_lvr_auc", "reading", "note",
]
NOTES = {"DG": "the contamination estimate has not been calibrated on DG units"}


def most_pairs_below_cut(num_spikes, total_samples, fs):
    """The largest whole number of refractory pairs that keeps rp_contamination below the cut of
    the good-cell rule, for a unit with this many spikes."""
    pairs = 0
    while contamination_from_pairs(pairs + 1, num_spikes, total_samples, fs) < MAX_CONTAMINATION:
        pairs += 1
    return pairs


def is_testable(num_spikes, total_samples, fs):
    """Whether a unit has enough spikes that it could be flagged as likely contaminated while
    still passing the cut: with the most pairs that pass, its lower bound is above
    LIKELY_CONTAMINATED. The other units are slow: they cannot be flagged, however contaminated."""
    pairs = most_pairs_below_cut(num_spikes, total_samples, fs)
    return contamination_lower_bound(pairs, num_spikes, total_samples, fs) > LIKELY_CONTAMINATED


def probe_files(session, probe):
    """What the check reads from one probe's stored files: the recording's length and sampling
    rate, the average templates and the sorted spike time within them, each unit's stored
    channels, and each unit's location (x, y) in um."""
    analyzer = load_analyzer(session, probe)
    templates_extension = analyzer.get_extension("templates")
    fs = analyzer.sampling_frequency
    return {
        "total_samples": analyzer.get_total_samples(),
        "fs": fs,
        "templates": templates_extension.get_data(operator="average"),  # units x time x channels
        "sorted_ms": templates_extension.nbefore * 1000 / fs,
        "unit_ids": list(analyzer.unit_ids),
        "stored_channels": analyzer.sparsity.unit_id_to_channel_indices,
        "locations": analyzer.get_extension("unit_locations").get_data()[:, :2],
    }


def load_files(table):
    """The stored files of every session and probe in a unit table: {(session, probe): probe_files}."""
    files = {}
    for session, probe in zip(table.session, table.probe):
        if (session, probe) not in files:
            files[(session, probe)] = probe_files(session, probe)
    return files


def testable_units(units, files):
    """True for each unit of a table that is testable (is_testable) in its own recording."""
    testable = []
    for unit in units.itertuples():
        probe = files[(unit.session, unit.probe)]
        testable.append(is_testable(unit.num_spikes, probe["total_samples"], probe["fs"]))
    return np.array(testable, dtype=bool)


def claimed_classes(version_fit):
    """The number of classes that a claim of more than two classes would be about in a fitted
    version (Objective 1, rule 10): the smaller of the numbers chosen by BIC and by ICL."""
    rows = []
    for count, numbers in version_fit["fits"].items():
        sizes = class_sizes(hard_labels(version_fit["points"], numbers), count)
        rows.append({"classes": count, "icl": icl(numbers, version_fit["points"]), "smallest_class": min(sizes)})
    return min(version_fit["chosen"], lowest_score(rows, "icl"))


def means_and_shares(width_ms, labels):
    """Each class's mean trough-to-peak (ms) over its members and its share of the units, in class
    order. The labels count from 0 in width order and every class has a member."""
    means = []
    shares = []
    for k in range(int(labels.max()) + 1):
        means.append(float(np.mean(width_ms[labels == k])))
        shares.append(float(np.mean(labels == k)))
    return means, shares


def breaks(mean_ms, share, refit_means, refit_shares):
    """Whether a refit breaks a class of the fit under check: the refit has no class between its
    narrowest and its broadest; or the one of those nearest in mean trough-to-peak lies MOVED_MS or
    more from the class's mean; or its share of the units differs by SHARE_CHANGED or more.
    Returns (broken, the shift in ms, the change in share); the last two are NaN when the refit
    has no class in between."""
    if len(refit_means) < 3:
        return True, np.nan, np.nan
    nearest = 1
    for k in range(1, len(refit_means) - 1):
        if abs(refit_means[k] - mean_ms) < abs(refit_means[nearest] - mean_ms):
            nearest = k
    moved = refit_means[nearest] - mean_ms
    changed = refit_shares[nearest] - share
    return bool(abs(moved) >= MOVED_MS or abs(changed) >= SHARE_CHANGED), moved, changed


def refit_labels(points, width_ms, counts, seed):
    """Fit the points again and choose the number of classes as the fit under check was chosen:
    the smaller of the BIC and the ICL choice among `counts`, with 20 starts. Returns each point's
    class, counted from 0 in width order."""
    chosen, rows, fits = choose_class_count(points, counts, N_INIT, seed)
    claimed = min(chosen, lowest_score(rows, "icl"))
    return hard_labels(points, classes.number_by_width(fits[claimed], points, width_ms))


def left_out_sets(pool, size, seed):
    """The sets of units that the random refits of step 2 leave out: `size` of the positions in
    `pool` each, RANDOM_REFITS seeded draws, or every possible set once if there are fewer than
    that. No set if the pool holds fewer than `size` units."""
    if size > len(pool):
        return []
    if math.comb(len(pool), size) < RANDOM_REFITS:
        return [list(chosen) for chosen in itertools.combinations(pool, size)]
    rng = np.random.default_rng(seed)
    sets = []
    for draw in range(RANDOM_REFITS):
        sets.append(sorted(rng.choice(pool, size=size, replace=False).tolist()))
    return sets


def enrichment_p(contamination, members, testable):
    """Step 3: the one-sided Mann-Whitney p of rp_contamination being higher in a class's testable
    members than in the testable members of all other classes. NaN with fewer than
    MIN_TESTABLE_MEMBERS testable members (the class then counts as not enriched) or without a
    testable unit in the other classes."""
    inside = contamination[members & testable]
    outside = contamination[~members & testable]
    if len(inside) < MIN_TESTABLE_MEMBERS or len(outside) == 0:
        return np.nan
    return float(stats.mannwhitneyu(inside, outside, alternative="greater").pvalue)


def shifted(trace, lag):
    """The trace moved later by `lag` samples (earlier if negative), its end value repeated to
    fill the gap."""
    moved = np.empty(len(trace))
    if lag > 0:
        moved[lag:] = trace[:-lag]
        moved[:lag] = trace[0]
    elif lag < 0:
        moved[:lag] = trace[-lag:]
        moved[lag:] = trace[-1]
    else:
        moved[:] = trace
    return moved


def blend(host, donor, fs):
    """Step 5: HOST_SHARE of the host's trace plus DONOR_SHARE of the donor's, both on the host's
    feature channel (1-D, uV) and each taken from its own baseline. The donor is first shifted by
    the whole-sample lag within MAX_LAG_MS that gives the largest dot product with the host, then
    scaled so that its lowest sample is as far below the baseline as the host's. None if the
    donor's trace does not go below its baseline."""
    host = np.asarray(host, dtype=float) - baseline_level(host, fs)
    donor = np.asarray(donor, dtype=float) - baseline_level(donor, fs)
    most = int(round(MAX_LAG_MS * fs / 1000))
    best = None
    best_product = -np.inf
    for lag in range(-most, most + 1):
        moved = shifted(donor, lag)
        product = float(np.dot(host, moved))
        if product > best_product:
            best_product = product
            best = moved
    if best.min() >= 0:
        return None
    return HOST_SHARE * host + DONOR_SHARE * best * (host.min() / best.min())


def blend_points(analysis, units, labels, likely, files, scaling):
    """Step 5: the blends as points of the analysis. Every pair of a narrowest-class and a
    broadest-class unit of one session and probe whose locations are at most NEARBY_UM apart,
    neither likely contaminated, is blended in both directions on the host's feature channel and
    measured with features.py. A direction is skipped if the donor's template is not stored on
    that channel, if the donor has no trough there, or if the blend lacks a feature of the
    analysis. Returns (points, the directions skipped)."""
    measured_rows = []
    skipped = 0
    for i in np.flatnonzero((labels == 0) & ~likely):
        for j in np.flatnonzero((labels == labels.max()) & ~likely):
            first = units.iloc[i]
            second = units.iloc[j]
            if first.session != second.session or first.probe != second.probe:
                continue
            probe = files[(first.session, first.probe)]
            first_k = probe["unit_ids"].index(first.unit_id)
            second_k = probe["unit_ids"].index(second.unit_id)
            apart = probe["locations"][first_k] - probe["locations"][second_k]
            if np.sqrt(apart[0] ** 2 + apart[1] ** 2) > NEARBY_UM:
                continue
            for host, host_k, donor, donor_k in [(first, first_k, second, second_k), (second, second_k, first, first_k)]:
                channel = int(host.channel)
                if channel not in probe["stored_channels"][donor.unit_id]:
                    skipped += 1
                    continue
                trace = blend(probe["templates"][host_k][:, channel], probe["templates"][donor_k][:, channel], probe["fs"])
                if trace is None:
                    skipped += 1
                    continue
                features, landmarks = waveform_features(trace, probe["fs"], probe["sorted_ms"])
                measured_rows.append(features)
    if len(measured_rows) == 0:
        return np.empty((0, len(classes.ANALYSES[analysis]))), skipped
    points = classes.to_points(pd.DataFrame(measured_rows), analysis, scaling)
    complete = ~np.isnan(points).any(axis=1)
    return points[complete], skipped + int((~complete).sum())


def reading(broken, break_rate, enriched, slow_members, too_many):
    """The check's reading of one class, from its steps. Possibly contaminated: step 1 breaks the
    class and fewer than FEW_RANDOM_BREAKS of the random refits do, or step 3 finds it enriched.
    Unstable: step 1 breaks it and it is not possibly contaminated (the random refits break it
    too, or none could be made). Passes: not broken, not enriched, and its slow members are too
    many to be blends, or it has none. Otherwise partly checked: the slow members could be blends."""
    if (broken and break_rate < FEW_RANDOM_BREAKS) or enriched:  # an empty break rate is not under the limit
        return "possibly contaminated"
    if broken:
        return "unstable"
    if slow_members == 0 or too_many:
        return "passes"
    return "partly checked"


def check_fit(analysis, fit, fitted, files, scaling):
    """The check of one analysis in one area's fit: one row per class of the claimed fit other
    than the narrowest and the broadest. `fitted` holds the fit's versions as classes.load_fitted
    returns them. No row if the claimed fit has fewer than three classes."""
    main = fitted[classes.MAIN]
    count = claimed_classes(main)
    if count < 3:
        return []
    points = main["points"]
    units = main["units"]
    width_ms = units.trough_to_peak_ms.to_numpy(dtype=float)
    labels = hard_labels(points, main["fits"][count])  # counted from 0 in width order
    means, shares = means_and_shares(width_ms, labels)
    likely = (units.rp_contamination_lower > LIKELY_CONTAMINATED).to_numpy()
    testable = testable_units(units, files)
    contamination = units.rp_contamination.to_numpy(dtype=float)
    slow_units = int((~testable).sum())

    # step 1: the fit without the likely contaminated units is the version of that name
    refit = fitted[REFIT_VERSION]
    refit_count = claimed_classes(refit)
    refit_units = refit["units"]
    refit_class = hard_labels(refit["points"], refit["fits"][refit_count])
    refit_means, refit_shares = means_and_shares(refit_units.trough_to_peak_ms.to_numpy(dtype=float), refit_class)
    class_by_position = dict(zip(main["positions"], labels))
    main_class_of_refit_units = [class_by_position[position] for position in refit["positions"]]
    rand_index = adjusted_rand_score(main_class_of_refit_units, refit_class)

    # step 2: the likely contaminated units stay in; as many testable units that are not likely
    # contaminated are left out instead
    random_fits = []
    pool = np.flatnonzero(testable & ~likely)
    for number, left_out in enumerate(left_out_sets(pool, int(likely.sum()), main["seed"] + RANDOM_SEED)):
        keep = np.ones(len(points), dtype=bool)
        keep[left_out] = False
        again = refit_labels(points[keep], width_ms[keep], main["counts"], main["seed"] + RANDOM_SEED + 10 * (number + 1))
        random_fits.append(means_and_shares(width_ms[keep], again))

    # step 6: rate and LvR between the classes of the refit of step 1
    firing = {}
    for place, variable in enumerate(FIRING):
        firing[variable] = {"p": np.nan, "auc": np.nan}
        if refit_count >= 2:
            values = refit_units[variable].to_numpy(dtype=float)
            firing[variable] = class_differences(values, refit_class, main["seed"] + FIRING_SEED + place)

    blended = None  # the blends' classes under the claimed fit, made once a class needs them
    blends_skipped = 0
    rows = []
    for k in range(1, count - 1):
        members = labels == k
        broken, moved, changed = breaks(means[k], shares[k], refit_means, refit_shares)
        random_breaks = 0
        for other_means, other_shares in random_fits:
            if breaks(means[k], shares[k], other_means, other_shares)[0]:
                random_breaks += 1
        break_rate = np.nan
        if len(random_fits) > 0:
            break_rate = random_breaks / len(random_fits)
        p_enriched = enrichment_p(contamination, members, testable)
        enriched = bool(p_enriched < ENRICHED_BELOW)  # False without a p
        slow_members = int((members & ~testable).sum())
        median_contamination = np.nan
        if (members & testable).any():
            median_contamination = float(np.median(contamination[members & testable]))
        row = {
            "analysis": analysis, "fit": fit, "class": k + 1, "called": extra_class_name(means, k),
            "classes": count, "units": len(points), "members": int(members.sum()),
            "mean_trough_to_peak_ms": means[k], "share": shares[k],
            "likely_contaminated_units": int(likely.sum()),
            "refit_units": len(refit_class), "refit_classes": refit_count, "broken": broken,
            "moved_us": 1000 * moved, "share_change_points": 100 * changed, "rand_index": rand_index,
            "random_refits": len(random_fits), "random_breaks": random_breaks, "break_rate": break_rate,
            "testable_members": int((members & testable).sum()),
            "likely_contaminated_members": int((members & likely).sum()),
            "median_contamination_testable": median_contamination,
            "enriched_p": p_enriched, "enriched": enriched,
            "slow_members": slow_members, "slow_share": slow_members / int(members.sum()), "slow_units": slow_units,
            "blends": np.nan, "blends_skipped": np.nan, "blend_share": np.nan, "too_many_p": np.nan,
        }
        if not broken and not enriched and slow_members > 0:  # step 5
            if blended is None:
                blend_at, blends_skipped = blend_points(analysis, units, labels, likely, files, scaling)
                blended = np.empty(0, dtype=int)
                if len(blend_at) > 0:
                    blended = hard_labels(blend_at, main["fits"][count])
            row["blends"] = len(blended)
            row["blends_skipped"] = blends_skipped
            if len(blended) > 0:
                row["blend_share"] = float(np.mean(blended == k))
                # the chance that at least this many of the fit's slow units fall in the class as blends do
                row["too_many_p"] = float(stats.binom.sf(slow_members - 1, slow_units, row["blend_share"]))
        row["too_many"] = bool(row["too_many_p"] < TOO_MANY_BELOW)  # False without blends
        row["refit_rate_p"] = firing["rate_hz"]["p"]
        row["refit_rate_auc"] = firing["rate_hz"]["auc"]
        row["refit_lvr_p"] = firing["lvr"]["p"]
        row["refit_lvr_auc"] = firing["lvr"]["auc"]
        row["reading"] = reading(broken, break_rate, enriched, slow_members, row["too_many"])
        row["note"] = NOTES.get(fit, "")
        rows.append(row)
    return rows


def main(sessions, name):
    """Run the check on every analysis with statements in every area's fit of the model file
    written under `name` for these sessions (the pool, or a fold's training sessions), and write
    the table. Fits whose claimed number of classes is under three get no row."""
    threadpool_limits(1)  # one thread, so that a fit gives the same numbers in every process
    classes.refuse_frozen_name(name)
    model = classes.load_model(name)
    table = classes.load_table(sessions)
    masks = versions(table)
    fits_listed = classes.fit_names(sessions)
    files = None  # read once a fit needs them
    rows = []
    for analysis in classes.STATEMENT_ANALYSES:
        for fit in classes.analysed_areas(sessions):
            if fit not in model["fits"][analysis]:
                continue
            inputs = classes.version_inputs(table, masks, analysis, fit, model["scaling"], fits_listed)
            fitted = classes.load_fitted(analysis, model["fits"][analysis][fit], inputs)
            if claimed_classes(fitted[classes.MAIN]) < 3:
                continue
            if files is None:
                files = load_files(table[table.analysed])
            rows = rows + check_fit(analysis, fit, fitted, files, model["scaling"])
    checked = pd.DataFrame(rows, columns=COLUMNS)
    checked.to_csv(OUTPUT_DIR / f"class_intermediate_{name}.csv", index=False)
    if len(checked) == 0:
        print("No fit has three or more classes by BIC and by ICL: nothing to check.")
        return
    pd.set_option("display.width", 200)
    shown = [
        "analysis", "fit", "class", "called", "members", "broken", "break_rate", "enriched", "slow_share",
        "blend_share", "too_many", "reading",
    ]
    print(checked[shown].round(3).to_string(index=False))
    print("No reading means that contamination is ruled out.")


if __name__ == "__main__":
    sessions = pool_from_command_line()
    main(sessions, dataset_name(sessions))
