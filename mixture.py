"""Gaussian mixtures on plain arrays: fits, scores, the test by simulation, the valley between two
classes, distances and overlaps. Points are units x features in any number of features. A fitted
mixture is held as plain numbers, a dict of weights, means and covariances. No function here reads
a file."""

import diptest
import numpy as np
from scipy import special, stats
from sklearn.mixture import GaussianMixture

N_INIT = 20  # starts of every fit that gives classes
TEST_STARTS = 5  # starts of every refit inside a test by simulation or a stability subset
REG_COVAR = 0.001  # added to each class's variances, in the scaled units of the points
TOLERANCE = 1e-5  # a fit stops when its mean log-likelihood per unit gains less than this in a step
MAX_ITERATIONS = 1000
MAX_CLASSES = 5
UNITS_PER_PARAMETER = 3  # a class count needs at least this many units per free parameter
MIN_CLASS_UNITS = 5  # a class count whose best fit has a smaller class is not chosen
RIDGELINE_POINTS = 201


def parameter_count(classes, dimensions):
    """Free parameters of a full-covariance mixture: the weights (one fewer than the classes), and
    each class's mean and covariance."""
    per_class = dimensions + dimensions * (dimensions + 1) // 2
    return (classes - 1) + classes * per_class


def eligible_class_counts(units, dimensions):
    """The class counts, from 1 up, with at least UNITS_PER_PARAMETER units per free parameter."""
    counts = []
    for classes in range(1, MAX_CLASSES + 1):
        if units < UNITS_PER_PARAMETER * parameter_count(classes, dimensions):
            break
        counts.append(classes)
    return counts


def class_log_densities(points, numbers):
    """log(weight x density) of each point under each class: units x classes."""
    columns = []
    for weight, mean, covariance in zip(numbers["weights"], numbers["means"], numbers["covariances"]):
        density = stats.multivariate_normal(mean=mean, cov=covariance)
        columns.append(np.log(weight) + density.logpdf(points))
    return np.column_stack(columns)


def log_likelihood(points, numbers):
    """Log-likelihood of the points under the mixture, summed over the units."""
    return float(np.sum(special.logsumexp(class_log_densities(points, numbers), axis=1)))


def responsibilities(points, numbers):
    """Each point's probability of belonging to each class: units x classes, rows summing to 1."""
    log_densities = class_log_densities(points, numbers)
    totals = special.logsumexp(log_densities, axis=1, keepdims=True)
    return np.exp(log_densities - totals)


def hard_labels(points, numbers):
    """Each point's most probable class, as a position in the mixture's class order (from 0)."""
    return np.argmax(responsibilities(points, numbers), axis=1)


def class_sizes(labels, classes):
    """How many points carry each label 0 .. classes - 1."""
    sizes = []
    for k in range(classes):
        sizes.append(int(np.sum(labels == k)))
    return sizes


def fit_mixture(points, classes, starts, seed):
    """Fit a full-covariance mixture of this many classes, keeping the best of `starts` starts.

    Returns its plain numbers: weights, means, covariances, the log-likelihood computed from them,
    and whether the best start converged. One class has a formula (the mean and the covariance of
    the points, plus REG_COVAR), so it is not fitted by iteration.
    """
    dimensions = points.shape[1]
    if classes == 1:
        centred = points - points.mean(axis=0)
        covariance = centred.T @ centred / len(points) + REG_COVAR * np.eye(dimensions)
        numbers = {
            "weights": np.array([1.0]),
            "means": points.mean(axis=0).reshape(1, dimensions),
            "covariances": covariance.reshape(1, dimensions, dimensions),
            "converged": True,
        }
    else:
        model = GaussianMixture(
            n_components=classes, covariance_type="full", n_init=starts, reg_covar=REG_COVAR,
            tol=TOLERANCE, max_iter=MAX_ITERATIONS, random_state=seed,
        )
        model.fit(points)
        numbers = {
            "weights": model.weights_,
            "means": model.means_,
            "covariances": model.covariances_,
            "converged": bool(model.converged_),
        }
    # scikit-learn's own lower bound is the likelihood before its last update, not that of the
    # numbers it returns
    numbers["log_likelihood"] = log_likelihood(points, numbers)
    return numbers


def score_from_likelihood(total_log_likelihood, classes, dimensions, units):
    """BIC from a log-likelihood: -2 x log-likelihood + parameters x ln(units). Lower is better."""
    return -2 * total_log_likelihood + parameter_count(classes, dimensions) * np.log(units)


def bic(numbers, points):
    """BIC of the mixture on these points. Lower is better."""
    classes = len(numbers["weights"])
    return score_from_likelihood(log_likelihood(points, numbers), classes, points.shape[1], len(points))


def icl(numbers, points):
    """ICL of the mixture on these points: BIC plus a penalty for units that sit between classes,
    -2 x the sum of ln(each unit's probability of its most probable class). Lower is better."""
    best = responsibilities(points, numbers).max(axis=1)
    return bic(numbers, points) - 2 * float(np.sum(np.log(best)))


def lowest_score(rows, column):
    """The class count with the lowest value in `column`, among the rows whose smallest class has
    at least MIN_CLASS_UNITS units. One class if no row qualifies."""
    best_classes = 1
    best_value = np.inf
    for row in rows:
        if row["smallest_class"] >= MIN_CLASS_UNITS and row[column] < best_value:
            best_classes = row["classes"]
            best_value = row[column]
    return best_classes


def choose_class_count(points, counts, starts, seed):
    """Fit each class count in `counts` and choose the one with the lowest BIC.

    Returns (chosen count, rows, fits): one row per count with its parameters, log-likelihood, BIC,
    ICL, smallest class and convergence, and the fitted numbers by count.
    """
    rows = []
    fits = {}
    for classes in counts:
        numbers = fit_mixture(points, classes, starts, seed + classes)
        sizes = class_sizes(hard_labels(points, numbers), classes)
        rows.append({
            "classes": classes,
            "parameters": parameter_count(classes, points.shape[1]),
            "log_likelihood": numbers["log_likelihood"],
            "bic": bic(numbers, points),
            "icl": icl(numbers, points),
            "smallest_class": min(sizes),
            "converged": numbers["converged"],
        })
        fits[classes] = numbers
    return lowest_score(rows, "bic"), rows, fits


def sample_mixture(numbers, count, rng):
    """`count` points drawn from the mixture with the numpy generator `rng`.

    GaussianMixture.sample is not used: with a number as its seed it returns the same draw on
    every call.
    """
    weights = np.asarray(numbers["weights"], dtype=float)
    sizes = rng.multinomial(count, weights / weights.sum())
    parts = []
    for size, mean, covariance in zip(sizes, numbers["means"], numbers["covariances"]):
        parts.append(rng.multivariate_normal(mean, covariance, size=size))
    return np.vstack(parts)


def gain_of_one_more_class(points, classes, seed):
    """The gain of one more class: 2 x (log-likelihood with classes + 1 - log-likelihood with
    classes), both mixtures fitted with TEST_STARTS starts. Returns (gain, the numbers of the
    smaller fit). Raises ValueError if the gain is not a finite number."""
    smaller = fit_mixture(points, classes, TEST_STARTS, seed)
    larger = fit_mixture(points, classes + 1, TEST_STARTS, seed + 1)
    gain = 2 * (larger["log_likelihood"] - smaller["log_likelihood"])
    if not np.isfinite(gain):
        raise ValueError("the gain of one more class is not a finite number")
    return gain, smaller


def simulation_test(points, classes, repeats, seed, stop_after):
    """Test by simulation of `classes` against `classes + 1`.

    The test makes its own fits of the points, with TEST_STARTS starts, and takes their gain. Data
    sets of the same size are drawn from its fit with `classes` classes, and the gain of each is
    computed exactly as for the points. p = (1 + simulated gains at least as large as the observed
    one) / (1 + data sets drawn). With `stop_after` set, the drawing stops once that many
    simulated gains have reached the observed one; p is then above stop_after / (repeats + 1).
    Returns (observed gain, p, data sets drawn).
    """
    observed, smaller = gain_of_one_more_class(points, classes, seed)
    rng = np.random.default_rng(seed + 2)
    reached = 0
    drawn = 0
    for repeat in range(repeats):
        simulated = sample_mixture(smaller, len(points), rng)
        gain, simulated_fit = gain_of_one_more_class(simulated, classes, seed + 10 + 2 * repeat)
        drawn += 1
        if gain >= observed:
            reached += 1
        if stop_after is not None and reached >= stop_after:
            break
    return observed, (1 + reached) / (1 + drawn), drawn


def ridgeline_heights(numbers, first, second):
    """The density of two classes of a mixture alone, at RIDGELINE_POINTS points along the
    ridgeline joining their centres (Ray & Lindsay 2005), the two centres included.

    The two classes' weights are rescaled to sum to 1 and the other classes are left out. Every
    peak of a two-class density lies on the ridgeline x(a) = [(1 - a) P1 + a P2]^-1 [(1 - a) P1 m1
    + a P2 m2], with P the inverse covariances and m the means, for a from 0 to 1.
    """
    weights = np.array([numbers["weights"][first], numbers["weights"][second]], dtype=float)
    weights = weights / weights.sum()
    means = [numbers["means"][first], numbers["means"][second]]
    covariances = [numbers["covariances"][first], numbers["covariances"][second]]
    precisions = [np.linalg.inv(covariances[0]), np.linalg.inv(covariances[1])]
    densities = [
        stats.multivariate_normal(mean=means[0], cov=covariances[0]),
        stats.multivariate_normal(mean=means[1], cov=covariances[1]),
    ]
    heights = []
    for a in np.linspace(0, 1, RIDGELINE_POINTS):
        matrix = (1 - a) * precisions[0] + a * precisions[1]
        vector = (1 - a) * precisions[0] @ means[0] + a * precisions[1] @ means[1]
        point = np.linalg.solve(matrix, vector)
        heights.append(float(weights[0] * densities[0].pdf(point) + weights[1] * densities[1].pdf(point)))
    return heights


def valley_ratio(heights):
    """The valley ratio of densities listed along a ridgeline: the lowest density between the
    first and the last peak, over the lower of those two peaks. 1.0 when there is a single peak.

    A peak is a density higher than the one before it and not lower than the one after it. The
    ends of the ridgeline count, with nothing beyond them.
    """
    padded = [-np.inf] + list(heights) + [-np.inf]
    peaks = []
    for i in range(len(heights)):
        if padded[i + 1] > padded[i] and padded[i + 1] >= padded[i + 2]:
            peaks.append(i)
    if len(peaks) < 2:
        return 1.0
    first_peak = peaks[0]
    last_peak = peaks[-1]
    lower_peak = min(heights[first_peak], heights[last_peak])
    return float(min(heights[first_peak:last_peak + 1]) / lower_peak)


def ridgeline_valley(numbers, first, second):
    """The valley ratio between two classes of a mixture: valley_ratio of their densities along
    the ridgeline joining their centres."""
    return valley_ratio(ridgeline_heights(numbers, first, second))


def class_distances(points, numbers):
    """Mahalanobis distance of each point to each class (the distance to its centre in units of
    the class's own spread): units x classes."""
    columns = []
    for mean, covariance in zip(numbers["means"], numbers["covariances"]):
        offsets = points - mean
        solved = np.linalg.solve(covariance, offsets.T).T  # each row: covariance^-1 x offset
        columns.append(np.sqrt(np.sum(offsets * solved, axis=1)))
    return np.column_stack(columns)


def jaccard_by_class(labels, other_labels):
    """For each class in `labels`, its best Jaccard overlap with a class in `other_labels` (the
    units in both, over the units in either). Both label the same units. Returns {class: overlap}."""
    overlaps = {}
    for label in np.unique(labels):
        members = labels == label
        best = 0.0
        for other in np.unique(other_labels):
            other_members = other_labels == other
            shared = np.sum(members & other_members)
            either = np.sum(members | other_members)
            best = max(best, float(shared / either))
        overlaps[int(label)] = best
    return overlaps


def dip_test(values):
    """Hartigan's dip test of one peak against more than one. Returns (dip, p)."""
    dip, p = diptest.diptest(np.asarray(values, dtype=float))
    return float(dip), float(p)
