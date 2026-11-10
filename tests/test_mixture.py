"""Tests of the mixture code on synthetic points with known classes."""

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

import mixture

# The rules' numbers as analysis_plan.md states them, written out here rather than imported, so
# that a change to them in mixture.py makes a test fail
REG_COVAR = 0.001
TOLERANCE = 1e-5
MAX_ITERATIONS = 1000
N_INIT = 20
MIN_CLASS_UNITS = 5


def round_classes(seed, sizes, centres, dimensions):
    """Points from round classes of SD 1: sizes[k] points centred at centres[k] on the first axis
    and at 0 on the others. Returns (points, the class of each point)."""
    rng = np.random.default_rng(seed)
    parts = []
    truth = []
    for k in range(len(sizes)):
        part = rng.normal(0.0, 1.0, size=(sizes[k], dimensions))
        part[:, 0] += centres[k]
        parts.append(part)
        truth = truth + [k] * sizes[k]
    return np.vstack(parts), np.array(truth)


def two_class_numbers(separation):
    """Plain numbers of two equal round classes of SD 1 in two dimensions, this far apart."""
    return {
        "weights": np.array([0.5, 0.5]),
        "means": np.array([[0.0, 0.0], [separation, 0.0]]),
        "covariances": np.array([np.eye(2), np.eye(2)]),
    }


def test_parameter_counts():
    """Weights, means and full covariances: 6K - 1 in two dimensions, 15K - 1 in four, 55K - 1
    in nine."""
    counts = []
    for classes in range(1, 6):
        counts.append(mixture.parameter_count(classes, 2))
    assert counts == [5, 11, 17, 23, 29]
    assert mixture.parameter_count(2, 4) == 29
    assert mixture.parameter_count(3, 4) == 44
    assert mixture.parameter_count(2, 9) == 109
    assert mixture.parameter_count(1, 1) == 2


def test_eligible_class_counts():
    """Three units per parameter: 51 units allow three classes in two dimensions and 50 do not;
    87 units allow two classes in four dimensions and 86 do not; 327 allow two in nine."""
    assert mixture.eligible_class_counts(51, 2) == [1, 2, 3]
    assert mixture.eligible_class_counts(50, 2) == [1, 2]
    assert mixture.eligible_class_counts(87, 4) == [1, 2]
    assert mixture.eligible_class_counts(86, 4) == [1]
    assert mixture.eligible_class_counts(327, 9) == [1, 2]
    assert mixture.eligible_class_counts(326, 9) == [1]
    assert mixture.eligible_class_counts(1000, 2) == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("dimensions, units", [(2, 120), (4, 200), (9, 400)])
def test_one_class_gives_one(dimensions, units):
    """One round class is fitted best by one class."""
    points, truth = round_classes(1, [units], [0.0], dimensions)
    counts = mixture.eligible_class_counts(units, dimensions)
    chosen, rows, fits = mixture.choose_class_count(points, counts, N_INIT, 0)
    assert len(counts) >= 2
    assert chosen == 1


@pytest.mark.parametrize("dimensions, units", [(2, 120), (4, 200), (9, 400)])
def test_two_separated_classes_are_found(dimensions, units):
    """Two classes 5 SD apart give two classes whose labels agree with the truth."""
    first = int(0.4 * units)
    points, truth = round_classes(2, [first, units - first], [0.0, 5.0], dimensions)
    counts = mixture.eligible_class_counts(units, dimensions)
    chosen, rows, fits = mixture.choose_class_count(points, counts, N_INIT, 0)
    assert chosen == 2
    assert adjusted_rand_score(truth, mixture.hard_labels(points, fits[2])) >= 0.95


def test_three_planted_classes_are_found():
    """Three classes 5 SD apart are found with 300 units in two dimensions."""
    points, truth = round_classes(3, [90, 90, 120], [0.0, 5.0, 10.0], 2)
    chosen, rows, fits = mixture.choose_class_count(points, [1, 2, 3, 4, 5], N_INIT, 0)
    assert chosen == 3
    assert adjusted_rand_score(truth, mixture.hard_labels(points, fits[3])) >= 0.95


def test_clump_of_three_units_is_not_a_class():
    """Three units far from 100 others can win a class of their own by BIC, but a class under
    MIN_CLASS_UNITS units is never chosen."""
    points, truth = round_classes(4, [100, 3], [0.0, 12.0], 2)
    chosen, rows, fits = mixture.choose_class_count(points, [1, 2, 3], N_INIT, 0)
    by_count = {}
    for row in rows:
        by_count[row["classes"]] = row
    assert by_count[2]["smallest_class"] == 3
    assert by_count[2]["bic"] < by_count[1]["bic"]  # BIC alone would take the clump as a class
    assert by_count[chosen]["smallest_class"] >= MIN_CLASS_UNITS


def test_one_class_formula_matches_scikit_learn():
    """The one-class fit by formula equals scikit-learn's one-component fit."""
    points, truth = round_classes(5, [60], [0.0], 3)
    numbers = mixture.fit_mixture(points, 1, N_INIT, 0)
    model = GaussianMixture(n_components=1, covariance_type="full", reg_covar=REG_COVAR, random_state=0)
    model.fit(points)
    assert np.allclose(numbers["means"], model.means_, rtol=0, atol=1e-10)
    assert np.allclose(numbers["covariances"], model.covariances_, rtol=0, atol=1e-10)
    assert numbers["log_likelihood"] == pytest.approx(model.score(points) * len(points), abs=1e-8)


def test_responsibilities_match_scikit_learn():
    """Probabilities and log-likelihood computed from the plain numbers equal scikit-learn's for
    the same fitted mixture."""
    points, truth = round_classes(6, [40, 60], [0.0, 3.0], 2)
    model = GaussianMixture(
        n_components=2, covariance_type="full", n_init=N_INIT, reg_covar=REG_COVAR, tol=TOLERANCE,
        max_iter=MAX_ITERATIONS, random_state=0,
    )
    model.fit(points)
    numbers = {"weights": model.weights_, "means": model.means_, "covariances": model.covariances_}
    assert np.allclose(mixture.responsibilities(points, numbers), model.predict_proba(points), rtol=0, atol=1e-10)
    assert mixture.log_likelihood(points, numbers) == pytest.approx(model.score(points) * len(points), abs=1e-8)
    assert mixture.bic(numbers, points) == pytest.approx(model.bic(points), abs=1e-8)
    fitted = mixture.fit_mixture(points, 2, N_INIT, 0)
    assert np.allclose(fitted["means"], model.means_, rtol=0, atol=1e-12)  # same settings, same seed


def test_bic_and_icl_by_hand():
    """BIC and ICL of a known two-class mixture on five points, against the formulas written out
    with the density of a round Gaussian of SD 1 in two dimensions."""
    numbers = two_class_numbers(3.0)
    points = np.array([[0.0, 0.0], [0.5, 1.0], [1.5, 0.0], [3.0, -1.0], [4.0, 0.5]])
    total = 0.0
    best_log_sum = 0.0
    for point in points:
        parts = []
        for centre in [0.0, 3.0]:
            squared = (point[0] - centre) ** 2 + point[1] ** 2
            parts.append(0.5 * np.exp(-squared / 2) / (2 * np.pi))
        total += np.log(parts[0] + parts[1])
        best_log_sum += np.log(max(parts) / (parts[0] + parts[1]))
    expected_bic = -2 * total + 11 * np.log(5)
    assert mixture.bic(numbers, points) == pytest.approx(expected_bic, abs=1e-10)
    assert mixture.icl(numbers, points) == pytest.approx(expected_bic - 2 * best_log_sum, abs=1e-10)


def test_sample_mixture_follows_its_seed():
    """Draws differ between seeds and repeat with the same seed, and two draws from one generator
    differ from each other."""
    numbers = two_class_numbers(4.0)
    first = mixture.sample_mixture(numbers, 50, np.random.default_rng(1))
    again = mixture.sample_mixture(numbers, 50, np.random.default_rng(1))
    other = mixture.sample_mixture(numbers, 50, np.random.default_rng(2))
    rng = np.random.default_rng(3)
    one = mixture.sample_mixture(numbers, 50, rng)
    two = mixture.sample_mixture(numbers, 50, rng)
    assert first.shape == (50, 2)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)
    assert not np.array_equal(one, two)


def test_sample_mixture_class_shares():
    """A large draw has about the mixture's weights on either side of the midpoint."""
    numbers = two_class_numbers(10.0)
    numbers["weights"] = np.array([0.3, 0.7])
    points = mixture.sample_mixture(numbers, 20000, np.random.default_rng(0))
    assert np.mean(points[:, 0] < 5.0) == pytest.approx(0.3, abs=0.02)


def test_ridgeline_valley():
    """Two equal round classes have one peak at 1.5 SD apart (ratio 1), a shallow dip at 2.5 SD
    and a deep one at 4 SD. For equal classes the ratio is known: the density at the midpoint over
    the density at a peak."""
    assert mixture.ridgeline_valley(two_class_numbers(1.5), 0, 1) == 1.0
    shallow = mixture.ridgeline_valley(two_class_numbers(2.5), 0, 1)
    deep = mixture.ridgeline_valley(two_class_numbers(4.0), 0, 1)
    assert 0.8 < shallow < 1.0
    assert deep < 0.35
    # at 6 SD the peaks sit at the centres to within the ridgeline's steps, and the far class adds
    # almost nothing at a peak: ratio = 2 exp(-9/2) / (1 + exp(-18))
    assert mixture.ridgeline_valley(two_class_numbers(6.0), 0, 1) == pytest.approx(2 * np.exp(-4.5), rel=0.01)


def test_ridgeline_uses_only_the_two_classes():
    """A third class between two others does not fill the valley between those two."""
    numbers = {
        "weights": np.array([0.3, 0.4, 0.3]),
        "means": np.array([[0.0, 0.0], [3.0, 0.0], [6.0, 0.0]]),
        "covariances": np.array([np.eye(2), np.eye(2), np.eye(2)]),
    }
    assert mixture.ridgeline_valley(numbers, 0, 2) == pytest.approx(
        mixture.ridgeline_valley(two_class_numbers(6.0), 0, 1), rel=1e-9
    )


def test_ratio_test_on_one_and_two_classes():
    """With 39 simulated data sets the smallest p is 0.025. One class gives a p above 0.05; two
    classes 5 SD apart give the smallest p."""
    one, truth = round_classes(7, [80], [0.0], 2)
    ratio, p = mixture.ratio_test(one, 1, 39, 0, None)
    assert p > 0.05
    two, truth = round_classes(8, [35, 45], [0.0, 5.0], 2)
    ratio, p = mixture.ratio_test(two, 1, 39, 0, None)
    assert p == pytest.approx(1 / 40)


def test_ratio_test_stops_early():
    """With stop_after, drawing ends once that many simulated ratios reach the observed one, and
    the p reported is above stop_after / (repeats + 1)."""
    one, truth = round_classes(7, [80], [0.0], 2)
    ratio, full_p = mixture.ratio_test(one, 1, 39, 0, None)
    ratio, early_p = mixture.ratio_test(one, 1, 39, 0, 3)
    assert full_p > 0.1  # so that three simulated ratios do reach the observed one
    assert early_p > 3 / 40


def test_class_distances():
    """Distance to a class in units of its own spread: a point 2 SD from a round class of SD 1,
    and the same point against a class twice as wide along that axis."""
    numbers = {
        "weights": np.array([0.5, 0.5]),
        "means": np.array([[0.0, 0.0], [0.0, 0.0]]),
        "covariances": np.array([np.eye(2), np.diag([4.0, 1.0])]),
    }
    distances = mixture.class_distances(np.array([[2.0, 0.0]]), numbers)
    assert distances.shape == (1, 2)
    assert distances[0, 0] == pytest.approx(2.0)
    assert distances[0, 1] == pytest.approx(1.0)


def test_jaccard_by_class():
    """Overlap of each class with its best match: the units in both over the units in either."""
    labels = np.array([0, 0, 0, 0, 1, 1])
    other = np.array([5, 5, 5, 7, 7, 7])
    overlaps = mixture.jaccard_by_class(labels, other)
    assert overlaps[0] == pytest.approx(3 / 4)  # {0,1,2,3} against {0,1,2}
    assert overlaps[1] == pytest.approx(2 / 3)  # {4,5} against {3,4,5}


def test_dip_test():
    """The dip test rejects one peak for two well-separated groups and not for one group."""
    rng = np.random.default_rng(0)
    two_groups = np.concatenate([rng.normal(0, 1, 100), rng.normal(6, 1, 100)])
    dip, p = mixture.dip_test(two_groups)
    assert p < 0.01
    dip, p = mixture.dip_test(rng.normal(0, 1, 200))
    assert p > 0.2
