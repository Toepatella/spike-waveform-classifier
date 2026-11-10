"""The independent recounts in checks.py against the code they check, on made-up inputs. Each
pair was written separately from the same rule, so where the two disagree one of them is wrong."""

from types import SimpleNamespace

import numpy as np

import checks
import class_outside
import class_rules
import class_statements
import mixture


def test_readings_agree_with_the_rule_code():
    """checks.expected_readings and class_rules.statement give the same two readings and the same
    failed condition for every combination of numbers, setting and intermediate-class reading."""
    compared = 0
    for two_eligible in [True, False]:
        for three_eligible in [True, False]:
            for bic_classes in [1, 2, 3, 4]:
                for icl_classes in [1, 2, 3, 4]:
                    for p_one_two in [0.01, 0.05, 0.2, np.nan]:
                        for p_two_three in [0.01, 0.03, 0.2, np.nan]:
                            for valley in [0.5, 0.85, 1.0, np.nan]:
                                for share, overlap in [(0.9, 0.9), (0.8, 0.75), (0.5, 0.9), (0.9, 0.5), (np.nan, np.nan)]:
                                    numbers = {
                                        "two_eligible": two_eligible, "three_eligible": three_eligible,
                                        "bic_classes": bic_classes, "icl_classes": icl_classes,
                                        "p_one_two": p_one_two, "p_two_three": p_two_three,
                                        "two_valley": valley, "two_share": share, "two_overlap": overlap,
                                        "many_valley": valley, "many_share": share, "many_overlap": overlap,
                                    }
                                    row = SimpleNamespace(**numbers)
                                    for level, valley_limit in [(0.05, 1.0), (0.05, 0.9), (0.02, 0.8)]:
                                        for check in ["", "pending", "passes", "unstable", "possibly contaminated"]:
                                            by_rule = class_rules.statement(numbers, level, valley_limit, check)
                                            by_check = checks.expected_readings(row, level, valley_limit, check)
                                            assert by_check == (
                                                by_rule["reading_1"], by_rule["reading_2"], by_rule["failed_condition"]
                                            ), (numbers, level, valley_limit, check)
                                            compared += 1
    assert compared == 2 * 2 * 4 * 4 * 4 * 4 * 4 * 5 * 3 * 5


def test_holm_agrees():
    """The two Holm corrections agree on random p-values with ties and with tests that were not
    run."""
    rng = np.random.default_rng(0)
    for trial in range(3000):
        p_values = [float(p) for p in np.round(rng.random(3) ** 3, 2)]  # many small and tied values
        missing = rng.random(3) < 0.2
        for place in range(3):
            if missing[place]:
                p_values[place] = np.nan
        by_code = class_outside.holm_adjusted(p_values)
        by_check = checks.holm_three([None if np.isnan(p) else p for p in p_values])
        for place in range(3):
            if not missing[place]:
                assert abs(by_code[place] - by_check[place]) <= 1e-12, p_values


def test_auc_agrees():
    """The AUC from ranks equals the share of pairs won, counted pair by pair, with ties."""
    rng = np.random.default_rng(1)
    for trial in range(200):
        first = np.round(rng.normal(0.3, 1.0, rng.integers(3, 40)), 1)
        second = np.round(rng.normal(0.0, 1.0, rng.integers(3, 40)), 1)
        assert abs(class_outside.auc(first, second) - checks.pair_share(first, second)) <= 1e-12


def test_footprint_agrees():
    """The two footprint decay lengths agree on random footprints over two columns of sites, with
    channels that are not stored and footprints that never fall to 1/e."""
    rng = np.random.default_rng(2)
    locations = np.array([[0.0, 20.0 * i] for i in range(12)] + [[32.0, 20.0 * i] for i in range(12)])
    missing = 0
    for trial in range(300):
        channel = int(rng.integers(0, 24))
        distance = np.abs(locations[:, 1] - locations[channel, 1]) + np.abs(locations[:, 0] - locations[channel, 0])
        amplitudes = 100 * np.exp(-distance / rng.uniform(10, 200)) * rng.uniform(0.7, 1.0, 24)
        amplitudes[channel] = 100.0
        template = np.array([np.zeros(24), amplitudes])
        stored = [site for site in range(24) if site == channel or rng.random() < 0.8]
        by_code = class_outside.footprint_decay_um(template, stored, locations, channel)
        by_check = checks.decay_length_recount(template, stored, locations, channel)
        if np.isnan(by_code):
            missing += 1
            assert np.isnan(by_check)
        else:
            assert abs(by_code - by_check) <= 1e-9
    assert 0 < missing < 300  # both kinds of footprint occurred


def test_mixture_formulas_agree():
    """Probabilities, distances and the log-likelihood from the checks' own formulas equal those of
    mixture.py, for fitted mixtures of two and three classes in two and four features."""
    rng = np.random.default_rng(3)
    for features, classes in [(2, 2), (2, 3), (4, 2), (4, 3)]:
        points = rng.normal(0.0, 1.0, size=(150, features))
        points[:60, 0] += 4.0
        points[100:, 1] -= 3.0
        fit = mixture.fit_mixture(points, classes, 5, 0)
        probabilities, distances, log_density = checks.mixture_probabilities(points, fit)
        assert np.allclose(probabilities, mixture.responsibilities(points, fit), rtol=0, atol=1e-10)
        assert np.allclose(distances, mixture.class_distances(points, fit), rtol=0, atol=1e-10)
        assert abs(log_density.sum() - mixture.log_likelihood(points, fit)) <= 1e-8
        assert abs(log_density.sum() - fit["log_likelihood"]) <= 1e-8


def test_parameters_and_eligible_counts_agree():
    """Free parameters and eligible numbers of classes are counted alike."""
    for features in range(1, 10):
        for classes in range(1, 6):
            assert checks.free_parameters(classes, features) == mixture.parameter_count(classes, features)
        for units in range(0, 1200, 7):
            assert checks.eligible_counts(units, features) == mixture.eligible_class_counts(units, features)


def test_extra_class_names_agree():
    """The classes between the narrowest and the broadest get the same names from both."""
    rng = np.random.default_rng(4)
    for trial in range(300):
        classes = int(rng.integers(3, 6))
        centres = np.sort(rng.uniform(0.15, 0.9, classes))
        labels = np.repeat(np.arange(classes), 6)
        width = centres[labels] + rng.normal(0, 0.005, len(labels))
        by_code = class_statements.extra_class_names(width, labels)
        by_check = checks.extra_class_names(width, labels + 1)
        assert by_code == by_check
