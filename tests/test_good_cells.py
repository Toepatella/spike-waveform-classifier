"""Tests of the split-neuron keeper."""

from good_cells import one_piece_per_neuron


def test_one_piece_kept_when_biggest_piece_fails():
    """Pieces 0, 1 and 2 of one neuron. Piece 0 has the most spikes but fails this version (for the
    SNR-only check: it passes the main rule only through the amplitude clause); 1 and 2 pass it.
    The version keeps piece 1, the bigger of the two that pass."""
    passes = [False, True, True]
    passes_strict = [False, False, False]
    kept = one_piece_per_neuron([[0, 1, 2]], passes, passes_strict, [1000, 900, 800])
    assert kept == [False, True, False]
