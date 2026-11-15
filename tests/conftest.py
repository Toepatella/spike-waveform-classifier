"""Settings shared by every test. pytest reads this file before it imports the tests."""

import os

# The fits in these tests are small. On one thread they run about three times faster than when
# numpy and scikit-learn start a thread per processor, and they give the same numbers.
os.environ.setdefault("OMP_NUM_THREADS", "1")

# Figures are drawn with Agg, which opens no window, whatever backend is set outside the tests.
# TkAgg, the default here, starts a Tcl interpreter for each figure, and that start failed now
# and then when many tests ran at once.
os.environ["MPLBACKEND"] = "Agg"
