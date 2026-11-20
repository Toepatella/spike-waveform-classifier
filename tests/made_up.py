"""Made-up units, sessions and calibration rows that the tests share, and a stand-in for a pool of
processes."""

import numpy as np
import pandas as pd

# Centres of the made-up narrow and broad groups, feature by feature
NARROW = {
    "trough_to_peak_ms": 0.25, "half_width_ms": 0.12, "peak_trough_ratio": 0.35, "recovery_slope": -2.2,
    "peak_decay_ms": 0.15, "falling_phase_ms": 0.07, "rising_phase_ms": 0.12, "fall_slope": -22.0,
    "rise_slope": 12.0,
}
BROAD = {
    "trough_to_peak_ms": 0.70, "half_width_ms": 0.25, "peak_trough_ratio": 0.25, "recovery_slope": -0.9,
    "peak_decay_ms": 0.35, "falling_phase_ms": 0.13, "rising_phase_ms": 0.30, "fall_slope": -11.0,
    "rise_slope": 5.0,
}

# Two made-up sessions, in the order received (not alphabetical)
RED_AND_BLUE = {
    "red": {"probes": {"PFC": ["PFC", "OFC"], "HPC": ["CA3", "DG"]}},
    "blue": {"probes": {"PFC": ["PFC"], "HPC": ["CA3", "DG"]}},
}
# (session, probe, area, narrow units, broad units, seed of made_up_table) of their units
RED_AND_BLUE_UNITS = [
    ("red", "PFC", "PFC", 20, 30, 31), ("red", "PFC", "OFC", 6, 9, 32), ("red", "HPC", "CA3", 15, 20, 33),
    ("red", "HPC", "DG", 14, 21, 34), ("blue", "PFC", "PFC", 16, 24, 35), ("blue", "HPC", "CA3", 5, 7, 36),
    ("blue", "HPC", "DG", 2, 2, 37),
]


def made_up_table(seed, narrow_units, broad_units):
    """A unit table of one area ("PFC") of a made-up session, "first", with a narrow and a broad
    group: each feature is its group's centre times 10 to a Gaussian of SD 0.05. Every unit is in
    the main and SNR-only versions; the first two thirds are in the strict version. The units sit
    10 um apart along the probe from 1000 um, the narrow group lowest."""
    rng = np.random.default_rng(seed)
    units = narrow_units + broad_units
    table = pd.DataFrame({
        "session": "first", "probe": "PFC", "unit_id": np.arange(units),
        "phy_cluster_id": np.arange(units) + 1000, "area": "PFC", "depth_um": 1000.0 + 10.0 * np.arange(units),
        "analysed": True,
        "main_analysis": True, "main_analysis_snr_only": True,
        "main_analysis_strict": np.arange(units) % 3 != 2,
        "rp_contamination_lower": 0.0, "near_wm_limit": False, "bombcell_non_somatic": False,
        "rate_hz": rng.uniform(0.5, 10, units), "lvr": rng.uniform(0.6, 1.5, units),
    })
    for name in NARROW:
        centres = np.array([NARROW[name]] * narrow_units + [BROAD[name]] * broad_units)
        table[name] = centres * 10 ** rng.normal(0, 0.05, units)
    table["snr"] = rng.uniform(3, 9, units)
    return table


def write_red_and_blue(folder):
    """Write in folder the unit, feature, firing and reliability tables of RED_AND_BLUE: narrow and
    broad groups of main units (made_up_table), red 50 PFC, 15 OFC, 35 CA3 and 35 DG, blue 40 PFC,
    12 CA3 and 4 DG, every feature measured and reliable."""
    for session in RED_AND_BLUE:
        parts = []
        for listed, probe, area, narrow, broad, seed in RED_AND_BLUE_UNITS:
            if listed == session:
                part = made_up_table(seed, narrow, broad)
                part["probe"] = probe
                part["area"] = area
                parts.append(part)
        table = pd.concat(parts, ignore_index=True)
        table["session"] = session
        table["unit_id"] = np.arange(len(table))
        table["phy_cluster_id"] = np.arange(len(table)) + 1000
        unit_columns = [
            "session", "probe", "unit_id", "phy_cluster_id", "area", "depth_um", "main_analysis",
            "main_analysis_strict", "main_analysis_snr_only", "rp_contamination_lower", "near_wm_limit", "snr",
        ]
        table[unit_columns].to_csv(folder / f"good_cells_{session}.csv", index=False)
        feature_columns = ["session", "probe", "unit_id", "phy_cluster_id", "area", "bombcell_non_somatic"] + list(NARROW)
        table[feature_columns].to_csv(folder / f"features_{session}.csv", index=False)
        table[["session", "probe", "unit_id", "rate_hz", "lvr"]].to_csv(folder / f"firing_{session}.csv", index=False)
        reliability = []
        for probe_areas in RED_AND_BLUE[session]["probes"].values():
            for area in probe_areas:
                for feature in NARROW:
                    reliability.append({
                        "session": session, "area": area, "feature": feature, "units": 40, "halves_correlation": 0.98,
                        "reliability": 2 * 0.98 / 1.98,
                    })
        pd.DataFrame(reliability).to_csv(folder / f"feature_reliability_{session}.csv", index=False)


def made_up_adopted():
    """Adopted calibration rows for two and four features: every truth without an extra class
    finished at 51 and 100 units, and with two features two classes 4 SD apart called in 84 of 300
    runs at 51 units and in 213 at 100."""
    rows = []
    for dimensions in [2, 4]:
        for units in [51, 100]:
            for truth in ["one_class", "one_skewed", "one_scatter", "two_classes", "two_skewed", "two_scatter"]:
                called = 0
                if dimensions == 2 and truth == "two_classes" and units == 51:
                    called = 84
                if dimensions == 2 and truth == "two_classes" and units == 100:
                    called = 213
                rows.append({
                    "dimensions": dimensions, "truth": truth, "units": units, "level": 0.05, "valley_limit": 1.0,
                    "adopted": True, "repeats_done": 300, "repeats_planned": 300, "two_classes": called,
                    "more_than_two": 0,
                })
    return pd.DataFrame(rows)


class FinishedTask:
    """A stand-in for the future that ProcessPoolExecutor.submit returns, of a task already run:
    its value, or the exception it raised."""

    def __init__(self, value, failure):
        self.value = value
        self.failure = failure

    def exception(self):
        """The exception the task raised, or None."""
        return self.failure

    def result(self):
        """The task's value; its exception, raised again, if it raised one."""
        if self.failure is not None:
            raise self.failure
        return self.value


class InProcessWorkers:
    """A stand-in for ProcessPoolExecutor that runs each task at once, in this process."""

    def __init__(self, max_workers):
        """Takes the number of processes asked for; none is started."""

    def submit(self, function, *arguments):
        """Run the task now, keeping an exception it raises for the caller, as a future does."""
        try:
            return FinishedTask(function(*arguments), None)
        except Exception as failure:
            return FinishedTask(None, failure)

    def shutdown(self, cancel_futures):
        """Nothing is left to stop."""
        return None
