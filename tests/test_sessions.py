"""Sessions are named only in sessions.py, and the runs of sessions that the class scripts and
the checks take from the command line."""

import pytest

import sessions
from load_data import PROJECT_DIR
from sessions import SESSIONS


def test_no_session_named_outside_sessions_py():
    """No script other than sessions.py contains the name of a session listed there, inside a path
    or file name included."""
    offenders = []
    for path in sorted(PROJECT_DIR.glob("*.py")):
        if path.name == "sessions.py":
            continue
        text = path.read_text(encoding="utf-8")
        for session in SESSIONS:
            if session in text:
                offenders.append(f"{path.name} ({session})")
    assert offenders == []


def listed(monkeypatch):
    """Four made-up sessions in the order listed; the third is marked as a different chain."""
    made_up = {"first": {}, "second": {}, "third": {"different_chain": True}, "fourth": {}}
    monkeypatch.setattr(sessions, "SESSIONS", made_up)


def test_sessions_between(monkeypatch):
    """A run holds every session from its first to its last in the order listed."""
    listed(monkeypatch)
    assert sessions.sessions_between("first", "second") == ["first", "second"]
    assert sessions.sessions_between("second", "second") == ["second"]
    with pytest.raises(ValueError):
        sessions.sessions_between("second", "first")
    with pytest.raises(ValueError):
        sessions.sessions_between("first", "unknown")


def test_a_different_chain_is_left_out_of_a_run(monkeypatch):
    """A session marked as a different chain is not part of a run of several sessions, and cannot
    be its first or last; named alone it is still returned, for its own tables and checks."""
    listed(monkeypatch)
    assert sessions.is_different_chain("third")
    assert not sessions.is_different_chain("first")
    assert sessions.sessions_between("first", "fourth") == ["first", "second", "fourth"]
    assert sessions.sessions_between("third", "third") == ["third"]
    with pytest.raises(ValueError):
        sessions.sessions_between("first", "third")
    with pytest.raises(ValueError):
        sessions.sessions_between("third", "fourth")


def test_dataset_name():
    """One session is named by itself, several by the first and the last."""
    assert sessions.dataset_name(["first"]) == "first"
    assert sessions.dataset_name(["first", "second", "fourth"]) == "first_to_fourth"
