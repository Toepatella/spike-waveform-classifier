"""Sessions are named only in sessions.py; the pool of sessions, its names, and the sessions that
scripts take from the command line."""

import sys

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


def test_the_pool_leaves_out_a_different_chain(monkeypatch):
    """The pool is every session listed that is not marked as a different chain, in the order
    listed."""
    listed(monkeypatch)
    assert sessions.is_different_chain("third")
    assert not sessions.is_different_chain("first")
    assert sessions.pool_sessions() == ["first", "second", "fourth"]


def test_sessions_from_command_line(monkeypatch):
    """One known session is returned alone, whatever its mark; the first and the last session of
    the pool stand for the whole pool; anything else stops the run, a part of the pool and the
    pool named backwards included."""
    listed(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["script.py", "second"])
    assert sessions.sessions_from_command_line() == ["second"]
    monkeypatch.setattr(sys, "argv", ["script.py", "third"])
    assert sessions.sessions_from_command_line() == ["third"]
    monkeypatch.setattr(sys, "argv", ["script.py", "first", "fourth"])
    assert sessions.sessions_from_command_line() == ["first", "second", "fourth"]
    for names in [["first", "second"], ["fourth", "first"], ["unknown"], [], ["first", "second", "fourth"]]:
        monkeypatch.setattr(sys, "argv", ["script.py"] + names)
        with pytest.raises(SystemExit):
            sessions.sessions_from_command_line()


def test_pool_from_command_line(monkeypatch):
    """The class scripts take the whole pool and nothing less: each session of a pool of several,
    named alone, is refused, the newest included; a pool of one session is named by that
    session."""
    listed(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["script.py", "first", "fourth"])
    assert sessions.pool_from_command_line() == ["first", "second", "fourth"]
    for name in ["first", "second", "fourth"]:
        monkeypatch.setattr(sys, "argv", ["script.py", name])
        with pytest.raises(SystemExit):
            sessions.pool_from_command_line()
    monkeypatch.setattr(sessions, "SESSIONS", {"first": {}, "second": {"different_chain": True}})
    monkeypatch.setattr(sys, "argv", ["script.py", "first"])
    assert sessions.pool_from_command_line() == ["first"]


def test_dataset_name():
    """One session is named by itself, several by pooled_ with the first and the last; no session
    at all has no name."""
    assert sessions.dataset_name(["first"]) == "first"
    assert sessions.dataset_name(["first", "second", "fourth"]) == "pooled_first_to_fourth"
    with pytest.raises(ValueError):
        sessions.dataset_name([])


def test_fold_name():
    """A fold is named by its pool and the session it leaves out. No fold's name is the name of
    any list of the pool's sessions, so a fold's outputs never land on a pooled analysis's or a
    single session's; a session that is not in the pool has no fold."""
    pool = ["first", "second", "fourth"]
    lists = [[name] for name in pool] + [pool[:2], pool[1:], [pool[0], pool[2]], pool]
    names = [sessions.dataset_name(sessions_listed) for sessions_listed in lists]
    for held_out in pool:
        assert sessions.fold_name(pool, held_out) == f"pooled_first_to_fourth_without_{held_out}"
        assert sessions.fold_name(pool, held_out) not in names
    with pytest.raises(ValueError):
        sessions.fold_name(pool, "third")


def test_the_pool_scripts_take_the_whole_pool():
    """chain_check.py, the four class scripts, freeze.py and replication.py take the whole pool
    from the command line, never one session of it, and the three class scripts that take a name
    are given the pool's name. Would catch one of them reading its sessions with
    sessions_from_command_line, which accepts any one session."""
    whole_pool = "\n    main(pool_from_command_line())\n"
    named_pool = "\n    sessions = pool_from_command_line()\n    main(sessions, dataset_name(sessions))\n"
    blocks = {
        "chain_check.py": whole_pool,
        "classes.py": named_pool,
        "intermediate_check.py": named_pool,
        "class_statements.py": named_pool,
        "class_outside.py": whole_pool,
        "freeze.py": whole_pool,
        "replication.py": whole_pool,
    }
    for script in blocks:
        text = (PROJECT_DIR / script).read_text(encoding="utf-8")
        assert text.split('if __name__ == "__main__":')[1] == blocks[script], script


def test_the_pool_is_named_by_its_own_last_session(monkeypatch):
    """When the last session listed is marked as a different chain, the pool ends at the session
    before it, and is named by that session, never by the last session listed."""
    monkeypatch.setattr(sessions, "SESSIONS", {"first": {}, "second": {}, "third": {"different_chain": True}})
    monkeypatch.setattr(sys, "argv", ["script.py", "first", "second"])
    assert sessions.pool_from_command_line() == ["first", "second"]
    monkeypatch.setattr(sys, "argv", ["script.py", "first", "third"])
    with pytest.raises(SystemExit):
        sessions.pool_from_command_line()


def test_a_session_marked_different_is_not_a_pool(monkeypatch):
    """A session marked as a different chain is refused as the pool, even when it is named alone."""
    monkeypatch.setattr(sessions, "SESSIONS", {"first": {}, "second": {"different_chain": True}})
    monkeypatch.setattr(sys, "argv", ["script.py", "second"])
    with pytest.raises(SystemExit):
        sessions.pool_from_command_line()


def test_every_session_records_its_sorter_and_curation():
    """Every session listed says which sorter and which curation it went through (rule 14), if only
    that they are not yet given."""
    for session in SESSIONS:
        assert len(SESSIONS[session]["sorter"]) > 0
        assert len(SESSIONS[session]["curation"]) > 0
