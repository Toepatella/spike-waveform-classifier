"""Sessions are named only in sessions.py."""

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
