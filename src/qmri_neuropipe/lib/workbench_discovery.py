"""One way for Workbench pages to find a participant's files.

Each page lists files for the selected participant/session under one or
more roots (derivatives, models, work). This walks
``<root>/sub-<label>[/ses-<label>]``, skips hidden folders and files, sorts
the results, and labels each option ``"<root label> · <relative path>"``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, Optional, Union

Match = Union[str, Iterable[str], Callable[[Path], bool]]


def session_dir(root, subject: str, session: Optional[str]) -> Path:
    directory = Path(root).expanduser().resolve() / f"sub-{subject}"
    return directory / f"ses-{session}" if session else directory


def session_files(root, subject: str, session: Optional[str], match: Match = "*") -> list[Path]:
    """Files under the participant/session folder of ``root``.

    ``match`` is a glob pattern, a list of patterns, or a predicate on the
    path. Hidden folders and files are skipped. A missing folder gives ``[]``.
    """
    directory = session_dir(root, subject, session)
    if not directory.is_dir():
        return []
    if callable(match):
        candidates = (path for path in directory.rglob("*") if match(path))
    else:
        patterns = [match] if isinstance(match, str) else list(match)
        candidates = (path for pattern in patterns for path in directory.rglob(pattern))
    found = {
        path for path in candidates
        if path.is_file() and not any(part.startswith(".") for part in path.relative_to(directory).parts)
    }
    return sorted(found)


def session_file_options(roots, subject: str, session: Optional[str], match: Match = "*") -> list[dict]:
    """Dropdown options for files under each ``(label, root)``; first root wins for duplicates."""
    options = {}
    for label, root in roots:
        if not root:
            continue
        directory = session_dir(root, subject, session)
        for path in session_files(root, subject, session, match):
            options.setdefault(str(path), f"{label} · {path.relative_to(directory)}")
    return [{"label": label, "value": path} for path, label in options.items()]
