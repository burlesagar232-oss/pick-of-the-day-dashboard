"""Keep picks.json current without restarting the dashboard.

The morning research run commits the new picks.json to GitHub. Every copy of the dashboard
(the laptop at localhost:8501 / 8503, the hosted Streamlit Cloud app and so the phone app)
checks that copy every few minutes. When its as_of is newer than the local file, the local
picks.json is replaced (the old one is kept as picks_prev.json) and the page shows it on the
next refresh. Nothing has to be pushed to the laptop, and it catches up as soon as it is on.

Set the environment variable PICKS_URL to another address to use a different source, or to an
empty value to turn this off. Uses only the standard library.
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

DEFAULT_URL = ("https://raw.githubusercontent.com/burlesagar232-oss/"
               "pick-of-the-day-dashboard/main/picks.json")


def remote_url() -> str:
    return os.environ.get("PICKS_URL", DEFAULT_URL).strip()


def _as_of(d: dict) -> str:
    # as_of is written as "YYYY-MM-DD HH:MM IST", so plain string order is time order.
    return str(d.get("as_of") or "")


def _read_local(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def refresh(path: str | Path, timeout: float = 8.0) -> str:
    """Replace picks.json at path with the remote copy if the remote one is newer.

    Returns a short status line for the sidebar. Never raises: on any problem the local
    file is left as it is.
    """
    path = Path(path)
    url = remote_url()
    if not url:
        return "Auto-update of picks is off (PICKS_URL is empty)."
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "pick-of-the-day-dashboard",
                                                   "Cache-Control": "no-cache"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
        remote = json.loads(raw.decode("utf-8"))
    except Exception as e:  # offline, blocked, bad JSON
        return f"Couldn't check for new picks ({type(e).__name__}); showing the saved copy."
    if not isinstance(remote, dict) or not remote.get("picks") or not _as_of(remote):
        return "The online picks file looks incomplete; showing the saved copy."
    local = _read_local(path)
    if _as_of(remote) <= _as_of(local):
        return f"Picks are up to date ({_as_of(local)})."
    try:
        if path.exists():
            path.with_name("picks_prev.json").write_bytes(path.read_bytes())
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, path)
    except Exception as e:
        return f"New picks found but couldn't be saved ({type(e).__name__})."
    return f"Loaded new picks ({_as_of(remote)})."
