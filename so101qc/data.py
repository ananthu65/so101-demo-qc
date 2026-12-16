"""Load numeric LeRobot episode data from datasets-server JSON pages."""

import json
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray


class Episode(TypedDict):
    """Time-ordered measured state and commanded action for one demonstration."""

    id: int
    S: NDArray[np.float64]
    A: NDArray[np.float64]


def load(pages_dir: str | Path) -> tuple[list[Episode], int]:
    """Load complete pages and group rows by episode and frame index."""
    pages = sorted(Path(pages_dir).glob("p_*.json"))
    if not pages:
        raise ValueError(f"No JSON pages in {pages_dir}. Run scripts/fetch_data.py.")

    rows = []
    total = None
    for path in pages:
        try:
            page = json.loads(path.read_text(encoding="utf-8"))
            if total is None:
                total = page["num_rows_total"]
            if page["num_rows_total"] != total:
                raise ValueError("pages disagree on total row count")
            for item in page["rows"]:
                row = item["row"]
                if row["index"] != len(rows):
                    raise ValueError(f"expected row {len(rows)}, got {row['index']}")
                rows.append(row)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid page {path.name}: {exc}") from exc
    if not rows or len(rows) != total:
        raise ValueError(f"Expected {total} rows, found {len(rows)}. Resume the fetch.")

    ep_ids = np.array([row["episode_index"] for row in rows])
    states = np.array([row["observation.state"] for row in rows], dtype=float)
    actions = np.array([row["action"] for row in rows], dtype=float)
    frames = np.array([row["frame_index"] for row in rows])
    if states.shape != (len(rows), 6) or actions.shape != states.shape:
        raise ValueError("Expected six state and action values per row.")
    if not (np.isfinite(states).all() and np.isfinite(actions).all()):
        raise ValueError("State and action values must be finite.")

    episodes: list[Episode] = []
    for episode_id in np.unique(ep_ids):
        mask = ep_ids == episode_id
        order = np.argsort(frames[mask])
        if not np.array_equal(frames[mask][order], np.arange(mask.sum())):
            raise ValueError(f"Episode {episode_id} has missing or duplicate frames.")
        episodes.append(
            {"id": int(episode_id), "S": states[mask][order], "A": actions[mask][order]}
        )
    return episodes, len(rows)
