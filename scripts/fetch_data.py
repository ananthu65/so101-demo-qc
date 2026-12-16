"""Cache the LeRobot train split as datasets-server JSON pages."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

API = "https://datasets-server.huggingface.co/rows"
DATASET = "lerobot/svla_so101_pickplace"
PAGE_SIZE = 100
EXPECTED_ROWS = 11_939
DEFAULT_OUT = Path("data/pages")


def validate_page(page: dict[str, Any], offset: int) -> None:
    """Check the expected split size, page length and absolute row indices."""
    if page["num_rows_total"] != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS} total rows, got {page['num_rows_total']}")
    indices = [item["row"]["index"] for item in page["rows"]]
    expected = range(offset, min(offset + PAGE_SIZE, EXPECTED_ROWS))
    if indices != list(expected):
        raise ValueError(f"missing or out-of-order rows at offset {offset}")


def write_page(path: Path, page: dict[str, Any]) -> None:
    """Replace a page atomically so an interrupted fetch can resume safely."""
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as file:
        temporary = Path(file.name)
        try:
            json.dump(page, file, separators=(",", ":"))
            file.close()
            temporary.replace(path)
        finally:
            file.close()
            temporary.unlink(missing_ok=True)


def fetch(out: Path, resume: bool) -> int:
    """Download missing pages and verify the total cached row count."""
    out.mkdir(parents=True, exist_ok=True)
    offsets = range(0, EXPECTED_ROWS, PAGE_SIZE)
    expected_names = {f"p_{offset:05d}.json" for offset in offsets}
    extras = {path.name for path in out.glob("p_*.json")} - expected_names
    if extras:
        raise ValueError("Unexpected page files in output directory: " + ", ".join(sorted(extras)))

    retry = Retry(total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    total = 0
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        for offset in offsets:
            path = out / f"p_{offset:05d}.json"
            if resume and path.is_file():
                try:
                    page = json.loads(path.read_text(encoding="utf-8"))
                    validate_page(page, offset)
                except (KeyError, OSError, TypeError, ValueError):
                    pass
                else:
                    total += len(page["rows"])
                    continue
            params = {
                "dataset": DATASET,
                "config": "default",
                "split": "train",
                "offset": offset,
                "length": PAGE_SIZE,
            }
            response = session.get(API, params=params, timeout=(10, 60))
            response.raise_for_status()
            page = response.json()
            validate_page(page, offset)
            write_page(path, page)
            total += len(page["rows"])
    if total != EXPECTED_ROWS:
        raise ValueError(f"cached {total} rows, expected {EXPECTED_ROWS}")
    return total


def main() -> None:
    """Run the dataset cache command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--resume", action="store_true", help="reuse valid cached pages")
    args = parser.parse_args()
    try:
        count = fetch(args.out, args.resume)
    except (requests.RequestException, OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Fetch failed: {exc}\n")
    print(f"Verified {count:,} rows in {args.out}")


if __name__ == "__main__":
    main()
