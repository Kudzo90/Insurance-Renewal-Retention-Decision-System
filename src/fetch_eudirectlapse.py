"""Download and convert the public CASdatasets eudirectlapse R data file."""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import urlopen

import pyreadr

SOURCE_URL = "https://raw.githubusercontent.com/dutangc/CASdatasets/master/data/eudirectlapse.rda"


def fetch(output: Path, url: str = SOURCE_URL) -> Path:
    """Fetch the upstream RDA file and export its dataframe to CSV."""
    output.parent.mkdir(parents=True, exist_ok=True)
    rda_path = output.with_suffix(".rda")
    with urlopen(url, timeout=60) as response:
        rda_path.write_bytes(response.read())

    objects = pyreadr.read_r(str(rda_path))
    data = objects.get("eudirectlapse")
    if data is None or "lapse" not in data.columns:
        raise ValueError("Downloaded RDA file did not contain the documented eudirectlapse dataframe")
    data.to_csv(output, index=False)
    print(f"Exported {len(data):,} rows to {output}")
    print(f"Upstream source: {url}")
    print("Reminder: cite CASdatasets and follow its data terms when sharing derived material.")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/eudirectlapse.csv"))
    parser.add_argument("--url", default=SOURCE_URL, help="Upstream RDA URL")
    args = parser.parse_args()
    fetch(args.output, args.url)


if __name__ == "__main__":
    main()
