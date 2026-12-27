"""Helper script to fetch or guide manual placement of public RF jamming datasets.

Supports:
    - Hanegraaf et al. (2026), IEEE 802.11 Weak-Jamming Dataset (arXiv:2505.19633)
    - Alhazbi et al. (2022), Indoor Wireless Jamming IQ Dataset (Zenodo 10.5281/zenodo.7119040)
    - WiFiSpectralJam (2026), ath10k Spectral-Scan Dataset (arXiv:2608.15728 / Kaggle)

Never fabricates downloaded files: if remote hosts are blocked, too large, or require
authentication, this script writes exact manual URLs/instructions to `data/raw/README.md`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import urllib.error
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"
USER_AGENT = "IOT-Project-Sem-6-Team14/1.0 (Academic Research)"

DATASET_REGISTRY = [
    {
        "name": "hanegraaf_2026",
        "title": "Weak-Jamming Detection in IEEE 802.11 Networks (Hanegraaf et al., 2026)",
        "url": "https://arxiv.org/abs/2505.19633",
        "target_dir": "hanegraaf_2026",
        "expected_files": "Exported CSV feature tables (*.csv) with RSSI/SNR/retry/PDR/label columns",
        "notes": "Paper released open-source PHY/image dataset; place derived summary CSVs here.",
    },
    {
        "name": "alhazbi_zenodo",
        "title": "A Dataset of IQ samples in Indoor Jamming Scenarios (Alhazbi et al., 2022)",
        "api_url": "https://zenodo.org/api/records/7119040",
        "url": "https://zenodo.org/records/7119040",
        "target_dir": "alhazbi_zenodo",
        "expected_files": "Windowed *.npy IQ shards or summary *.csv files (full archive is 118.5 GB)",
        "notes": "Avoid downloading the full 118.5 GB archive onto Raspberry Pi 3; extract single files.",
    },
    {
        "name": "wifispectraljam",
        "title": "WiFiSpectralJam (arXiv:2608.15728)",
        "url": "https://www.kaggle.com/datasets/daniaherzalla/radio-frequency-jamming",
        "target_dir": "wifispectraljam",
        "expected_files": "Derived ath10k spectral-summary CSV files (*.csv)",
        "notes": "Requires Kaggle account / API token for automated CLI download.",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_zenodo_metadata(api_url: str, timeout_s: float = 8.0) -> dict | None:
    req = urllib.request.Request(api_url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        logger.warning("Could not reach %s (%s)", api_url, exc)
        return None


def write_raw_readme(raw_dir: Path, zenodo_files: list[str] | None = None) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Staging Area for External Public RF Jamming Datasets (`data/raw/`)",
        "",
        "This directory is gitignored to keep large external captures out of Git.",
        "Re-run `python -m track_b_decision_based.prepare_public_rf` after placing files below.",
        "",
        "| Subfolder | Dataset | URL | Expected Format |",
        "|---|---|---|---|",
    ]
    for item in DATASET_REGISTRY:
        lines.append(
            f"| `{item['target_dir']}/` | {item['title']} | {item['url']} | {item['expected_files']} |"
        )
    if zenodo_files:
        lines.extend(["", "## Sample Files Listed by Zenodo API (Record 7119040)", ""])
        for fname in zenodo_files[:10]:
            lines.append(f"- `{fname}`")
    else:
        lines.extend(
            [
                "",
                "## Fetch Status",
                "Automated remote metadata check was skipped or blocked in this environment.",
                "Download summary CSV/NPY files manually using the URLs above and verify SHA-256 checksums before running harmonization.",
            ]
        )
    out = raw_dir / "README.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def verify_and_prepare(raw_dir: Path = DEFAULT_RAW_DIR, skip_network: bool = False) -> dict:
    raw_dir = Path(raw_dir)
    for item in DATASET_REGISTRY:
        (raw_dir / item["target_dir"]).mkdir(parents=True, exist_ok=True)
    (raw_dir / "generic_rf").mkdir(parents=True, exist_ok=True)

    zenodo_files: list[str] | None = None
    if not skip_network:
        meta = probe_zenodo_metadata("https://zenodo.org/api/records/7119040")
        if meta and isinstance(meta.get("files"), list):
            zenodo_files = [
                f"{f.get('key')} ({f.get('size', 0) / (1024**3):.2f} GB)"
                for f in meta["files"]
            ]

    readme_path = write_raw_readme(raw_dir, zenodo_files=zenodo_files)
    staged = [
        {"file": str(p.relative_to(raw_dir)), "sha256": sha256_file(p)}
        for p in sorted(raw_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in {".csv", ".npy", ".npz"}
    ]
    return {
        "raw_dir": str(raw_dir),
        "readme_written": str(readme_path),
        "zenodo_reachable": zenodo_files is not None,
        "staged_files": staged,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and verify public RF dataset staging folder.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--skip-network", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(verify_and_prepare(args.raw_dir, skip_network=args.skip_network), indent=2))


if __name__ == "__main__":
    main()
