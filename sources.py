"""Fetch or verify the published titanium lattice-rotation dataset."""

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen


FILENAME = "GND_data_Zenodo.mat"
URL = f"https://zenodo.org/records/3521826/files/{FILENAME}?download=1"
SIZE = 17_866_033
ZENODO_MD5 = "5d341ff6983204021444ca7e265b6099"
SHA256 = "6b1802e6b30a668e7a7d2ac81f82e37206d221e1b083f558120826fccd5d0af8"


def verify(path):
    """Check the deposited byte count, Zenodo's MD5, and the study's SHA-256."""
    if path.stat().st_size != SIZE:
        raise ValueError(f"Expected {SIZE:,} bytes in {path}")
    for algorithm, digest in (("md5", ZENODO_MD5), ("sha256", SHA256)):
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, algorithm).hexdigest()
        if actual != digest:
            raise ValueError(f"{algorithm.upper()} mismatch in {path}: expected {digest}, found {actual}")
    return path


def input_path(data):
    """Return the verified local MAT file, without making a network request."""
    path = Path(data) / FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run: python sources.py --data \"{data}\"")
    return verify(path)


def prepare(data, original=None):
    """Cache the original deposit from Zenodo or use a local copy offline."""
    directory = Path(data)
    path = directory / FILENAME
    if original is not None:
        original = verify(Path(original))
    if path.exists():
        return verify(path)
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as staging:
        temporary = Path(staging) / FILENAME
        if original is None:
            with urlopen(URL, timeout=90) as response, temporary.open("wb") as out:
                shutil.copyfileobj(response, out)
        else:
            shutil.copyfile(original, temporary)
        verify(temporary)
        temporary.replace(path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data", type=Path, help="local input directory")
    parser.add_argument("--original", type=Path, help=f"use an existing copy of {FILENAME} offline")
    args = parser.parse_args()
    print(f"Verified {prepare(args.data, args.original)}")
