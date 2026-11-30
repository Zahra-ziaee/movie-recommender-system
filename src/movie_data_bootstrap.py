
"""Prepare MovieLens-100K for the Streamlit demo."""

from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from src.prepare_datasets import prepare_movielens_100k


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_URL = (
    "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
)
MAX_DOWNLOAD_BYTES = 12_000_000


def ensure_movielens_100k():
    """Download and prepare the dataset only when needed."""

    raw_dir = PROJECT_ROOT / "data" / "raw" / "ml-100k"
    ratings_raw = raw_dir / "u.data"
    movie_metadata = raw_dir / "u.item"
    ratings_csv = (
        PROJECT_ROOT / "data" / "processed" / "ratings_100k.csv"
    )

    if ratings_csv.is_file() and movie_metadata.is_file():
        return

    if not ratings_raw.is_file() or not movie_metadata.is_file():
        try:
            with urlopen(DATASET_URL, timeout=60) as response:
                archive_bytes = response.read(
                    MAX_DOWNLOAD_BYTES + 1
                )

            if len(archive_bytes) > MAX_DOWNLOAD_BYTES:
                raise ValueError("Dataset archive is too large.")

            with ZipFile(BytesIO(archive_bytes)) as archive:
                ratings_bytes = archive.read("ml-100k/u.data")
                metadata_bytes = archive.read("ml-100k/u.item")

            if len(ratings_bytes.splitlines()) != 100_000:
                raise ValueError("Unexpected number of ratings.")

        except (OSError, BadZipFile, KeyError, ValueError) as exc:
            raise RuntimeError(
                "Could not download the official MovieLens-100K "
                "dataset from GroupLens. Check network access "
                "and TLS certificate validation."
            ) from exc

        raw_dir.mkdir(parents=True, exist_ok=True)

        if not ratings_raw.is_file():
            ratings_raw.write_bytes(ratings_bytes)

        if not movie_metadata.is_file():
            movie_metadata.write_bytes(metadata_bytes)

    if not ratings_csv.is_file():
        prepare_movielens_100k()
