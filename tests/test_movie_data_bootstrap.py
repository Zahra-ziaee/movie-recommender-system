
"""Tests for MovieLens-100K data bootstrap."""

from io import BytesIO
from zipfile import ZipFile

from src import movie_data_bootstrap as bootstrap


def test_download_when_data_missing(tmp_path, monkeypatch):
    """Missing data should trigger download and preparation."""

    archive_buffer = BytesIO()

    with ZipFile(archive_buffer, "w") as archive:
        archive.writestr(
            "ml-100k/u.data",
            b"1\t1\t5\t123\n" * 100_000,
        )
        archive.writestr(
            "ml-100k/u.item",
            b"sample movie metadata",
        )

    def fake_urlopen(url, timeout):
        assert url == bootstrap.DATASET_URL
        return BytesIO(archive_buffer.getvalue())

    def fake_prepare():
        raw = tmp_path / "data/raw/ml-100k/u.data"
        metadata = tmp_path / "data/raw/ml-100k/u.item"

        assert raw.is_file()
        assert metadata.is_file()

        output = tmp_path / "data/processed/ratings_100k.csv"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "userId,movieId,rating,timestamp\n",
            encoding="utf-8",
        )

    monkeypatch.setattr(bootstrap, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(bootstrap, "urlopen", fake_urlopen)
    monkeypatch.setattr(
        bootstrap,
        "prepare_movielens_100k",
        fake_prepare,
    )

    bootstrap.ensure_movielens_100k()

    assert (
        tmp_path / "data/processed/ratings_100k.csv"
    ).is_file()


def test_existing_data_skips_download(tmp_path, monkeypatch):
    """Existing prepared data should not be downloaded again."""

    raw_dir = tmp_path / "data/raw/ml-100k"
    raw_dir.mkdir(parents=True)
    (raw_dir / "u.item").write_bytes(b"metadata")

    processed = tmp_path / "data/processed/ratings_100k.csv"
    processed.parent.mkdir(parents=True)
    processed.write_text("existing", encoding="utf-8")

    def unexpected_download(*args, **kwargs):
        raise AssertionError("Unexpected download")

    monkeypatch.setattr(bootstrap, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        bootstrap, "urlopen", unexpected_download
    )

    bootstrap.ensure_movielens_100k()
