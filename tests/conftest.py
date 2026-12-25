"""Shared test setup. Tests never touch the real database, uploads or results."""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_work = Path(tempfile.mkdtemp(prefix="deepfake_tests_"))
# Set TEST_DATABASE_URL to an EMPTY PostgreSQL database to run the same tests on PostgreSQL.
os.environ.update({
    "DATABASE_URL": os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{(_work / 'test.sqlite3').as_posix()}",
    "SECRET_KEY": "test-only-key-" + "x" * 40, "APP_ENV": "development", "MAX_UPLOAD_MB": "5",
    "MAX_AUDIO_UPLOAD_MB": "2", "MAX_MEDIA_SECONDS": "60", "KEEP_UPLOADS": "false",
    "UPLOAD_DIR": str(_work / "uploads"), "RESULT_DIR": str(_work / "results")})

from fastapi.testclient import TestClient  # noqa: E402

from backend.main import app  # noqa: E402


def make(target: Path, *arguments: str) -> Path:
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *arguments, str(target)], check=True)
    return target


@pytest.fixture(scope="session")
def files(tmp_path_factory) -> dict[str, Path]:
    """Small media files made with FFmpeg. None of them contains a face."""
    folder = tmp_path_factory.mktemp("media")
    picture, tone = "testsrc=size=320x240:rate=15:duration=3", "sine=frequency=300:duration=3"
    out = {
        "video": make(folder / "video.mp4", "-f", "lavfi", "-i", picture, "-f", "lavfi", "-i", tone,
                      "-pix_fmt", "yuv420p", "-shortest"),
        "no_sound": make(folder / "no_sound.mp4", "-f", "lavfi", "-i", picture, "-pix_fmt", "yuv420p"),
        "silent_video": make(folder / "silent_video.mp4", "-f", "lavfi", "-i", picture, "-f", "lavfi", "-i",
                             "anullsrc=r=16000:cl=mono", "-pix_fmt", "yuv420p", "-t", "3"),
        "tone": make(folder / "tone.wav", "-f", "lavfi", "-i", tone),
        "silence": make(folder / "silence.wav", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "3"),
        "long": make(folder / "long.mp3", "-f", "lavfi", "-i", "sine=frequency=300:duration=61", "-b:a", "32k"),
    }
    (folder / "fake.mp4").write_bytes(b"this is only text " * 100)
    (folder / "empty.mp4").write_bytes(b"")
    (folder / "broken.mp4").write_bytes(out["video"].read_bytes()[:4000])
    return {**out, "text": folder / "fake.mp4", "empty": folder / "empty.mp4", "broken": folder / "broken.mp4"}


SAMPLES = Path(os.environ.get("DEEPFAKE_SAMPLES") or ROOT / "data/raw/FakeAVCeleb/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2")


@pytest.fixture(scope="session")
def samples() -> dict[str, Path]:
    """One real dataset clip from each category."""
    found = {}
    for category in ("RealVideo-RealAudio", "RealVideo-FakeAudio", "FakeVideo-RealAudio", "FakeVideo-FakeAudio"):
        clip = next((SAMPLES / category).rglob("*.mp4"), None) if (SAMPLES / category).is_dir() else None
        if clip is None:
            pytest.skip("FakeAVCeleb clips not found. Set DEEPFAKE_SAMPLES to the dataset folder.")
        found[category] = clip
    return found


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client


_count = iter(range(10_000))


@pytest.fixture
def new_user(client):
    def create() -> dict[str, str]:
        name = f"user{next(_count)}_{os.getpid()}"
        answer = client.post("/api/auth/register", json={
            "username": name, "email": f"{name}@example.com", "password": "correct horse"})
        assert answer.status_code == 201, answer.text
        return {"Authorization": f"Bearer {answer.json()['access_token']}"}
    return create


@pytest.fixture
def user(new_user):
    return new_user()


@pytest.fixture
def analyse(client, user):
    """Upload, wait for the end, and return the finished analysis."""
    def run(kind: str, **uploads: Path) -> dict:
        handles = {name: (path.name, path.read_bytes()) for name, path in uploads.items()}
        answer = client.post(f"/api/analyses/{kind}", files=handles, headers=user)
        assert answer.status_code == 202, answer.text
        for _ in range(600):
            item = client.get(f"/api/analyses/{answer.json()['analysis_id']}", headers=user).json()
            if item["status"] in ("completed", "failed"):
                return item
            time.sleep(0.2)
        raise AssertionError("The analysis did not finish")
    return run
