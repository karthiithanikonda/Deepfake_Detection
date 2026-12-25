"""Accounts, uploads, security, database and the full path from upload to PDF."""
import re
from io import BytesIO

import jwt
import pytest
from pypdf import PdfReader
from sqlalchemy import func, inspect, select

from backend.services import jobs
from backend.database.models import Analysis, Prediction, Report, SessionLocal, User, engine
from backend.core.settings import Settings, get_settings

from .conftest import make


def upload(client, headers, kind="video", **parts):
    return client.post(f"/api/analyses/{kind}", files=parts, headers=headers)


# ---------------------------------------------------------------- system and accounts

def test_health_and_docs(client):
    health = client.get("/api/health").json()
    assert health["status"] == "online" and health["database"]["connected"]
    assert client.get("/docs").status_code == 200
    assert "/api/analyses/combined" in client.get("/openapi.json").json()["paths"]


def test_migration_created_the_tables(client):
    assert {"users", "analyses", "predictions", "reports", "alembic_version"} <= set(inspect(engine).get_table_names())


def test_account_rules(client):
    body = {"username": "Maria", "email": "Maria@Example.com", "password": "correct horse"}
    assert client.post("/api/auth/register", json=body).status_code == 201
    assert client.post("/api/auth/register", json={**body, "username": "maria", "email": "b@example.com"}).status_code == 409
    assert client.post("/api/auth/register", json={**body, "username": "new", "password": "short"}).status_code == 422
    assert client.post("/api/auth/login", json={"login": "maria@example.com", "password": "correct horse"}).status_code == 200
    assert client.post("/api/auth/token", data={"username": "maria", "password": "correct horse"}).status_code == 200
    with SessionLocal() as session:
        stored = session.scalar(select(User).where(User.username == "Maria")).password_hash
    assert stored.startswith("$argon2") and "correct" not in stored


def test_sql_injection_and_repeated_guesses(client):
    for _ in range(8):
        answer = client.post("/api/auth/login", json={"login": "' OR 1=1 --", "password": "x"})
        assert answer.status_code == 401
    assert client.post("/api/auth/login", json={"login": "' OR 1=1 --", "password": "x"}).status_code == 429


def test_sign_in_is_required(client):
    for method, path in (("get", "/api/analyses"), ("get", "/api/stats"), ("get", "/api/analyses/x"),
                         ("get", "/api/analyses/x/report"), ("delete", "/api/analyses/x"), ("post", "/api/analyses/video")):
        assert getattr(client, method)(path).status_code == 401
    forged = jwt.encode({"sub": "someone", "exp": 9999999999}, "another-key" * 5, algorithm="HS256")
    assert client.get("/api/stats", headers={"Authorization": f"Bearer {forged}"}).status_code == 401


def test_production_needs_a_secret(monkeypatch):
    from backend.core import settings
    with pytest.raises(RuntimeError):
        settings._load_secret(Settings(app_env="production", secret_key=""))
    with pytest.raises(RuntimeError):
        settings._load_secret(Settings(secret_key="short"))


# ---------------------------------------------------------------- upload checks

def test_bad_uploads_are_refused_and_removed(client, user, files):
    def send(name, filename=None):
        return upload(client, user, video=(filename or files[name].name, files[name].read_bytes())).status_code
    assert send("text", "script.exe") == 415
    assert send("tone") == 415
    assert send("text") == 422
    assert send("broken") == 422
    assert send("tone", "sound.mp4") == 422
    assert send("empty") == 400
    assert upload(client, user, video=("big.mp4", b"0" * (6 * 1048576))).status_code == 413
    assert upload(client, user, kind="audio", audio=("x.mp3", files["long"].read_bytes())).status_code == 422
    assert list(get_settings().upload_dir.iterdir()) == []


def test_other_users_cannot_see_an_analysis(client, new_user, analyse, files):
    item = analyse("audio", audio=files["tone"])
    other = new_user()
    path = f"/api/analyses/{item['analysis_id']}"
    assert [client.get(path, headers=other).status_code, client.get(path + "/report", headers=other).status_code,
            client.delete(path, headers=other).status_code] == [404, 404, 404]
    assert client.get("/api/analyses", headers=other).json()["total"] == 0


def test_file_name_cannot_leave_the_folder(client, user, files):
    answer = upload(client, user, kind="audio", audio=("../../evil<b>.wav", files["tone"].read_bytes()))
    assert answer.status_code == 202 and answer.json()["filename"] == "evil<b>.wav"


def test_browser_origin_rules(client):
    ask = {"Access-Control-Request-Method": "GET"}
    good = client.options("/api/stats", headers={"Origin": "http://localhost:5173", **ask})
    bad = client.options("/api/stats", headers={"Origin": "https://evil.example", **ask})
    assert good.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "access-control-allow-origin" not in bad.headers


# ---------------------------------------------------------------- missing parts are never invented

def test_audio_only(analyse, files):
    item = analyse("audio", audio=files["tone"])
    result = item["result"]
    assert item["status"] == "completed" and result["mode"] == "audio_only"
    assert result["video"]["status"] == "not_provided" and "fake_probability" not in result["video"]
    assert item["prediction"]["video_prediction"] is None and item["prediction"]["multimodal_prediction"] is None


def test_video_without_a_face_uses_the_sound(analyse, files):
    result = analyse("video", video=files["video"])["result"]
    assert result["video"]["status"] == "no_face" and result["mode"] == "audio_only"


@pytest.mark.parametrize("name", ["no_sound", "silent_video"])
def test_nothing_to_score_fails_clearly(analyse, files, name):
    item = analyse("video", video=files[name])
    assert item["status"] == "failed" and "nothing could be analysed" in item["error"]
    assert item["prediction"] is None and item["result"] is None


def test_foreign_letters_in_media_details(analyse, tmp_path):
    clip = make(tmp_path / "తెలుగు.wav", "-f", "lavfi", "-i", "sine=duration=2", "-metadata", "title=తెలుగు 中文")
    item = analyse("audio", audio=clip)
    assert item["status"] == "completed" and item["filename"] == "తెలుగు.wav"


def test_interrupted_analysis_is_closed(client, user, analyse, files):
    item = analyse("audio", audio=files["tone"])
    with SessionLocal.begin() as session:
        session.get(Analysis, item["analysis_id"]).status = "running"
    assert client.delete(f"/api/analyses/{item['analysis_id']}", headers=user).status_code == 409
    assert jobs.recover() == 1
    after = client.get(f"/api/analyses/{item['analysis_id']}", headers=user).json()
    assert after["status"] == "failed" and "restarted" in after["error"]


# ---------------------------------------------------------------- whole path with real clips

@pytest.mark.parametrize("category", ["RealVideo-RealAudio", "FakeVideo-FakeAudio"])
def test_real_clip_from_upload_to_report(client, user, analyse, samples, category):
    clip = samples[category]
    item = analyse("video", video=clip)
    result, path = item["result"], f"/api/analyses/{item['analysis_id']}"
    assert item["status"] == "completed", item["error"]
    assert result["mode"] == "multimodal" and result["modalities_used"] == ["video", "audio"]
    assert result["prediction"] in ("REAL", "FAKE") and 0.5 <= result["confidence"] <= 1
    assert result["video"]["frames"][0]["gradcam_data_url"].startswith("data:image/png")
    assert result["audio"]["spectrogram_data_url"].startswith("data:image/png")

    pdf = client.get(path + "/report", headers=user)
    assert pdf.headers["content-type"] == "application/pdf"
    text = " ".join("\n".join(p.extract_text() for p in PdfReader(BytesIO(pdf.content)).pages).split())
    for needed in (item["analysis_id"], item["sha256"], "not definitive proof of manipulation", "Most suspicious frames",
                   "Spectrogram", "Limitations", "Conclusion", f"Final result: {result['prediction']}"):
        assert needed in text
    assert client.get(path + "/report", headers=user).content == pdf.content

    assert client.get("/api/analyses", headers=user).json()["total"] == 1
    assert client.get("/api/stats", headers=user).json()["completed"] == 1
    assert list(get_settings().upload_dir.iterdir()) == []
    assert client.delete(path, headers=user).status_code == 204
    assert client.get(path, headers=user).status_code == 404
    with SessionLocal() as session:
        for table in (Prediction, Report):
            assert session.scalar(select(func.count()).select_from(table).where(
                table.analysis_id == item["analysis_id"])) == 0


def test_compressed_video_gets_a_warning(client, user, analyse, samples, tmp_path):
    clip = make(tmp_path / "forwarded.mp4", "-i", str(samples["RealVideo-RealAudio"]), "-c:v", "libx264", "-crf", "36")
    item = analyse("video", video=clip)
    assert "strongly compressed" in item["result"]["warning"]
    pdf = client.get(f"/api/analyses/{item['analysis_id']}/report", headers=user)
    assert "strongly compressed" in " ".join(PdfReader(BytesIO(pdf.content)).pages[0].extract_text().split())


def test_video_with_separate_audio(analyse, samples, files):
    item = analyse("combined", video=samples["RealVideo-RealAudio"], audio=files["tone"])
    assert item["audio_filename"] == "tone.wav" and item["result"]["mode"] == "multimodal"


def test_web_page_is_served(client):
    page = client.get("/")
    assert page.status_code == 200
    script = re.search(r'src="(/assets/[^"]+\.js)"', page.text)
    if script:  # only when the web page is built
        assert client.get(script.group(1)).headers["content-type"].startswith("text/javascript")
    assert client.get("/api/unknown").status_code == 404
