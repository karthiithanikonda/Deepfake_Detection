"""FastAPI application: accounts, uploads, analysis progress, history and PDF reports."""
from __future__ import annotations

import hashlib
import json
import logging
import mimetypes
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from alembic import command
from alembic.config import Config
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError, InterfaceError, OperationalError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from backend.core import auth
from backend.services import jobs, pipeline, reports
from preprocessing import media
from .database.models import Analysis, Prediction, Report, User, database_status, get_session
from .services.inference import MediaValidationError
from .schemas.responses import (
    AnalysisDetail,
    AnalysisOut,
    HealthOut,
    HistoryOut,
    LoginRequest,
    RegisterRequest,
    StatsOut,
    TokenOut,
    UserOut,
)
from .core.settings import ROOT, get_settings

VERSION = "3.0.0"
FRONTEND_DIST = ROOT / "frontend" / "dist"
CHUNK = 1024 * 1024
MAX_ACTIVE_PER_USER = 5

settings = get_settings()
logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("deepfake.api")


def migrate() -> None:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "database" / "migrations"))
    command.upgrade(config, "head")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        await run_in_threadpool(migrate)
        await run_in_threadpool(jobs.recover)
    except (OperationalError, InterfaceError) as exc:
        logger.error("The database is not reachable: %s. Check DATABASE_URL and restart.", type(exc).__name__)
    if not pipeline.model_status()["ready"]:
        logger.error("Some model files are missing. See /api/model-status.")
    yield


app = FastAPI(
    title="Multimodal Deepfake Detection API", version=VERSION, lifespan=lifespan,
    description="Upload video or sound, follow the analysis and download a forensic report. "
                "Use **Authorize** with a registered account to try the protected calls.")
app.add_middleware(
    CORSMiddleware, allow_origins=settings.origins, allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"], allow_headers=["Authorization", "Content-Type"],
    expose_headers=["Content-Disposition"])


@app.middleware("http")
async def guard(request: Request, call_next):
    # Refuse oversized requests before the body is written to a temporary file.
    length = request.headers.get("content-length", "")
    limit = (settings.max_upload_mb + settings.max_audio_upload_mb + 1) * CHUNK
    if length.isdigit() and int(length) > limit:
        return JSONResponse({"detail": "The upload is too large."}, 413)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(OperationalError)
@app.exception_handler(InterfaceError)
async def database_down(_request: Request, exc: Exception):
    logger.error("Database error: %s", type(exc).__name__)
    return JSONResponse({"detail": "The database is not available right now."}, 503)


# ---------------------------------------------------------------- system

@app.get("/api/health", response_model=HealthOut, tags=["System"])
def health():
    database = database_status()
    ready, ffmpeg = pipeline.model_status()["ready"], bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
    return {"status": "online" if database["connected"] and ready and ffmpeg else "degraded",
            "version": VERSION, "database": database, "models_ready": ready, "ffmpeg": ffmpeg}


@app.get("/api/model-status", tags=["System"])
def model_status():
    return pipeline.model_status()


# ---------------------------------------------------------------- accounts

def _token(user: User) -> dict:
    token, seconds = auth.create_token(user)
    return {"access_token": token, "expires_in": seconds, "user": user}


@app.post("/api/auth/register", response_model=TokenOut, status_code=201, tags=["Accounts"])
def register(body: RegisterRequest, session: Session = Depends(get_session)):
    taken = session.scalar(select(User).where(or_(
        func.lower(User.username) == body.username.lower(), User.email == body.email)))
    if taken:
        raise HTTPException(409, "That username or email is already registered.")
    user = User(username=body.username, email=body.email, password_hash=auth.hash_password(body.password))
    session.add(user)
    try:
        session.commit()
    except IntegrityError as exc:
        raise HTTPException(409, "That username or email is already registered.") from exc
    return _token(user)


def _login(login: str, password: str, request: Request, session: Session) -> dict:
    name = login.strip().lower()
    key = f"{request.client.host if request.client else ''}|{name}"
    auth.login_limiter.check(key)
    user = session.scalar(select(User).where(or_(func.lower(User.username) == name, User.email == name)))
    if not auth.verify_password(user, password):
        auth.login_limiter.fail(key)
        raise HTTPException(401, "Wrong username or password.")
    auth.login_limiter.reset(key)
    return _token(user)


@app.post("/api/auth/login", response_model=TokenOut, tags=["Accounts"])
def login(body: LoginRequest, request: Request, session: Session = Depends(get_session)):
    return _login(body.login, body.password, request, session)


@app.post("/api/auth/token", response_model=TokenOut, tags=["Accounts"], summary="Login form used by /docs")
def token(request: Request, form: OAuth2PasswordRequestForm = Depends(), session: Session = Depends(get_session)):
    return _login(form.username, form.password, request, session)


@app.get("/api/auth/me", response_model=UserOut, tags=["Accounts"])
def me(user: User = Depends(auth.current_user)):
    return user


# ---------------------------------------------------------------- uploads

async def _store(upload: UploadFile, kind: str) -> tuple[Path, str, int, str, float]:
    """Save under a random name, then check what the file really contains."""
    name = Path((upload.filename or "").replace("\\", "/")).name
    name = "".join(c for c in name if c.isprintable())[-255:]
    extension = Path(name).suffix.lower()
    allowed = media.VIDEO_EXTENSIONS if kind == "video" else media.AUDIO_EXTENSIONS
    if extension not in allowed:
        raise HTTPException(415, f"Unsupported {kind} type. Allowed: {', '.join(sorted(allowed))}")
    limit = settings.max_upload_mb if kind == "video" else settings.max_audio_upload_mb
    target = settings.upload_dir / f"{uuid4().hex}{extension}"
    size, digest = 0, hashlib.sha256()
    try:
        with target.open("wb") as handle:
            while chunk := await upload.read(CHUNK):
                size += len(chunk)
                if size > limit * CHUNK:
                    raise HTTPException(413, f"The {kind} file is larger than {limit} MB.")
                digest.update(chunk)
                await run_in_threadpool(handle.write, chunk)
        if size == 0:
            raise HTTPException(400, "The file is empty.")
        info = await run_in_threadpool(media.validate, target, kind, settings.max_media_seconds)
        return target, name, size, digest.hexdigest(), info.duration
    except MediaValidationError as exc:
        target.unlink(missing_ok=True)
        raise HTTPException(422, str(exc)) from exc
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()


async def _create(user: User, session: Session, media_type: str, video: UploadFile | None,
                  audio: UploadFile | None) -> Analysis:
    active = session.scalar(select(func.count()).select_from(Analysis).where(
        Analysis.user_id == user.user_id, Analysis.status.in_(("queued", "running"))))
    if active >= MAX_ACTIVE_PER_USER:
        raise HTTPException(429, "Please wait for your running analyses to finish first.")
    stored = []
    try:
        for upload, kind in ((video, "video"), (audio, "audio")):
            if upload is not None:
                stored.append(await _store(upload, kind))
        digest = stored[0][3] if len(stored) == 1 else hashlib.sha256(
            (stored[0][3] + stored[1][3]).encode()).hexdigest()
        row = Analysis(
            user_id=user.user_id, media_type=media_type, filename=stored[0][1],
            audio_filename=stored[1][1] if len(stored) == 2 else None, size_bytes=sum(s[2] for s in stored),
            duration_seconds=round(max(s[4] for s in stored), 3), sha256=digest)
        session.add(row)
        session.commit()
        session.refresh(row)
    except BaseException:
        for item in stored:
            item[0].unlink(missing_ok=True)
        raise
    jobs.submit(row.analysis_id, stored[0][0] if video else None, stored[-1][0] if audio else None)
    return row


@app.post("/api/analyses/video", response_model=AnalysisOut, status_code=202, tags=["Analyses"])
async def analyse_video(video: UploadFile = File(description="The sound in the video is analysed too"),
                        user: User = Depends(auth.current_user), session: Session = Depends(get_session)):
    return await _create(user, session, "video", video, None)


@app.post("/api/analyses/audio", response_model=AnalysisOut, status_code=202, tags=["Analyses"])
async def analyse_audio(audio: UploadFile = File(), user: User = Depends(auth.current_user),
                        session: Session = Depends(get_session)):
    return await _create(user, session, "audio", None, audio)


@app.post("/api/analyses/combined", response_model=AnalysisOut, status_code=202, tags=["Analyses"])
async def analyse_combined(video: UploadFile = File(),
                           audio: UploadFile = File(description="Used instead of the sound inside the video"),
                           user: User = Depends(auth.current_user), session: Session = Depends(get_session)):
    return await _create(user, session, "combined", video, audio)


# ---------------------------------------------------------------- results and history

def _own(analysis_id: str, user: User, session: Session) -> Analysis:
    row = session.get(Analysis, analysis_id)
    if row is None or row.user_id != user.user_id:
        raise HTTPException(404, "Analysis not found.")
    return row


def _result(row: Analysis) -> dict | None:
    path = jobs.result_path(row.analysis_id)
    if row.status != "completed" or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/analyses", response_model=HistoryOut, tags=["Analyses"])
def history(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0),
            user: User = Depends(auth.current_user), session: Session = Depends(get_session)):
    mine = select(Analysis).where(Analysis.user_id == user.user_id)
    total = session.scalar(select(func.count()).select_from(mine.subquery()))
    rows = session.scalars(mine.order_by(Analysis.created_at.desc()).limit(limit).offset(offset)).all()
    return {"total": total, "items": rows}


@app.get("/api/analyses/{analysis_id}", response_model=AnalysisDetail, tags=["Analyses"],
         summary="Status, progress and result")
def analysis(analysis_id: str, user: User = Depends(auth.current_user), session: Session = Depends(get_session)):
    row = _own(analysis_id, user, session)
    return AnalysisDetail.model_validate(row).model_copy(update={"result": _result(row)})


@app.delete("/api/analyses/{analysis_id}", status_code=204, tags=["Analyses"])
def delete(analysis_id: str, user: User = Depends(auth.current_user), session: Session = Depends(get_session)):
    row = _own(analysis_id, user, session)
    if row.status in ("queued", "running"):
        raise HTTPException(409, "This analysis is still running.")
    session.delete(row)
    session.commit()
    jobs.result_path(analysis_id).unlink(missing_ok=True)
    reports.report_path(analysis_id).unlink(missing_ok=True)


@app.get("/api/analyses/{analysis_id}/report", tags=["Reports"], response_class=FileResponse,
         summary="Download the PDF forensic report")
def report(analysis_id: str, user: User = Depends(auth.current_user), session: Session = Depends(get_session)):
    row = _own(analysis_id, user, session)
    result = _result(row)
    if result is None:
        raise HTTPException(409, "The report is available after the analysis is completed.")
    path = reports.report_path(analysis_id)
    if not path.is_file():
        reports.build(AnalysisOut.model_validate(row).model_dump(), result, path)
        session.add(Report(analysis_id=analysis_id, report_path=path.name))
        session.commit()
    return FileResponse(path, media_type="application/pdf", filename=f"deepfake-report-{analysis_id[:8]}.pdf")


@app.get("/api/stats", response_model=StatsOut, tags=["Analyses"])
def stats(user: User = Depends(auth.current_user), session: Session = Depends(get_session)):
    def count(column, base):
        return dict(session.execute(base.group_by(column)).all())

    statuses = count(Analysis.status, select(Analysis.status, func.count()).where(Analysis.user_id == user.user_id))
    labels = count(Prediction.final_prediction, select(Prediction.final_prediction, func.count()).join(
        Prediction.analysis).where(Analysis.user_id == user.user_id))
    return {"total": sum(statuses.values()), "completed": statuses.get("completed", 0),
            "failed": statuses.get("failed", 0), "fake": labels.get("FAKE", 0), "real": labels.get("REAL", 0)}


# ---------------------------------------------------------------- web page

@app.api_route("/api/{path:path}", methods=["GET", "POST", "DELETE"], include_in_schema=False)
def unknown_api(path: str):
    raise HTTPException(404, "Not found.")


# Some Windows computers register .js as plain text, and browsers then refuse to run it.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")
if (FRONTEND_DIST / "index.html").is_file():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="web")
else:
    @app.get("/", include_in_schema=False)
    def home():
        return {"application": "Multimodal Deepfake Detection API", "docs": "/docs",
                "web_page": "Not built. Run npm install and npm run build in frontend."}
