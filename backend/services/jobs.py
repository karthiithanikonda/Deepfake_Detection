"""Runs one analysis at a time in the background, so a laptop is not overloaded."""
from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sqlalchemy import select

from . import pipeline
from backend.database.models import Analysis, Prediction, SessionLocal, now
from backend.services.inference import MediaValidationError
from backend.core.settings import get_settings

logger = logging.getLogger("deepfake.jobs")
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analysis")


def result_path(analysis_id: str) -> Path:
    return get_settings().result_dir / f"{analysis_id}.json"


def _update(analysis_id: str, **values) -> bool:
    with SessionLocal.begin() as session:
        row = session.get(Analysis, analysis_id)
        if row is None:
            return False
        for key, value in values.items():
            setattr(row, key, value)
        return True


def _save(analysis_id: str, result: dict) -> bool:
    video, audio = result["video"], result["audio"]
    with SessionLocal.begin() as session:
        row = session.get(Analysis, analysis_id)
        if row is None:  # deleted while it was running
            return False
        result_path(analysis_id).write_text(json.dumps(result), encoding="utf-8")
        row.prediction = Prediction(
            video_prediction=video.get("prediction"), audio_prediction=audio.get("prediction"),
            video_confidence=video.get("confidence"), audio_confidence=audio.get("confidence"),
            multimodal_prediction=result["prediction"] if result["mode"] == "multimodal" else None,
            final_prediction=result["prediction"], final_confidence=result["confidence"],
            pipeline_version=result["pipeline_version"])
        row.status, row.stage, row.progress, row.finished_at = "completed", "Finished", 100, now()
        return True


def _run(analysis_id: str, video: Path | None, audio: Path | None) -> None:
    started = time.monotonic()
    try:
        if not _update(analysis_id, status="running", stage="Starting", progress=5):
            return
        result = pipeline.analyse(video, audio, lambda stage, percent: _update(
            analysis_id, stage=stage, progress=percent))
        result["processing_seconds"] = round(time.monotonic() - started, 2)
        _save(analysis_id, result)
    except MediaValidationError as exc:
        _update(analysis_id, status="failed", stage="Stopped", error=str(exc), finished_at=now())
    except Exception:
        logger.exception("Analysis %s failed", analysis_id)
        try:
            _update(analysis_id, status="failed", stage="Stopped", finished_at=now(),
                    error="Something went wrong during the analysis. Details are in the server log.")
        except Exception:
            logger.exception("Could not record the failure of %s", analysis_id)
    finally:
        if not get_settings().keep_uploads:
            for path in (video, audio):
                if path:
                    path.unlink(missing_ok=True)


def submit(analysis_id: str, video: Path | None, audio: Path | None) -> None:
    _executor.submit(_run, analysis_id, video, audio)


def recover() -> int:
    """Close analyses that were interrupted when the server stopped."""
    with SessionLocal.begin() as session:
        rows = session.scalars(select(Analysis).where(Analysis.status.in_(("queued", "running")))).all()
        for row in rows:
            row.status, row.stage, row.finished_at = "failed", "Stopped", now()
            row.error = "The server was restarted during this analysis. Please upload the file again."
        return len(rows)
