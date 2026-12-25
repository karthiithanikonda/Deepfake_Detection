"""PDF forensic report, built from a saved analysis result."""
from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.core.settings import get_settings

TITLE = "Multimodal Deepfake Detection"
LABEL = "AI-generated assessment, not definitive proof of manipulation"
INK, MUTED, LINE = colors.HexColor("#172033"), colors.HexColor("#59677f"), colors.HexColor("#d5dbea")
RED, GREEN = colors.HexColor("#b3261e"), colors.HexColor("#1b7f56")
MODEL_NAMES = {
    "video_net": "VideoDeepfakeNet (Phase 12, frame sequence)",
    "image_net": "MobileNetV3-Small v2 (single frames)",
    "xception_video": "Xception v2 (decides for strongly compressed videos)",
    "audio_net": "AudioNet v2 (trained without the silence clue, spectrogram)",
    "xception_audio": "Xception, original FakeAVCeleb audio checkpoint",
}

_base = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=_base["BodyText"], fontSize=9.5, leading=13.5, textColor=INK)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8, leading=11, textColor=MUTED)
H1 = ParagraphStyle("h1", parent=_base["Title"], fontSize=19, leading=23, alignment=0, textColor=INK, spaceAfter=2)
H2 = ParagraphStyle("h2", parent=_base["Heading2"], fontSize=12.5, leading=16, textColor=INK, spaceBefore=10)


def report_path(analysis_id: str) -> Path:
    return get_settings().result_dir / f"{analysis_id}.pdf"


def _text(value: object, style: ParagraphStyle = BODY) -> Paragraph:
    # The built-in PDF font only holds Latin-1, so other letters in file names become "?".
    return Paragraph(escape(str(value).encode("latin-1", "replace").decode("latin-1")), style)


def _table(rows: list[list], widths: list[float], header: bool = False) -> Table:
    table = Table([[cell if isinstance(cell, Paragraph) else _text(cell) for cell in row] for row in rows],
                  colWidths=widths, repeatRows=1 if header else 0)
    style = [("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef0fa")))
    table.setStyle(TableStyle(style))
    return table


def _image(data_url: str, width: float) -> Image:
    picture = Image(BytesIO(base64.b64decode(data_url.split(",", 1)[1])))
    picture.drawHeight = width * picture.imageHeight / picture.imageWidth
    picture.drawWidth = width
    return picture


def _percent(value: float) -> str:
    return f"{value:.1%}"


def _outcome(part: dict) -> str:
    if part["status"] == "analysed":
        return f"{part['prediction']}, confidence {_percent(part['confidence'])}"
    return f"Not scored. {part['reason']}"


def _frames(frames: list[dict]) -> list:
    out = [_text("Most suspicious frames", H2),
           _text("Left: the frame and the face that was found. Right: Grad-CAM heatmap, where warm colours "
                 "had the most influence on the FAKE score of the frame model.", SMALL), Spacer(1, 4)]
    cells = []
    for item in frames[:4]:
        caption = _text(f"{item['timestamp_sec']:.2f} s, frame model score for fake "
                        f"{_percent(item['fake_probability'])}", SMALL)
        pair = Table([[_image(item["face_box_data_url"], 38 * mm), _image(item["gradcam_data_url"], 38 * mm)]],
                     colWidths=[40 * mm, 40 * mm])
        pair.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        cells.append([pair, caption])
    rows = [cells[i:i + 2] + [""] * (2 - len(cells[i:i + 2])) for i in range(0, len(cells), 2)]
    grid = Table(rows, colWidths=[85 * mm, 85 * mm])
    grid.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return out + [grid]


def _footer(canvas, document) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(20 * mm, 11 * mm, LABEL)
    canvas.drawRightString(190 * mm, 11 * mm, f"Page {document.page}")
    canvas.restoreState()


def build(analysis: dict, result: dict, target: Path) -> Path:
    video, audio = result["video"], result["audio"]
    fake = result["prediction"] == "FAKE"
    verdict = ParagraphStyle("verdict", parent=H1, fontSize=16, textColor=RED if fake else GREEN, spaceAfter=0)
    created = analysis["created_at"].strftime("%d %B %Y, %H:%M UTC")
    name = analysis["filename"] + (f" with {analysis['audio_filename']}" if analysis["audio_filename"] else "")
    multimodal = (f"{result['prediction']}, confidence {_percent(result['confidence'])}"
                  if result["mode"] == "multimodal" else "Not available. Only one part could be scored.")

    story = [
        _text(TITLE, H1), _text("Forensic analysis report", BODY), _text(LABEL, SMALL), Spacer(1, 8),
        _text(f"Final result: {result['prediction']}", verdict),
        _text(f"Confidence {_percent(result['confidence'])} ({result['strength']}). {result['explanation']}"),
        *([_text(f"Warning: {result['warning']}")] if result.get("warning") else []),
        _text("File", H2),
        _table([
            ["Analysis ID", analysis["analysis_id"]], ["File", name], ["Type", analysis["media_type"]],
            ["Size", f"{analysis['size_bytes'] / 1048576:.2f} MB"],
            ["Duration", f"{analysis['duration_seconds']:.2f} seconds"], ["Date", created],
            ["SHA-256", analysis["sha256"]]], [35 * mm, 135 * mm]),
        _text("Results", H2),
        _table([["Video", _outcome(video)], ["Audio", _outcome(audio)], ["Video and audio together", multimodal]],
               [45 * mm, 125 * mm]),
    ]
    if video.get("frames"):
        story += _frames(video["frames"])
    if audio.get("spectrogram_data_url"):
        pictures = Table([[_image(audio["spectrogram_data_url"], 70 * mm), _image(audio["gradcam_data_url"], 70 * mm)]],
                         colWidths=[80 * mm, 80 * mm])
        story.append(KeepTogether([
            _text("Sound", H2),
            _text(f"Spectrogram of the most suspicious piece, starting at {audio['spectrogram_start_sec']:.1f} s of "
                  "the scored sound (left), and its Grad-CAM heatmap (right). Time runs left to right, low "
                  "frequencies are at the bottom.", SMALL), Spacer(1, 4), pictures]))
    if len(audio.get("segments", [])) > 1:
        story += [Spacer(1, 6), _table(
            [["Sound segment", "Probability of fake"]]
            + [[f"{s['start_sec']:.1f} s to {s['start_sec'] + s['duration_sec']:.1f} s",
                _percent(s["fake_probability"])] for s in audio["segments"]], [85 * mm, 85 * mm], header=True)]

    scores = {**video.get("model_scores", {}), **audio.get("model_scores", {})}
    story += [
        _text("Models", H2),
        _table([["Model", "Raw score for fake (before calibration)"]]
               + [[MODEL_NAMES[k], _percent(v)] for k, v in scores.items()], [110 * mm, 60 * mm], header=True),
        Spacer(1, 4),
        _text(f"Fusion: {result['fusion_method']}. Pipeline version {result['pipeline_version']}, device "
              f"{result['device']}, processing time {result.get('processing_seconds', 0)} seconds. Raw scores of single "
              "models can disagree with the calibrated result.", SMALL),
        _text("Limitations", H2)]
    story += [Paragraph(escape(item), BODY, bulletText="-") for item in result["limitations"]]
    story.append(KeepTogether([
        _text("Conclusion", H2),
        _text(f"The models assess this file as {result['prediction']} with {result['strength']} confidence "
              f"({_percent(result['confidence'])}). {result['disclaimer']} A person should check the original "
              "source and context before any decision is made.")]))

    temporary = target.with_suffix(".tmp")
    SimpleDocTemplate(str(temporary), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                      bottomMargin=20 * mm, title=f"{TITLE} report", author=TITLE).build(
        story, onFirstPage=_footer, onLaterPages=_footer)
    temporary.replace(target)
    return target
