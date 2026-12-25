"""Preprocessing, model loading and fusion."""
import numpy as np
import pytest
import torch

from backend.services import inference, pipeline
from preprocessing import media
from backend.services.inference import MediaValidationError


def test_short_clip_uses_training_timestamps():
    assert media.sample_timestamps(5.0) == [[0.5, 1.0, 1.5, 2.0]]
    assert media.sample_timestamps(1.0) == [pytest.approx([0.1, 0.3, 0.5, 0.7])]
    long = media.sample_timestamps(600)
    assert len(long) == media.MAX_WINDOWS and max(long[-1]) < 600


def test_leading_silence_does_not_change_the_scored_sound():
    voice = (np.sin(np.arange(32000) / 9) * 0.5 + 0.01).astype(np.float32)
    padded = np.concatenate([np.zeros(1600, np.float32), voice])
    assert media.strip_lead(padded)[1] == pytest.approx(100, abs=1)
    np.testing.assert_array_equal(media.strip_lead(voice)[0], media.strip_lead(padded)[0])
    assert media.strip_lead(np.zeros(100, np.float32))[0].size == 0


def test_long_sound_is_split_into_segments():
    noise = np.random.default_rng(0).normal(0, 0.1, 16000 * 30).astype(np.float32)
    pieces = media.audio_segments(noise)
    assert len(pieces) == 6 and all(p.size == 80000 for _, p in pieces)


def test_face_crop_is_square_even_at_the_border():
    image = np.zeros((480, 854, 3), np.uint8)
    assert media.crop_face(image, (0, 0, 90, 120)).shape == (160, 160, 3)
    assert media.crop_face(image, (800, 400, 90, 120)).shape == (160, 160, 3)


def test_no_face_in_a_test_pattern(files):
    windows = media.face_windows(files["video"], 3.0)
    assert len(windows[0]) == 4 and all(f.crop is None for f in windows[0])
    assert pipeline.visual_scores(windows) is None


def test_silent_sound_is_not_scored(files, tmp_path):
    assert pipeline.audio_scores(media.extract_audio(files["silence"], tmp_path / "a.wav")) is None


@pytest.mark.parametrize("name, kind, message", [
    ("text", "video", "damaged"), ("broken", "video", "damaged"), ("no_sound", "audio", "no sound"),
    ("tone", "video", "no video"), ("long", "audio", "minute limit")])
def test_bad_media_is_refused(files, name, kind, message):
    with pytest.raises(MediaValidationError, match=message):
        media.validate(files[name], kind, 60)


def test_every_model_loads_and_gives_two_outputs():
    assert pipeline.model_status()["ready"]
    batch = torch.zeros(1, 3, 224, 224)
    with torch.inference_mode():
        assert inference.get_models()["image"](batch).shape == (1, 2)
        assert inference.get_models()["video"](batch.repeat(4, 1, 1, 1).unsqueeze(0)).shape == (1, 2)
        assert pipeline.project_models()["image"](batch).shape == (1, 2)
        assert pipeline.project_models()["audio"](torch.zeros(1, 1, 224, 224)).shape == (1, 2)
        for net in pipeline.xception_models().values():
            assert net(batch).shape == (1, 2)


def test_fusion_rules():
    assert pipeline.fuse(0.2, None) == 0.2
    assert pipeline.fuse(None, 0.9) == 0.9
    threshold = pipeline.calibration()["fusion"]["threshold"]
    assert pipeline.fuse(threshold, 0.0) == pytest.approx(0.5, abs=1e-6)
    assert pipeline.fuse(0.95, 0.05) > 0.5 and pipeline.fuse(0.05, 0.95) > 0.5
    assert pipeline.fuse(0.1, 0.1) < 0.5
    with pytest.raises(MediaValidationError):
        pipeline.fuse(None, None)


def test_confidence_belongs_to_the_label():
    assert pipeline.verdict(0.1)["prediction"] == "REAL" and pipeline.verdict(0.1)["confidence"] == 0.9
    assert pipeline.verdict(0.8)["prediction"] == "FAKE" and pipeline.verdict(0.8)["confidence"] == 0.8


def test_the_sound_does_not_give_its_class_away_by_its_start(samples, tmp_path):
    """The first audio model decided by the silence at the start. The current one must not."""
    for category in ("RealVideo-RealAudio", "FakeVideo-FakeAudio"):
        sound = media.extract_audio(samples[category], tmp_path / "sound.wav")
        silence = np.zeros(800, np.float32)
        changed = [pipeline.audio_scores(s)[0] for s in (sound, np.concatenate([silence, sound]), sound[3200:])]
        assert len({pipeline.verdict(pipeline.calibrated("audio", s))["prediction"] for s in changed}) == 1
