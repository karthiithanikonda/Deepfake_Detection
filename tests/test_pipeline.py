"""Regression test for the earlier Phase 18 fusion, which is kept in the project for comparison.

The upload, security and end-to-end tests that were here moved to test_api.py, for the new API.
"""
from backend.services import phase19_inference


def test_phase18_checkpoints_and_fusion_contract():
    status = phase19_inference.model_status()
    for name in ("video", "audio", "image", "fusion"):
        assert status[f"{name}_checkpoint_found"] is True
    assert status["prediction_ready"] is True

    validation = phase19_inference.validate_integration()
    assert validation["status"] == "PASS"
    assert validation["fusion_loaded"] is True
    assert 0.0 <= validation["fusion_smoke_test_probability"] <= 1.0
