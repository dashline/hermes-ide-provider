"""Run from a Hermes checkout, for example: .venv/bin/python -m pytest <this file> (HERMES_AGENT_REPO picks it)."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("HERMES_AGENT_REPO", os.getcwd()))

spec = importlib.util.spec_from_file_location("ide_provider", PLUGIN / "__init__.py")
ide = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ide)

from providers import get_provider_profile  # noqa: E402

CATALOG = {
    "data": [
        {
            "id": "qwen4-35b-a3b",
            "is_ready": True,
            "input_modalities": [
                {"type": "text", "supported_inputs": {"max_context_length": {"value": 65536}}},
                {"type": "image"},
            ],
            "output_modalities": [{"type": "text", "supported_parameters": {"tools": {}, "reasoning": {}}}],
        },
        {
            "id": "nemotron-3.5-lightning",
            "is_ready": True,
            "input_modalities": [{"type": "text", "supported_inputs": {"max_context_length": {"value": 131072}}}],
            "output_modalities": [{"type": "text", "supported_parameters": {"tools": {}}}],
        },
        {"id": "qwen3-asr-1.7b", "is_ready": True, "input_modalities": [{"type": "audio"}], "output_modalities": [{"type": "transcription"}]},
        {"id": "warming-up", "is_ready": False, "input_modalities": [{"type": "text"}], "output_modalities": [{"type": "text"}]},
    ]
}


def profile():
    return get_provider_profile("ide")


def test_registers_under_name_and_aliases():
    assert profile() is not None
    assert get_provider_profile("industrialdata") is profile()
    assert profile().models_dev_id == "ide"
    assert profile().env_vars[0] == "IDE_API_KEY"


def test_chat_models_keeps_ready_text_models_only():
    models = ide.chat_models(CATALOG)
    assert list(models) == ["qwen4-35b-a3b", "nemotron-3.5-lightning"]
    assert models["qwen4-35b-a3b"] == {"supports_vision": True, "supports_tools": True, "supports_reasoning": True, "context_window": 65536}
    assert models["nemotron-3.5-lightning"]["supports_vision"] is False
    assert models["nemotron-3.5-lightning"]["supports_reasoning"] is False


def test_chat_models_tolerates_bad_shapes():
    assert ide.chat_models(None) == {}
    assert ide.chat_models({"data": "x"}) == {}
    assert ide.chat_models({"data": [None, {"id": 3, "is_ready": True}]}) == {}


def test_thinking_off_uses_reasoning_enabled_false():
    for config in ({"enabled": False}, {"enabled": True, "effort": "none"}):
        assert profile().build_api_kwargs_extras(reasoning_config=config, model="qwen4-35b-a3b") == ({"reasoning": {"enabled": False}}, {})


def test_effort_maps_to_the_model_levels():
    def effort(level, model):
        return profile().build_api_kwargs_extras(reasoning_config={"enabled": True, "effort": level}, model=model)[1]["reasoning_effort"]

    assert [effort(level, "qwen4-35b-a3b") for level in ("minimal", "low", "medium", "high", "xhigh", "max")] == ["low", "low", "high", "high", "xhigh", "xhigh"]
    assert [effort(level, "qwen3.8-27b") for level in ("minimal", "low", "medium", "high", "xhigh", "max")] == ["low", "low", "medium", "xhigh", "xhigh", "xhigh"]


def test_on_off_models_and_unset_send_nothing():
    extras = profile().build_api_kwargs_extras
    assert extras(reasoning_config={"enabled": True, "effort": "high"}, model="qwen3.6-35b-a3b") == ({}, {})
    assert extras(reasoning_config=None, model="qwen4-35b-a3b") == ({}, {})


def test_fetch_models_fills_capabilities(monkeypatch):
    import io
    import json

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["auth"] = request.get_header("Authorization")
        return Response(json.dumps(CATALOG).encode())

    monkeypatch.setattr(ide.urllib.request, "urlopen", fake_urlopen)
    p = profile()
    assert p.fetch_models(api_key="ide_sk_not_a_real_key") == ["qwen4-35b-a3b", "nemotron-3.5-lightning"]
    assert seen == {"url": "https://infer.industrialdata.ca/v1/models", "auth": None}
    assert p.model_capabilities["qwen4-35b-a3b"]["context_window"] == 65536
    assert p.default_vision_model() == "qwen4-35b-a3b"


def test_fetch_models_returns_none_when_unreachable(monkeypatch):
    def fail(request, timeout):
        raise OSError("offline")

    monkeypatch.setattr(ide.urllib.request, "urlopen", fail)
    assert profile().fetch_models() is None
