"""Industrial Data Inference (IDE) provider profile: OpenAI-compatible chat on https://infer.industrialdata.ca/v1.

The model list and each model's context, image input, tools and thinking come from IDE's public catalog
(``GET /v1/models``, no key needed), read when Hermes lists models. Until then, and when the catalog can't
be read, models.dev (provider id ``ide``) and ``fallback_models`` fill in.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Any

from agent.reasoning_effort import clamp_effort
from providers import register_provider
from providers.base import ProviderProfile

BASE_URL = "https://infer.industrialdata.ca/v1"

# Effort levels each model's chat template reads, lowest first, and where Hermes levels the template lacks
# go (as in the IDE VS Code extension; others clamp down). The API passes ``reasoning_effort`` to the template
# as is. Other models (Qwen3.6, Nemotron 3.5) only switch thinking on or off.
_TEMPLATE_EFFORTS = (
    # Qwen/Qwen3.8-27B chat_template.jinja; xhigh is the default
    ("qwen3.8-", ("low", "medium", "xhigh"), {"high": "xhigh"}),
    # Qwen/Qwen4-35B-A3B encoding_qwen4.py; high is the default
    ("qwen4-", ("low", "high", "xhigh"), {"medium": "high"}),
)

# Off for every IDE model. ``reasoning_effort: "none"`` does not turn Qwen4 off; this does.
_THINKING_OFF = {"reasoning": {"enabled": False}}


def effort_levels(model: str) -> tuple[tuple[str, ...], dict[str, str]]:
    """Graded levels *model* accepts and its level mapping, or ((), {}) when it only switches on or off."""
    return next(((levels, mapping) for prefix, levels, mapping in _TEMPLATE_EFFORTS if model.startswith(prefix)), ((), {}))


def chat_models(catalog: Any) -> dict[str, dict[str, Any]]:
    """Ready text-chat models in an IDE ``/v1/models`` response, as ``model_capabilities`` entries.

    Skips models that are not ready and ones that do not answer in text (speech-to-text).
    """
    entries = catalog.get("data") if isinstance(catalog, dict) else None
    result: dict[str, dict[str, Any]] = {}
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict) or not entry.get("is_ready") or not isinstance(entry.get("id"), str):
            continue
        inputs = [m for m in entry.get("input_modalities") or [] if isinstance(m, dict)]
        outputs = [m for m in entry.get("output_modalities") or [] if isinstance(m, dict)]
        text_in = next((m for m in inputs if m.get("type") == "text"), None)
        text_out = next((m for m in outputs if m.get("type") == "text"), None)
        if text_in is None or text_out is None:
            continue
        params = text_out.get("supported_parameters") or {}
        caps: dict[str, Any] = {
            "supports_vision": any(m.get("type") == "image" for m in inputs),
            "supports_tools": "tools" in params,
            "supports_reasoning": "reasoning" in params or "reasoning_effort" in params,
        }
        context = ((text_in.get("supported_inputs") or {}).get("max_context_length") or {}).get("value")
        if isinstance(context, int) and context > 0:
            caps["context_window"] = context
        result[entry["id"]] = caps
    return result


class IdeProfile(ProviderProfile):
    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, **context: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Hermes thinking settings to IDE's request fields.

        Off (``enabled: false`` or effort ``none``) sends ``reasoning.enabled = false``. An effort on a model
        with graded levels goes out as ``reasoning_effort``, mapped to a level it has. Anything
        else sends nothing, so the model thinks at its own default.
        """
        if not isinstance(reasoning_config, dict):
            return {}, {}
        effort = str(reasoning_config.get("effort") or "").strip().lower()
        if reasoning_config.get("enabled") is False or effort == "none":
            return dict(_THINKING_OFF), {}
        levels, mapping = effort_levels(str(context.get("model") or ""))
        if effort and levels:
            return {}, {"reasoning_effort": clamp_effort(effort, levels, mapping)}
        return {}, {}

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0
    ) -> list[str] | None:
        """Ready chat models from the catalog, and their capabilities into ``model_capabilities``.

        The catalog is public, so the key is not sent. Returns None when it can't be read, and Hermes
        then shows ``fallback_models``.
        """
        url = (base_url or self.base_url).rstrip("/") + "/models"
        request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "hermes-ide-provider"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - https catalog URL
                models = chat_models(json.loads(response.read().decode()))
        except Exception:
            return None
        if not models:
            return None
        self.model_capabilities.update(models)
        return list(models)

    def default_vision_model(self) -> str | None:
        """First catalog model that reads images, once the catalog has been read."""
        return next((model for model, caps in self.model_capabilities.items() if caps.get("supports_vision")), None)


register_provider(IdeProfile(
    name="ide",
    aliases=("industrialdata", "industrial-data", "industrial-data-inference"),
    display_name="Industrial Data Inference",
    description="Industrial Data Inference (IDE): open models on Canadian GPUs, pay per token",
    signup_url="https://infer.industrialdata.ca/account",
    env_vars=("IDE_API_KEY", "IDE_BASE_URL"),
    base_url=BASE_URL,
    auth_type="api_key",
    hostnames=("infer.industrialdata.ca",),
    models_dev_id="ide",
    # Cheap and fast, with a 131K window, for compression and summaries.
    default_aux_model="nemotron-3.5-lightning",
    # Shown only when the catalog can't be read.
    fallback_models=("qwen4-35b-a3b", "qwen3.6-35b-a3b", "qwen3.8-27b", "nemotron-3.5-lightning"),
))
