from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.aleph import aleph_service
from src.config import config
from src.constants import JOB_INTERVAL_SECONDS
from src.model import _per_token_price, openai_model_entry, openrouter_model_entry, router

META = {
    "id": "glm-5.3",
    "name": "GLM 5.3",
    "hf_id": "zai-org/GLM-5.3",
    "pricing": {"text": {"price_per_million_input_tokens": 0.15, "price_per_million_output_tokens": 0.6}},
    "capabilities": {
        "text": {"tee": True, "vision": False, "reasoning": True, "context_window": 128000, "function_calling": True}
    },
}

EMBEDDING_META = {
    "id": "bge-m3",
    "name": "BGE M3",
    "pricing": {"embedding": {"price_per_million_input_tokens": 0.01}},
    "capabilities": {"embedding": {}},
}


def test_per_token_price_has_no_float_artifacts():
    assert _per_token_price(0.15) == "0.00000015"
    assert _per_token_price(0.6) == "0.0000006"
    assert _per_token_price(3) == "0.000003"


def test_openai_entry_enriched_from_aggregate():
    entry = openai_model_entry("glm-5.3", META, created=123)
    assert entry["id"] == "glm-5.3"
    assert entry["object"] == "model"
    assert entry["owned_by"] == "libertai"
    assert entry["context_length"] == 128000
    assert entry["hugging_face_id"] == "zai-org/GLM-5.3"
    assert entry["pricing"] == {"prompt": "0.00000015", "completion": "0.0000006"}


def test_openai_entry_openrouter_style_metadata():
    entry = openai_model_entry("glm-5.3", META, created=123)
    assert entry["name"] == "GLM 5.3"
    assert entry["architecture"] == {
        "modality": "text->text",
        "input_modalities": ["text"],
        "output_modalities": ["text"],
    }
    assert "tools" in entry["supported_parameters"]
    assert "temperature" in entry["supported_parameters"]
    assert "reasoning" not in entry["supported_parameters"]
    assert "input_cache_read" not in entry["pricing"]


def test_openai_entry_vision_and_cached_pricing():
    meta = {
        **META,
        "capabilities": {"text": {**META["capabilities"]["text"], "vision": True}},
        "pricing": {
            "text": {
                "price_per_million_input_tokens": 0.15,
                "price_per_million_output_tokens": 0.6,
                "price_per_million_cached_input_tokens": 0.03,
            }
        },
    }
    entry = openai_model_entry("glm-5.3", meta, created=123)
    assert entry["architecture"]["input_modalities"] == ["text", "image"]
    assert entry["architecture"]["modality"] == "text+image->text"
    assert entry["pricing"]["input_cache_read"] == "0.00000003"


def test_openai_thinking_variant_metadata():
    entry = openai_model_entry("glm-5.3", META, created=123, thinking=True)
    assert entry["name"] == "GLM 5.3 (Thinking)"
    assert "reasoning" in entry["supported_parameters"]


def test_openai_entry_embedding_model():
    entry = openai_model_entry("bge-m3", EMBEDDING_META, created=123)
    assert entry["name"] == "BGE M3"
    assert entry["pricing"] == {"prompt": "0.00000001"}
    assert entry["architecture"] == {
        "modality": "text->embeddings",
        "input_modalities": ["text"],
        "output_modalities": ["embeddings"],
    }
    assert "supported_parameters" not in entry


def test_openai_entry_image_model():
    entry = openai_model_entry("z-image-turbo", {"pricing": {"image": 0.005}}, created=123)
    assert entry["pricing"] == {"request": "0.005"}
    assert entry["architecture"]["output_modalities"] == ["image"]


def test_openai_entry_tts_model():
    meta = {"pricing": {"audio": {"price_per_million_input_characters": 0.7}}, "capabilities": {"audio": {}}}
    entry = openai_model_entry("kokoro-82m", meta, created=123)
    assert entry["pricing"] == {"input_character": "0.0000007"}
    assert entry["architecture"]["output_modalities"] == ["audio"]


def test_openai_entry_unpriced_non_chat_model_has_no_pricing():
    entry = openai_model_entry("bge-m3", {"capabilities": {"embedding": {}}}, created=123)
    assert "pricing" not in entry
    assert "architecture" not in entry


def test_openai_entry_without_aggregate_metadata_stays_bare():
    entry = openai_model_entry("mystery-model", None, created=123)
    assert entry == {"id": "mystery-model", "object": "model", "created": 123, "owned_by": "libertai"}


def test_openai_entry_with_incomplete_pricing_has_no_pricing_key():
    """Aggregate entries without both price keys must not crash or emit partial pricing."""
    entry = openai_model_entry(
        "glm-5.3",
        {
            "capabilities": {"text": {"context_window": 128000}},
            "pricing": {"text": {"price_per_million_input_tokens": 0.15}},
        },
        created=123,
    )
    assert "pricing" not in entry


def test_openai_thinking_variant_id():
    entry = openai_model_entry("glm-5.3", META, created=123, thinking=True)
    assert entry["id"] == "glm-5.3-thinking"


def test_openrouter_entry_schema():
    entry = openrouter_model_entry("glm-5.3", META, created=123)
    assert entry is not None
    assert entry["schema_version"] == "2.4"
    assert entry["id"] == "glm-5.3"
    assert entry["name"] == "GLM 5.3"
    assert entry["hugging_face_id"] == "zai-org/GLM-5.3"

    text_input = entry["input_modalities"][0]
    assert len(entry["input_modalities"]) == 1
    assert text_input["type"] == "text"
    assert text_input["supported_inputs"] == {"max_context_length": {"value": 128000, "unit": "token"}}
    assert text_input["pricing"] == [{"type": "prompt", "unit": "token", "cost_usd": "0.00000015"}]

    (output,) = entry["output_modalities"]
    assert output["type"] == "text"
    assert output["streaming"] is True
    assert output["max_length"] == {"value": 128000, "unit": "token"}
    assert output["pricing"] == [{"type": "completion", "unit": "token", "cost_usd": "0.0000006"}]
    assert "tools" in output["supported_parameters"]
    assert "reasoning" not in output["supported_parameters"]
    assert "temperature" in output["supported_parameters"]
    assert "properties" in output["supported_parameters"]["logit_bias"]


def test_openrouter_entry_maps_first_party_quant_to_catalog_model():
    """OpenRouter matches by hugging_face_id; our quant repos are not in its catalog."""
    meta = {**META, "hf_id": "LibertAIDAI/GLM-5.3-NVFP4"}
    entry = openrouter_model_entry("glm-5.3", meta, created=123)
    assert entry is not None
    assert entry["hugging_face_id"] == "zai-org/GLM-5.3"
    assert entry["quantization"] == "nvfp4"


def test_openrouter_entry_maps_tee_fp8_to_base_model():
    meta = {**META, "hf_id": "Qwen/Qwen3.8-27B-FP8"}
    entry = openrouter_model_entry("qwen3.8-27b-tee", meta, created=123)
    assert entry is not None
    assert entry["hugging_face_id"] == "Qwen/Qwen3.8-27B"
    assert entry["quantization"] == "fp8"


def test_openrouter_entry_omits_unknown_quantization():
    meta = {**META, "hf_id": "Qwen/Qwen3.6-35B-A3B"}
    entry = openrouter_model_entry("qwen3.6-35b-a3b", meta, created=123)
    assert entry is not None
    assert entry["hugging_face_id"] == "Qwen/Qwen3.6-35B-A3B"
    assert "quantization" not in entry


def test_openai_entry_uses_catalog_hugging_face_id():
    meta = {**META, "hf_id": "LibertAIDAI/GLM-5.3-NVFP4"}
    entry = openai_model_entry("glm-5.3", meta, created=123)
    assert entry["hugging_face_id"] == "zai-org/GLM-5.3"
    assert entry["quantization"] == "nvfp4"


def test_openrouter_thinking_variant_declares_reasoning():
    entry = openrouter_model_entry("glm-5.3", META, created=123, thinking=True)
    assert entry is not None
    assert entry["id"] == "glm-5.3-thinking"
    assert entry["name"] == "GLM 5.3 (Thinking)"
    output = entry["output_modalities"][0]
    assert "reasoning" in output["supported_parameters"]


def test_openrouter_entry_skips_non_chat_models():
    assert openrouter_model_entry("bge-m3", EMBEDDING_META, created=123) is None


def test_openrouter_entry_skips_incomplete_pricing():
    entry = openrouter_model_entry(
        "glm-5.3",
        {
            "capabilities": {"text": {"context_window": 128000}},
            "pricing": {"text": {"price_per_million_input_tokens": 0.15}},
        },
        created=123,
    )
    assert entry is None


def test_openrouter_vision_model_lists_image_modality():
    meta = {
        **META,
        "capabilities": {"text": {**META["capabilities"]["text"], "vision": True}},
    }
    entry = openrouter_model_entry("glm-5.3", meta, created=123)
    assert entry is not None
    assert [m["type"] for m in entry["input_modalities"]] == ["text", "image"]
    image_modality = entry["input_modalities"][1]
    assert image_modality["pricing"] == [{"type": "prompt", "unit": "token", "cost_usd": "0.00000015"}]


def test_openrouter_cached_prompt_pricing():
    meta = {
        **META,
        "pricing": {
            "text": {
                "price_per_million_input_tokens": 0.15,
                "price_per_million_output_tokens": 0.6,
                "price_per_million_cached_input_tokens": 0.03,
            }
        },
    }
    entry = openrouter_model_entry("glm-5.3", meta, created=123)
    assert entry is not None
    assert entry["input_modalities"][0]["pricing"] == [
        {"type": "prompt", "unit": "token", "cost_usd": "0.00000015"},
        {"type": "cached_prompt", "unit": "token", "cost_usd": "0.00000003"},
    ]


def test_openrouter_entry_without_context_window_omits_lengths():
    meta = {**META, "capabilities": {"text": {**META["capabilities"]["text"], "context_window": None}}}
    entry = openrouter_model_entry("glm-5.3", meta, created=123)
    assert entry is not None
    assert "supported_inputs" not in entry["input_modalities"][0]
    assert "max_length" not in entry["output_modalities"][0]


# --- Route-level tests ------------------------------------------------------


def _client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


AGGREGATE = {
    "glm-5.3": dict(META),
    "bge-m3": EMBEDDING_META,
}


def test_openai_models_route(monkeypatch):
    saved = config.MODELS
    config.MODELS = {"glm-5.3": ["server1"], "bge-m3": ["server2"]}
    monkeypatch.setattr(aleph_service, "get_model", lambda model: AGGREGATE.get(model), raising=True)
    monkeypatch.setattr(aleph_service, "is_reasoning_model", lambda model: model == "glm-5.3", raising=True)
    try:
        resp = _client().get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()["data"]
        ids = [entry["id"] for entry in data]
        assert ids == ["glm-5.3", "glm-5.3-thinking", "bge-m3"]
        glm = data[0]
        assert glm["pricing"] == {"prompt": "0.00000015", "completion": "0.0000006"}
        bge = data[2]
        assert bge["pricing"] == {"prompt": "0.00000001"}
    finally:
        config.MODELS = saved


def test_openai_models_route_does_not_500_on_partial_aggregate_entry(monkeypatch):
    saved = config.MODELS
    config.MODELS = {"glm-5.3": ["server1"]}
    monkeypatch.setattr(
        aleph_service,
        "get_model",
        lambda model: {"capabilities": {"text": {"context_window": 128000}}, "pricing": {"text": {}}},
        raising=True,
    )
    monkeypatch.setattr(aleph_service, "is_reasoning_model", lambda model: False, raising=True)
    try:
        resp = _client().get("/v1/models")
        assert resp.status_code == 200
        assert "pricing" not in resp.json()["data"][0]
    finally:
        config.MODELS = saved


def test_openrouter_models_route(monkeypatch):
    saved = config.MODELS
    config.MODELS = {"glm-5.3": ["server1"], "bge-m3": ["server2"]}
    monkeypatch.setattr(aleph_service, "models", dict(AGGREGATE), raising=True)
    monkeypatch.setattr(aleph_service, "models_loaded", True, raising=True)
    monkeypatch.setattr(aleph_service, "is_reasoning_model", lambda model: model == "glm-5.3", raising=True)
    try:
        resp = _client().get("/openrouter/models")
        assert resp.status_code == 200
        data = resp.json()["data"]
        ids = [entry["id"] for entry in data]
        assert ids == ["glm-5.3", "glm-5.3-thinking"]
        assert data[0]["schema_version"] == "2.4"
    finally:
        config.MODELS = saved


def test_openrouter_models_route_503s_while_aggregate_is_not_loaded(monkeypatch):
    """Cold start: no Aleph snapshot yet must be a retryable error, not an empty listing."""
    monkeypatch.setattr(aleph_service, "models_loaded", False, raising=True)
    resp = _client().get("/openrouter/models")
    assert resp.status_code == 503
    assert resp.headers["retry-after"] == str(JOB_INTERVAL_SECONDS)


def test_openrouter_models_route_serves_authoritatively_empty_aggregate(monkeypatch):
    """A loaded but empty aggregate is authoritative: 200 with an empty list."""
    saved = config.MODELS
    config.MODELS = {"glm-5.3": ["server1"]}
    monkeypatch.setattr(aleph_service, "models", {}, raising=True)
    monkeypatch.setattr(aleph_service, "models_loaded", True, raising=True)
    try:
        resp = _client().get("/openrouter/models")
        assert resp.status_code == 200
        assert resp.json() == {"data": []}
    finally:
        config.MODELS = saved


def test_libertai_models_route(monkeypatch):
    saved = config.MODELS
    config.MODELS = {"glm-5.3": ["server1"]}
    monkeypatch.setattr(aleph_service, "is_reasoning_model", lambda model: model == "glm-5.3", raising=True)
    try:
        resp = _client().get("/libertai/models")
        assert resp.status_code == 200
        assert resp.json() == {
            "glm-5.3": {"servers": ["server1"]},
            "glm-5.3-thinking": {"servers": ["server1"]},
        }
    finally:
        config.MODELS = saved
