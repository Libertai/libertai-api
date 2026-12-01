import time
from decimal import Decimal

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from src.aleph import aleph_service
from src.config import config
from src.constants import JOB_INTERVAL_SECONDS

router = APIRouter(tags=["Models"])

# Stable across requests so OpenRouter's crawler sees one timestamp per deploy
# instead of a new one on every fetch.
_DEPLOY_TIMESTAMP = int(time.time())

# Sampling parameters our vLLM backends accept, as OpenRouter capability
# descriptors (schema_version 2.4).
SUPPORTED_SAMPLING_PARAMETERS = {
    "temperature": {"type": "range", "min": 0, "max": 2},
    "top_p": {"type": "range", "min": 0, "max": 1},
    "top_k": {"type": "integer", "min": 0, "max": 500},
    "min_p": {"type": "range", "min": 0, "max": 1},
    "frequency_penalty": {"type": "range", "min": -2, "max": 2},
    "presence_penalty": {"type": "range", "min": -2, "max": 2},
    "repetition_penalty": {"type": "range", "min": 0.01, "max": 2},
    "stop": {"type": "array", "max_items": 4},
    "seed": {"type": "integer", "min": 0, "max": 2147483647},
    "logit_bias": {"type": "object", "properties": {}},
}


def _per_token_price(price_per_million_tokens: float) -> str:
    """USD per token as a decimal string (OpenRouter pricing format), e.g. 0.15 -> '0.00000015'."""
    return format(Decimal(str(price_per_million_tokens)) / Decimal(1_000_000), "f")


# OpenRouter attaches an entry to its catalog model by hugging_face_id. The
# aggregate points at LibertAI's first-party quantization repos for the models
# we quantize ourselves, which do not exist in OpenRouter's catalog, so publish
# the upstream model id plus the precision we actually serve.
OPENROUTER_MODEL_METADATA = {
    "glm-5.3": {"hugging_face_id": "zai-org/GLM-5.3", "quantization": "nvfp4"},
    "glm-5.3-flash": {"hugging_face_id": "zai-org/GLM-5.3-Flash", "quantization": "nvfp4"},
    "qwen3.8-27b-tee": {"hugging_face_id": "Qwen/Qwen3.8-27B", "quantization": "fp8"},
}


def _model_metadata(model_name: str, meta: dict) -> tuple[str | None, str | None]:
    """(hugging_face_id, quantization) to publish for a model, if known."""
    override = OPENROUTER_MODEL_METADATA.get(model_name.lower(), {})
    return override.get("hugging_face_id") or meta.get("hf_id"), override.get("quantization")


def _text_metadata(meta: dict) -> tuple[dict, dict | None]:
    capabilities = meta.get("capabilities", {}).get("text", {})
    pricing = meta.get("pricing", {}).get("text")
    return capabilities, pricing


def _text_prices(pricing: dict | None) -> tuple[str | None, str | None]:
    """(prompt, completion) per-token prices from the aggregate entry, if fully priced."""
    if not pricing:
        return None, None
    input_price = pricing.get("price_per_million_input_tokens")
    output_price = pricing.get("price_per_million_output_tokens")
    if input_price is None or output_price is None:
        return None, None
    return _per_token_price(input_price), _per_token_price(output_price)


def _non_text_metadata(meta: dict) -> tuple[dict, dict] | None:
    """(pricing, architecture) for embedding, image and TTS models, if priced.

    Embeddings use OpenRouter's per-token `prompt`. OpenRouter has no key for a price per
    generated image or per input character, so those use `request` (per image) and
    `input_character`.
    """
    pricing = meta.get("pricing", {})
    embedding = pricing.get("embedding") or {}
    if embedding.get("price_per_million_input_tokens") is not None:
        return {"prompt": _per_token_price(embedding["price_per_million_input_tokens"])}, {
            "modality": "text->embeddings",
            "input_modalities": ["text"],
            "output_modalities": ["embeddings"],
        }
    image = pricing.get("image")
    if isinstance(image, (int, float)) and not isinstance(image, bool):
        return {"request": format(Decimal(str(image)), "f")}, {
            "modality": "text->image",
            "input_modalities": ["text"],
            "output_modalities": ["image"],
        }
    audio = pricing.get("audio") or {}
    if audio.get("price_per_million_input_characters") is not None:
        return {"input_character": _per_token_price(audio["price_per_million_input_characters"])}, {
            "modality": "text->audio",
            "input_modalities": ["text"],
            "output_modalities": ["audio"],
        }
    return None


def openai_model_entry(model_name: str, meta: dict | None, created: int, thinking: bool = False) -> dict:
    entry = {
        "id": f"{model_name}-thinking" if thinking else model_name,
        "object": "model",
        "created": created,
        "owned_by": "libertai",
    }
    if meta is None:
        return entry

    # Extra fields follow OpenRouter's public /api/v1/models schema.
    capabilities, pricing = _text_metadata(meta)
    if meta.get("name"):
        entry["name"] = f"{meta['name']} (Thinking)" if thinking else meta["name"]
    context_window = capabilities.get("context_window")
    if context_window:
        entry["context_length"] = context_window
    hf_id, quantization = _model_metadata(model_name, meta)
    if hf_id:
        entry["hugging_face_id"] = hf_id
    if quantization:
        entry["quantization"] = quantization
    if capabilities:
        input_modalities = ["text", "image"] if capabilities.get("vision") else ["text"]
        entry["architecture"] = {
            "modality": f"{'+'.join(input_modalities)}->text",
            "input_modalities": input_modalities,
            "output_modalities": ["text"],
        }
        supported_parameters = ["max_tokens", *SUPPORTED_SAMPLING_PARAMETERS]
        if capabilities.get("function_calling"):
            supported_parameters += ["tools", "tool_choice"]
        if thinking:
            supported_parameters.append("reasoning")
        entry["supported_parameters"] = supported_parameters
    prompt_price, completion_price = _text_prices(pricing)
    if prompt_price is not None:
        prices = {"prompt": prompt_price, "completion": completion_price}
        cached_input_price = pricing.get("price_per_million_cached_input_tokens") if pricing else None
        if cached_input_price is not None:
            prices["input_cache_read"] = _per_token_price(cached_input_price)
        entry["pricing"] = prices
    elif not capabilities and (non_text := _non_text_metadata(meta)) is not None:
        entry["pricing"], entry["architecture"] = non_text
    return entry


def openrouter_model_entry(model_name: str, meta: dict, created: int, thinking: bool = False) -> dict | None:
    """One model in the schema OpenRouter's provider listing endpoint requires.

    https://openrouter.ai/docs/guides/community/for-providers (schema_version 2.4).
    Returns None for models without complete text chat pricing (embeddings, TTS, image, search).
    """
    capabilities, pricing = _text_metadata(meta)
    prompt_price, completion_price = _text_prices(pricing)
    if not capabilities or prompt_price is None:
        return None

    context_window = capabilities.get("context_window")

    supported_parameters = dict(SUPPORTED_SAMPLING_PARAMETERS)
    if context_window:
        supported_parameters["max_tokens"] = {"type": "integer", "min": 1, "max": context_window, "unit": "token"}
    if capabilities.get("function_calling"):
        supported_parameters["tools"] = {"type": "boolean"}
    if thinking:
        supported_parameters["reasoning"] = {"type": "boolean"}

    text_input_modality: dict = {"type": "text"}
    if context_window:
        text_input_modality["supported_inputs"] = {"max_context_length": {"value": context_window, "unit": "token"}}
    text_input_modality["pricing"] = [{"type": "prompt", "unit": "token", "cost_usd": prompt_price}]
    cached_input_price = pricing.get("price_per_million_cached_input_tokens") if pricing else None
    if cached_input_price is not None:
        text_input_modality["pricing"].append(
            {"type": "cached_prompt", "unit": "token", "cost_usd": _per_token_price(cached_input_price)}
        )

    input_modalities = [text_input_modality]
    if capabilities.get("vision"):
        # Image input is tokenized and billed as prompt tokens.
        input_modalities.append(
            {"type": "image", "pricing": [{"type": "prompt", "unit": "token", "cost_usd": prompt_price}]}
        )

    output_modality: dict = {
        "type": "text",
        "streaming": True,
        "supported_parameters": supported_parameters,
        "pricing": [{"type": "completion", "unit": "token", "cost_usd": completion_price}],
    }
    if context_window:
        output_modality["max_length"] = {"value": context_window, "unit": "token"}

    name = meta.get("name") or model_name
    entry: dict = {
        "schema_version": "2.4",
        "id": f"{model_name}-thinking" if thinking else model_name,
        "name": f"{name} (Thinking)" if thinking else name,
        "created": created,
        "input_modalities": input_modalities,
        "output_modalities": [output_modality],
    }
    hf_id, quantization = _model_metadata(model_name, meta)
    if hf_id:
        entry["hugging_face_id"] = hf_id
    if quantization:
        entry["quantization"] = quantization
    return entry


@router.get("/libertai/models")
async def models_list():
    # Get all configured servers
    data = {}
    for model_name, servers in config.MODELS.items():
        data[model_name] = {"servers": servers}
        if aleph_service.is_reasoning_model(model_name):
            data[f"{model_name}-thinking"] = {"servers": servers}

    return JSONResponse(content=data)


@router.get("/v1/models")
async def openai_models_list():
    """
    Returns a list of available models in OpenAI API format, enriched with
    context length, Hugging Face id and USD-per-token pricing when the model
    is priced in the Aleph LTAI_PRICING aggregate.
    """
    models_data = []
    for model_name in config.MODELS:
        meta = aleph_service.get_model(model_name)
        models_data.append(openai_model_entry(model_name, meta, _DEPLOY_TIMESTAMP))
        if aleph_service.is_reasoning_model(model_name):
            models_data.append(openai_model_entry(model_name, meta, _DEPLOY_TIMESTAMP, thinking=True))

    return JSONResponse(content={"object": "list", "data": models_data})


@router.get("/openrouter/models")
async def openrouter_models_list():
    """
    Models listing in the schema OpenRouter requires from providers
    (https://openrouter.ai/docs/guides/community/for-providers).
    Only chat models priced in the Aleph aggregate are listed.
    """
    if not aleph_service.models_loaded:
        # OpenRouter treats an empty list as authoritative. During cold start the
        # Aleph snapshot is not loaded yet, so fail with a retryable error instead
        # of letting a crawler cache an empty listing.
        raise HTTPException(
            status_code=503,
            detail="Model metadata is still loading",
            headers={"Retry-After": str(JOB_INTERVAL_SECONDS)},
        )

    models_data = []
    for model_name in config.MODELS:
        meta = aleph_service.get_model(model_name)
        if meta is None:
            continue
        entry = openrouter_model_entry(model_name, meta, _DEPLOY_TIMESTAMP)
        if entry is None:
            continue
        models_data.append(entry)
        if aleph_service.is_reasoning_model(model_name):
            models_data.append(openrouter_model_entry(model_name, meta, _DEPLOY_TIMESTAMP, thinking=True))

    return JSONResponse(content={"data": models_data})
