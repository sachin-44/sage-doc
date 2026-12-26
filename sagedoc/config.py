"""Load a YAML config into typed settings (pydantic validates it)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field


class IngestConfig(BaseModel):
    dpi: int = 144
    ocr: Literal["pdf_text", "auto", "tesseract", "none"] = "pdf_text"  # auto = OCR only pages without text
    cache_dir: str = "data/cache"


class RetrievalConfig(BaseModel):
    use_bm25: bool = True
    use_dense: bool = False  # bge-m3 via sentence-transformers
    dense_model: str = "BAAI/bge-m3"
    dense_device: str | None = None  # e.g. "cuda:1" to keep the embedder off the reader's GPU
    use_visual: bool = False  # ColQwen2 via colpali-engine
    visual_model: str = "vidore/colqwen2-v1.0"
    rrf_k: int = 60
    top_k: int = 4
    more_k: int = 2  # pages added per retrieve_more step


class ModelConfig(BaseModel):
    backend: Literal["mock", "openai", "gemini", "gemma", "local_qwen"] = "mock"
    model: str = "mock"
    api_base: Optional[str] = None  # falls back to $SAGE_API_BASE
    temperature: float = 0.0
    max_tokens: int = 512
    max_image_side: int = 1280
    score_mode: Literal["json", "pyes"] = "json"  # verifier only; pyes = P(Yes) from logprobs
    # local_qwen only: GPU placement. Two models + an embedder share 2 x 16 GB T4s, so placement is explicit.
    four_bit: bool = False  # NF4 weights (same base precision as the QLoRA verifier)
    device_map: str | dict = "auto"  # e.g. {"": 1} = whole model on GPU 1
    attn_implementation: str = "sdpa"
    max_memory: dict | None = None  # e.g. {0: "8GiB", 1: "8GiB"} caps weights per GPU, leaving room for activations


class AgentConfig(BaseModel):
    budget: int = 3  # max look-again steps
    # Fixed, label-free policy. Order matters and must NOT be tuned on test labels.
    policy: list[Literal["zoom", "switch_modality", "retrieve_more"]] = Field(
        default_factory=lambda: ["zoom", "switch_modality", "retrieve_more"]
    )
    # Internal "good enough, stop looking" level. It is a fixed constant, never the calibrated
    # lambda, so the final score does not depend on lambda and conformal risk control stays valid.
    stop_score: float = 0.9
    # Which questions get extra looks. "low_score": refusals and drafts under stop_score (all benchmark runs).
    # "refusal": only drafts that refuse. On 1,287 unseen questions it kept the accuracy with 41% of the looks (test R1).
    look_when: Literal["low_score", "refusal"] = "low_score"
    # two_look only: ask again with the same pages and approve an answer only if the second draft agrees (docs/PROTOCOL_3.md)
    confirm: bool = False
    zoom_scale: float = 2.0
    start_modality: Literal["image", "text"] = "image"  # how retrieved pages are first shown to the reader
    # Final scoring pass for black-box APIs without logprobs (0 = off, use the plain verifier score).
    # S = w * mean(verifier support over m samples) + (1-w) * share of k reader samples that agree.
    final_reader_samples: int = 0
    final_verifier_samples: int = 0
    final_temperature: float = 1.0
    final_weight: float = 0.5


class GuardConfig(BaseModel):
    heuristic_filter: bool = True
    verifier_flag: bool = True
    spotlight: bool = True  # wrap evidence as quoted data with random delimiters
    # when the verifier flags a page: True = locate the injected strip, paint it over and keep the rest of
    # the page; False = drop the whole page (v1 behaviour, high false-block cost)
    sanitize: bool = False


class CalibrationConfig(BaseModel):
    method: Literal["crc", "ltt"] = "crc"
    alpha: float = 0.10
    delta: float = 0.10  # only for ltt: guarantee holds with prob >= 1 - delta
    grid_size: int = 1001


class Config(BaseModel):
    seed: int = 0
    # "loop" = reader + verifier with look-again tools; "two_look" = one hosted model that states its own chance of being right
    pipeline: Literal["loop", "two_look"] = "loop"
    ingest: IngestConfig = IngestConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    reader: ModelConfig = ModelConfig()
    verifier: ModelConfig = ModelConfig()
    agent: AgentConfig = AgentConfig()
    guard: GuardConfig = GuardConfig()
    calibration: CalibrationConfig = CalibrationConfig()


def load_config(path: str | Path | None = None, **overrides) -> Config:
    data: dict = {}
    if path is not None:
        data = yaml.safe_load(Path(path).read_text()) or {}
    for dotted, value in overrides.items():
        cur = data
        keys = dotted.split(".")
        for k in keys[:-1]:
            cur = cur.setdefault(k, {})
        cur[keys[-1]] = value
    return Config.model_validate(data)
