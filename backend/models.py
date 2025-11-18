"""
Model registry and lazy loading system.
Models are loaded on first use and cached in memory.
"""
from typing import Dict, Any, Optional
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
import torch
import time

from schemas import ModelInfo


# ============================================================================
# Model Registry - Central source of truth
# ============================================================================

MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "all-MiniLM-L6-v2": {
        "type": "bi-encoder",
        "capabilities": ["encode"],
        "params": "22M",
        "max_seq_length": 256,
        "embedding_dim": 384,
        "tokenizer_type": "WordPiece",
        "description": "Fast sentence encoder, ideal for semantic search and similarity",
        "loader": lambda: SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    },
    "cross-encoder/nli-deberta-v3-base": {
        "type": "cross-encoder",
        "capabilities": ["compare", "classify"],
        "params": "86M",
        "max_seq_length": 512,
        "embedding_dim": None,
        "tokenizer_type": "SentencePiece",
        "output_type": "nli",  # Returns [contradiction, neutral, entailment]
        "description": "NLI cross-encoder for logical reasoning (entailment, contradiction, neutral)",
        "loader": lambda: CrossEncoder('cross-encoder/nli-deberta-v3-base')
    },
    "cross-encoder/stsb-roberta-base": {
        "type": "cross-encoder",
        "capabilities": ["compare"],
        "params": "125M",
        "max_seq_length": 512,
        "embedding_dim": None,
        "tokenizer_type": "BPE",
        "output_type": "similarity",  # Returns single similarity score
        "description": "Semantic similarity cross-encoder trained on STS benchmark (0-5 scale)",
        "loader": lambda: CrossEncoder('cross-encoder/stsb-roberta-base')
    },
    "dslim/bert-base-NER": {
        "type": "token-classifier",
        "capabilities": ["extract"],
        "params": "110M",
        "max_seq_length": 512,
        "embedding_dim": 768,
        "tokenizer_type": "WordPiece",
        "description": "BERT fine-tuned for Named Entity Recognition (BIO tagging)",
        "loader": lambda: pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="none")
    },
    "ModernBERT-base": {
        "type": "bi-encoder",
        "capabilities": ["encode"],
        "params": "149M",
        "max_seq_length": 8192,
        "embedding_dim": 768,
        "tokenizer_type": "WordPiece",
        "description": "Modern encoder with 8K context, Flash Attention, RoPE (Dec 2024)",
        "loader": lambda: SentenceTransformer('answerdotai/ModernBERT-base')
    }
}


# ============================================================================
# Global Model Cache
# ============================================================================

_model_cache: Dict[str, Any] = {}
_load_times: Dict[str, float] = {}


def list_available_models() -> list[ModelInfo]:
    """Return information about all available models"""
    models = []
    for name, info in MODEL_REGISTRY.items():
        models.append(ModelInfo(
            name=name,
            type=info["type"],
            capabilities=info["capabilities"],
            params=info["params"],
            max_seq_length=info["max_seq_length"],
            embedding_dim=info["embedding_dim"],
            tokenizer_type=info["tokenizer_type"],
            description=info["description"]
        ))
    return models


def load_model(model_name: str) -> Any:
    """
    Load a model by name. Uses lazy loading with caching.
    Returns the loaded model object.
    """
    if model_name not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model: {model_name}. Available: {available}")

    # Return cached model if already loaded
    if model_name in _model_cache:
        return _model_cache[model_name]

    # Load model and track time
    print(f"Loading model: {model_name}...")
    start = time.time()

    loader_fn = MODEL_REGISTRY[model_name]["loader"]
    model = loader_fn()

    load_time = time.time() - start
    _load_times[model_name] = load_time
    _model_cache[model_name] = model

    print(f"✓ Loaded {model_name} in {load_time:.2f}s")
    return model


def get_model_info(model_name: str) -> Dict[str, Any]:
    """Get registry information for a model"""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}")

    info = MODEL_REGISTRY[model_name].copy()
    # Remove the loader function from returned info
    info.pop("loader", None)

    # Add load time if available
    if model_name in _load_times:
        info["load_time_s"] = _load_times[model_name]

    # Add loaded status
    info["loaded"] = model_name in _model_cache

    return info


def unload_model(model_name: str) -> bool:
    """
    Remove a model from cache to free memory.
    Returns True if model was unloaded, False if not loaded.
    """
    if model_name in _model_cache:
        del _model_cache[model_name]
        # Try to free GPU memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"✓ Unloaded {model_name}")
        return True
    return False


def get_loaded_models() -> list[str]:
    """Return list of currently loaded model names"""
    return list(_model_cache.keys())
