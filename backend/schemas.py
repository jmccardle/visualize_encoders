"""
Pydantic schemas for API requests and responses.
All responses follow the pattern: {result, intermediate, metadata}
"""
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


# ============================================================================
# Common Response Structure
# ============================================================================

class Metadata(BaseModel):
    """Metadata about model execution"""
    model_name: str
    model_params: str  # e.g., "22M", "149M"
    inference_time_ms: float
    sequence_length: Optional[int] = None
    batch_size: Optional[int] = None
    tokenizer_type: Optional[str] = None  # "WordPiece", "BPE", "SentencePiece"


class IntermediateRepresentation(BaseModel):
    """Intermediate representations for educational transparency"""
    tokens: Optional[List[str]] = None
    token_ids: Optional[List[int]] = None
    embeddings: Optional[List[float]] = None  # Flattened for JSON
    embedding_dim: Optional[int] = None
    pooling_strategy: Optional[str] = None  # "cls", "mean", "max"
    attention_weights: Optional[List[List[float]]] = None


# ============================================================================
# Encode (Bi-encoder)
# ============================================================================

class EncodeRequest(BaseModel):
    text: str
    model_name: str = "all-MiniLM-L6-v2"
    return_tokens: bool = True


class EncodeResponse(BaseModel):
    result: Dict[str, Any]  # {"embedding": [...], "norm": float}
    intermediate: IntermediateRepresentation
    metadata: Metadata


# ============================================================================
# Compare (Cross-encoder)
# ============================================================================

class CompareRequest(BaseModel):
    text_a: str
    text_b: str
    model_name: str = "cross-encoder/nli-deberta-v3-base"


class CompareResponse(BaseModel):
    result: Dict[str, Any]  # {"similarity_score": float, "label": str}
    intermediate: IntermediateRepresentation
    metadata: Metadata


# ============================================================================
# Classify (Zero-shot via NLI)
# ============================================================================

class ClassifyRequest(BaseModel):
    text: str
    labels: List[str]
    model_name: str = "cross-encoder/nli-deberta-v3-base"
    hypothesis_template: str = "This text is about {}."


class ClassifyResponse(BaseModel):
    result: Dict[str, Any]  # {"predictions": [{label, score}], "top_label": str}
    intermediate: IntermediateRepresentation
    metadata: Metadata


# ============================================================================
# Extract (Token classification)
# ============================================================================

class ExtractRequest(BaseModel):
    text: str
    model_name: str = "dslim/bert-base-NER"
    tagging_scheme: str = "BIO"  # "BIO", "binary", "BIOES", "nested" (extensible)
    return_spans: bool = True


class EntitySpan(BaseModel):
    """Represents a labeled span in the text"""
    text: str
    label: str
    start: int
    end: int
    confidence: Optional[float] = None


class TokenLabel(BaseModel):
    """Represents a single token's label"""
    token: str
    label: str
    position: int
    confidence: Optional[float] = None


class ExtractResponse(BaseModel):
    result: Dict[str, Any]  # {"entities": [EntitySpan], "tokens": [TokenLabel]}
    intermediate: IntermediateRepresentation
    metadata: Metadata


# ============================================================================
# Batch Processing
# ============================================================================

class BatchRequest(BaseModel):
    """For CSV uploads - simplified response focused on metrics"""
    texts: List[str]
    capability: str  # "encode", "compare", "classify", "extract"
    model_name: str
    # Additional params per capability
    params: Optional[Dict[str, Any]] = None


class BatchResponse(BaseModel):
    result: Dict[str, Any]  # {"total_time_ms": float, "avg_time_ms": float, "throughput": float}
    samples: List[Dict[str, Any]]  # Individual results (simplified)
    metadata: Metadata


# ============================================================================
# Model Registry
# ============================================================================

class ModelInfo(BaseModel):
    """Information about an available model"""
    name: str
    type: str  # "bi-encoder", "cross-encoder", "token-classifier"
    capabilities: List[str]  # ["encode", "search"] etc.
    params: str  # "22M", "149M"
    max_seq_length: int
    embedding_dim: Optional[int] = None
    tokenizer_type: str  # "WordPiece", "BPE", "SentencePiece"
    description: str


class ModelListResponse(BaseModel):
    models: List[ModelInfo]
