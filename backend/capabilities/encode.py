"""
Encode capability: Convert text to dense vector embeddings using bi-encoders.
"""
import time
import numpy as np
from typing import Dict, Any

from models import load_model, get_model_info
from schemas import EncodeRequest, EncodeResponse, IntermediateRepresentation, Metadata


def encode_text(request: EncodeRequest) -> EncodeResponse:
    """
    Encode text into a dense vector embedding.

    Returns embedding vector, tokenization details, and metadata.
    """
    # Load model (cached after first call)
    model = load_model(request.model_name)
    model_info = get_model_info(request.model_name)

    # Time the encoding
    start = time.perf_counter()
    embedding = model.encode(request.text, convert_to_numpy=True)
    inference_time_ms = (time.perf_counter() - start) * 1000

    # Calculate embedding norm
    embedding_norm = float(np.linalg.norm(embedding))

    # Get tokenization details if requested
    tokens = None
    token_ids = None
    if request.return_tokens:
        tokenizer = model.tokenizer
        encoded = tokenizer.encode_plus(
            request.text,
            add_special_tokens=True,
            return_tensors=None
        )
        tokens = tokenizer.convert_ids_to_tokens(encoded['input_ids'])
        token_ids = encoded['input_ids']

    # Build response
    result = {
        "embedding": embedding.tolist(),
        "embedding_dim": len(embedding),
        "norm": embedding_norm
    }

    intermediate = IntermediateRepresentation(
        tokens=tokens,
        token_ids=token_ids,
        embeddings=embedding.tolist(),
        embedding_dim=len(embedding),
        pooling_strategy="mean"  # sentence-transformers uses mean pooling by default
    )

    metadata = Metadata(
        model_name=request.model_name,
        model_params=model_info["params"],
        inference_time_ms=inference_time_ms,
        sequence_length=len(tokens) if tokens else None
    )

    return EncodeResponse(
        result=result,
        intermediate=intermediate,
        metadata=metadata
    )


def encode_batch(texts: list[str], model_name: str) -> Dict[str, Any]:
    """
    Encode multiple texts in batch for performance comparison.
    Returns summary statistics rather than full embeddings.
    """
    model = load_model(model_name)
    model_info = get_model_info(model_name)

    start = time.perf_counter()
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    total_time_ms = (time.perf_counter() - start) * 1000

    avg_time_ms = total_time_ms / len(texts)
    throughput = (len(texts) / total_time_ms) * 1000  # texts per second

    return {
        "total_time_ms": total_time_ms,
        "avg_time_ms": avg_time_ms,
        "throughput_per_sec": throughput,
        "num_texts": len(texts),
        "embedding_dim": embeddings.shape[1],
        "model_params": model_info["params"]
    }
