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
    For models that don't support encoding (cross-encoders, token-classifiers),
    returns tokenization only if return_tokens=True.
    """
    # Load model (cached after first call)
    model = load_model(request.model_name)
    model_info = get_model_info(request.model_name)
    model_type = model_info["type"]

    # Get tokenizer for different model types
    if hasattr(model, 'tokenizer'):
        tokenizer = model.tokenizer
    elif hasattr(model, 'model') and hasattr(model.model, 'config'):
        # For pipelines (token-classifiers)
        tokenizer = model.tokenizer
    else:
        raise ValueError(f"Cannot access tokenizer for model type: {model_type}")

    # Check if model supports encoding
    can_encode = model_type == "bi-encoder"

    if can_encode:
        # Time the encoding
        start = time.perf_counter()

        # Get both pooled embedding and per-token embeddings
        embedding = model.encode(request.text, convert_to_numpy=True)

        # Get per-token embeddings by running inference manually
        import torch
        features = model.tokenize([request.text])

        # Move to model's device
        features = {k: v.to(model.device) for k, v in features.items()}

        with torch.no_grad():
            output = model.forward(features)
            # Extract token embeddings from the last hidden layer
            # Shape: (batch_size, seq_len, hidden_dim) -> (seq_len, hidden_dim)
            token_embeddings_tensor = output['token_embeddings'][0]
            token_embeddings = token_embeddings_tensor.cpu().numpy()

        inference_time_ms = (time.perf_counter() - start) * 1000

        # Calculate embedding norm
        embedding_norm = float(np.linalg.norm(embedding))
    else:
        # For non-encoding models, only provide tokenization
        if not request.return_tokens:
            raise ValueError(f"Model {request.model_name} (type: {model_type}) does not support encoding. Use for tokenization only or choose a bi-encoder model.")

        # Time just the tokenization
        start = time.perf_counter()
        # Dummy tokenization to measure time
        _ = tokenizer.encode_plus(request.text, add_special_tokens=True, return_tensors=None)
        inference_time_ms = (time.perf_counter() - start) * 1000

        embedding = None
        embedding_norm = None

    # Get tokenization details if requested
    tokens = None
    token_ids = None
    if request.return_tokens:
        encoded = tokenizer.encode_plus(
            request.text,
            add_special_tokens=True,
            return_tensors=None
        )
        tokens = tokenizer.convert_ids_to_tokens(encoded['input_ids'])
        token_ids = encoded['input_ids']

    # Build response
    if can_encode:
        result = {
            "embedding": embedding.tolist(),
            "embedding_dim": len(embedding),
            "norm": embedding_norm,
            "token_embeddings": token_embeddings.tolist(),  # (seq_len, hidden_dim)
            "num_tokens": len(token_embeddings)
        }
    else:
        # For tokenization-only
        result = {
            "embedding": None,
            "embedding_dim": None,
            "norm": None,
            "tokenization_only": True
        }

    intermediate = IntermediateRepresentation(
        tokens=tokens,
        token_ids=token_ids,
        embeddings=embedding.tolist() if can_encode else None,
        embedding_dim=len(embedding) if can_encode else None,
        pooling_strategy="mean" if can_encode else None
    )

    metadata = Metadata(
        model_name=request.model_name,
        model_params=model_info["params"],
        inference_time_ms=inference_time_ms,
        sequence_length=len(tokens) if tokens else None,
        tokenizer_type=model_info.get("tokenizer_type")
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
