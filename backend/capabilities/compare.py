"""
Compare capability: Pairwise text comparison using cross-encoders.
"""
import time
from typing import Dict, Any

from models import load_model, get_model_info
from schemas import CompareRequest, CompareResponse, IntermediateRepresentation, Metadata


def compare_texts(request: CompareRequest) -> CompareResponse:
    """
    Compare two texts using a cross-encoder.

    Cross-encoders process both texts jointly for maximum accuracy.
    Returns similarity score in [0, 1] range.
    """
    # Load model (cached after first call)
    model = load_model(request.model_name)
    model_info = get_model_info(request.model_name)

    # Time the comparison
    start = time.perf_counter()
    # CrossEncoder.predict expects list of pairs: [(text_a, text_b)]
    import numpy as np
    scores = model.predict([(request.text_a, request.text_b)])
    inference_time_ms = (time.perf_counter() - start) * 1000

    # Convert to Python float (handle numpy array/scalar properly)
    score = float(np.asarray(scores).flatten()[0])

    # Convert score to [0, 1] range
    # NLI models typically output raw logits, but CrossEncoder normalizes them
    # For safety, we'll apply sigmoid if score is outside [0, 1]
    if score < 0 or score > 1:
        score = float(1 / (1 + np.exp(-score)))  # sigmoid

    # Determine label based on threshold
    if score >= 0.7:
        label = "high similarity"
    elif score >= 0.4:
        label = "moderate similarity"
    else:
        label = "low similarity"

    # Get tokenization details
    tokenizer = model.tokenizer
    # Cross-encoder concatenates: [CLS] text_a [SEP] text_b [SEP]
    combined_text = f"{request.text_a} {request.text_b}"
    encoded = tokenizer.encode_plus(
        request.text_a,
        request.text_b,
        add_special_tokens=True,
        return_tensors=None
    )
    tokens = tokenizer.convert_ids_to_tokens(encoded['input_ids'])
    token_ids = encoded['input_ids']

    # Build response
    result = {
        "similarity_score": float(score),
        "label": label,
        "text_a_length": len(request.text_a),
        "text_b_length": len(request.text_b)
    }

    intermediate = IntermediateRepresentation(
        tokens=tokens,
        token_ids=token_ids,
        pooling_strategy="cls_classification"  # Cross-encoder uses [CLS] for classification
    )

    metadata = Metadata(
        model_name=request.model_name,
        model_params=model_info["params"],
        inference_time_ms=inference_time_ms,
        sequence_length=len(tokens),
        tokenizer_type=model_info.get("tokenizer_type")
    )

    return CompareResponse(
        result=result,
        intermediate=intermediate,
        metadata=metadata
    )


def compare_batch(pairs: list[tuple[str, str]], model_name: str) -> Dict[str, Any]:
    """
    Compare multiple text pairs in batch.
    Returns summary statistics.
    """
    model = load_model(model_name)
    model_info = get_model_info(model_name)

    start = time.perf_counter()
    scores = model.predict(pairs)
    total_time_ms = (time.perf_counter() - start) * 1000

    avg_time_ms = total_time_ms / len(pairs)
    throughput = (len(pairs) / total_time_ms) * 1000  # pairs per second

    return {
        "total_time_ms": total_time_ms,
        "avg_time_ms": avg_time_ms,
        "throughput_per_sec": throughput,
        "num_pairs": len(pairs),
        "avg_score": float(scores.mean()),
        "model_params": model_info["params"]
    }
