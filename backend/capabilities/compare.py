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
    output_type = model_info.get("output_type", "nli")  # Default to NLI for backwards compat

    # Time the comparison
    start = time.perf_counter()
    # CrossEncoder.predict expects list of pairs: [(text_a, text_b)]
    import numpy as np
    scores = model.predict([(request.text_a, request.text_b)])
    inference_time_ms = (time.perf_counter() - start) * 1000

    if output_type == "similarity":
        # Similarity models return a normalized score in [0, 1] range
        # We convert to the 0-5 STS benchmark scale for interpretability
        normalized_score = float(np.asarray(scores).flatten()[0])
        normalized_score = max(0.0, min(1.0, normalized_score))  # Clamp to [0, 1]

        # Convert to 0-5 STS scale
        similarity_score = normalized_score * 5.0

        # Determine label based on STS score
        if similarity_score >= 4.0:
            label = "highly similar"
        elif similarity_score >= 3.0:
            label = "moderately similar"
        elif similarity_score >= 2.0:
            label = "somewhat similar"
        else:
            label = "dissimilar"

        result = {
            "output_type": "similarity",
            "similarity_score": similarity_score,
            "normalized_score": normalized_score,
            "label": label,
            "text_a_length": len(request.text_a),
            "text_b_length": len(request.text_b)
        }
    else:
        # NLI models return 3 logits: [contradiction, neutral, entailment]
        logits = np.asarray(scores).flatten()

        # Apply softmax to convert logits to probabilities
        exp_logits = np.exp(logits - np.max(logits))  # Subtract max for numerical stability
        probabilities = exp_logits / exp_logits.sum()

        # Extract individual probabilities
        contradiction_prob = float(probabilities[0])
        neutral_prob = float(probabilities[1])
        entailment_prob = float(probabilities[2])

        # Determine the predicted label (highest probability)
        predicted_idx = int(np.argmax(probabilities))
        label_names = ["contradiction", "neutral", "entailment"]
        predicted_label = label_names[predicted_idx]
        predicted_score = float(probabilities[predicted_idx])

        result = {
            "output_type": "nli",
            "contradiction": contradiction_prob,
            "neutral": neutral_prob,
            "entailment": entailment_prob,
            "predicted_label": predicted_label,
            "predicted_score": predicted_score,
            "text_a_length": len(request.text_a),
            "text_b_length": len(request.text_b)
        }

    # Get tokenization details
    tokenizer = model.tokenizer
    # Cross-encoder concatenates: [CLS] text_a [SEP] text_b [SEP]
    encoded = tokenizer.encode_plus(
        request.text_a,
        request.text_b,
        add_special_tokens=True,
        return_tensors=None
    )
    tokens = tokenizer.convert_ids_to_tokens(encoded['input_ids'])
    token_ids = encoded['input_ids']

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
