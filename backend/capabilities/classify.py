"""
Classify capability: Zero-shot classification using NLI cross-encoder.

Transforms classification into entailment:
- Premise: text to classify
- Hypothesis: "This text is about {label}."
"""
import time
from typing import Dict, Any, List

from models import load_model, get_model_info
from schemas import ClassifyRequest, ClassifyResponse, IntermediateRepresentation, Metadata


def classify_text(request: ClassifyRequest) -> ClassifyResponse:
    """
    Classify text into one of the provided labels using zero-shot NLI.

    The cross-encoder evaluates entailment between the text and each label hypothesis.
    No task-specific training required - works with arbitrary labels!
    """
    # Load model (cached after first call)
    model = load_model(request.model_name)
    model_info = get_model_info(request.model_name)

    # Create hypothesis for each label
    hypotheses = [request.hypothesis_template.format(label) for label in request.labels]

    # Create text-hypothesis pairs
    pairs = [(request.text, hypothesis) for hypothesis in hypotheses]

    # Time the classification
    start = time.perf_counter()
    scores = model.predict(pairs)
    inference_time_ms = (time.perf_counter() - start) * 1000

    # Normalize scores to probabilities (softmax)
    import numpy as np
    # Apply softmax to convert scores to probabilities
    scores_array = np.asarray(scores)

    # NLI models return 3 logits: [contradiction, neutral, entailment]
    # For zero-shot classification, we use the entailment score (index 2)
    if scores_array.ndim > 1:
        # Take entailment logit (last column)
        entailment_scores = scores_array[:, -1]
    else:
        # Single score per pair
        entailment_scores = scores_array

    # Apply softmax
    exp_scores = np.exp(entailment_scores - np.max(entailment_scores))
    probabilities = exp_scores / exp_scores.sum()

    # Convert to list of Python floats
    prob_list = probabilities.tolist()

    # Create predictions with labels and scores
    predictions = [
        {"label": label, "score": prob}
        for label, prob in zip(request.labels, prob_list)
    ]

    # Sort by score descending
    predictions.sort(key=lambda x: x["score"], reverse=True)

    # Get tokenization details for the top hypothesis
    tokenizer = model.tokenizer
    top_hypothesis = hypotheses[request.labels.index(predictions[0]["label"])]
    encoded = tokenizer.encode_plus(
        request.text,
        top_hypothesis,
        add_special_tokens=True,
        return_tensors=None
    )
    tokens = tokenizer.convert_ids_to_tokens(encoded['input_ids'])
    token_ids = encoded['input_ids']

    # Build response
    result = {
        "predictions": predictions,
        "top_label": predictions[0]["label"],
        "top_score": predictions[0]["score"],
        "num_labels": len(request.labels)
    }

    intermediate = IntermediateRepresentation(
        tokens=tokens,
        token_ids=token_ids,
        pooling_strategy="cls_classification"
    )

    metadata = Metadata(
        model_name=request.model_name,
        model_params=model_info["params"],
        inference_time_ms=inference_time_ms,
        sequence_length=len(tokens),
        batch_size=len(request.labels),  # Number of hypotheses evaluated
        tokenizer_type=model_info.get("tokenizer_type")
    )

    return ClassifyResponse(
        result=result,
        intermediate=intermediate,
        metadata=metadata
    )


def classify_batch(texts: List[str], labels: List[str], model_name: str,
                   hypothesis_template: str = "This text is about {}.") -> Dict[str, Any]:
    """
    Classify multiple texts in batch.
    Returns summary statistics and per-text predictions.
    """
    model = load_model(model_name)
    model_info = get_model_info(model_name)

    # Create all pairs for batch processing
    all_pairs = []
    for text in texts:
        hypotheses = [hypothesis_template.format(label) for label in labels]
        pairs = [(text, hyp) for hyp in hypotheses]
        all_pairs.extend(pairs)

    start = time.perf_counter()
    all_scores = model.predict(all_pairs)
    total_time_ms = (time.perf_counter() - start) * 1000

    # Reshape scores: (num_texts, num_labels)
    import numpy as np
    scores_matrix = all_scores.reshape(len(texts), len(labels))

    # Apply softmax per row
    exp_scores = np.exp(scores_matrix - np.max(scores_matrix, axis=1, keepdims=True))
    probabilities = exp_scores / exp_scores.sum(axis=1, keepdims=True)

    # Get top prediction for each text
    top_indices = np.argmax(probabilities, axis=1)
    top_labels = [labels[idx] for idx in top_indices]
    top_scores = [probabilities[i, idx] for i, idx in enumerate(top_indices)]

    avg_time_ms = total_time_ms / len(texts)
    throughput = (len(texts) / total_time_ms) * 1000

    return {
        "total_time_ms": total_time_ms,
        "avg_time_ms": avg_time_ms,
        "throughput_per_sec": throughput,
        "num_texts": len(texts),
        "num_labels": len(labels),
        "top_labels": top_labels,
        "top_scores": [float(s) for s in top_scores],
        "model_params": model_info["params"]
    }
