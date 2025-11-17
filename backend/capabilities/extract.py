"""
Extract capability: Token classification with extensible tagging schemes.

Supports multiple tagging schemes:
- BIO: Begin, Inside, Outside (standard NER)
- binary: Simple 1/0 span identification
- BIOES: Begin, Inside, Outside, End, Single (future)
- nested: Multiple overlapping labels (future)
"""
import time
from typing import Dict, Any, List, Tuple
from abc import ABC, abstractmethod

from models import load_model, get_model_info
from schemas import (
    ExtractRequest, ExtractResponse, EntitySpan, TokenLabel,
    IntermediateRepresentation, Metadata
)


# ============================================================================
# Tagging Scheme Abstraction (Extensible Design)
# ============================================================================

class TaggingScheme(ABC):
    """
    Abstract base class for tagging schemes.
    To add new schemes (BIOES, nested), inherit and implement convert_from_bio()
    """

    @abstractmethod
    def convert_from_bio(self, bio_tags: List[Tuple[str, str, float]]) -> List[TokenLabel]:
        """
        Convert BIO tags to this scheme's representation.

        Args:
            bio_tags: List of (token, bio_label, confidence)

        Returns:
            List of TokenLabel objects
        """
        pass

    @abstractmethod
    def extract_spans(self, token_labels: List[TokenLabel], text: str) -> List[EntitySpan]:
        """
        Extract entity spans from token labels.

        Args:
            token_labels: List of TokenLabel objects
            text: Original text

        Returns:
            List of EntitySpan objects
        """
        pass


class BIOScheme(TaggingScheme):
    """Standard BIO tagging: B-PER, I-PER, O"""

    def convert_from_bio(self, bio_tags: List[Tuple[str, str, float]]) -> List[TokenLabel]:
        """BIO tags are already in correct format"""
        return [
            TokenLabel(
                token=token,
                label=label,
                position=i,
                confidence=conf
            )
            for i, (token, label, conf) in enumerate(bio_tags)
        ]

    def extract_spans(self, token_labels: List[TokenLabel], text: str) -> List[EntitySpan]:
        """Extract entities from BIO tags"""
        spans = []
        current_entity = None
        current_tokens = []
        start_pos = 0

        for i, tl in enumerate(token_labels):
            if tl.label.startswith("B-"):
                # Save previous entity if exists
                if current_entity:
                    entity_text = " ".join(current_tokens)
                    spans.append(EntitySpan(
                        text=entity_text,
                        label=current_entity,
                        start=start_pos,
                        end=start_pos + len(entity_text)
                    ))

                # Start new entity
                current_entity = tl.label[2:]  # Remove "B-" prefix
                current_tokens = [tl.token]
                start_pos = text.find(tl.token, start_pos)

            elif tl.label.startswith("I-") and current_entity:
                # Continue current entity
                current_tokens.append(tl.token)

            else:  # "O" or mismatched I- tag
                # Save current entity if exists
                if current_entity:
                    entity_text = " ".join(current_tokens)
                    spans.append(EntitySpan(
                        text=entity_text,
                        label=current_entity,
                        start=start_pos,
                        end=start_pos + len(entity_text)
                    ))
                    current_entity = None
                    current_tokens = []

        # Don't forget last entity
        if current_entity:
            entity_text = " ".join(current_tokens)
            spans.append(EntitySpan(
                text=entity_text,
                label=current_entity,
                start=start_pos,
                end=start_pos + len(entity_text)
            ))

        return spans


class BinaryScheme(TaggingScheme):
    """Simple binary: 1 (in-span) or 0 (out-of-span)"""

    def convert_from_bio(self, bio_tags: List[Tuple[str, str, float]]) -> List[TokenLabel]:
        """Convert BIO to binary: any B-/I- becomes '1', O becomes '0'"""
        return [
            TokenLabel(
                token=token,
                label="1" if label != "O" else "0",
                position=i,
                confidence=conf
            )
            for i, (token, label, conf) in enumerate(bio_tags)
        ]

    def extract_spans(self, token_labels: List[TokenLabel], text: str) -> List[EntitySpan]:
        """Extract contiguous '1' regions as spans"""
        spans = []
        current_tokens = []
        start_pos = 0
        search_from = 0

        for i, tl in enumerate(token_labels):
            if tl.label == "1":
                if not current_tokens:
                    # Starting new span - find token position
                    start_pos = text.find(tl.token, search_from)
                current_tokens.append(tl.token)
            else:
                if current_tokens:
                    entity_text = " ".join(current_tokens)
                    end_pos = start_pos + len(entity_text)
                    spans.append(EntitySpan(
                        text=entity_text,
                        label="SPAN",
                        start=start_pos,
                        end=end_pos
                    ))
                    current_tokens = []
                    # Update search position to after this span
                    search_from = end_pos

        # Don't forget last span
        if current_tokens:
            entity_text = " ".join(current_tokens)
            spans.append(EntitySpan(
                text=entity_text,
                label="SPAN",
                start=start_pos,
                end=start_pos + len(entity_text)
            ))

        return spans


# Registry of available schemes (extensible!)
TAGGING_SCHEMES: Dict[str, TaggingScheme] = {
    "BIO": BIOScheme(),
    "binary": BinaryScheme(),
    # Future: "BIOES": BIOESScheme(),
    # Future: "nested": NestedScheme(),
}


# ============================================================================
# Main Extraction Logic
# ============================================================================

def extract_entities(request: ExtractRequest) -> ExtractResponse:
    """
    Extract named entities or labeled spans from text.

    Uses token classification model and converts to requested tagging scheme.
    """
    # Validate tagging scheme
    if request.tagging_scheme not in TAGGING_SCHEMES:
        available = ", ".join(TAGGING_SCHEMES.keys())
        raise ValueError(f"Unknown tagging scheme: {request.tagging_scheme}. Available: {available}")

    # Load model (cached after first call)
    model = load_model(request.model_name)
    model_info = get_model_info(request.model_name)

    # Time the extraction
    start = time.perf_counter()

    # Get the underlying model and tokenizer from the pipeline
    tokenizer = model.tokenizer
    ner_model = model.model

    # Tokenize the full input to get ALL tokens
    encoded = tokenizer(request.text, return_tensors="pt", truncation=True)
    tokens_decoded = tokenizer.convert_ids_to_tokens(encoded['input_ids'][0])

    # Get predictions for all tokens
    import torch
    with torch.no_grad():
        outputs = ner_model(**encoded)
        predictions = torch.argmax(outputs.logits, dim=2)[0]
        scores = torch.max(torch.softmax(outputs.logits, dim=2), dim=2)[0][0]

    inference_time_ms = (time.perf_counter() - start) * 1000

    # Convert predictions to labels
    id2label = ner_model.config.id2label

    # Build BIO tags for ALL tokens (except special tokens)
    bio_tags = []
    for i, (token, pred_id, score) in enumerate(zip(tokens_decoded, predictions, scores)):
        # Skip special tokens
        if token in ['[CLS]', '[SEP]', '[PAD]']:
            continue

        label = id2label[pred_id.item()]
        bio_tags.append((token, label, score.item()))

    # Get tagging scheme converter
    scheme = TAGGING_SCHEMES[request.tagging_scheme]

    # Convert to requested scheme
    token_labels = scheme.convert_from_bio(bio_tags)

    # Extract spans if requested
    spans = []
    if request.return_spans:
        spans = scheme.extract_spans(token_labels, request.text)

    # Get full tokenization for intermediate representation
    # Note: For NER pipeline, we get token labels directly
    tokens = [tl.token for tl in token_labels]

    # Build response
    result = {
        "entities": [span.model_dump() for span in spans],
        "tokens": [tl.model_dump() for tl in token_labels],
        "num_entities": len(spans),
        "tagging_scheme": request.tagging_scheme
    }

    intermediate = IntermediateRepresentation(
        tokens=tokens,
        pooling_strategy="token_classification"
    )

    metadata = Metadata(
        model_name=request.model_name,
        model_params=model_info["params"],
        inference_time_ms=inference_time_ms,
        sequence_length=len(tokens),
        tokenizer_type=model_info.get("tokenizer_type")
    )

    return ExtractResponse(
        result=result,
        intermediate=intermediate,
        metadata=metadata
    )


def extract_batch(texts: List[str], model_name: str, tagging_scheme: str = "BIO") -> Dict[str, Any]:
    """
    Extract entities from multiple texts in batch.
    Returns summary statistics.
    """
    model = load_model(model_name)
    model_info = get_model_info(model_name)

    start = time.perf_counter()
    all_entities = [model(text) for text in texts]
    total_time_ms = (time.perf_counter() - start) * 1000

    avg_time_ms = total_time_ms / len(texts)
    throughput = (len(texts) / total_time_ms) * 1000

    total_entities = sum(len(ents) for ents in all_entities)

    return {
        "total_time_ms": total_time_ms,
        "avg_time_ms": avg_time_ms,
        "throughput_per_sec": throughput,
        "num_texts": len(texts),
        "total_entities": total_entities,
        "avg_entities_per_text": total_entities / len(texts),
        "model_params": model_info["params"]
    }
