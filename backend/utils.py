"""
Utility functions for timing, batching, and data processing
"""
import time
from typing import Callable, Any, Tuple
from functools import wraps


def time_execution(func: Callable) -> Callable:
    """
    Decorator to time function execution.
    Returns (result, execution_time_ms) tuple.
    """
    @wraps(func)
    def wrapper(*args, **kwargs) -> Tuple[Any, float]:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000
        return result, elapsed_ms
    return wrapper


def format_param_count(params: str) -> str:
    """
    Standardize parameter count formatting.
    '22M' -> '22M parameters'
    """
    return f"{params} parameters"


def truncate_text(text: str, max_length: int = 512, tokenizer=None) -> str:
    """
    Truncate text to maximum token length.
    If tokenizer provided, uses token count; otherwise uses character count.
    """
    if tokenizer:
        tokens = tokenizer.encode(text, add_special_tokens=True)
        if len(tokens) > max_length:
            truncated_tokens = tokens[:max_length-1] + [tokenizer.sep_token_id]
            return tokenizer.decode(truncated_tokens, skip_special_tokens=True)
        return text
    else:
        # Simple character-based truncation
        if len(text) > max_length * 4:  # Rough estimate: 1 token ≈ 4 chars
            return text[:max_length * 4] + "..."
        return text


def normalize_score(score: float, range_min: float = -1, range_max: float = 1) -> float:
    """
    Normalize a score to 0-1 range.
    Useful for cross-encoder scores that may be in different ranges.
    """
    return (score - range_min) / (range_max - range_min)


def detect_tokenizer_type(tokenizer) -> str:
    """
    Detect the tokenization algorithm used by a tokenizer.
    Returns: "WordPiece", "BPE", "SentencePiece", or "Unknown"
    """
    tokenizer_class = tokenizer.__class__.__name__

    # Test with a simple word to detect the algorithm
    test_tokens = tokenizer.tokenize("running")

    # SentencePiece uses ▁ prefix for spaces
    if any(token.startswith('▁') for token in test_tokens):
        return "SentencePiece"

    # BPE: RoBERTa, GPT-2, GPT-J use BPE
    if 'Roberta' in tokenizer_class or 'GPT' in tokenizer_class:
        return "BPE"

    # DeBERTa v2/v3 uses SentencePiece
    if 'Deberta' in tokenizer_class:
        return "SentencePiece"

    # BERT, DistilBERT, MiniLM use WordPiece
    if 'Bert' in tokenizer_class or 'bert' in str(type(tokenizer)):
        return "WordPiece"

    # Default fallback
    return "Unknown"
