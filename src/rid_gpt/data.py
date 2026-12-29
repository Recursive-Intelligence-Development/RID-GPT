"""Deterministic character-boundary corpus splitting for byte-level training."""

def split_text(text: str, validation_fraction: float = 0.1) -> tuple[str, str]:
    """Split a UTF-8 text corpus into contiguous train and held-out text portions."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text:
        raise ValueError("text corpus cannot be empty")
    if type(validation_fraction) not in (int, float) or not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5")
    boundary = int(len(text) * (1.0 - validation_fraction))
    if boundary <= 0 or boundary >= len(text):
        raise ValueError("corpus is too small for the requested validation split")
    training_text, validation_text = text[:boundary], text[boundary:]
    if not training_text.strip() or not validation_text.strip():
        raise ValueError("training and validation portions must both contain non-whitespace text")
    return training_text, validation_text
