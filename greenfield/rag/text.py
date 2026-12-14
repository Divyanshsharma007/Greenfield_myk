"""
Shared text normalisation for the two NON-neural retrieval paths
(keyword search and offline hashing embeddings), so both treat words the same way.
"""

from __future__ import annotations

import re

# Words that carry no topic meaning. "car", "service" etc. are here because
# they appear almost everywhere in a car-service KB and would match everything.
STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "do", "does", "did", "you", "your", "i", "me", "my",
    "we", "our", "to", "of", "for", "in", "on", "at", "and", "or", "can", "could", "will",
    "would", "should", "what", "which", "who", "how", "there", "any", "it", "this", "that",
    "be", "with", "have", "has", "get", "if", "about", "please", "tell", "know", "want",
    "need", "car", "cars", "vehicle", "greenfield", "motors", "dealership", "hi", "hello",
    "thanks", "much", "also", "up", "from", "by", "so", "as", "not", "no", "yes",
}


def tokenize(text: str) -> list[str]:
    """Lowercase words with a very light plural strip ('brakes' -> 'brake')."""
    # Words are runs of letters, digits or hyphens ("wi-fi", "no-show", "10").
    words = re.findall(r"[a-z0-9\-]+", text.lower())
    tokens = []
    for word in words:
        word = word.strip("-")   # "--" separators in tables become empty and are dropped
        # Crude singular form so "brakes" matches "brake". Words of 3 letters
        # or fewer ("bus", "gas") and words ending in "ss" ("glass") are kept.
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        if word:
            tokens.append(word)
    return tokens


def content_tokens(text: str) -> list[str]:
    """tokenize() without stopwords: only the words that say what the text is about."""
    return [t for t in tokenize(text) if t not in STOPWORDS]
