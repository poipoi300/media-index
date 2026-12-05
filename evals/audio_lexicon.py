"""Pre-registered caption -> attribute mapping for the ``media-index#3`` captioner bakeoff.

Free-text captions are scored by the first gender word and the first emotion word they
mention (word-boundary, case-insensitive). The lexicon was fixed before any caption was
generated; ``evals/README.md`` records the protocol.
"""

from __future__ import annotations

import re

GENDER_WORDS: dict[str, tuple[str, ...]] = {
    "female": ("female", "woman", "women", "girl", "lady", "feminine", "she", "her"),
    "male": ("male", "man", "men", "boy", "guy", "masculine", "he", "his", "him"),
}

EMOTION_WORDS: dict[str, tuple[str, ...]] = {
    "anger": (
        "angry",
        "anger",
        "angrily",
        "irritated",
        "irritation",
        "frustrated",
        "frustration",
        "furious",
        "annoyed",
        "annoyance",
        "agitated",
        "hostile",
        "rage",
    ),
    "disgust": (
        "disgust",
        "disgusted",
        "disgusting",
        "contempt",
        "contemptuous",
        "repulsed",
        "revulsion",
        "distaste",
    ),
    "fear": (
        "fear",
        "fearful",
        "afraid",
        "scared",
        "frightened",
        "anxious",
        "anxiety",
        "nervous",
        "panic",
        "panicked",
        "terrified",
        "worried",
        "apprehensive",
    ),
    "happy": (
        "happy",
        "happiness",
        "joy",
        "joyful",
        "cheerful",
        "excited",
        "delighted",
        "elated",
        "upbeat",
        "amused",
        "playful",
        "glad",
        "enthusiastic",
    ),
    "neutral": (
        "neutral",
        "flat",
        "monotone",
        "monotonous",
        "matter-of-fact",
        "unemotional",
        "emotionless",
        "detached",
        "even-toned",
    ),
    "sad": (
        "sad",
        "sadness",
        "sorrow",
        "sorrowful",
        "melancholy",
        "melancholic",
        "gloomy",
        "somber",
        "sombre",
        "mournful",
        "dejected",
        "downcast",
        "tearful",
        "crying",
        "despondent",
        "saddened",
    ),
    "calm": ("calm", "calmly", "relaxed", "serene", "soothing", "peaceful", "composed"),
    "surprise": ("surprise", "surprised", "astonished", "amazed", "shocked", "startled"),
}

# CREMA-D has no calm or surprise class; RAVDESS has both.
DATASET_EMOTIONS: dict[str, tuple[str, ...]] = {
    "crema-d": ("anger", "disgust", "fear", "happy", "neutral", "sad"),
    "ravdess": ("anger", "disgust", "fear", "happy", "neutral", "sad", "calm", "surprise"),
}
# Folding a label the dataset does not have into the nearest one it does.
DATASET_FOLD: dict[str, dict[str, str]] = {
    "crema-d": {"calm": "neutral"},
    "ravdess": {},
}


def _pattern(words: dict[str, tuple[str, ...]]) -> re.Pattern[str]:
    alternatives = sorted({w for ws in words.values() for w in ws}, key=len, reverse=True)
    return re.compile(
        r"(?<![\w-])(" + "|".join(map(re.escape, alternatives)) + r")(?![\w-])", re.IGNORECASE
    )


_GENDER_RE = _pattern(GENDER_WORDS)
_EMOTION_RE = _pattern(EMOTION_WORDS)
_GENDER_OF = {w: label for label, ws in GENDER_WORDS.items() for w in ws}
_EMOTION_OF = {w: label for label, ws in EMOTION_WORDS.items() for w in ws}
_NEGATION_RE = re.compile(
    r"\b(not|no|without|never|nor|isn't|wasn't|doesn't)\s+(\w+\s+)?$", re.IGNORECASE
)


def first_gender(caption: str) -> str | None:
    """``"female"``/``"male"`` from the first gender word, or ``None``."""
    m = _GENDER_RE.search(caption)
    return _GENDER_OF[m.group(1).lower()] if m else None


def first_emotion(caption: str, dataset: str) -> str | None:
    """First non-negated emotion word mapped into ``dataset``'s label set, or ``None``."""
    allowed = DATASET_EMOTIONS[dataset]
    fold = DATASET_FOLD[dataset]
    for m in _EMOTION_RE.finditer(caption):
        if _NEGATION_RE.search(caption[: m.start()]):
            continue
        label = _EMOTION_OF[m.group(1).lower()]
        label = fold.get(label, label)
        if label in allowed:
            return label
    return None


def mentions(caption: str, words: tuple[str, ...]) -> bool:
    return any(
        re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", caption, re.IGNORECASE) for w in words
    )


AGE_WORDS = (
    "young",
    "younger",
    "old",
    "older",
    "elderly",
    "middle-aged",
    "adult",
    "teen",
    "teenage",
    "child",
    "aged",
    "twenties",
    "thirties",
    "forties",
    "fifties",
    "sixties",
    "senior",
)
ACCENT_WORDS = ("accent", "accented", "dialect")
