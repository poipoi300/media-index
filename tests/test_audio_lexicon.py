"""The pre-registered caption -> attribute mapping used by the #3 captioner bakeoff."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from audio_lexicon import first_emotion, first_gender, mentions


@pytest.mark.parametrize(
    ("caption", "expected"),
    [
        ("A female speaker with a calm voice.", "female"),
        ("A man speaks; a woman answers.", "male"),
        ("The woman's voice is husky.", "female"),
        ("Rain falls on a tin roof.", None),
        ("Manually operated machinery hums.", None),  # no substring matches
        ("A middle-aged male voice.", "male"),
    ],
)
def test_first_gender(caption: str, expected: str | None) -> None:
    assert first_gender(caption) == expected


@pytest.mark.parametrize(
    ("caption", "dataset", "expected"),
    [
        ("She sounds angry and frustrated.", "crema-d", "anger"),
        ("The tone is not angry but sad.", "crema-d", "sad"),
        ("Calm, relaxed delivery.", "crema-d", "neutral"),  # calm folds to neutral
        ("Calm, relaxed delivery.", "ravdess", "calm"),
        ("He sounds surprised.", "crema-d", None),  # no surprise class in CREMA-D
        ("He sounds surprised.", "ravdess", "surprise"),
        ("A matter-of-fact, neutral statement.", "ravdess", "neutral"),
        ("Traffic noise in the background.", "ravdess", None),
        ("Without any fear, she speaks happily and cheerful.", "crema-d", "happy"),
    ],
)
def test_first_emotion(caption: str, dataset: str, expected: str | None) -> None:
    assert first_emotion(caption, dataset) == expected


def test_mentions_word_boundaries() -> None:
    assert mentions("A slight Irish accent.", ("accent",))
    assert not mentions("Accentuated drums.", ("accent",))
