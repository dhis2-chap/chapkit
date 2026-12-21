"""Tests for the digest-pinned chapkit base images used by init and migrate."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from chapkit.cli import base_images
from chapkit.cli.migrate import _VALID_BASE_IMAGES


def test_every_base_image_is_pinned_by_digest() -> None:
    """Each image init and migrate can write has a <image>:<tag>@sha256:<digest> reference."""
    references = base_images.base_image_references()
    assert set(references) == set(_VALID_BASE_IMAGES)
    for name, reference in references.items():
        assert re.fullmatch(rf"ghcr\.io/dhis2-chap/{name}:latest@sha256:[0-9a-f]{{64}}", reference)


def test_unpinned_base_image_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A FROM line without a digest fails loudly instead of scaffolding an unpinned image."""
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("# comment\nFROM ghcr.io/dhis2-chap/chapkit-py:latest\n")
    monkeypatch.setattr(base_images, "BASE_IMAGES_DOCKERFILE", dockerfile)
    base_images.base_image_references.cache_clear()
    try:
        with pytest.raises(ValueError, match="not pinned"):
            base_images.base_image_references()
    finally:
        base_images.base_image_references.cache_clear()
