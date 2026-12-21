"""Digest-pinned chapkit base images written into scaffolded and migrated Dockerfiles."""

import re
from functools import cache
from pathlib import Path

BASE_IMAGES_DOCKERFILE = Path(__file__).parent / "templates" / "base-images" / "Dockerfile"

_FROM_LINE = re.compile(
    r"^FROM\s+(?P<reference>ghcr\.io/dhis2-chap/(?P<name>[a-z0-9-]+):[\w.-]+@sha256:[0-9a-f]{64})\s*$"
)


@cache
def base_image_references() -> dict[str, str]:
    """Map each chapkit base image name to its digest-pinned reference."""
    references: dict[str, str] = {}
    for line in BASE_IMAGES_DOCKERFILE.read_text().splitlines():
        if not line.startswith("FROM"):
            continue
        match = _FROM_LINE.match(line)
        if match is None:
            raise ValueError(f"{BASE_IMAGES_DOCKERFILE}: base image is not pinned as <image>:<tag>@sha256:...: {line}")
        references[match["name"]] = match["reference"]
    return references
