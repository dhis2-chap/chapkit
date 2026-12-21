# Base images that `chapkit init` and `chapkit mlproject migrate` write into a model's
# Dockerfile, pinned by digest so rebuilding the same model commit gives the same image.
# This file is never built: chapkit reads the FROM lines (src/chapkit/cli/base_images.py)
# and Dependabot keeps the digests current (.github/dependabot.yml). Keep one FROM line per
# image, written as ghcr.io/dhis2-chap/<image>:<tag>@sha256:<digest>.
FROM ghcr.io/dhis2-chap/chapkit-py:latest@sha256:14f49ee2f9f608f65ff87b854893efe31aada78708a5d88a2d1fe2f3f5b35878
FROM ghcr.io/dhis2-chap/chapkit-r:latest@sha256:cb2761f95c33f81d580530d78b5ad845ead75111efa8184475d885a07218775e
FROM ghcr.io/dhis2-chap/chapkit-r-tidyverse:latest@sha256:143066deedc766d0f4814f0a4891a0735ca24486130c8a4ff6c6821dcbf2bfd2
FROM ghcr.io/dhis2-chap/chapkit-r-inla:latest@sha256:da68e4c0d22b9b908fb2d3950f2d63ce1bf79b0a2c084ff8000ddb1c942089e0
