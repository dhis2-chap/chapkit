# Base images that `chapkit init` and `chapkit mlproject migrate` write into a model's
# Dockerfile, pinned by digest so rebuilding the same model commit gives the same image.
# This file is never built: chapkit reads the FROM lines (src/chapkit/cli/base_images.py)
# and Dependabot keeps the digests current (.github/dependabot.yml). Keep one FROM line per
# image, written as ghcr.io/dhis2-chap/<image>:<tag>@sha256:<digest>.
FROM ghcr.io/dhis2-chap/chapkit-py:latest@sha256:23af11a92be72d869978fbcc85f6807b934ecf6ffc226bde44df70ad6f7914b1
FROM ghcr.io/dhis2-chap/chapkit-r:latest@sha256:f8a86f5601fff18f2d5c0f4cf626794b523137d0e204e65c623bab1b82bbd2a0
FROM ghcr.io/dhis2-chap/chapkit-r-tidyverse:latest@sha256:4100eeaaeb4fca62c1871d8f6fdf258749651912fb709be6e78283bda0f70853
FROM ghcr.io/dhis2-chap/chapkit-r-inla:latest@sha256:021bde986038aedaf393ee21ecfa671532cf85e6a967dc39d2821eb8a4130921
