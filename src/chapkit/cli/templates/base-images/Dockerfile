# Base images that `chapkit init` and `chapkit mlproject migrate` write into a model's
# Dockerfile, pinned by digest so rebuilding the same model commit gives the same image.
# This file is never built: chapkit reads the FROM lines (src/chapkit/cli/base_images.py)
# and Dependabot keeps the digests current (.github/dependabot.yml). Keep one FROM line per
# image, written as ghcr.io/dhis2-chap/<image>:<tag>@sha256:<digest>.
FROM ghcr.io/dhis2-chap/chapkit-py:latest@sha256:75f1f42b50fa8e1bdc11da37704847ff257176b84032def097e8afbbaa7e0e07
FROM ghcr.io/dhis2-chap/chapkit-r:latest@sha256:b8fb945a48dbf0ccad97e922b013c1620338539116aac6ad795df5daeb3a3ef8
FROM ghcr.io/dhis2-chap/chapkit-r-tidyverse:latest@sha256:04fc5c89bea2c8501fa9fb73bfb58c5d5a56cb5cb9e58e4807e90eac17f6ebd5
FROM ghcr.io/dhis2-chap/chapkit-r-inla:latest@sha256:d10ccc3f3eb91ffa2a351332c83f7ee6c8ceac4fa73e706d419c54426c694d5c
