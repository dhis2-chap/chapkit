"""Tests for `chapkit migrate`: classification, detection, schema codegen, and end-to-end."""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chapkit.cli.base_images import base_image_references
from chapkit.cli.cli import app
from chapkit.cli.migrate import (
    Action,
    MigrateError,
    build_config_fields,
    build_service_info_context,
    classify,
    detect_base_image,
)
from chapkit.cli.mlproject import MLProject, _python_class_name, parse_mlproject


def test_python_class_name_pascal_cases_snake() -> None:
    assert _python_class_name("ewars_template") == "EwarsTemplate"
    assert _python_class_name("minimalist_r") == "MinimalistR"
    assert _python_class_name("simple_multistep_example") == "SimpleMultistepExample"
    # Edge cases: leading digit gets ML_ prefix via _python_identifier, then PascalCase.
    # "123bad" -> "ML_123bad" -> ["ML","123bad"] -> "ML" + "123bad" (digit cannot upper) -> "ML123bad"
    assert _python_class_name("123bad") == "ML123bad"


def test_python_class_name_preserves_internal_caps() -> None:
    # We uppercase the first letter of each segment and leave the rest alone,
    # so "foo_BAR" -> "FooBAR" (not "FooBar") - useful for acronyms.
    assert _python_class_name("foo_BAR") == "FooBAR"


MINIMALIST_MLPROJECT = """
name: minimalist_r
renv_env: renv.lock
entry_points:
  train:
    parameters:
      train_data: path
      model: str
    command: "Rscript train.r {train_data} {model}"
  predict:
    parameters:
      historic_data: path
      future_data: path
      model: str
      out_file: path
    command: "Rscript predict.r {model} {historic_data} {future_data} {out_file}"
"""

EWARS_MLPROJECT = """
name: ewars_template
target: disease_cases
required_covariates:
  - population
supported_period_type: any
allow_free_additional_continuous_covariates: true
meta_data:
  display_name: CHAP-EWARS Model
  description: Modified version of the WHO EWARS model.
  author: CHAP team
  author_assessed_status: orange
  organization: HISP Centre, University of Oslo
  organization_logo_url: https://example.org/logo.png
  contact_email: knut.rand@dhis2.org
  citation_info: Cite me.
docker_env:
  image: ghcr.io/dhis2-chap/docker_r_inla:master
user_options:
  n_lags:
    type: integer
    default: 3
  precision:
    type: number
    default: 0.01
entry_points:
  train:
    command: "Rscript train.R {train_data} {model} {model_config}"
  predict:
    command: "Rscript predict.R {model} {historic_data} {future_data} {out_file} {model_config}"
"""

PYTHON_MLPROJECT = """
name: simple_multistep_example
uv_env: pyproject.toml
entry_points:
  train:
    command: "python train.py {train_data} {model}"
  predict:
    command: "python predict.py {model} {historic_data} {future_data} {out_file}"
"""

UNKNOWN_PARAM_MLPROJECT = """
name: custom_param_model
entry_points:
  train:
    command: "python train.py {dataset}"
  predict:
    command: "python predict.py {historic_data} {future_data} {out_file}"
"""


def _seed_project(root: Path, mlproject_yaml: str, files: dict[str, str]) -> MLProject:
    root.mkdir(parents=True, exist_ok=True)
    (root / "MLproject").write_text(mlproject_yaml)
    for name, content in files.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    return parse_mlproject(root)


def test_classify_chaff_metadata_moves_to_old_user_data_stays(tmp_path: Path) -> None:
    # Source / helpers / lockfiles / LICENSE / arbitrary user data files stay.
    (tmp_path / "train.r").write_text("# train\n")
    (tmp_path / "predict.r").write_text("# predict\n")
    (tmp_path / "lib.R").write_text("# helpers\n")
    (tmp_path / "renv.lock").write_text("{}\n")
    (tmp_path / "LICENSE").write_text("MIT\n")
    (tmp_path / "schema.yaml").write_text("kind: config\n")  # arbitrary config script may read
    (tmp_path / "my_package").mkdir()
    (tmp_path / "my_package" / "__init__.py").write_text("\n")
    (tmp_path / ".github").mkdir()

    # Project metadata, MLproject, ad-hoc runners, stale data -> _old/.
    (tmp_path / "MLproject").write_text("name: x\nentry_points: {}\n")
    (tmp_path / "README.md").write_text("# doc\n")
    (tmp_path / ".gitignore").write_text("__pycache__/\n")
    (tmp_path / ".dockerignore").write_text(".venv\n")
    (tmp_path / ".python-version").write_text("3.13\n")
    (tmp_path / "pyproject.toml").write_text('[project]\nname="x"\nversion="0"\n')
    (tmp_path / ".Rprofile").write_text("# profile\n")
    (tmp_path / "Makefile").write_text("all:\n\ttrue\n")
    (tmp_path / "isolated_run.r").write_text("# dev runner\n")
    (tmp_path / "input").mkdir()
    (tmp_path / "output").mkdir()
    (tmp_path / "example_data_monthly").mkdir()

    # Ignored.
    (tmp_path / ".git").mkdir()
    (tmp_path / "__pycache__").mkdir()

    result = {c.path.name: c.action for c in classify(tmp_path)}

    assert result["train.r"] is Action.KEEP
    assert result["predict.r"] is Action.KEEP
    assert result["lib.R"] is Action.KEEP
    assert result["renv.lock"] is Action.KEEP
    assert result["LICENSE"] is Action.KEEP
    assert result["schema.yaml"] is Action.KEEP  # user data file, not chapkit metadata
    assert result["my_package"] is Action.KEEP
    assert result[".github"] is Action.KEEP

    assert result["MLproject"] is Action.MOVE_TO_OLD
    assert result["README.md"] is Action.MOVE_TO_OLD
    assert result[".gitignore"] is Action.MOVE_TO_OLD
    assert result[".dockerignore"] is Action.MOVE_TO_OLD
    assert result[".python-version"] is Action.MOVE_TO_OLD
    assert result["pyproject.toml"] is Action.MOVE_TO_OLD
    assert result[".Rprofile"] is Action.MOVE_TO_OLD
    assert result["Makefile"] is Action.MOVE_TO_OLD
    assert result["isolated_run.r"] is Action.MOVE_TO_OLD
    assert result["input"] is Action.MOVE_TO_OLD
    assert result["output"] is Action.MOVE_TO_OLD
    assert result["example_data_monthly"] is Action.MOVE_TO_OLD

    assert result[".git"] is Action.IGNORE
    assert result["__pycache__"] is Action.IGNORE


def test_detect_base_image_r_no_inla(tmp_path: Path) -> None:
    mlproject = _seed_project(
        tmp_path,
        MINIMALIST_MLPROJECT,
        {"train.r": "df <- read.csv('x')\n", "predict.r": "df <- read.csv('x')\n"},
    )
    image, language, _ = detect_base_image(tmp_path, mlproject, override=None)
    assert image == "chapkit-r"
    assert language == "r"


def test_detect_base_image_r_with_inla(tmp_path: Path) -> None:
    mlproject = _seed_project(
        tmp_path,
        EWARS_MLPROJECT,
        {"train.R": "library(INLA)\n", "predict.R": "library(INLA)\n"},
    )
    image, language, rationale = detect_base_image(tmp_path, mlproject, override=None)
    assert image == "chapkit-r-inla"
    assert language == "r"
    assert "docker_r_inla" in rationale or "INLA" in rationale


def test_detect_base_image_python(tmp_path: Path) -> None:
    mlproject = _seed_project(
        tmp_path,
        PYTHON_MLPROJECT,
        {"train.py": "import pandas\n", "predict.py": "import pandas\n"},
    )
    image, language, _ = detect_base_image(tmp_path, mlproject, override=None)
    assert image == "chapkit-py"
    assert language == "python"


def test_detect_base_image_reads_python_scripts_from_the_commands(tmp_path: Path) -> None:
    mlproject = _seed_project(
        tmp_path,
        PYTHON_MLPROJECT.replace("python train.py", "python scripts/train.py").replace(
            "python predict.py", "python scripts/predict.py"
        ),
        {"scripts/train.py": "import pandas\n", "scripts/predict.py": "import pandas\n"},
    )
    image, language, _ = detect_base_image(tmp_path, mlproject, override=None)
    assert image == "chapkit-py"
    assert language == "python"


def test_detect_base_image_reads_r_scripts_from_the_commands(tmp_path: Path) -> None:
    mlproject = _seed_project(
        tmp_path,
        MINIMALIST_MLPROJECT.replace("Rscript train.r", "Rscript scripts/train.r").replace(
            "Rscript predict.r", "Rscript scripts/predict.r"
        ),
        {"scripts/train.r": "library(INLA)\n", "scripts/predict.r": "library(INLA)\n"},
    )
    image, language, rationale = detect_base_image(tmp_path, mlproject, override=None)
    assert image == "chapkit-r-inla"
    assert language == "r"
    assert "INLA" in rationale


def test_detect_base_image_without_scripts_names_the_commands(tmp_path: Path) -> None:
    mlproject = _seed_project(tmp_path, PYTHON_MLPROJECT, {})
    with pytest.raises(MigrateError, match="entry-point commands"):
        detect_base_image(tmp_path, mlproject, override=None)


def test_detect_base_image_mixed_picks_fat(tmp_path: Path) -> None:
    mlproject = _seed_project(
        tmp_path,
        MINIMALIST_MLPROJECT,
        {"train.r": "...", "predict.r": "...", "helper.py": "..."},
    )
    image, language, _ = detect_base_image(tmp_path, mlproject, override=None)
    assert image == "chapkit-r-inla"
    assert language == "mixed"


def test_detect_base_image_override_respected(tmp_path: Path) -> None:
    mlproject = _seed_project(
        tmp_path,
        PYTHON_MLPROJECT,
        {"train.py": "...", "predict.py": "..."},
    )
    image, language, _ = detect_base_image(tmp_path, mlproject, override="chapkit-r")
    assert image == "chapkit-r"
    assert language == "r"


def test_detect_base_image_invalid_override(tmp_path: Path) -> None:
    mlproject = _seed_project(tmp_path, PYTHON_MLPROJECT, {"train.py": "...", "predict.py": "..."})
    with pytest.raises(MigrateError):
        detect_base_image(tmp_path, mlproject, override="something-else")


def test_detect_base_image_requires_scripts(tmp_path: Path) -> None:
    mlproject = _seed_project(tmp_path, PYTHON_MLPROJECT, {})
    with pytest.raises(MigrateError):
        detect_base_image(tmp_path, mlproject, override=None)


def test_detect_base_image_r_with_tidyverse(tmp_path: Path) -> None:
    mlproject = _seed_project(
        tmp_path,
        MINIMALIST_MLPROJECT,
        {"train.R": "library(fable)\n", "predict.R": "library(tsibble)\n"},
    )
    image, language, rationale = detect_base_image(tmp_path, mlproject, override=None)
    assert image == "chapkit-r-tidyverse"
    assert language == "r"
    assert "tidyverse" in rationale


def test_detect_base_image_inla_beats_tidyverse(tmp_path: Path) -> None:
    mlproject = _seed_project(
        tmp_path,
        MINIMALIST_MLPROJECT,
        {"train.R": "library(INLA)\nlibrary(dplyr)\n", "predict.R": "library(INLA)\n"},
    )
    image, _language, rationale = detect_base_image(tmp_path, mlproject, override=None)
    assert image == "chapkit-r-inla"
    assert "INLA" in rationale


def test_detect_base_image_tidyverse_override(tmp_path: Path) -> None:
    mlproject = _seed_project(
        tmp_path,
        MINIMALIST_MLPROJECT,
        {"train.R": "df <- read.csv('x')\n", "predict.R": "df <- read.csv('x')\n"},
    )
    image, language, _ = detect_base_image(tmp_path, mlproject, override="chapkit-r-tidyverse")
    assert image == "chapkit-r-tidyverse"
    assert language == "r"


@pytest.mark.parametrize(
    "import_line",
    [
        "library(fable)",
        'library("fable")',
        "library('fable')",
        "library (fable)",
        "library(fable, quietly = TRUE)",
        "require(fable)",
        'requireNamespace("fable", quietly = TRUE)',
    ],
)
def test_detect_base_image_tidyverse_import_forms(tmp_path: Path, import_line: str) -> None:
    """Tidyverse detection covers library/require/requireNamespace, quoted/unquoted, with extra args."""
    mlproject = _seed_project(
        tmp_path,
        MINIMALIST_MLPROJECT,
        {"train.R": f"{import_line}\n", "predict.R": "df <- read.csv('x')\n"},
    )
    image, _language, _ = detect_base_image(tmp_path, mlproject, override=None)
    assert image == "chapkit-r-tidyverse"


def test_detect_base_image_tidyverse_substring_does_not_false_match(tmp_path: Path) -> None:
    """A package name embedded in another identifier (e.g. `mydplyr`) must not trigger detection."""
    mlproject = _seed_project(
        tmp_path,
        MINIMALIST_MLPROJECT,
        {"train.R": "library(mydplyr)\n", "predict.R": "df <- read.csv('x')\n"},
    )
    image, _language, _ = detect_base_image(tmp_path, mlproject, override=None)
    assert image == "chapkit-r"


def test_detect_base_image_mixed_with_tidyverse_flags_rationale(tmp_path: Path) -> None:
    """Mixed R+Python with tidyverse imports still picks chapkit-r-inla but flags missing packages."""
    mlproject = _seed_project(
        tmp_path,
        MINIMALIST_MLPROJECT,
        {"train.R": "library(fable)\n", "predict.R": "library(tsibble)\n", "helper.py": "..."},
    )
    image, language, rationale = detect_base_image(tmp_path, mlproject, override=None)
    assert image == "chapkit-r-inla"
    assert language == "mixed"
    assert "tidyverse" in rationale
    assert "install_packages.R" in rationale or "renv.lock" in rationale


@pytest.mark.parametrize("base_image", ["chapkit-py", "chapkit-r", "chapkit-r-tidyverse", "chapkit-r-inla"])
def test_migrate_dockerfile_pins_base_image_by_digest(tmp_path: Path, base_image: str) -> None:
    """Every base image a migration can pick is written as <image>:<tag>@sha256:..."""
    _seed_project(
        tmp_path,
        MINIMALIST_MLPROJECT,
        {"train.R": "x <- 1\n", "predict.R": "x <- 1\n"},
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes", "--base-image", base_image])
    assert result.exit_code == 0, result.output

    from_lines = [line for line in (tmp_path / "Dockerfile").read_text().splitlines() if line.startswith("FROM")]
    assert len(from_lines) == 1
    assert from_lines[0].endswith(f" {base_image_references()[base_image]}")
    assert re.search(rf"ghcr\.io/dhis2-chap/{base_image}:latest@sha256:[0-9a-f]{{64}}$", from_lines[0])


def test_migrate_dockerfile_uses_chapkit_r_tidyverse(tmp_path: Path) -> None:
    """A migrated project with tidyverse imports gets a chapkit-r-tidyverse Dockerfile, no platform pin."""
    _seed_project(
        tmp_path,
        MINIMALIST_MLPROJECT,
        {"train.R": "library(fable)\n", "predict.R": "library(forecast)\n"},
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output

    dockerfile = (tmp_path / "Dockerfile").read_text()
    assert f"FROM {base_image_references()['chapkit-r-tidyverse']}\n" in dockerfile
    assert "@sha256:" in base_image_references()["chapkit-r-tidyverse"]
    # chapkit-r-tidyverse is multi-arch; no amd64 ARG should be emitted.
    assert "ARG BASE_PLATFORM" not in dockerfile
    assert "--platform=" not in dockerfile
    # GIT_REVISION is baked into the image and passed by the Makefile and compose.yml.
    assert 'ARG GIT_REVISION=""' in dockerfile
    assert "ENV GIT_REVISION=${GIT_REVISION}" in dockerfile
    assert "--build-arg GIT_REVISION=$(shell git rev-parse HEAD 2>/dev/null)" in (tmp_path / "Makefile").read_text()
    compose_yml = (tmp_path / "compose.yml").read_text()
    assert "GIT_REVISION: ${GIT_REVISION:-}" in compose_yml
    # Hardened runtime: unprivileged user, switched to only after the build steps.
    assert "id -u chapkit >/dev/null 2>&1" in dockerfile
    assert "useradd --uid 1000 --gid 1000 --no-create-home --shell /usr/sbin/nologin chapkit" in dockerfile
    assert dockerfile.index("USER chapkit") > dockerfile.index("COPY . /work")
    assert "read_only: true" in compose_yml
    assert "user: chapkit:chapkit" in compose_yml


def test_build_service_info_context_ewars(tmp_path: Path) -> None:
    (tmp_path / "MLproject").write_text(EWARS_MLPROJECT)
    mlproject = parse_mlproject(tmp_path)
    ctx = build_service_info_context(mlproject)

    assert ctx["META_AUTHOR"] == "CHAP team"
    assert ctx["META_ASSESSED_STATUS"] == "orange"
    assert ctx["META_CONTACT_EMAIL"] == "knut.rand@dhis2.org"
    assert ctx["META_ORGANIZATION"] == "HISP Centre, University of Oslo"
    assert ctx["META_ORGANIZATION_LOGO_URL"] == "https://example.org/logo.png"
    assert ctx["META_CITATION_INFO"] == "Cite me."
    # supported_period_type: any passes through unchanged.
    assert ctx["PERIOD_TYPE"] == "any"
    assert ctx["REQUIRED_COVARIATES"] == ["population"]
    assert ctx["ALLOW_FREE_COVARIATES"] is True
    assert ctx["REQUIRES_GEO"] is False


def test_build_service_info_context_minimalist_defaults(tmp_path: Path) -> None:
    (tmp_path / "MLproject").write_text(MINIMALIST_MLPROJECT)
    mlproject = parse_mlproject(tmp_path)
    ctx = build_service_info_context(mlproject)

    assert ctx["META_AUTHOR"] is None
    assert ctx["META_ASSESSED_STATUS"] is None
    assert ctx["PERIOD_TYPE"] == "any"  # default when supported_period_type absent, as in chap-core
    assert ctx["REQUIRED_COVARIATES"] == []
    assert ctx["ALLOW_FREE_COVARIATES"] is False


def test_build_service_info_context_invalid_assessed_status(tmp_path: Path) -> None:
    (tmp_path / "MLproject").write_text(
        """
name: magenta_model
meta_data:
  author_assessed_status: magenta
entry_points:
  train:
    command: "echo {train_data}"
  predict:
    command: "echo {historic_data} {future_data} {out_file}"
"""
    )
    mlproject = parse_mlproject(tmp_path)
    ctx = build_service_info_context(mlproject)
    # Unknown status falls back to None so the template emits the TODO default.
    assert ctx["META_ASSESSED_STATUS"] is None


def test_build_service_info_context_weekly_period(tmp_path: Path) -> None:
    (tmp_path / "MLproject").write_text(
        """
name: weekly_model
supported_period_type: weekly
entry_points:
  train:
    command: "echo {train_data}"
  predict:
    command: "echo {historic_data} {future_data} {out_file}"
"""
    )
    mlproject = parse_mlproject(tmp_path)
    assert build_service_info_context(mlproject)["PERIOD_TYPE"] == "weekly"


def test_build_service_info_context_drops_non_url_logo(tmp_path: Path) -> None:
    (tmp_path / "MLproject").write_text(
        """
name: bad_url_model
meta_data:
  organization_logo_url: /local/path/logo.png
  repository_url: not-a-url
entry_points:
  train:
    command: "echo {train_data}"
  predict:
    command: "echo {historic_data} {future_data} {out_file}"
"""
    )
    mlproject = parse_mlproject(tmp_path)
    ctx = build_service_info_context(mlproject)
    # Non-http(s) values get dropped so MLServiceInfo's HttpUrl validation doesn't blow up.
    assert ctx["META_ORGANIZATION_LOGO_URL"] is None
    assert ctx["META_REPOSITORY_URL"] is None


def test_build_config_fields_ewars_user_options(tmp_path: Path) -> None:
    (tmp_path / "MLproject").write_text(EWARS_MLPROJECT)
    mlproject = parse_mlproject(tmp_path)
    fields = build_config_fields(mlproject)
    by_name = {name: (ty, default, desc, alias) for name, ty, default, desc, alias in fields}
    # prediction_periods is injected automatically; its description is set by migrate.
    assert by_name["prediction_periods"][:2] == ("int", "3")
    assert by_name["prediction_periods"][2] is not None
    assert by_name["prediction_periods"][3] is None
    # user_options without descriptions carry None forward (ewars_template's n_lags/precision
    # in the test fixture declare no description). Both names are already valid Python
    # identifiers, so alias is None.
    assert by_name["n_lags"] == ("int", "3", None, None)
    assert by_name["precision"] == ("float", "0.01", None, None)


def test_build_config_fields_description_pulled_from_user_option(tmp_path: Path) -> None:
    (tmp_path / "MLproject").write_text(
        """
name: with_descriptions
user_options:
  n_lags:
    type: integer
    default: 3
    description: Number of temporal lags included in the INLA basis.
entry_points:
  train:
    command: "echo {train_data}"
  predict:
    command: "echo {historic_data} {future_data} {out_file}"
"""
    )
    mlproject = parse_mlproject(tmp_path)
    fields = {name: desc for name, _ty, _default, desc, _alias in build_config_fields(mlproject)}
    assert fields["n_lags"] == "Number of temporal lags included in the INLA basis."


def test_build_config_fields_minimalist_only_prediction_periods(tmp_path: Path) -> None:
    (tmp_path / "MLproject").write_text(MINIMALIST_MLPROJECT)
    mlproject = parse_mlproject(tmp_path)
    fields = build_config_fields(mlproject)
    # Just the auto-injected prediction_periods, with its canned description.
    assert len(fields) == 1
    assert fields[0][:3] == ("prediction_periods", "int", "3")
    assert fields[0][3] is not None
    assert fields[0][4] is None


def test_build_config_fields_aliases_nonidentifier_names(tmp_path: Path) -> None:
    """MLproject option names that aren't Python identifiers get aliased."""
    (tmp_path / "MLproject").write_text(
        """
name: hyphens_in_options
user_options:
  n-lags:
    type: integer
    default: 3
  class:
    type: string
    default: forecast
entry_points:
  train:
    command: "echo {train_data}"
  predict:
    command: "echo {historic_data} {future_data} {out_file}"
"""
    )
    mlproject = parse_mlproject(tmp_path)
    fields = build_config_fields(mlproject)
    by_alias = {alias: name for name, _ty, _default, _desc, alias in fields if alias is not None}
    # Hyphens become underscores; alias preserves the wire name.
    assert by_alias["n-lags"] == "n_lags"
    # Python keyword suffixed.
    assert by_alias["class"] == "class_"


def test_generated_main_py_emits_alias_when_option_name_has_hyphen(tmp_path: Path) -> None:
    """Migrated projects with hyphenated user_options produce valid Python main.py with Field(alias=...)."""
    mlproject_yaml = """
name: hyphens_in_options
user_options:
  n-lags:
    type: integer
    default: 3
    description: Temporal lags.
entry_points:
  train:
    command: "python train.py {train_data} {model}"
  predict:
    command: "python predict.py {model} {historic_data} {future_data} {out_file}"
"""
    _seed_project(tmp_path, mlproject_yaml, {"train.py": "...", "predict.py": "..."})
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output
    source = (tmp_path / "main.py").read_text()
    # Python field name is the normalized identifier.
    assert "n_lags: int = Field(" in source
    # Wire-format name preserved via alias.
    assert 'alias="n-lags"' in source
    # And the generated source parses cleanly.
    ast.parse(source)


def test_train_predict_commands_with_quotes_render_as_valid_python(tmp_path: Path) -> None:
    """MLproject commands containing quotes round-trip through tojson into valid Python."""
    mlproject_yaml = r"""
name: quoted_flags
entry_points:
  train:
    command: 'python train.py --flag "a b" {train_data} {model}'
  predict:
    command: 'python predict.py --mode "x" {model} {historic_data} {future_data} {out_file}'
"""
    _seed_project(tmp_path, mlproject_yaml, {"train.py": "...", "predict.py": "..."})
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output
    source = (tmp_path / "main.py").read_text()
    # Must parse cleanly - this is the main.py the user will run.
    tree = ast.parse(source)
    # Locate the ShellModelRunner(...) call and pull out train_command / predict_command literals.
    runner_kwargs: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "ShellModelRunner":
            for kw in node.keywords:
                if kw.arg in ("train_command", "predict_command") and isinstance(kw.value, ast.Constant):
                    value = kw.value.value
                    assert isinstance(value, str)
                    runner_kwargs[kw.arg] = value
    assert 'python train.py --flag "a b"' in runner_kwargs["train_command"]
    assert 'python predict.py --mode "x"' in runner_kwargs["predict_command"]


def test_generated_pyproject_escapes_quotes_in_description(tmp_path: Path) -> None:
    """Descriptions containing double-quotes produce valid TOML."""
    mlproject_yaml = r"""
name: quoted_description
meta_data:
  description: 'A model with "quoted" metadata and a \ backslash'
entry_points:
  train:
    command: "python train.py {train_data} {model}"
  predict:
    command: "python predict.py {model} {historic_data} {future_data} {out_file}"
"""
    _seed_project(tmp_path, mlproject_yaml, {"train.py": "...", "predict.py": "..."})
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output
    # Parse the generated pyproject.toml with tomllib - this is what uv / pip do.
    toml_bytes = (tmp_path / "pyproject.toml").read_bytes()
    parsed = tomllib.loads(toml_bytes.decode("utf-8"))
    assert 'with "quoted" metadata' in parsed["project"]["description"]


def test_requirements_txt_only_project_keeps_its_deps(tmp_path: Path) -> None:
    """A Python project that ships only requirements.txt has its deps pulled into migrate's output.

    requirements.txt is moved to _old/ as regenerated metadata, but migrate reads it first -
    including following `-r other.txt` recursively and preserving index directives - so a common
    Python project layout doesn't silently drop anything.
    """
    base_requirements = "numpy>=1.26\njoblib>=1.3\n"
    main_requirements = """\
# runtime deps from upstream
-r base.txt
pandas>=2.0
statsmodels==0.14.1
importlib-metadata; python_version < "3.10"
--extra-index-url https://internal.example.org/simple
-e .
"""
    _seed_project(
        tmp_path,
        PYTHON_MLPROJECT,
        {
            "train.py": "...",
            "predict.py": "...",
            "requirements.txt": main_requirements,
            "base.txt": base_requirements,
        },
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output

    # Originals preserved under _old/ as with other regenerated metadata.
    assert (tmp_path / "_old" / "requirements.txt").is_file()
    # base.txt is not a filename migrate classifies as chaff; it stays at root so the
    # generated requirements.txt still resolves `-r`-references if the user keeps them.
    # Content below verifies the transitive deps were inlined, which is what actually matters.

    # Deps from BOTH files flowed into the generated pyproject.toml.
    generated_pyproject = (tmp_path / "pyproject.toml").read_text()
    assert '"numpy>=1.26"' in generated_pyproject
    assert '"joblib>=1.3"' in generated_pyproject
    assert '"pandas>=2.0"' in generated_pyproject
    assert '"statsmodels==0.14.1"' in generated_pyproject
    assert 'importlib-metadata; python_version < \\"3.10\\"' in generated_pyproject

    # Same for the generated requirements.txt (what the Dockerfile installs).
    generated_reqs = (tmp_path / "requirements.txt").read_text()
    assert "numpy>=1.26" in generated_reqs
    assert "joblib>=1.3" in generated_reqs
    assert "pandas>=2.0" in generated_reqs
    assert "statsmodels==0.14.1" in generated_reqs
    assert 'importlib-metadata; python_version < "3.10"' in generated_reqs

    # --extra-index-url preserved for the private index - uv needs this to resolve.
    assert "--extra-index-url https://internal.example.org/simple" in generated_reqs

    # `-e .` doesn't leak (the migrated project is a service, not installable).
    assert "\n-e .\n" not in generated_reqs
    # `-r base.txt` was inlined, not echoed verbatim.
    lines = [ln.strip() for ln in generated_reqs.splitlines()]
    assert "-r base.txt" not in lines


def test_requirements_txt_constraint_file_is_passthrough_not_recursed(tmp_path: Path) -> None:
    """`-c constraints.txt` is preserved verbatim; its entries are NOT installed as deps.

    pip semantics: constraint files bound versions for packages pulled in elsewhere; they
    don't cause installation. Recursing them into the dep list would silently install
    packages the user never asked for.
    """
    constraints_txt = """\
# lower bounds the project relies on when pulled in transitively
django<5
only-if-someone-else-needs-me==1.2.3
"""
    main_requirements = """\
-c constraints.txt
pandas>=2.0
"""
    _seed_project(
        tmp_path,
        PYTHON_MLPROJECT,
        {
            "train.py": "...",
            "predict.py": "...",
            "requirements.txt": main_requirements,
            "constraints.txt": constraints_txt,
        },
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output

    # constraints.txt lives at the project root (not chaff) so `-c constraints.txt`
    # in the generated requirements.txt resolves at build time.
    assert (tmp_path / "constraints.txt").is_file()

    # The -c directive itself is preserved verbatim in the generated requirements.txt,
    # NOT inlined as deps.
    generated_reqs = (tmp_path / "requirements.txt").read_text()
    assert "-c constraints.txt" in generated_reqs
    assert "pandas>=2.0" in generated_reqs
    # Constraint entries must NOT leak into deps - that is the bug this test guards against.
    assert "django" not in generated_reqs
    assert "only-if-someone-else-needs-me" not in generated_reqs

    # In the generated pyproject.toml: pandas is a real dep, constraint entries land under
    # [tool.uv].constraint-dependencies (constraint-only; they never turn into installable deps)
    # so `uv sync` enforces the same version bounds as `uv pip install -r requirements.txt`.
    parsed_pyproject = tomllib.loads((tmp_path / "pyproject.toml").read_text())
    assert "pandas>=2.0" in parsed_pyproject["project"]["dependencies"]
    assert "django" not in " ".join(parsed_pyproject["project"]["dependencies"])
    tool_uv = parsed_pyproject.get("tool", {}).get("uv", {})
    assert "django<5" in tool_uv.get("constraint-dependencies", [])
    assert "only-if-someone-else-needs-me==1.2.3" in tool_uv.get("constraint-dependencies", [])


def test_requirements_txt_nested_constraint_path_rewritten_to_project_root(tmp_path: Path) -> None:
    """A `-c constraints.txt` in a nested -r'd file must be re-expressed relative to the project root.

    The generated requirements.txt lives at the project root, so a naive verbatim pass-through of
    `-c constraints.txt` from `sub/requirements.txt` would make uv look for
    `<root>/constraints.txt` when it should be pointing at `<root>/sub/constraints.txt`.
    """
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "constraints.txt").write_text("django<5\n")
    (tmp_path / "sub" / "requirements.txt").write_text("-c constraints.txt\npandas>=2.0\n")
    (tmp_path / "requirements.txt").write_text("-r sub/requirements.txt\n")
    _seed_project(tmp_path, PYTHON_MLPROJECT, {"train.py": "...", "predict.py": "..."})

    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output

    generated_reqs = (tmp_path / "requirements.txt").read_text()
    # Path was rewritten relative to the root where the generated requirements.txt lives.
    assert "-c sub/constraints.txt" in generated_reqs
    # The original `-c constraints.txt` form (which would resolve to root/constraints.txt) must NOT leak.
    assert "\n-c constraints.txt\n" not in generated_reqs
    # Real dep from the nested file still flowed through.
    assert "pandas>=2.0" in generated_reqs
    # Constraint file is still at its original nested location; uv resolves the rewritten path.
    assert (tmp_path / "sub" / "constraints.txt").is_file()


def test_requirements_txt_nested_find_links_path_rewritten_to_project_root(tmp_path: Path) -> None:
    """Nested `--find-links wheels/` paths must be rewritten the same way `-c` paths are.

    Without rewriting, a `--find-links wheels` inside `sub/requirements.txt` ends up in
    the generated root requirements.txt verbatim, resolving to `<root>/wheels` when the
    author meant `<root>/sub/wheels`.
    """
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "wheels").mkdir()
    (tmp_path / "sub" / "requirements.txt").write_text("--find-links wheels\npandas>=2.0\n")
    (tmp_path / "requirements.txt").write_text("-r sub/requirements.txt\n")
    _seed_project(tmp_path, PYTHON_MLPROJECT, {"train.py": "...", "predict.py": "..."})

    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output

    generated_reqs = (tmp_path / "requirements.txt").read_text()
    # Path rewritten for the root-level generated requirements.txt.
    assert "--find-links sub/wheels" in generated_reqs
    # Original unrewritten form (which would resolve to <root>/wheels) must NOT leak.
    assert "--find-links wheels\n" not in generated_reqs
    assert "pandas>=2.0" in generated_reqs


def test_pyproject_gets_tool_uv_section_with_index_context(tmp_path: Path) -> None:
    """Index directives from requirements.txt are lifted into `[tool.uv]` so `uv sync` works too.

    Without this, the Docker build path (uv pip install -r requirements.txt) would honour
    --extra-index-url / --find-links / -c but the local `uv sync` path (reads pyproject.toml)
    would not - private packages would fail to resolve, constraints wouldn't bind versions.
    """
    (tmp_path / "wheels").mkdir()
    (tmp_path / "constraints.txt").write_text("django<5\nfoo>=1.0\n")
    (tmp_path / "requirements.txt").write_text(
        "--extra-index-url https://internal.example.org/simple\n--find-links wheels\n-c constraints.txt\npandas>=2.0\n"
    )
    _seed_project(tmp_path, PYTHON_MLPROJECT, {"train.py": "...", "predict.py": "..."})

    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output

    parsed = tomllib.loads((tmp_path / "pyproject.toml").read_text())
    tool_uv = parsed.get("tool", {}).get("uv", {})

    # Extra indexes lifted from requirements.txt to pyproject.
    assert "https://internal.example.org/simple" in tool_uv.get("extra-index-url", [])

    # find-links rewritten relative to project root and lifted.
    assert "wheels" in tool_uv.get("find-links", [])

    # Constraint file contents inlined into constraint-dependencies.
    constraints = tool_uv.get("constraint-dependencies", [])
    assert "django<5" in constraints
    assert "foo>=1.0" in constraints

    # Real dep still in [project.dependencies].
    assert "pandas>=2.0" in parsed["project"]["dependencies"]


def test_pyproject_no_tool_uv_section_when_no_index_context(tmp_path: Path) -> None:
    """Projects without index directives don't get an empty `[tool.uv]` block."""
    (tmp_path / "requirements.txt").write_text("pandas>=2.0\n")
    _seed_project(tmp_path, PYTHON_MLPROJECT, {"train.py": "...", "predict.py": "..."})
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output
    parsed = tomllib.loads((tmp_path / "pyproject.toml").read_text())
    # No [tool.uv] section at all - the block is only emitted when it has content.
    assert "uv" not in parsed.get("tool", {})


def test_requirements_txt_url_forms_pass_through_unchanged(tmp_path: Path) -> None:
    """URL-form values on --find-links / --extra-index-url are preserved verbatim.

    They're not paths, so the relative-path rewrite machinery must not touch them.
    """
    (tmp_path / "requirements.txt").write_text(
        "--find-links https://example.org/wheels/\n"
        "--extra-index-url https://internal.example.org/simple\n"
        "--find-links file:///opt/wheels\n"
        "pandas>=2.0\n"
    )
    _seed_project(tmp_path, PYTHON_MLPROJECT, {"train.py": "...", "predict.py": "..."})

    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output
    generated_reqs = (tmp_path / "requirements.txt").read_text()
    assert "--find-links https://example.org/wheels/" in generated_reqs
    assert "--extra-index-url https://internal.example.org/simple" in generated_reqs
    assert "--find-links file:///opt/wheels" in generated_reqs


def test_migrate_errors_when_entry_points_reference_main_py(tmp_path: Path) -> None:
    """If the MLproject's entry_points call `python main.py train/predict`, migrate refuses.

    chapkit migrate always writes a main.py (the FastAPI service). A script-style main.py
    collides with it, so we fail fast BEFORE any files move - the user needs to rename
    their runner and update entry_points upstream.
    """
    mlproject_yaml = """
name: hmc_style_model
entry_points:
  train:
    command: "python main.py train {train_data} {model}"
  predict:
    command: "python main.py predict {model} {historic_data} {future_data} {out_file}"
"""
    _seed_project(tmp_path, mlproject_yaml, {"main.py": "# user's CLI runner\n"})
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 1
    output = (result.output or "") + (result.stderr or "")
    assert "reference main.py" in output
    assert "Rename your script" in output
    # No side effects: the user's main.py is untouched, no _old/ was created.
    assert (tmp_path / "main.py").is_file()
    assert (tmp_path / "main.py").read_text() == "# user's CLI runner\n"
    assert not (tmp_path / "_old").exists()


def test_existing_main_py_moves_to_old_during_remigrate(tmp_path: Path) -> None:
    """A stale main.py at the project root is preserved under _old/ before regeneration.

    This is the re-migrate safety case: without moving the prior main.py, a second
    `chapkit migrate` on an already-migrated project would silently overwrite user edits.
    """
    _seed_project(
        tmp_path,
        PYTHON_MLPROJECT,
        {
            "train.py": "...",
            "predict.py": "...",
            "main.py": "# previous chapkit service\n",
        },
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output
    # Fresh chapkit main.py exists at root.
    new_main = (tmp_path / "main.py").read_text()
    assert "ShellModelRunner" in new_main
    # The previous main.py is preserved for reference under _old/.
    old_main = (tmp_path / "_old" / "main.py").read_text()
    assert old_main == "# previous chapkit service\n"


def test_requirements_txt_cycle_does_not_loop(tmp_path: Path) -> None:
    """Circular `-r` references are short-circuited via a visited-file set."""
    _seed_project(
        tmp_path,
        PYTHON_MLPROJECT,
        {
            "train.py": "...",
            "predict.py": "...",
            "requirements.txt": "-r a.txt\npandas\n",
            "a.txt": "-r b.txt\nnumpy\n",
            "b.txt": "-r a.txt\njoblib\n",
        },
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output
    generated = (tmp_path / "requirements.txt").read_text()
    for dep in ("pandas", "numpy", "joblib"):
        assert dep in generated


def test_requirements_txt_unknown_directive_warns(tmp_path: Path) -> None:
    """Unrecognized requirements.txt directives surface as warnings, not silent drops."""
    _seed_project(
        tmp_path,
        PYTHON_MLPROJECT,
        {
            "train.py": "...",
            "predict.py": "...",
            "requirements.txt": "pandas\n--totally-made-up-flag foo\n",
        },
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output
    output = (result.output or "") + (result.stderr or "")
    assert "--totally-made-up-flag" in output
    assert "unrecognized" in output.lower() or "Warning" in output


def test_requirements_txt_preserves_url_fragments_in_direct_deps(tmp_path: Path) -> None:
    """# in a requirement is only a comment marker when preceded by whitespace.

    Direct-URL deps and VCS installs legitimately carry `#sha256=...` or
    `#subdirectory=...` fragments that must survive the pass - stripping them
    would break hash-pinned installs and drop subdirectory info.
    """
    requirements = """\
# whole-line comment
pandas>=2.0   # pinned-ish  (this IS an inline comment - whitespace-hash)
pkg-hash @ https://example.org/wheels/pkg_hash-1.0-py3-none-any.whl#sha256=abc123def456
pkg-vcs @ git+https://github.com/example/repo@v1.0#subdirectory=src
# another whole-line
statsmodels  # trailing-comment keeper
"""
    _seed_project(
        tmp_path,
        PYTHON_MLPROJECT,
        {
            "train.py": "...",
            "predict.py": "...",
            "requirements.txt": requirements,
        },
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output

    generated_reqs = (tmp_path / "requirements.txt").read_text()
    # URL fragment preserved verbatim (most important case).
    assert "pkg-hash @ https://example.org/wheels/pkg_hash-1.0-py3-none-any.whl#sha256=abc123def456" in generated_reqs
    # VCS fragment preserved.
    assert "pkg-vcs @ git+https://github.com/example/repo@v1.0#subdirectory=src" in generated_reqs
    # Inline comments (space+hash) still get stripped from plain deps.
    assert "pandas>=2.0" in generated_reqs
    assert "pinned-ish" not in generated_reqs
    assert "statsmodels" in generated_reqs
    assert "trailing-comment keeper" not in generated_reqs
    # Whole-line comments don't leak.
    assert "whole-line comment" not in generated_reqs
    assert "another whole-line" not in generated_reqs


def test_generated_requirements_txt_preserves_pep508_markers_with_quotes(tmp_path: Path) -> None:
    """Deps with PEP 508 markers containing nested quotes survive verbatim into pyproject + requirements.txt.

    The generated Dockerfile installs deps via `uv sync` against pyproject.toml + uv.lock, not via
    an inline shell command, so markers like `importlib-metadata; python_version < "3.10"` don't
    need any shell escaping - they just land in the file as written.
    """
    tricky_dep = 'importlib-metadata; python_version < "3.10"'
    user_pyproject = f"""\
[project]
name = "marker-demo"
version = "0.0.1"
dependencies = [
    "pandas>=2.0",
    {tricky_dep!r},
]
"""
    _seed_project(
        tmp_path,
        PYTHON_MLPROJECT,
        {
            "train.py": "...",
            "predict.py": "...",
            "pyproject.toml": user_pyproject,
        },
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output

    # requirements.txt still gets generated for reference; each dep on its own line, verbatim.
    requirements = (tmp_path / "requirements.txt").read_text()
    assert "pandas>=2.0" in requirements
    assert tricky_dep in requirements

    # pyproject.toml carries the dep with its marker preserved (this is what `uv sync` reads).
    pyproject_text = (tmp_path / "pyproject.toml").read_text()
    parsed = tomllib.loads(pyproject_text)
    assert "pandas>=2.0" in parsed["project"]["dependencies"]
    assert tricky_dep in parsed["project"]["dependencies"]

    # Dockerfile installs via `uv sync`, not inline quoted args.
    dockerfile = (tmp_path / "Dockerfile").read_text()
    assert "uv sync --frozen --no-dev --no-install-project" in dockerfile
    # Sanity: no leaked raw shell-quoted dep on the build command line.
    assert f'"{tricky_dep}"' not in dockerfile


def test_no_requirements_txt_when_no_user_deps(tmp_path: Path) -> None:
    """Python projects with no user deps don't get a requirements.txt, and the Dockerfile skips the install step."""
    _seed_project(tmp_path, PYTHON_MLPROJECT, {"train.py": "...", "predict.py": "..."})
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output
    assert not (tmp_path / "requirements.txt").exists()
    dockerfile = (tmp_path / "Dockerfile").read_text()
    assert "uv pip install" not in dockerfile


def test_dockerfile_runs_install_packages_r_when_present(tmp_path: Path) -> None:
    """R repos that ship install_packages.R (chap-models convention) get it baked into the image.

    Many chap-models R repos declare their R deps in install_packages.R (a helper that
    calls install.packages(...) for a fixed list) instead of renv.lock. Without a
    `RUN Rscript install_packages.R` step at image build time, the container would
    hit `there is no package called 'dplyr'` at the first train call.
    """
    _seed_project(
        tmp_path,
        MINIMALIST_MLPROJECT,
        {
            "train.r": "library(dplyr)\n",
            "predict.r": "library(dplyr)\n",
            "install_packages.R": 'packages <- c("dplyr")\ninstall.packages(packages, repos = "https://cloud.r-project.org")\n',
        },
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output

    dockerfile = (tmp_path / "Dockerfile").read_text()
    assert "RUN Rscript install_packages.R" in dockerfile
    # The renv block is mutually exclusive - this repo has no renv.lock.
    assert "renv::restore" not in dockerfile


def test_dockerfile_prefers_renv_over_install_packages_r(tmp_path: Path) -> None:
    """If a repo has both renv.lock and install_packages.R, renv wins (it's the proper lockfile)."""
    _seed_project(
        tmp_path,
        MINIMALIST_MLPROJECT,
        {
            "train.r": "library(dplyr)\n",
            "predict.r": "library(dplyr)\n",
            "renv.lock": "{}\n",
            "install_packages.R": 'install.packages("dplyr")\n',
        },
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output

    dockerfile = (tmp_path / "Dockerfile").read_text()
    assert "renv::restore" in dockerfile
    assert "RUN Rscript install_packages.R" not in dockerfile


def test_no_requirements_txt_for_r_projects(tmp_path: Path) -> None:
    """R projects use renv, so chapkit migrate doesn't emit a Python requirements.txt."""
    _seed_project(
        tmp_path,
        MINIMALIST_MLPROJECT,
        {"train.r": "df <- read.csv('x')\n", "predict.r": "df <- read.csv('x')\n", "renv.lock": "{}\n"},
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output
    assert not (tmp_path / "requirements.txt").exists()


def test_conda_env_only_extracts_pip_sublist(tmp_path: Path) -> None:
    """conda.yaml's dependencies mix conda scalars and a nested pip list - only pip entries are used."""
    mlproject_yaml = """
name: conda_model
conda_env: conda.yaml
entry_points:
  train:
    command: "python train.py {train_data} {model}"
  predict:
    command: "python predict.py {model} {historic_data} {future_data} {out_file}"
"""
    conda_yaml = """
name: myenv
channels:
  - conda-forge
dependencies:
  - python=3.11
  - pip
  - conda-forge::numpy=1.26
  - pip:
      - pandas>=2.0,<2.1
      - statsmodels==0.14.1
"""
    _seed_project(tmp_path, mlproject_yaml, {"train.py": "...", "predict.py": "...", "conda.yaml": conda_yaml})
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output
    generated = (tmp_path / "pyproject.toml").read_text()
    # pip sub-list carried through verbatim.
    assert '"pandas>=2.0,<2.1"' in generated
    assert '"statsmodels==0.14.1"' in generated
    # Conda-native scalars filtered out - they'd break uv pip install.
    assert "python=3.11" not in generated
    assert "conda-forge::numpy" not in generated
    # Bare `pip` isn't a pip-installable requirement either; must be excluded.
    lines = [ln.strip() for ln in generated.splitlines()]
    assert '"pip",' not in lines


def test_dry_run_changes_nothing(tmp_path: Path) -> None:
    _seed_project(
        tmp_path,
        MINIMALIST_MLPROJECT,
        {"train.r": "...", "predict.r": "...", "input/data.csv": "a,b\n1,2\n"},
    )
    snapshot_before = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")}

    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "Dry run: no files changed." in result.output

    snapshot_after = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")}
    assert snapshot_before == snapshot_after


def test_full_run_moves_chaff_and_writes_outputs(tmp_path: Path) -> None:
    _seed_project(
        tmp_path,
        EWARS_MLPROJECT,
        {
            "train.R": "library(INLA)\n",
            "predict.R": "library(INLA)\n",
            "lib.R": "# helpers\n",
            "input/data.csv": "a,b\n1,2\n",
            "isolated_run.R": "# ad-hoc\n",
        },
    )

    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output

    assert (tmp_path / "_old" / "MLproject").is_file()
    assert (tmp_path / "_old" / "input" / "data.csv").is_file()
    assert (tmp_path / "_old" / "isolated_run.R").is_file()

    assert (tmp_path / "train.R").is_file()
    assert (tmp_path / "predict.R").is_file()
    assert (tmp_path / "lib.R").is_file()

    main_py = tmp_path / "main.py"
    assert main_py.is_file()
    source = main_py.read_text()
    assert "class EwarsTemplateConfig(BaseConfig)" in source
    # Config fields without user-option descriptions stay as plain `name: type = default`;
    # description-carrying ones get wrapped in Field(...).
    assert "n_lags: int = 3" in source
    assert "precision: float = 0.01" in source
    # Commands use ShellModelRunner's template vocabulary, not literal filenames.
    assert "Rscript train.R {data_file} model config.yml" in source
    assert "Rscript predict.R model {historic_file} {future_file} {output_file} config.yml" in source
    # Migrated projects opt into chap-core's nested config.yml shape so ported
    # train/predict scripts can read config["user_option_values"][...] unchanged.
    assert 'config_format="chap_core"' in source
    # Persistent SQLite block is always emitted.
    assert 'os.getenv("DATABASE_URL"' in source
    assert "db_path.parent.mkdir" in source
    # chap-core ecosystem default for additional_continuous_covariates is pinned
    # to rainfall + mean_temperature (with a comment telling users to delete the
    # block if the model doesn't use climate covariates).
    assert "additional_continuous_covariates" in source
    assert 'default=["rainfall", "mean_temperature"]' in source
    assert "DELETE the whole" in source  # the "remove if not intended" note
    ast.parse(source)

    dockerfile = (tmp_path / "Dockerfile").read_text()
    # chapkit-r-inla is amd64-only, so the FROM line pins the build platform via ARG.
    assert "ARG BASE_PLATFORM=linux/amd64" in dockerfile
    assert f"FROM --platform=${{BASE_PLATFORM}} {base_image_references()['chapkit-r-inla']}\n" in dockerfile

    assert (tmp_path / "CHAPKIT.md").is_file()
    assert (tmp_path / "pyproject.toml").is_file()
    assert (tmp_path / "compose.yml").is_file()


def test_old_dir_already_exists_errors(tmp_path: Path) -> None:
    _seed_project(tmp_path, PYTHON_MLPROJECT, {"train.py": "...", "predict.py": "..."})
    (tmp_path / "_old").mkdir()

    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 1
    assert "_old" in result.output


def test_existing_readme_moves_to_old(tmp_path: Path) -> None:
    _seed_project(
        tmp_path,
        PYTHON_MLPROJECT,
        {"train.py": "...", "predict.py": "...", "README.md": "# user readme\n"},
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "_old" / "README.md").read_text() == "# user readme\n"
    assert (tmp_path / "README.md").is_file()
    assert (tmp_path / "README.md").read_text() != "# user readme\n"
    assert (tmp_path / "CHAPKIT.md").is_file()


def test_existing_user_pyproject_moves_to_old_and_deps_merge(tmp_path: Path) -> None:
    user_pyproject = """\
[project]
name = "user-model"
version = "0.0.1"
description = "user's model"
dependencies = [
    "pandas>=2.0",
    "scikit-learn>=1.3",
    "numpy",
    "chapkit>=0.1",
]
"""
    _seed_project(
        tmp_path,
        PYTHON_MLPROJECT,
        {
            "train.py": "...",
            "predict.py": "...",
            "pyproject.toml": user_pyproject,
        },
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output

    # Original user pyproject.toml is preserved under _old/ for reference.
    assert (tmp_path / "_old" / "pyproject.toml").is_file()
    assert "user-model" in (tmp_path / "_old" / "pyproject.toml").read_text()

    # Generated root pyproject.toml is chapkit-shaped AND includes the user's deps,
    # except for any chapkit entry (we add chapkit ourselves with a pinned version).
    generated = (tmp_path / "pyproject.toml").read_text()
    assert "user-model" not in generated
    assert "chapkit>=" in generated
    assert _chapkit_requirement_from(generated) is not None
    assert "pandas>=2.0" in generated
    assert "scikit-learn>=1.3" in generated
    assert '"numpy"' in generated
    # Must NOT contain the user's own chapkit entry (our version wins).
    assert '"chapkit>=0.1"' not in generated

    assert "Merged 3 dependency" in result.output
    assert "_old/pyproject.toml" in result.output


def test_pyenv_yaml_fallback_when_mlproject_uses_docker_env_only(tmp_path: Path) -> None:
    """pyenv.yaml at project root is picked up even when MLproject declares only docker_env.

    Repos like chap-models/rwanda_sarimax ship pyenv.yaml alongside a docker_env-only
    MLproject; without this fallback, the image would lack pandas/statsmodels/joblib
    and train.py would crash on import. Falls back only when the MLproject is silent
    about python_env / conda_env so explicit declarations stay authoritative.
    """
    docker_env_only_mlproject = """
name: docker_env_only_model
docker_env:
  image: ghcr.io/dhis2-chap/python_base_image:master
entry_points:
  train:
    command: "python train.py {train_data} {model}"
  predict:
    command: "python predict.py {model} {historic_data} {future_data} {out_file}"
"""
    pyenv_yaml = """
python: "3.11.3"
dependencies:
  - pandas
  - statsmodels
  - joblib
"""
    _seed_project(
        tmp_path,
        docker_env_only_mlproject,
        {
            "train.py": "...",
            "predict.py": "...",
            "pyenv.yaml": pyenv_yaml,
        },
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output

    generated = (tmp_path / "pyproject.toml").read_text()
    assert '"pandas"' in generated
    assert '"statsmodels"' in generated
    assert '"joblib"' in generated


def test_pyproject_without_deps_still_works(tmp_path: Path) -> None:
    _seed_project(
        tmp_path,
        PYTHON_MLPROJECT,
        {
            "train.py": "...",
            "predict.py": "...",
            "pyproject.toml": '[project]\nname = "nodeps"\nversion = "0.0.1"\n',
        },
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output
    generated = (tmp_path / "pyproject.toml").read_text()
    assert "chapkit>=" in generated
    # No "Merged N dependencies" line when there were none.
    assert "Merged" not in result.output


def test_invalid_pyproject_does_not_crash(tmp_path: Path) -> None:
    _seed_project(
        tmp_path,
        PYTHON_MLPROJECT,
        {
            "train.py": "...",
            "predict.py": "...",
            "pyproject.toml": "this is: not @@@ valid TOML",
        },
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output
    generated = (tmp_path / "pyproject.toml").read_text()
    assert "chapkit>=" in generated
    # Broken toml was still moved aside, and no deps were merged.
    assert (tmp_path / "_old" / "pyproject.toml").is_file()
    assert "Merged" not in result.output


def test_unknown_param_hard_errors_with_yes(tmp_path: Path) -> None:
    _seed_project(
        tmp_path,
        UNKNOWN_PARAM_MLPROJECT,
        {"train.py": "...", "predict.py": "..."},
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 1
    assert "dataset" in result.output


def test_unknown_param_override_via_flag(tmp_path: Path) -> None:
    _seed_project(
        tmp_path,
        UNKNOWN_PARAM_MLPROJECT,
        {"train.py": "...", "predict.py": "..."},
    )
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes", "--param", "dataset=data.csv"])
    assert result.exit_code == 0, result.output
    source = (tmp_path / "main.py").read_text()
    assert "python train.py data.csv" in source


def test_unknown_param_interactive_prompt(tmp_path: Path) -> None:
    _seed_project(
        tmp_path,
        UNKNOWN_PARAM_MLPROJECT,
        {"train.py": "...", "predict.py": "..."},
    )
    runner = CliRunner()
    # Answer the prompt with "data.csv\n" then confirm the plan with "y\n".
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path)], input="data.csv\ny\n")
    assert result.exit_code == 0, result.output
    source = (tmp_path / "main.py").read_text()
    assert "python train.py data.csv" in source


def _chapkit_requirement_from(pyproject: str) -> re.Match[str] | None:
    """Find a bounded chapkit requirement (floor plus next-major ceiling) in a rendered pyproject."""
    return re.search(r'"chapkit>=(\d+)\.(\d+)\.(\d+),<(\d+)"', pyproject)


def test_migrate_pyproject_pins_chapkit_with_floor_and_ceiling(tmp_path: Path) -> None:
    """`chapkit mlproject migrate` emits a bounded chapkit requirement without a dev suffix."""
    _seed_project(tmp_path, PYTHON_MLPROJECT, {"train.py": "...", "predict.py": "..."})
    runner = CliRunner()
    result = runner.invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output

    generated = (tmp_path / "pyproject.toml").read_text()
    match = _chapkit_requirement_from(generated)
    assert match is not None, generated
    assert int(match.group(4)) == int(match.group(1)) + 1
    assert "dev" not in match.group(0)
    assert "rc" not in match.group(0)


def test_chapkit_requirement_helper_handles_dev_and_unknown_versions() -> None:
    """The shared helper strips pre-release suffixes and degrades gracefully."""
    from chapkit.cli.requirements import chapkit_requirement

    assert chapkit_requirement("1.2.0.dev0") == "chapkit>=1.2.0,<2"
    assert chapkit_requirement("2.0.0rc1") == "chapkit>=2.0.0,<3"
    assert chapkit_requirement("1.1.0") == "chapkit>=1.1.0,<2"
    assert chapkit_requirement("unknown") == "chapkit"


@pytest.mark.parametrize(("declared", "expected"), [("week", "weekly"), ("month", "monthly"), ("any", "any")])
def test_build_service_info_context_maps_chap_core_period_spellings(
    tmp_path: Path, declared: str, expected: str
) -> None:
    (tmp_path / "MLproject").write_text(
        f"""
name: period_model
supported_period_type: {declared}
entry_points:
  train:
    command: "echo {{train_data}}"
  predict:
    command: "echo {{historic_data}} {{future_data}} {{out_file}}"
"""
    )
    assert build_service_info_context(parse_mlproject(tmp_path))["PERIOD_TYPE"] == expected


def test_build_service_info_context_carries_full_contract(tmp_path: Path) -> None:
    (tmp_path / "MLproject").write_text(
        """
name: contract_model
target: Cases
min_prediction_length: 1
max_prediction_length: 6
hpo_search_space:
  n_lags: {low: 1, high: 6, type: int}
  seasonal: {values: [true, false]}
adapters:
  Cases: disease_cases
  ID_year: year
meta_data:
  contact_email: not-an-email
entry_points:
  train:
    command: "echo {train_data}"
  predict:
    command: "echo {historic_data} {future_data} {out_file}"
"""
    )
    issues: list[str] = []
    ctx = build_service_info_context(parse_mlproject(tmp_path), issues)

    assert ctx["MIN_PREDICTION_PERIODS"] == 1
    assert ctx["MAX_PREDICTION_PERIODS"] == 6
    assert ctx["TARGET"] == "Cases"
    assert ctx["ADAPTERS_REPR"] == "{'Cases': 'disease_cases', 'ID_year': 'year'}"
    # Python literals, so booleans render as True / False in main.py.
    assert "True" in ctx["HPO_SEARCH_SPACE_REPR"]
    # A malformed email would make the generated main.py fail to import; it is dropped with a warning.
    assert ctx["META_CONTACT_EMAIL"] is None
    assert any("contact_email" in issue for issue in issues)


def test_build_service_info_context_omits_default_target(tmp_path: Path) -> None:
    (tmp_path / "MLproject").write_text(MINIMALIST_MLPROJECT)
    ctx = build_service_info_context(parse_mlproject(tmp_path))
    assert ctx["TARGET"] is None
    assert ctx["MIN_PREDICTION_PERIODS"] is None
    assert ctx["HPO_SEARCH_SPACE_REPR"] is None
    assert ctx["ADAPTERS_REPR"] is None


def test_generated_main_py_serves_full_contract_and_adapters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The migrated main.py imports cleanly and carries period, horizon, target, HPO space and adapters."""
    import importlib.util

    mlproject_yaml = """
name: full_contract
target: Cases
supported_period_type: week
min_prediction_length: 1
max_prediction_length: 12
hpo_search_space:
  seasonal: {values: [true, false]}
  prior: null
adapters:
  Cases: disease_cases
  week: week
entry_points:
  train:
    command: "python train.py {train_data} {model}"
  predict:
    command: "python predict.py {model} {historic_data} {future_data} {out_file}"
"""
    _seed_project(tmp_path, mlproject_yaml, {"train.py": "...", "predict.py": "..."})
    result = CliRunner().invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    spec = importlib.util.spec_from_file_location("migrated_full_contract_main", tmp_path / "main.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.info.period_type.value == "weekly"
    assert module.info.min_prediction_periods == 1
    assert module.info.max_prediction_periods == 12
    assert module.info.target == "Cases"
    assert module.info.hpo_search_space == {"seasonal": {"values": [True, False]}, "prior": None}
    assert module.runner.adapters == {"Cases": "disease_cases", "week": "week"}


def test_generated_pyproject_floor_follows_contract_fields(tmp_path: Path) -> None:
    """adapters / target / hpo_search_space need the chapkit release that introduced them."""
    contract_dir = tmp_path / "contract"
    plain_dir = tmp_path / "plain"
    _seed_project(
        contract_dir,
        """
name: with_adapters
adapters:
  Cases: disease_cases
entry_points:
  train:
    command: "python train.py {train_data} {model}"
  predict:
    command: "python predict.py {model} {historic_data} {future_data} {out_file}"
""",
        {"train.py": "...", "predict.py": "..."},
    )
    _seed_project(
        plain_dir,
        """
name: without_adapters
entry_points:
  train:
    command: "python train.py {train_data} {model}"
  predict:
    command: "python predict.py {model} {historic_data} {future_data} {out_file}"
""",
        {"train.py": "...", "predict.py": "..."},
    )

    for project in (contract_dir, plain_dir):
        result = CliRunner().invoke(app, ["mlproject", "migrate", str(project), "--yes"])
        assert result.exit_code == 0, result.output

    contract_deps = tomllib.loads((contract_dir / "pyproject.toml").read_text())["project"]["dependencies"]
    plain_deps = tomllib.loads((plain_dir / "pyproject.toml").read_text())["project"]["dependencies"]
    assert "chapkit>=2.3.0,<3" in contract_deps
    assert not any(dep.startswith("chapkit>=2.3.0") for dep in plain_deps)


@pytest.mark.parametrize(
    ("bounds", "expected_default"), [("max_prediction_periods: 1", "1"), ("min_prediction_periods: 6", "6")]
)
def test_build_config_fields_clamps_prediction_periods_default(
    tmp_path: Path, bounds: str, expected_default: str
) -> None:
    (tmp_path / "MLproject").write_text(
        f"""
name: bounded
{bounds}
entry_points:
  train:
    command: "echo {{train_data}}"
  predict:
    command: "echo {{historic_data}} {{future_data}} {{out_file}}"
"""
    )
    fields = build_config_fields(parse_mlproject(tmp_path))
    assert fields[0][:3] == ("prediction_periods", "int", expected_default)


def test_migrate_uses_the_config_format_the_mlproject_declares(tmp_path: Path) -> None:
    mlproject = MINIMALIST_MLPROJECT.replace("entry_points:", "meta_data:\n  config_format: flat\nentry_points:", 1)
    _seed_project(tmp_path, mlproject, {"train.R": "\n", "predict.R": "\n"})
    result = CliRunner().invoke(app, ["mlproject", "migrate", str(tmp_path), "--yes"])
    assert result.exit_code == 0, result.output
    assert 'config_format="flat"' in (tmp_path / "main.py").read_text()
