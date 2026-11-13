#!/usr/bin/env python3
"""Install the Many-Model Forecasting skill into a target project.

Copies skill files and configures AI coding tools (Claude Code, Cursor, Gemini CLI)
to discover them.

Usage:
    python install.py --target /path/to/project
    python install.py --target /path/to/project --tools claude cursor
    python install.py --target /path/to/project --dry-run
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError

SKILL_DIR = "databricks-skills/many-model-forecasting"
SKILL_FILE_DESCRIPTIONS = {
    "SKILL.md": "overview and workflow",
    "1-prep-and-clean-data.md": "data discovery, quality checks, and cleaning",
    "2-profile-and-classify-series.md": "series profiling and classification (optional)",
    "3-provision-forecasting-resources.md": "cluster setup and provisioning",
    "4-execute-mmf-forecast.md": "running the forecasting pipeline",
    "5-post-process-and-evaluate.md": "post-processing and evaluation",
    "6-hierarchical-reconciliation.md": "hierarchical reconciliation (optional)",
    "mmf_local_notebook_template.ipynb": "local notebook template",
    "mmf_global_ml_notebook_template.ipynb": "global ML notebook template (MLForecast LightGBM, single-node CPU)",
    "mmf_gpu_run_notebook_template.ipynb": "GPU single-model runner (static, uses widgets)",
    "mmf_gpu_orchestrator_notebook_template.ipynb": "GPU orchestrator (loops models via dbutils.notebook.run)",
    "mmf_gpu_serverless_notebook_template.ipynb": "serverless GPU runner (one notebook per GPU class, loops models)",
    "mmf_calibration_notebook_template.ipynb": (
        "prediction-interval calibration on CPU, after the forecast jobs (calibrate_intervals)"
    ),
    "serverless_gpu_ai_v6_environment.yml": (
        "AI v6 environment spec for serverless GPU jobs (fallback base environment)"
    ),
    "mmf_profiling_notebook_template.ipynb": "profiling notebook template",
    "mmf_prep_notebook_template.ipynb": "data prep reproducibility notebook (generated after Skill 1)",
    "mmf_post_process_notebook_template.ipynb": "post-processing reproducibility notebook (generated after Skill 5)",
    "mmf_reconciliation_notebook_template.ipynb": "hierarchical reconciliation notebook (Skill 6)",
    "8-plug-custom-model.md": "plug in a custom model without forking mmf_sa (optional)",
    "mmf_custom_model_notebook_template.ipynb": "custom model run notebook (Skill 8)",
    "mmf_custom_model_pipeline_template.py": "custom model adapter template (Skill 8)",
    "mmf_custom_model_conf_template.yaml": "custom model registry entry template (Skill 8)",
    "mmf_custom_model_tests_template.py": "custom model contract tests template (Skill 8)",
}
SKILL_FILES = list(SKILL_FILE_DESCRIPTIONS)
MARKER = "<!-- mmf-dev-kit:skills -->"
ALL_TOOLS = ["claude", "cursor", "gemini"]
REPO_RAW_URL = "https://raw.githubusercontent.com/databricks-industry-solutions/many-model-forecasting/main/skills"

SKILL_FILE_LIST = "".join(f"- `{SKILL_DIR}/{name}` — {desc}\n" for name, desc in SKILL_FILE_DESCRIPTIONS.items())

SKILL_REFERENCE_BLOCK = f"""\
## Many-Model Forecasting Skill

This project includes the Many-Model Forecasting (MMF) skill for Databricks.
Read these files to learn the patterns before starting any forecasting task:

{SKILL_FILE_LIST}"""

CURSOR_RULE_CONTENT = f"""\
---
description: Many-Model Forecasting (MMF) on Databricks
globs:
alwaysApply: false
---

# Many-Model Forecasting Skill

This project includes the Many-Model Forecasting (MMF) skill for Databricks.
Read these files to learn the patterns before starting any forecasting task:

{SKILL_FILE_LIST}"""


def resolve_source_dir() -> Path:
    """Find skill source files relative to this script, or download from GitHub."""
    source = Path(__file__).resolve().parent / SKILL_DIR
    if source.is_dir() and any(source.iterdir()):
        return source

    # Running standalone (e.g. downloaded install.py only) — fetch from GitHub
    print("Skill files not found locally, downloading from GitHub...")
    tmp = Path(tempfile.mkdtemp(prefix="mmf-dev-kit-"))
    skill_tmp = tmp / SKILL_DIR
    skill_tmp.mkdir(parents=True)
    for name in SKILL_FILES:
        url = f"{REPO_RAW_URL}/{SKILL_DIR}/{name}"
        try:
            data = urlopen(url).read()
        except URLError as e:
            print(f"Error: failed to download {url}: {e}", file=sys.stderr)
            sys.exit(1)
        (skill_tmp / name).write_bytes(data)
        print(f"  downloaded: {name}")
    return skill_tmp


def copy_skill_files(src: Path, tgt: Path, dry_run: bool) -> list[str]:
    """Copy skill files from src to tgt. Returns list of actions taken."""
    actions = []
    tgt.mkdir(parents=True, exist_ok=True)
    for name in SKILL_FILES:
        src_file = src / name
        tgt_file = tgt / name
        if not src_file.exists():
            print(f"Warning: source file missing: {src_file}", file=sys.stderr)
            continue
        action = "would copy" if dry_run else "copied"
        if not dry_run:
            shutil.copy2(src_file, tgt_file)
        actions.append(f"  {action}: {tgt_file}")
    return actions


def _update_marker_block(file_path: Path, block_content: str, dry_run: bool) -> str:
    """Insert or replace a marker-delimited block in a file. Returns action description."""
    marked_block = f"{MARKER}\n{block_content}\n{MARKER}\n"

    if file_path.exists():
        existing = file_path.read_text()
        parts = existing.split(MARKER)
        if len(parts) >= 3:
            # Replace existing block: parts[0] is before, parts[2] is after
            new_content = f"{parts[0]}{marked_block}{parts[2].lstrip()}"
            action_verb = "would update" if dry_run else "updated"
        else:
            # Append block
            separator = "\n" if existing and not existing.endswith("\n") else ""
            new_content = f"{existing}{separator}\n{marked_block}"
            action_verb = "would update" if dry_run else "updated"
    else:
        new_content = marked_block
        action_verb = "would create" if dry_run else "created"

    if not dry_run:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(new_content)

    return f"  {action_verb}: {file_path}"


def configure_claude(target: Path, dry_run: bool) -> str:
    """Append/update a marked block in CLAUDE.md."""
    return _update_marker_block(target / "CLAUDE.md", SKILL_REFERENCE_BLOCK, dry_run)


def configure_gemini(target: Path, dry_run: bool) -> str:
    """Append/update a marked block in GEMINI.md."""
    return _update_marker_block(target / "GEMINI.md", SKILL_REFERENCE_BLOCK, dry_run)


def configure_cursor(target: Path, dry_run: bool) -> str:
    """Write .cursor/rules/many-model-forecasting.mdc."""
    rule_path = target / ".cursor" / "rules" / "many-model-forecasting.mdc"
    action_verb = "would create" if dry_run else "created"
    if rule_path.exists():
        action_verb = "would overwrite" if dry_run else "overwrote"
    if not dry_run:
        rule_path.parent.mkdir(parents=True, exist_ok=True)
        rule_path.write_text(CURSOR_RULE_CONTENT)
    return f"  {action_verb}: {rule_path}"


def main():
    parser = argparse.ArgumentParser(description="Install the Many-Model Forecasting skill into a target project.")
    parser.add_argument(
        "--target",
        type=Path,
        default=Path.cwd(),
        help="Target project directory (default: current directory)",
    )
    parser.add_argument(
        "--tools",
        nargs="+",
        choices=ALL_TOOLS,
        default=ALL_TOOLS,
        help="Which AI tools to configure (default: all)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without making changes",
    )
    args = parser.parse_args()

    target = args.target.resolve()
    source = resolve_source_dir()

    if args.dry_run:
        print("Dry run — no files will be modified.\n")

    # Copy skill files
    actions = copy_skill_files(source, target / SKILL_DIR, args.dry_run)

    # Configure tools
    tool_configurators = {
        "claude": configure_claude,
        "cursor": configure_cursor,
        "gemini": configure_gemini,
    }
    for tool in args.tools:
        actions.append(tool_configurators[tool](target, args.dry_run))

    # Summary
    print("Summary:")
    for action in actions:
        print(action)
    print(f"\nDone. {'(dry run)' if args.dry_run else ''}")


if __name__ == "__main__":
    main()
