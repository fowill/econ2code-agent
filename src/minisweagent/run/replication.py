"""Command-line entry point for the econ replication agent."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from minisweagent.mini_agent import EconReplicationAgent, LLMClient, ReplicationTaskConfig
from minisweagent.mini_env import EconEnvConfig, EconReplicationEnv
from minisweagent.tools.data_loader import SUPPORTED_EXTENSIONS
from minisweagent.utils.log import logger


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replicate an empirical econ/finance table.")
    parser.add_argument("--pdf", required=True, help="Path to the paper PDF.")
    parser.add_argument(
        "--data",
        nargs="*",
        default=[],
        help="Paths to dataset files or directories (directories are scanned recursively).",
    )
    parser.add_argument(
        "--data-dir",
        nargs="*",
        default=[],
        help="Additional directories containing datasets (recursively).",
    )
    parser.add_argument("--table", required=True, help="Target table identifier, e.g. 'Table 4 Panel A'.")
    parser.add_argument(
        "--project",
        default="",
        help="Logical project name; when set and --workdir is omitted, results go to runs/<project>.",
    )
    parser.add_argument(
        "--workdir",
        default="",
        help="Manual override for the working directory (otherwise derived from --project).",
    )
    parser.add_argument(
        "--result-path",
        default="",
        help="Optional explicit path for the standardized result CSV/XLSX (default derives from workdir).",
    )
    parser.add_argument("--provider", default="openai", help="LLM provider name (openai/claude/deepseek/shubiaobiao).")
    parser.add_argument("--model", default="gpt-4o-mini", help="Model name to request from the provider.")
    parser.add_argument("--llm-config", default="", help="Path to llm_config.yaml if not using env vars.")
    parser.add_argument("--task-name", default="", help="Optional human-readable task name.")
    parser.add_argument("--max-steps", type=int, default=30, help="Maximum agent steps before aborting.")
    parser.add_argument(
        "--observation-limit",
        type=int,
        default=2000,
        help="Maximum characters of each observation that get replayed to the model.",
    )
    return parser


def main(cli_args: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(cli_args)

    pdf_path = Path(args.pdf).expanduser().resolve()
    if not pdf_path.exists():
        parser.error(f"PDF not found: {pdf_path}")

    data_files = _resolve_data_inputs(args.data, args.data_dir, parser)

    working_dir = _determine_workdir(args.workdir, args.project)

    result_path = Path(args.result_path).expanduser().resolve() if args.result_path else working_dir / "replication_results.csv"

    logger.info("Running replication task. Working dir: %s", working_dir)

    llm_client = LLMClient(provider=args.provider, model=args.model, config_path=args.llm_config or None)
    env = EconReplicationEnv(config=EconEnvConfig(working_dir=str(working_dir)))
    agent = EconReplicationAgent(
        llm_client,
        env,
        max_steps=args.max_steps,
        observation_limit=args.observation_limit,
    )

    task = ReplicationTaskConfig(
        pdf_path=str(pdf_path),
        data_files=data_files,
        target_table=args.table,
        working_dir=str(working_dir),
        result_path=str(result_path),
        task_name=args.task_name or None,
    )

    result = agent.run(task)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _resolve_data_inputs(file_args: list[str], dir_args: list[str], parser: argparse.ArgumentParser) -> list[str]:
    """Expand file and directory arguments into a flat list of supported data files."""
    files: list[str] = []
    for raw in file_args:
        path = Path(raw).expanduser().resolve()
        if not path.exists():
            parser.error(f"Data path not found: {path}")
        if path.is_dir():
            files.extend(_list_supported_files(path))
        else:
            files.append(str(path))

    for raw in dir_args:
        path = Path(raw).expanduser().resolve()
        if not path.exists():
            parser.error(f"Data directory not found: {path}")
        if not path.is_dir():
            parser.error(f"--data-dir expects directories, got: {path}")
        files.extend(_list_supported_files(path))

    return sorted(set(files))


def _list_supported_files(directory: Path) -> list[str]:
    """Return all files under directory matching supported extensions."""
    matched: list[str] = []
    for file in directory.rglob("*"):
        if file.is_file() and file.suffix.lower() in SUPPORTED_EXTENSIONS:
            matched.append(str(file.resolve()))
    return matched


def _determine_workdir(workdir_arg: str, project: str) -> Path:
    if workdir_arg:
        target = Path(workdir_arg)
    elif project:
        slug = _slugify_project(project)
        target = Path("runs") / slug
    else:
        target = Path("runs/latest")
    target = target.expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    return target


def _slugify_project(project: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", project.strip())
    return cleaned or "default_project"


if __name__ == "__main__":
    raise SystemExit(main())
