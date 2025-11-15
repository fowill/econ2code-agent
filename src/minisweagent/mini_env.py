"""Environment helpers for the economics replication workflow."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from minisweagent.tools.data_loader import inspect_data as inspect_dataset, load_data
from minisweagent.tools.pdf_to_text import convert_pdf_to_text
from minisweagent.tools.result_checker import REQUIRED_RESULT_COLUMNS, validate_result
from minisweagent.utils.log import logger


@dataclass
class EconEnvConfig:
    """Configuration for the replication environment."""

    working_dir: str = ""
    timeout: int = 180
    stata_binary: str = ""
    default_result_name: str = "replication_results.csv"
    text_filename: str = "paper_text.txt"


@dataclass
class TaskArtifacts:
    """Tracks the main files associated with a replication task."""

    task_name: str
    pdf_path: Path
    paper_text_path: Path
    data_files: list[Path]
    result_path: Path
    target_table: str
    extra: dict[str, Any] = field(default_factory=dict)


class EconReplicationEnv:
    """Environment responsible for executing actions on the local machine."""

    def __init__(self, *, config: EconEnvConfig | None = None):
        self.config = config or EconEnvConfig()
        self.working_dir = Path(self.config.working_dir or Path.cwd()).resolve()
        self.working_dir.mkdir(parents=True, exist_ok=True)
        self.current_task: TaskArtifacts | None = None
        self.history: list[dict[str, Any]] = []

    # === task lifecycle helpers ===
    def prepare_task(
        self,
        *,
        pdf_path: str | Path,
        data_files: Sequence[str | Path],
        target_table: str,
        task_name: str | None = None,
        result_path: str | Path | None = None,
    ) -> TaskArtifacts:
        """Convert the PDF to text and materialize a task context."""
        pdf = self._resolve_path(pdf_path)
        text_destination = self.working_dir / self.config.text_filename
        paper_text = convert_pdf_to_text(pdf, text_destination)
        result = Path(result_path) if result_path else self.working_dir / self.config.default_result_name
        result = result.resolve()
        result.parent.mkdir(parents=True, exist_ok=True)
        datasets = [self._resolve_path(path) for path in data_files]
        task = TaskArtifacts(
            task_name=task_name or f"Replication_{target_table.strip().replace(' ', '_')}",
            pdf_path=pdf,
            paper_text_path=paper_text,
            data_files=datasets,
            result_path=result,
            target_table=target_table,
        )
        self.current_task = task
        logger.info("Prepared task '%s' (table %s)", task.task_name, target_table)
        return task

    def start_task(self, task_name: str) -> None:
        logger.info("Starting task %s", task_name)
        if self.current_task:
            self.current_task.task_name = task_name
        else:
            self.current_task = TaskArtifacts(
                task_name=task_name,
                pdf_path=self.working_dir / "paper.pdf",
                paper_text_path=self.working_dir / self.config.text_filename,
                data_files=[],
                result_path=self.working_dir / self.config.default_result_name,
                target_table=task_name,
            )

    def end_task(self, task_name: str, *, result_path: str | Path | None = None) -> dict[str, Any]:
        logger.info("Completed task %s", task_name)
        if result_path:
            result = Path(result_path)
        elif self.current_task:
            result = self.current_task.result_path
        else:
            result = self.working_dir / self.config.default_result_name
        report = validate_result(result, raise_on_error=False)
        report["result_path"] = str(result)
        return report

    def abort_task(self, task_name: str, *, reason: str = "") -> dict[str, Any]:
        logger.warning("Aborting task %s: %s", task_name, reason)
        return {"status": "aborted", "task": task_name, "reason": reason}

    # === action implementations ===
    def load_data(self, file_path: str | Path, **kwargs) -> pd.DataFrame | dict[str, Any]:
        path = self._resolve_path(file_path)
        return load_data(path, **kwargs)

    def inspect_data(self, file_path: str | Path) -> dict[str, Any]:
        path = self._resolve_path(file_path)
        return inspect_dataset(path)

    def write_to_csv(self, file_path: str | Path, data: pd.DataFrame, *, index: bool = False) -> Path:
        path = self._resolve_path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(path, index=index)
        logger.info("Wrote CSV result to %s", path)
        return path

    def write_to_excel(self, file_path: str | Path, data: pd.DataFrame, *, index: bool = False) -> Path:
        path = self._resolve_path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data.to_excel(path, index=index)
        logger.info("Wrote Excel result to %s", path)
        return path

    def write_replication_script(self, file_path: str | Path, code: str) -> Path:
        path = self._resolve_path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")
        logger.info("Saved replication script to %s", path)
        return path

    def read_file(self, file_path: str | Path, *, limit: int = 4000) -> str:
        path = self._resolve_path(file_path)
        text = path.read_text(encoding="utf-8", errors="replace")
        return text if limit <= 0 else text[:limit]

    def validate_result(self, file_path: str | Path) -> dict[str, Any]:
        path = self._resolve_path(file_path)
        return validate_result(path, raise_on_error=False)

    def run_python_code(self, code: str, *, timeout: int | None = None) -> dict[str, Any]:
        process = subprocess.run(
            [sys.executable, "-c", code],
            cwd=self.working_dir,
            capture_output=True,
            text=True,
            timeout=timeout or self.config.timeout,
        )
        return {
            "returncode": process.returncode,
            "stdout": process.stdout,
            "stderr": process.stderr,
        }

    def run_stata_code(self, code: str, *, timeout: int | None = None) -> dict[str, Any]:
        binary = self.config.stata_binary or os.getenv("STATA_BINARY", "")
        if not binary:
            msg = "STATA_BINARY is not configured; cannot execute Stata code."
            raise RuntimeError(msg)
        with tempfile.NamedTemporaryFile("w", suffix=".do", delete=False, dir=self.working_dir) as handle:
            handle.write(code)
            handle.flush()
            script_path = Path(handle.name)
        try:
            process = subprocess.run(
                [binary, "-b", "do", str(script_path)],
                cwd=self.working_dir,
                capture_output=True,
                text=True,
                timeout=timeout or self.config.timeout,
            )
            return {
                "returncode": process.returncode,
                "stdout": process.stdout,
                "stderr": process.stderr,
                "script": str(script_path),
            }
        finally:
            if "script_path" in locals():
                script_path.unlink(missing_ok=True)

    def run_shell_command(self, command: str, *, timeout: int | None = None) -> dict[str, Any]:
        process = subprocess.run(
            command,
            shell=True,
            cwd=self.working_dir,
            capture_output=True,
            text=True,
            timeout=timeout or self.config.timeout,
        )
        return {"returncode": process.returncode, "stdout": process.stdout, "stderr": process.stderr}

    # === helper utilities ===
    def has_stata(self) -> bool:
        return bool(self.config.stata_binary or os.getenv("STATA_BINARY", ""))

    def _resolve_path(self, path_like: str | Path) -> Path:
        path = Path(path_like)
        if not path.is_absolute():
            path = (self.working_dir / path).resolve()
        return path


__all__ = [
    "EconEnvConfig",
    "EconReplicationEnv",
    "REQUIRED_RESULT_COLUMNS",
    "TaskArtifacts",
]
