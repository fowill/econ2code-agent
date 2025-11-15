"""Econ replication agent built on top of mini-SWE-agent primitives."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import yaml
from anthropic import Anthropic
from openai import OpenAI

from minisweagent.mini_env import EconEnvConfig, EconReplicationEnv
from minisweagent.tools.result_checker import REQUIRED_RESULT_COLUMNS
from minisweagent.utils.log import logger


class LLMConfigurationError(RuntimeError):
    """Raised when the LLM client is misconfigured."""


@dataclass
class LLMClient:
    """Thin abstraction around different LLM providers."""

    provider: str
    model: str
    config_path: str | Path | None = None
    temperature: float = 0.2
    timeout: float | None = None
    base_url: str | None = None

    def __post_init__(self) -> None:
        self.provider = self.provider.lower()
        self._config = self._load_config()
        provider_config = self._config.get(self.provider, {})
        self.api_key = self._resolve_api_key(provider_config)
        self.base_url = self.base_url or provider_config.get("base_url") or self._default_base_url()
        self.extra_args: dict[str, Any] = provider_config.get("parameters", {})
        self._client = self._build_client()
        self.calls = 0

    def chat(self, messages: list[dict[str, str]], **kwargs) -> dict[str, str]:
        """Send a chat completion request."""
        temperature = kwargs.get("temperature", self.temperature)
        if self.provider in {"openai", "deepseek", "shubiaobiao"}:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                **self.extra_args,
            )
            self.calls += 1
            return {"role": "assistant", "content": response.choices[0].message.content}

        if self.provider in {"claude", "anthropic"}:
            system_prompt, dialogue = self._split_system_prompt(messages)
            response = self._client.messages.create(
                model=self.model,
                system=system_prompt,
                messages=dialogue,
                temperature=temperature,
                **self.extra_args,
            )
            text = "".join(getattr(block, "text", "") for block in response.content)
            self.calls += 1
            return {"role": "assistant", "content": text}

        msg = f"Unsupported provider '{self.provider}'."
        raise LLMConfigurationError(msg)

    # === helpers ===
    def _build_client(self):
        if self.provider in {"openai", "deepseek", "shubiaobiao"}:
            return OpenAI(api_key=self.api_key, base_url=self.base_url)
        if self.provider in {"claude", "anthropic"}:
            return Anthropic(api_key=self.api_key)
        msg = f"Unsupported provider '{self.provider}'."
        raise LLMConfigurationError(msg)

    def _default_base_url(self) -> str | None:
        if self.provider == "deepseek":
            return "https://api.deepseek.com/v1"
        if self.provider == "shubiaobiao":
            return "https://api.shubiaobiao.cn/v1/"
        return None

    def _split_system_prompt(self, messages: list[dict[str, str]]) -> tuple[str, list[dict[str, str]]]:
        system_parts: list[str] = []
        dialogue: list[dict[str, str]] = []
        for message in messages:
            if message["role"] == "system":
                system_parts.append(message["content"])
            else:
                dialogue.append(message)
        return "\n\n".join(system_parts), dialogue

    def _load_config(self) -> dict[str, Any]:
        candidates = [
            Path(p) for p in [self.config_path, os.getenv("ECON_LLM_CONFIG"), "config/llm_config.yaml", "llm_config.yaml"]
            if p
        ]
        for path in candidates:
            path = Path(path)
            if path.exists():
                logger.info("Loading LLM config from %s", path)
                return yaml.safe_load(path.read_text()) or {}
        return {}

    def _resolve_api_key(self, provider_config: dict[str, Any]) -> str:
        env_candidates = [
            os.getenv(f"{self.provider.upper()}_API_KEY"),
            os.getenv(f"ECON_AGENT_{self.provider.upper()}_API_KEY"),
            os.getenv("LLM_API_KEY"),
        ]
        api_key = provider_config.get("api_key") or next((value for value in env_candidates if value), "")
        if not api_key:
            msg = f"Missing API key for provider '{self.provider}'."
            raise LLMConfigurationError(msg)
        return api_key


@dataclass
class ReplicationTaskConfig:
    """Parameters required to start a replication run."""

    pdf_path: str
    target_table: str
    data_files: Sequence[str] = field(default_factory=list)
    working_dir: str | None = None
    result_path: str | None = None
    task_name: str | None = None


@dataclass
class PreparedTask:
    """Resolved paths and metadata for an active replication."""

    pdf_path: Path
    data_files: list[Path]
    target_table: str
    working_dir: Path
    result_path: Path
    task_name: str
    paper_text_path: Path


@dataclass
class ActionSpec:
    name: str
    description: str
    args: dict[str, str]


class EconReplicationAgent:
    """Reasoning loop that orchestrates the replication flow."""

    ACTION_SPECS = [
        ActionSpec("start_task", "Mark the beginning of work on the current problem.", {"task_name": "Human readable id."}),
        ActionSpec("load_data", "Load a dataset and cache it for future reference.", {"file_path": "Path to data file."}),
        ActionSpec("inspect_data", "Summarize columns, dtypes, and sample rows.", {"file_path": "Path to data file."}),
        ActionSpec(
            "run_python_code",
            "Execute standalone Python code that can load files, compute statistics, and persist intermediate tables.",
            {"code": "A complete Python script."},
        ),
        ActionSpec(
            "run_shell_command",
            "Execute a shell command for orchestration tasks (e.g., list files, run make, invoke scripts).",
            {"command": "Shell command string."},
        ),
        ActionSpec(
            "run_stata_code",
            "Run Stata .do code if STATA_BINARY is configured. Use only when required by the paper.",
            {"code": "Stata do-file contents."},
        ),
        ActionSpec(
            "write_to_csv",
            "Take computed rows and persist them as a CSV file.",
            {"file_path": "Destination path (defaults to task result path).", "data": "List of rows/records."},
        ),
        ActionSpec("write_to_excel", "Persist computed rows as Excel file.", {"file_path": "Destination .xlsx path.", "data": "List of rows."}),
        ActionSpec("read_file", "Read a text file to gather paper details or inspect generated scripts.", {"file_path": "Path to text file."}),
        ActionSpec(
            "write_replication_script",
            "Save the final cleaned replication script under the code/ directory (max two scripts total per task).",
            {
                "language": "Script language (python or stata).",
                "table_id": "Identifier for the target table.",
                "filename": "Optional filename override inside code/.",
                "code": "The full source code for the replication script.",
            },
        ),
        ActionSpec(
            "validate_result",
            "Run the schema checker on the final table; MUST pass before ending the task.",
            {"file_path": "Result CSV/XLSX path (defaults to task result path)."},
        ),
        ActionSpec("write_notes", "Record reasoning or TODO items inside the working directory.", {"file_path": "Path to write text to.", "content": "Note contents."}),
        ActionSpec("end_task", "Mark the task as complete after the checker succeeds.", {"task_name": "Task identifier."}),
        ActionSpec("abort_task", "Abort the task with a reason if it's impossible to proceed.", {"task_name": "Task identifier.", "reason": "Explanation."}),
    ]

    def __init__(
        self,
        llm_client: LLMClient,
        env: EconReplicationEnv,
        *,
        max_steps: int = 30,
        observation_limit: int = 2000,
    ):
        self.llm = llm_client
        self.env = env
        self.max_steps = max_steps
        self.observation_limit = observation_limit
        self.messages: list[dict[str, str]] = []
        self.action_history: list[dict[str, Any]] = []
        self._data_cache: dict[str, Any] = {}
        self._result_valid = False
        self.completed = False
        self._aborted = False
        self._replication_scripts: dict[str, dict[str, Any]] = {}

    # === public API ===
    def run(self, task_config: ReplicationTaskConfig) -> dict[str, Any]:
        task = self._materialize_task(task_config)
        self._replication_scripts = {}
        self.env.start_task(task.task_name)
        self.messages = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user", "content": self._build_task_prompt(task)},
        ]
        logger.info("Starting agent loop for %s", task.task_name)
        for step in range(1, self.max_steps + 1):
            response = self.llm.chat(self.messages)
            self.messages.append(response)
            try:
                action_payload = self._parse_action(response["content"])
            except ValueError as exc:
                observation = {"status": "error", "message": f"Failed to parse action: {exc}"}
                self.messages.append({"role": "user", "content": self._format_observation("parser_error", observation)})
                self.action_history.append({"step": step, "action": None, "observation": observation})
                continue

            observation = self._execute_action(action_payload, task)
            self.action_history.append({"step": step, "action": action_payload, "observation": observation})
            self.messages.append({"role": "user", "content": self._format_observation(action_payload["name"], observation)})

            if observation.get("status") in {"task_completed", "aborted"}:
                break
            if self._aborted:
                break
        else:
            self.env.abort_task(task.task_name, reason="Step limit reached before completion.")

        status = "success" if self.completed else ("aborted" if self._aborted else "incomplete")
        return {
            "status": status,
            "result_valid": self._result_valid,
            "steps": len(self.action_history),
            "history": self.action_history,
        }

    # === execution helpers ===
    def _execute_action(self, action_payload: dict[str, Any], task: PreparedTask) -> dict[str, Any]:
        name = action_payload["name"]
        args = action_payload.get("args", {})
        logger.info("Executing action %s with args %s", name, args)
        action_map = {
            "start_task": lambda: self._start_task(args, task),
            "load_data": lambda: self._load_data(args),
            "inspect_data": lambda: self._inspect_data(args),
            "run_python_code": lambda: self.env.run_python_code(args.get("code", "")),
            "run_shell_command": lambda: self.env.run_shell_command(args.get("command", "")),
            "run_stata_code": lambda: self._run_stata(args),
            "write_to_csv": lambda: self._write_table(args, writer=self.env.write_to_csv, default_path=task.result_path),
            "write_to_excel": lambda: self._write_table(args, writer=self.env.write_to_excel, default_path=task.result_path.with_suffix(".xlsx")),
            "read_file": lambda: self._read_file(args),
            "write_replication_script": lambda: self._write_replication_script(args, task),
            "validate_result": lambda: self._validate(args, task),
            "write_notes": lambda: self._write_notes(args, task),
            "end_task": lambda: self._end_task(args, task),
            "abort_task": lambda: self._abort_task(args, task),
        }
        handler = action_map.get(name)
        if not handler:
            return {"status": "error", "message": f"Unknown action '{name}'."}
        try:
            observation = handler()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Action %s failed", name)
            observation = {"status": "error", "message": str(exc)}
        return observation

    def _materialize_task(self, task_config: ReplicationTaskConfig) -> PreparedTask:
        working_dir = Path(task_config.working_dir or Path(task_config.pdf_path).parent).resolve()
        working_dir.mkdir(parents=True, exist_ok=True)
        self.env.working_dir = working_dir
        pdf_path = Path(task_config.pdf_path).resolve()
        data_paths: list[Path] = []
        for path in task_config.data_files:
            candidate = Path(path)
            data_paths.append(candidate.resolve() if candidate.is_absolute() else (working_dir / candidate).resolve())
        result_path = Path(task_config.result_path or working_dir / "replication_results.csv").resolve()
        task_name = task_config.task_name or f"EconReplication_{task_config.target_table.replace(' ', '_')}"
        artifacts = self.env.prepare_task(
            pdf_path=pdf_path,
            data_files=data_paths,
            target_table=task_config.target_table,
            task_name=task_name,
            result_path=result_path,
        )
        return PreparedTask(
            pdf_path=pdf_path,
            data_files=data_paths,
            target_table=task_config.target_table,
            working_dir=working_dir,
            result_path=result_path,
            task_name=task_name,
            paper_text_path=artifacts.paper_text_path,
        )

    # === action implementations ===
    def _start_task(self, args: dict[str, Any], task: PreparedTask) -> dict[str, Any]:
        task_name = args.get("task_name") or task.task_name or "unnamed_task"
        self.env.start_task(task_name)
        return {"status": "ok", "message": f"Task '{task_name}' acknowledged."}

    def _load_data(self, args: dict[str, Any]) -> dict[str, Any]:
        path = args.get("file_path")
        if not path:
            raise ValueError("file_path is required for load_data.")
        data = self.env.load_data(path)
        cache_key = str(Path(path).resolve())
        self._data_cache[cache_key] = data
        return {"status": "ok", "summary": self._summarize_loaded_data(data), "cache_key": cache_key}

    def _inspect_data(self, args: dict[str, Any]) -> dict[str, Any]:
        path = args.get("file_path")
        if not path:
            raise ValueError("file_path is required for inspect_data.")
        summary = self.env.inspect_data(path)
        return {"status": "ok", "summary": summary}

    def _run_stata(self, args: dict[str, Any]) -> dict[str, Any]:
        code = args.get("code", "")
        if not code.strip():
            raise ValueError("Stata code block cannot be empty.")
        return self.env.run_stata_code(code)

    def _write_table(self, args: dict[str, Any], *, writer, default_path: str | Path) -> dict[str, Any]:
        path = args.get("file_path") or default_path
        data_payload = args.get("data")
        frame = self._coerce_to_dataframe(data_payload)
        written = writer(path, frame)
        return {"status": "ok", "path": str(written), "rows": int(frame.shape[0])}

    def _write_replication_script(self, args: dict[str, Any], task: PreparedTask) -> dict[str, Any]:
        if not self._result_valid:
            return {
                "status": "error",
                "message": "Before saving the final replication script you must validate the current outputs. Run validate_result and ensure it returns success, then call write_replication_script.",
            }
        code = args.get("code", "")
        if not code.strip():
            raise ValueError("code is required for write_replication_script.")
        language = (args.get("language") or "python").strip().lower()
        table_id = args.get("table_id") or task.target_table
        filename = args.get("filename")
        if not self._replication_scripts and self.env.has_stata() and language != "stata":
            return {
                "status": "error",
                "message": "Stata is available; generate the primary regression script in Stata before producing other languages.",
            }
        relative_path = self._derive_script_path(language, table_id, filename)
        absolute_path = (task.working_dir / relative_path).resolve()
        path_key = str(absolute_path)
        existing_entry = self._replication_scripts.get(path_key)
        if not existing_entry and len(self._replication_scripts) >= 2:
            return {
                "status": "error",
                "message": "At most two replication scripts are allowed per task. Reuse or overwrite an existing script.",
                "scripts": list(self._replication_scripts.values()),
            }
        written_path = self.env.write_replication_script(relative_path, code)
        script_info = {
            "language": language,
            "table_id": table_id,
            "path": str(written_path),
            "relative_path": str(relative_path),
        }
        self._replication_scripts[path_key] = script_info
        self._result_valid = False
        logger.info(
            "write_replication_script recorded path=%s language=%s table_id=%s (total scripts=%s)",
            written_path,
            language,
            table_id,
            len(self._replication_scripts),
        )
        return {
            "status": "ok",
            "path": str(written_path),
            "language": language,
            "scripts_recorded": list(self._replication_scripts.values()),
        }

    def _validate(self, args: dict[str, Any], task: PreparedTask) -> dict[str, Any]:
        path = args.get("file_path") or task.result_path
        outcome = self.env.validate_result(path)
        self._result_valid = bool(outcome.get("valid"))
        return {"status": "ok" if self._result_valid else "error", "details": outcome}

    def _write_notes(self, args: dict[str, Any], task: PreparedTask) -> dict[str, Any]:
        path = args.get("file_path")
        content = args.get("content", "")
        if not path:
            raise ValueError("file_path is required for write_notes.")
        full_path = Path(path)
        if not full_path.is_absolute():
            full_path = task.working_dir / full_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content, encoding="utf-8")
        return {"status": "ok", "path": str(full_path), "bytes": len(content)}

    def _read_file(self, args: dict[str, Any]) -> dict[str, Any]:
        path = args.get("file_path")
        if not path:
            raise ValueError("file_path is required for read_file.")
        return {"status": "ok", "content": self.env.read_file(path)}

    def _derive_script_path(self, language: str, table_id: str | None, filename: str | None) -> Path:
        lang = (language or "python").strip().lower()
        subdir_map = {"python": "python", "stata": "stata"}
        ext_map = {"python": ".py", "stata": ".do"}
        subdir = subdir_map.get(lang, "other")
        default_ext = ext_map.get(lang, ".txt")
        if filename:
            resolved_filename = filename
        else:
            base = self._slugify(table_id or "table_script")
            resolved_filename = f"{base}{default_ext}"
        return Path("code") / subdir / resolved_filename

    def _slugify(self, value: str) -> str:
        text = value.strip() if value else ""
        text = re.sub(r"[^A-Za-z0-9._-]+", "_", text)
        return text or "table_script"

    def _end_task(self, args: dict[str, Any], task: PreparedTask) -> dict[str, Any]:
        if not self._result_valid:
            return {"status": "error", "message": "Cannot end task: result has not passed validation."}
        if len(self._replication_scripts) == 0:
            return {
                "status": "error",
                "message": "Cannot end task: no replication script found. Call write_replication_script to store a clean script under code/ (maximum two files).",
            }
        if self.env.has_stata() and not any(script["language"] == "stata" for script in self._replication_scripts.values()):
            return {
                "status": "error",
                "message": "Stata is available; you must save a Stata replication script via write_replication_script before ending the task.",
            }
        task_name = args.get("task_name") or task.task_name
        report = self.env.end_task(task_name, result_path=task.result_path)
        self.completed = True
        report["status"] = "task_completed"
        return report

    def _abort_task(self, args: dict[str, Any], task: PreparedTask) -> dict[str, Any]:
        self._aborted = True
        reason = args.get("reason", "no reason provided")
        return self.env.abort_task(args.get("task_name", task.task_name), reason=reason)

    # === formatting & parsing ===
    def _build_system_prompt(self) -> str:
        formatted_actions = "\n".join(
            f"- {spec.name}: {spec.description} Args: {spec.args}" for spec in self.ACTION_SPECS
        )
        schema = ", ".join(REQUIRED_RESULT_COLUMNS)
        return (
            "You are EconReplicationAgent, a meticulous research assistant for empirical economics.\n"
            "Respond with a JSON object that has keys 'thought' and 'action'. "
            "'action' must contain 'name' and 'args'.\n"
            "Never invent files—inspect what's available and write new ones when needed. "
            "The result file must use the schema columns: "
            f"{schema}\n"
            "Action list:\n"
            f"{formatted_actions}\n"
            "Rules:\n"
            "- Each task replicates a single table. Consolidate your final logic into a clean script inside code/ via write_replication_script.\n"
            "- Normally emit exactly one script; in rare cases you may keep two scripts total (e.g., Python + Stata). Never exceed two.\n"
            "- Regression tables should be produced with Stata when feasible; only use Python for post-processing/formatting if needed.\n"
            "- If Stata is available, your first replication script must be a Stata .do file saved via write_replication_script before any other language.\n"
            "- After saving the script, execute it (e.g., run_shell_command 'stata -b do code/<file>.do' or 'python code/<file>.py') to regenerate the outputs, then run validate_result.\n"
            "- You may only call end_task after a replication script exists and validate_result reports success.\n"
            "Always run validate_result before calling end_task. "
            "If validation fails you must fix issues and rerun."
        )

    def _build_task_prompt(self, task: PreparedTask) -> str:
        data_lines = "\n".join(f"- {path}" for path in task.data_files) if task.data_files else "None provided."
        return (
            f"PDF: {task.pdf_path}\n"
            f"Paper text file: {task.paper_text_path}\n"
            f"Target table: {task.target_table}\n"
            f"Data files:\n{data_lines}\n"
            f"Working directory: {task.working_dir}\n"
            f"Result path: {task.result_path}\n"
            "Use the available actions to interpret the table description, map data columns, write analysis code, "
            "and produce the requested table."
        )

    def _parse_action(self, content: str) -> dict[str, Any]:
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            json_block = self._extract_json_block(content)
            if not json_block:
                raise ValueError("Could not find JSON payload in the response.")
            data = json.loads(json_block)
        if "action" not in data or "name" not in data["action"]:
            raise ValueError("JSON must contain 'action' with 'name' and optional 'args'.")
        return {"name": data["action"]["name"], "args": data["action"].get("args", {}), "thought": data.get("thought", "")}

    def _extract_json_block(self, text: str) -> str | None:
        match = re.search(r"```json(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        return match.group(0).strip() if match else None

    def _format_observation(self, action_name: str, observation: dict[str, Any]) -> str:
        serialized = json.dumps(observation, ensure_ascii=False)
        if len(serialized) > self.observation_limit:
            serialized = serialized[: self.observation_limit] + "...[truncated]"
        return f"Observation for {action_name}: {serialized}"

    def _coerce_to_dataframe(self, payload: Any) -> pd.DataFrame:
        if isinstance(payload, pd.DataFrame):
            return payload
        if isinstance(payload, list):
            return pd.DataFrame(payload)
        if isinstance(payload, dict):
            if "rows" in payload:
                return pd.DataFrame(payload["rows"])
            return pd.DataFrame([payload])
        msg = (
            "write_to_csv/write_to_excel expects 'data' as a list of dict rows or a dict with a 'rows' key."
        )
        raise ValueError(msg)

    def _summarize_loaded_data(self, data: Any) -> dict[str, Any]:
        if isinstance(data, pd.DataFrame):
            preview = data.head(3).to_dict(orient="records")
            return {
                "type": "dataframe",
                "rows": int(data.shape[0]),
                "columns": list(map(str, data.columns)),
                "dtypes": {col: str(dtype) for col, dtype in data.dtypes.items()},
                "preview": preview,
            }
        if isinstance(data, dict):
            return {"type": "dict", "keys": list(data.keys())}
        return {"type": type(data).__name__, "repr": repr(data)[:200]}


__all__ = [
    "ActionSpec",
    "EconReplicationAgent",
    "EconEnvConfig",
    "EconReplicationEnv",
    "LLMClient",
    "LLMConfigurationError",
    "PreparedTask",
    "ReplicationTaskConfig",
]
