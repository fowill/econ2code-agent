"""Smoke tests for the econ replication CLI."""

from __future__ import annotations

import json
from pathlib import Path

from minisweagent.run import replication


def test_cli_uses_project_workdir(tmp_path, monkeypatch, capsys):
    papers_dir = tmp_path / "inputs" / "papers"
    data_dir = tmp_path / "inputs" / "data" / "MS1"
    papers_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = papers_dir / "paper.pdf"
    pdf_path.write_text("dummy pdf content", encoding="utf-8")
    (data_dir / "sample.csv").write_text("x,y\n1,2\n", encoding="utf-8")

    class DummyAgent:
        def __init__(self, client, env, **kwargs):
            self.env = env

        def run(self, task):
            assert "Table 3" == task.target_table
            return {"status": "ok", "working_dir": task.working_dir, "result_path": task.result_path}

    class DummyClient:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(replication, "LLMClient", DummyClient)
    monkeypatch.setattr(replication, "EconReplicationAgent", DummyAgent)

    exit_code = replication.main(
        [
            "--pdf",
            str(pdf_path),
            "--data",
            str(data_dir),
            "--table",
            "Table 3",
            "--provider",
            "openai",
            "--model",
            "dummy-model",
            "--project",
            "project_ms1",
        ]
    )

    assert exit_code == 0
    output = capsys.readouterr().out.strip()
    payload = json.loads(output)
    assert payload["status"] == "ok"
    assert Path(payload["working_dir"]).name == "project_ms1"
    assert (tmp_path / "runs" / "project_ms1").is_dir()
