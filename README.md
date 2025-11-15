# Econ Replication Agent

This repo repurposes mini-SWE-agent into a ready-to-run agent for empirical economics/finance replication. The agent ingests a paper PDF plus local datasets, plans Python/Stata code, generates the requested table, and refuses to stop until the standardized result schema passes validation.

## Layout

```
inputs/
  papers/            # store every paper PDF here
  data/<project>/    # project-specific folders containing csv/xlsx/dta/...
runs/                # project-specific working dirs (auto-created via --project)
config/              # optional llm_config.yaml (see config/llm_config.example.yaml)
src/minisweagent/    # agent, environment, tools, CLI entry points
```

`inputs/` and `runs/` are checked in with `.gitkeep` files so they are ready immediately.

## Quick start

```bash
micromamba activate Econ2Code    # all benchmarks/tests are run inside this env
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -e .

# configure LLM credentials (pick one method)
copy config\llm_config.example.yaml config\llm_config.yaml   # edit keys, or…
set OPENAI_API_KEY=sk-...    # same idea for ANTHROPIC_API_KEY / DEEPSEEK_API_KEY etc.

# stage your assets
copy your-paper.pdf inputs\papers\project_a.pdf
mkdir inputs\data\project_a
copy dataset.csv inputs\data\project_a\

# run (auto-creates runs/project_a)
econ-replication ^
  --pdf inputs/papers/project_a.pdf ^
  --data inputs/data/project_a ^
  --project project_a ^
  --table "Table IV" ^
  --provider openai ^
  --model gpt-4o-mini

# optional: override the working directory instead of using --project
econ-replication ^
  --pdf inputs/papers/project_a.pdf ^
  --data inputs/data/project_a ^
  --table "Table IV" ^
  --provider openai ^
  --model gpt-4o-mini ^
  --workdir runs/custom_override
```

Use either the `--project` form (which automatically chooses `runs/<project>`) or the explicit `--workdir` form—there is no need to pass both at once.

During the run the CLI will convert the PDF to text, iteratively call the action space (data loaders, code execution, file writers, validators), and write `replication_results.csv` under the chosen working directory. The final console output is a JSON blob that summarizes `status`, `result_valid`, `history`, and the saved result path.

You can invoke the same entry point via `python -m minisweagent.run.replication ...` if you prefer explicit module execution.

## CLI options

| Flag | Description |
|------|-------------|
| `--pdf` (required) | Path to the paper PDF. |
| `--data` | File **or directory** paths. Directories are scanned recursively for supported data files. |
| `--data-dir` | Additional directories containing datasets (same behavior as `--data` when pointed at folders). |
| `--project` | Logical project name; if `--workdir` is omitted, results are written under `runs/<project>`. |
| `--table` (required) | Target table identifier, e.g., `"Table 3 Panel A"`. |
| `--workdir` | Manual override for the working directory (otherwise derived from `--project`, default `runs/latest`). |
| `--result-path` | Optional explicit path for the standardized result file. |
| `--provider` | LLM provider (`openai`, `claude`, `deepseek`, `shubiaobiao`). |
| `--model` | Model name for the provider. |
| `--llm-config` | Override path to `llm_config.yaml` if not using env vars. |
| `--task-name` | Friendly identifier stored in the trajectory. |
| `--max-steps` | Maximum agent steps before aborting (default 30). |
| `--observation-limit` | Characters of each observation echoed back to the LLM. |

## Result schema

`minisweagent/tools/result_checker.py` enforces a single CSV/XLSX schema:

```
TableID, Panel, ColumnID, VariableName, DisplayName,
VariableSuffix, Coef, StdErr, tStat, PValue,
Significance, FixedEffects, Observations, R2
```

- `Coef`, `StdErr`, `tStat`, `PValue`, and `R2` must be numeric.
- `Observations` must be integer-parsable.
- Other columns are stored as strings (empty string if missing).

The agent keeps running until `validate_result` succeeds, so downstream evaluation always receives a consistent file.

## Tests

Run the smoke tests before submitting a PR:

```bash
micromamba activate Econ2Code
pytest tests/test_replication_cli.py
```

The test suite exercises the `econ-replication` CLI (with stubbed models) to ensure project-scoped working directories and argument parsing continue to behave.

## Configuration & extensions

- **LLM credentials** – either fill `config/llm_config.yaml` using the provided example or set env vars (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`, `SHUBIAOBIAO_API_KEY`). Custom `base_url` values are also supported.
- **Stata integration** – set `STATA_BINARY` to your local executable if you expect to run `.do` files; otherwise the agent stays in Python.
- **Working directories** – `--workdir` can point anywhere; each directory stores `paper_text.txt`, intermediate scripts, and outputs so you can inspect what the agent executed.
- **Custom actions** – implementations live in `src/minisweagent/mini_env.py`. Add new helpers there and register them in `EconReplicationAgent.ACTION_SPECS` when expanding the toolkit.

## FAQ

1. **Where do I put inputs?** Anywhere works, but `inputs/` keeps the repo tidy and aligns with the default instructions.
2. **How do I inspect generated code?** Check the chosen `--workdir`; the agent writes any Python/Stata scripts it executes plus the final CSV/XLSX.
3. **Can I emit Excel instead of CSV?** Yes—use the `write_to_excel` action (or call `EconReplicationEnv.write_to_excel`) and then run `validate_result` on the `.xlsx` path.

## Credits

This project keeps the simple control flow of mini-SWE-agent while adding PDF extraction, multi-format data loading, schema validation, and an econ-specific action space. Feel free to fork and extend it for your replication workloads.
