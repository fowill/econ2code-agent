# Inputs directory

Organize replication inputs using the default subfolders:

- `inputs/papers/` – source PDFs (one per task, named however you like).
- `inputs/data/<project>/` – datasets for each project. You can keep multiple files in each project folder.

The CLI automatically expands directories passed via `--data` or `--data-dir`, so you can point to
`inputs/data/project_001` and it will include every supported file inside (recursively).
