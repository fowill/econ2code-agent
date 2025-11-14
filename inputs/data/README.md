# Data storage

Place datasets in project-specific subdirectories under this folder:

```
inputs/data/project_001/
    panel.csv
    controls.dta
```

When invoking `econ-replication`, pass the subdirectory via `--data inputs/data/project_001`
or `--data-dir inputs/data/project_001` and the CLI will automatically load every supported file.
