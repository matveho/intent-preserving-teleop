# Evaluation reports

This folder holds the compact, version-controlled reports for evaluation runs. Raw episode logs and ratings remain under the ignored `data/evaluation/` folder; each report links its source run folder and summarizes every recorded trial.

After completing the 20-trial evaluation, generate the Git-friendly Markdown and JSON summaries with:

```bash
python src/intent_preserving_teleop/evaluation.py report data/evaluation/<run-folder>
```

By default, reports are written to `report/evaluation/<run-folder>/report.md` and `report.json`. Commit the generated run folder with the final results.

Use `--output <path>` to choose a different report destination. Practice runs should be reported separately and labeled as practice.
