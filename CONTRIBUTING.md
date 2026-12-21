# Contributing

Create a short-lived branch from the current base and use a pull request for review. Keep notebook changes focused on the relevant experiment. Include the dataset version, validation selection criterion, environment and test commands with an experiment change.

```sh
python -m pipeline check
python -m unittest discover -s tests -v
git diff --cached --stat
```

Keep credentials, generated downloads, training directories and temporary files local. The supplied NGD frames and grouped export are versioned inputs. See [checkpoint distribution](documentation/pipeline.md#checkpoints) for sharing a selected model.
