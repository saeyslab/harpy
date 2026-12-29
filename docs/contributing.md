# Development

## Storage internals

See [Metadata ownership and layout](development/metadata.md) for a schematic
overview of shared panels, element records and table metadata.

See [Storage writes and overwrite guarantees](development/storage.md) for the
shared storage architecture, whole-element versus component updates, and the
responsibilities of writers and the publication layer during recovery.

## Deprecations

See [Deprecating functions and parameters](development/deprecations.md) for
the warning, message and docstring that every deprecation in Harpy uses.

## Aggregation

See [How `DistributionAggregator` works](development/aggregation.md) for how
the median, quantiles, IQR and MAD of every instance are computed tile by tile,
and how the results are collected, and
[How `DistributionAggregator` uses histograms](development/histograms.md) for how
it counts the pixel values instead, for images of 32 bits or less.

See [How `MomentAggregator` works](development/moments.md) for how the count,
mean, variance and the other moments of every label are computed chunk by chunk,
and how the partial results are merged.

## Canonical centers

See [Canonical-center interoperability](development/canonical_centers.md) for
the contract for exchanging label-instance centers with downstream packages.

```{toctree}
:hidden: true

development/storage
development/metadata
development/deprecations
development/aggregation
development/histograms
development/moments
development/canonical_centers
```

## Setting up a development environment

First clone the GitHub repo and set it as the current directory:

```bash
git clone https://github.com/saeyslab/harpy.git
cd harpy
```

Install Harpy:

```bash
uv venv --python=3.12 # set python version
source .venv/bin/activate # activate the virtual environment
uv pip install -e '.[dev]' # use uv to pip install dependencies
python -c 'import harpy; print(harpy.__version__)' # check if the package is installed
# make changes
python -m pytest # run the tests
```

If you update the [pyproject.toml](../pyproject.toml), please also update the the [uv lock file](../uv.lock):

```bash
# update the lock file
uv lock
# check if lock file was updated correctly.
uv lock --check
```

This development environment is supported for:

- CentOS
- Ubuntu
- MacOS with an M1/M2 Pro
- Windows 11

Continuous integration will automatically run the tests on all pull requests.

## Type testing

Do a type test:

```
mypy --ignore-missing-imports src/
```

## Automated commit checks

After setting up each clone, install the Git hooks using the project's environment:

```bash
.venv/bin/pre-commit install
```

This installs both the commit and push hooks configured in `.pre-commit-config.yaml`.
Installing the Python package alone does not activate Git hooks. The hooks use the
pinned tool versions in the configuration, matching pre-commit.ci.

Run checks on the files you changed before committing:

```bash
.venv/bin/pre-commit run --files path/to/changed_file.py
```

If a hook modifies files, review the changes, stage them again, and retry the
commit. A failed check after automatic fixes is expected: the fixes need to be
included in the commit. Resolve any remaining reported lint errors manually.

To reproduce pre-commit.ci's checks across all tracked files, run:

```bash
.venv/bin/pre-commit run --all-files --show-diff-on-failure
```

Run this broader check when changing hook versions or investigating a CI failure,
since CI can report problems in files outside your commit.
