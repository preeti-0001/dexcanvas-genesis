"""The five MinFinger experiments. Each module exposes ``run(...)`` and writes its tables,
figures and a ``manifest.json`` (parameters, seeds, versions) to an output directory.

Nothing here fabricates data: every number in a result file is computed from the trajectories,
labels or rollouts handed in. Experiments that need Genesis / torch say so and stop with a
clear message when they are missing.
"""
