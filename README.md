# robot-world-models

A reproducible MuJoCo research testbed for learning and evaluating a small quadrotor world model and sampling-based planner.

![CI](https://github.com/couplet-physical-ai/robot-world-models/actions/workflows/ci.yml/badge.svg) ![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)

Created at [Exowatt](https://exowatt.com).

**Simulation only.** This export contains only a self-authored quadrotor model whose parameters are illustrative assumptions. The model is generated in code and runs only inside MuJoCo. No flight controller, offboard transport, real robot, real telemetry, site map, vendor asset, model checkpoint, or previously generated result is included. It cannot reach or control hardware and does not establish flight safety or sim-to-real validity.

## Quick start

Requires Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), and a CPU. Dependencies are downloaded separately from their public package sources; no trained weights or simulator assets are bundled.

```console
uv sync --locked
uv run --locked pytest -q
uv run python -m robot_world_models.quadrotor --help
```

The built-in module CLI exposes local collection, training, evaluation, and plotting modes. See `uv run python -m robot_world_models.quadrotor --help` for options. Each run writes output to a caller-selected local directory; generated output is not source data and should not be committed without review.

## Configuration

Use the experiment CLI's `--help` for commands and options. The MuJoCo scene is constructed from code; the assumed quadrotor parameters and synthetic disturbances are defined in `robot_world_models.quadrotor.env`. Results are about this model only.

## License and contributing

Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Contributions must be DCO-signed (`git commit -s`); see [CONTRIBUTING.md](CONTRIBUTING.md). Report security issues through [private vulnerability reporting](https://github.com/couplet-physical-ai/robot-world-models/security/advisories/new).
