# bot2 - ML Reinforcement Learning Bot

A PPO-based reinforcement learning agent for the go-towerfall game. This module provides the training infrastructure for training ML bots to play TowerFall through the game server API: a stepped vector environment and Stable-Baselines3's PPO as the learner.

For detailed architecture information, see [docs/architecture/bot.md](../docs/architecture/bot.md).

## Quick Start

### Installation

```bash
task bot2:install
```

### Running Training

Training runs on **stepped rooms**: training rooms that advance only when the
environment steps them, all rooms in one `POST /api/training/step` request per
step. The game server must be started with `TRAINING_STEP_API_ENABLED=true`;
without it, training fails at its first reset with a message naming the flag.

Start the game server with `task compose` (see the root README), which sets the
flag and gives the backend a free port:

```bash
task compose
```

`task be:run` also works, on port 4000 (bot2's default), if you set the flag
yourself: `TRAINING_STEP_API_ENABLED=true task be:run`. With `task compose`, point
bot2 at the backend URL the task prints, or at `DEPLOY_BACKEND_PORT` in
`.compose-deployment.env`:

```bash
export GAME_SERVER_HTTP_URL=http://localhost:<port>
export GAME_SERVER_WS_URL=ws://localhost:<port>/ws
export TOWERFALL_SERVER_URL=http://localhost:<port>   # read by the integration tests
```

Each environment step advances every room by `ticks_per_step` 20 ms ticks
(default 4, so 80 ms of sim time per decision); set it in the training config
(`ticks_per_step` in `config/training.yaml`). Training runs against a stationary
opponent; `opponent_model_id` must stay unset until self-play arrives.

Then start training using the CLI:

```bash
# Validate configuration
uv run python -m bot.cli config validate config/training.yaml

# Start training
uv run python -m bot.cli train start --config config/training.yaml

# Start training in background
uv run python -m bot.cli train start --background --config config/training.yaml

# Check training status
uv run python -m bot.cli train status

# Stop training gracefully
uv run python -m bot.cli train stop --run-id <run-id>
```

### Running Tests

```bash
# Run unit tests (no server required, excluding slow tests)
task bot2:test:unit

# Run only the slow unit tests: the Stable-Baselines3 learning tests.
# CI does not run these; run them in any change that touches the learner
# or its configuration and paste the result in the PR.
task bot2:test:unit:slow

# Run integration tests (requires a running server with TRAINING_STEP_API_ENABLED=true)
task bot2:test:integration

# Run all tests including slow tests
task bot2:test:all
```

### Running Checks

```bash
# Run all checks (lint, format, typecheck, unit tests)
task bot2:check

# Individual checks
task bot2:lint        # Linting with ruff
task bot2:lint:fix    # Auto-fix lint issues
task bot2:format      # Format code with ruff
task bot2:typecheck   # Type checking with ty
```

## CLI Commands

### Training

```bash
uv run python -m bot.cli train start --config config/training.yaml  # Start training
uv run python -m bot.cli train resume --run-id <id>                 # Resume from its last checkpoint
uv run python -m bot.cli train resume --checkpoint <file>.zip       # Resume from an SB3 checkpoint
uv run python -m bot.cli train status                               # Check status
uv run python -m bot.cli train stop --run-id <id>                   # Stop gracefully
uv run python -m bot.cli train list                                 # List all runs
```

### Models

```bash
uv run python -m bot.cli model list                     # List all models
uv run python -m bot.cli model show <model-id>          # Show model details
uv run python -m bot.cli model compare <id1> <id2>      # Compare models
uv run python -m bot.cli model evaluate <id>            # Play episodes vs the stationary opponent
uv run python -m bot.cli model export <id> --output model.zip  # Export model
```

### Configuration

```bash
uv run python -m bot.cli config validate config/training.yaml    # Validate config
uv run python -m bot.cli config generate config/new.yaml --preset quick  # Generate config
uv run python -m bot.cli config show config/training.yaml        # Show config
```

### Dashboard

```bash
uv run python -m bot.cli dashboard summary                       # Show generation metrics in terminal
uv run python -m bot.cli dashboard generate --output ./reports   # Generate HTML dashboard
uv run python -m bot.cli dashboard generate --format both        # Generate HTML and PNG files
uv run python -m bot.cli dashboard compare 0 1                   # Compare two generations side-by-side
```
