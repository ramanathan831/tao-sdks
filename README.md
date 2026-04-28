# TAO SDK

Agentic fine-tuning SDK for [NVIDIA TAO Toolkit](https://developer.nvidia.com/tao-toolkit). Express training intent in natural language, get a structured execution plan, and run it on cloud GPUs — all through a conversational interface powered by Claude Code.

## What is TAONext?

TAONext is the next-generation architecture for TAO Toolkit that separates **planning** from **execution**. Instead of manually configuring spec files and launching jobs, you describe what you want and the system handles the rest:

```
User: "Fine-tune CLIP on my holoscan dataset with 8 GPUs"
  → Agent parses intent
  → Planner generates a validated execution plan
  → User reviews and confirms
  → SDK submits the job to DGX Cloud
  → Monitor tracks progress and reports back
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Claude Code Agent                       │
│            (CLAUDE.md / SKILL.md instructions)              │
└──────────────┬──────────────────────────┬───────────────────┘
               │                          │
        ┌──────▼──────┐          ┌────────▼────────┐
        │   Planner   │◄────────►│   Skill Bank    │
        │             │          │  (marketplace)  │
        │ - parse     │          │                 │
        │ - generate  │          │ - workflow/     │
        │ - validate  │          │ - model/        │
        │ - render    │          │ - platform/     │
        └──────┬──────┘          │ - container/    │
               │                 │ - sdk/          │
               │ plan.json       └─────────────────┘
               │
        ┌──────▼──────┐
        │  SDK Core   │
        │             │
        │ - specs     │
        │ - images    │
        │ - creds     │
        │ - create_job│
        └──────┬──────┘
               │
        ┌──────▼──────┐         ┌─────────────────┐
        │  Backend    │────────►│  DGX Cloud /    │
        │  Handler    │         │  Lepton         │
        │  (Lepton)   │◄────────│  (GPU compute)  │
        └──────┬──────┘         └─────────────────┘
               │
        ┌──────▼──────┐
        │  Monitor    │──► tao_session_state.json
        │  (daemon)   │
        └─────────────┘
```

### Components

| Component | Module | Role |
|-----------|--------|------|
| **TaoExecutionSDK** | `tao_sdk.sdk` | Job creation, image resolution, credential management, backend routing |
| **Planner** | `tao_sdk.planner` | Converts intent to validated execution plans. No LLM calls — fully deterministic |
| **SkillBank** | `tao_sdk.planner` | Loads workflow, model, platform, and container skills from YAML |
| **JobMonitor** | `tao_sdk.monitor` | Background daemon thread for job polling and state persistence |
| **Agent Runner** | `tao_sdk.agent_runner` | CLI entrypoint for executing approved plans from JSON |
| **Models** | `tao_sdk.models` | Data classes: `Job`, `JobStatus`, `Checkpoint`, `CredentialError` |

### Skill Bank

Skills are YAML definitions that teach the agent about models, platforms, and workflows. They live in the [TAO Skill Marketplace](https://gitlab-master.nvidia.com/nvidia-tao-toolkit/tao-skills/tao-skill-marketplace) (included as a git submodule):

| Skill Type | Example | Purpose |
|-----------|---------|---------|
| **workflow** | `normal_train` | Defines the train → eval → export pipeline and prerequisites |
| **model** | `clip` | Model-specific defaults, hardware guidance, error patterns |
| **platform** | `lepton` | Backend credentials, failure modes, cloud storage protocol |
| **container** | `tao_pytorch` | Maps to TAO Toolkit container images on nvcr.io |
| **sdk** | `tao_execution_sdk` | SDK API surface, monitoring rules, spec shorthand mappings |

## Setup

### 1. Clone with submodules

```bash
git clone --recurse-submodules <repo-url> tao-sdk
cd tao-sdk
```

If already cloned:
```bash
git submodule update --init --recursive
```

### 2. Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]" --extra-index-url https://pypi.nvidia.com
```

This installs `nvidia-tao-core` from NVIDIA's PyPI registry.

### 3. Configure credentials

```bash
cp secrets.json.example secrets.json
# Edit secrets.json with your real values
```

Required:
- `LEPTON_WORKSPACE_ID` — your Lepton workspace
- `LEPTON_AUTH_TOKEN` — Lepton API token

Optional (for cloud storage):
- `NGC_KEY` — for pulling TAO container images
- `ACCESS_KEY`, `SECRET_KEY`, `S3_BUCKET_NAME`, `CLOUD_REGION` — for S3-compatible storage

### 4. Use with Claude Code

The SDK is designed to be used through Claude Code with the TAO Claw Agent skill:

```bash
# Install the skill from the marketplace
/plugin marketplace add ./tao-skill-marketplace
/plugin install tao-claw-plugin@tao-skills
```

Then just talk:

```
> Fine-tune CLIP on aws://my-bucket/train-data
> Use 8 GPUs and 5 epochs
> How's training going?
```

## Usage (Programmatic)

### Generate a plan

```python
from tao_sdk import TaoExecutionSDK, Planner

sdk = TaoExecutionSDK(creds_file="secrets.json")
planner = Planner(sdk)

plan = planner.generate_plan(
    intent="Fine-tune CLIP on medical imaging data",
    network_arch="clip",
    action="train",
    train_dataset_uri="aws://bucket/train",
    eval_dataset_uri="aws://bucket/val",
    platform="lepton",
    spec_overrides={"num_epochs": 5, "num_gpus": 4},
)

print(planner.render_plan(plan))
```

### Execute a plan

```bash
python -m tao_sdk.agent_runner plan.json secrets.json
```

### Monitor a job

```python
status = sdk.get_job_status(job_id)
logs = sdk.get_job_logs(job_id)
```

## Supported Models

Models are added as skill YAML files. Currently available:

- **CLIP** — Contrastive Language-Image Pre-training (SigLIP2 variant)

New models are added by creating a YAML skill in the marketplace's `skill-bank/model/` directory.

## Supported Platforms

- **Lepton** (DGX Cloud) — fully implemented
- **SLURM** — in-repo handler for SSH/sbatch/Pyxis execution
- **Local Docker** — in-repo handler for single-node Docker execution
- Kubernetes — planned

## Project Structure

```
tao-sdk/
├── pyproject.toml              # Package definition
├── secrets.json.example        # Credential template
├── CLAUDE.md                   # Agent instructions
├── tao_sdk/
│   ├── __init__.py             # Public API
│   ├── sdk.py                  # Core SDK (job creation, backend routing)
│   ├── planner.py              # Plan generation + skill bank
│   ├── monitor.py              # Background job monitor
│   ├── agent_runner.py         # CLI entrypoint
│   ├── models.py               # Data models
│   └── tests/                  # Unit tests
└── tao-skill-marketplace/      # Git submodule (skill bank)
    └── plugins/tao-claw-plugin/
        └── skills/tao-claw/
            ├── SKILL.md        # Agent skill definition
            └── skill-bank/     # Workflow, model, platform, container YAMLs
```
