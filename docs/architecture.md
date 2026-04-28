# TAONext Architecture Document

**Version:** 2026-03-28 | **Status:** Internal Engineering Reference

---

## 1. System Overview

### What is TAONext?

TAONext is an agent-driven execution SDK for launching, monitoring, and orchestrating GPU training jobs on cloud compute backends. It replaces the monolithic TAO Core microservice stack (Flask API, MongoDB, Kubernetes operator) with a lightweight, skill-driven architecture where an LLM agent (Claude) acts as the control plane.

### What problem does it solve?

TAO Core requires a full microservice deployment (FTMS) to manage jobs: MongoDB for state, Flask for the API, Kubernetes CRDs for scheduling, and a tightly coupled network registry for model configs. This makes it difficult to:

- Add new models (requires upstream registry changes in TAO Core)
- Support non-TAO models (Cosmos Predict, physics checkers, Qwen captioning)
- Run multi-step pipelines with heterogeneous workloads (GPU training + CPU data processing)
- Operate without Kubernetes (local dev, Slurm clusters, direct cloud APIs)

TAONext solves these by:

1. **Decoupling model knowledge from execution** -- skills are self-contained packages with their own configs, defaults, and scripts
2. **Replacing FTMS with an SDK** -- direct API calls to compute backends (Lepton), no HTTP server or database server needed
3. **Making the LLM agent the orchestrator** -- the agent reads skill docs, generates plans, and drives execution step-by-step
4. **Supporting heterogeneous workloads** -- GPU training, CPU data processing, external API calls, and parallel batch jobs all use the same execution path

### How does it differ from TAO Core?

| Concern | TAO Core (FTMS) | TAONext |
|---------|-----------------|---------|
| Model registry | Hard-coded Python classes in `nvidia_tao_core` | Skill packages (`.md` + `config.json` + `defaults.json`) |
| State storage | MongoDB | SQLite (`tao_session_state.db`) |
| API layer | Flask REST API | Direct Python SDK calls |
| Job scheduling | Kubernetes CRDs / Lepton via FTMS | Direct Lepton API via `LeptonHandler` |
| Spec resolution | `infer_params.py` + `infer_data_sources.py` | `JobStore.resolve_spec_param()` + `_inject_datasets_into_specs()` |
| Container I/O | `container_handler.py` (inside container, depends on TAO Core) | `script_runner.py` (inlined via heredoc, depends only on `fsspec`) |
| Orchestration | User calls REST endpoints sequentially | LLM agent drives execution via Planner + agent_runner |
| Non-TAO models | Not supported | First-class via args-mode script runner |

---

## 2. Architecture Diagram

```
                              USER INTENT
                                  |
                                  v
                     +========================+
                     |     LLM Agent (Claude)  |
                     |   reads CLAUDE.md       |
                     |   reads skill .md docs  |
                     +========================+
                          |             ^
              generate_plan()      render_plan()
              execute_step()       get_job_status()
                          |             |
                          v             |
              +=======================+ |
              |       Planner         | |
              |  (tao_sdk/planner.py) | |
              +-----------+-----------+ |
                          |             |
                reads     |             |
                          v             |
              +=======================+ |
              |     Skill Bank        | |
              |  skill-bank/          | |
              |  +-- model/           | |
              |  |   +-- cosmos-rl/   | |
              |  |   +-- clip/        | |
              |  |   +-- cosmos-...   | |
              |  +-- workflow/        | |
              |  |   +-- deft-co...   | |
              |  +-- platform/        | |
              |  |   +-- lepton.md    | |
              |  +-- sdk/             | |
              |      +-- tao-exec..   | |
              +=======================+ |
                                        |
                          +-------------+
                          |
                          v
              +=======================+     +=======================+
              |    Agent Runner       |---->|    TaoExecutionSDK    |
              | (tao_sdk/             |     |    (tao_sdk/sdk.py)   |
              |  agent_runner.py)     |     +----------+------------+
              |                       |                |
              | - resolve env vars    |     +----------+------------+
              | - inline script_runner|     |    LeptonHandler      |
              | - auto-detect mounts  |     | (tao_sdk/handlers/    |
              | - build entrypoint    |     |  lepton.py)           |
              +=======================+     +----------+------------+
                                                       |
                              +------------------------+------------------------+
                              |                        |                        |
                              v                        v                        v
                    +-----------------+     +--------------------+    +------------------+
                    |   JobStore      |     |   Lepton API       |    |   JobMonitor     |
                    |   (SQLite)      |     |   (DGX Cloud)      |    |   (bg thread)    |
                    |   tao_sdk/      |     |                    |    |   tao_sdk/       |
                    |   job_store.py  |     |  create job        |    |   monitor.py     |
                    |                 |     |  get status/logs   |    |                  |
                    | - jobs table    |     |  get replicas      |    | - poll status    |
                    | - checkpoints   |     |  failure analysis  |    | - fire hooks     |
                    | - spec_params   |     |  cancel/delete     |    | - epoch tracking |
                    +-----------------+     +--------+-----------+    +------------------+
                                                     |
                                                     v
                                        +========================+
                                        |   Compute Backend      |
                                        |   (Lepton / DGX Cloud) |
                                        |                        |
                                        |  +------------------+  |
                                        |  | Container        |  |
                                        |  |                  |  |
                                        |  | script_runner.py |  |        +================+
                                        |  | (inlined heredoc)|  |<------>|  S3 Storage    |
                                        |  |                  |  |        |  (datasets,    |
                                        |  | OR               |  |        |   results,     |
                                        |  | container_handler|  |        |   checkpoints) |
                                        |  | (TAO Core)       |  |        +================+
                                        |  +------------------+  |
                                        |                        |        +================+
                                        |  +------------------+  |        |  Lustre/NFS    |
                                        |  | NFS/Lustre Mount |  |<------>|  (shared vol)  |
                                        |  +------------------+  |        +================+
                                        +========================+
```

### Data Flow Summary

```
User Intent --> Planner (reads skills) --> Plan JSON
Plan JSON --> Agent Runner --> SDK.create_job() --> LeptonHandler --> Lepton API --> Container
Container --> script_runner.py --> S3 download --> command --> S3 upload
Agent --> SDK.get_job_status() / get_job_logs() --> LeptonHandler --> Lepton API --> status/logs
```

---

## 3. Skill Architecture

### 3.1 Skill Types

There are four skill types, each stored under `skill-bank/{type}/`:

| Type | Purpose | Examples |
|------|---------|---------|
| **model** | Defines a trainable/runnable model: container image, spec schema, data sources, actions | `cosmos-rl`, `clip`, `cosmos-predict-2-5`, `qwen-caption`, `physics-checker` |
| **workflow** | Defines a multi-step pipeline composed of model skills and scripts | `deft-cosmos-rl`, `normal-train` |
| **platform** | Defines a compute backend: credentials, resource shapes, storage protocol | `lepton` |
| **sdk** | Documents the SDK's own API for the LLM agent to reference | `tao-execution-sdk` |

### 3.2 Skill Package Structure

Skills are directories (packages) or flat files. Packages are preferred for anything non-trivial:

```
model/cosmos-rl/
  cosmos-rl.md          # Frontmatter (YAML) + body (Markdown documentation)
  config.json           # Structured config: image, data_sources, actions, spec_params
  defaults-train.json   # Default spec for train action
  defaults-evaluate.json # Default spec for evaluate action
  scripts/
    analyze_gaps.py     # Python scripts inlined into containers at runtime

workflow/deft-cosmos-rl/
  deft-cosmos-rl.md      # Frontmatter + documentation
  config.json           # Stages definition (iteration pipeline)
  scripts/
    split_data.py       # Workflow-specific scripts
    merge_annotations.py
  prompts/
    caption_collision.txt  # Prompt templates for captioning

platform/lepton.md      # Flat file (frontmatter + docs)
sdk/tao-execution-sdk.md # Flat file (frontmatter + docs)
```

### 3.3 Key Config.json Fields (Model Skills)

Defined in each model's `config.json`:

| Field | Purpose |
|-------|---------|
| `network_arch` | Model identifier (matches TAO Core naming) |
| `container_image` | Docker image URI |
| `data_format` | Dataset format (e.g., `llava`) |
| `gpu_spec_key` | Dot-path into specs to read GPU count (e.g., `policy.parallelism.dp_shard_size`) |
| `entrypoint` | Container command + args template (TAO skills use `container_handler`) |
| `data_sources` | Per-action mapping: spec path --> dataset URI + path resolution |
| `spec_params` | Per-action inference functions for dynamic spec values (mirrors FTMS `infer_params.py`) |
| `actions` | Per-action script runner config: command, mode, inputs/outputs, args |
| `spec_shorthand_keys` | User-friendly name --> full spec dot-path (e.g., `dp_shard_size` --> `policy.parallelism.dp_shard_size`) |
| `args_mapping` | For non-TAO skills: template args with `{storage_root}` placeholders |
| `key_defaults` | Per-action default overrides applied on top of `defaults-{action}.json` |

### 3.4 Skill Loading

Skills are loaded lazily by the `SkillBank` class (`tao_sdk/planner.py`):

1. **Discovery order**: explicit path --> `TAO_SKILL_BANK_PATH` env var --> `tao-skill-marketplace` submodule --> `skill-bank/` fallback
2. **Loading**: `get_skill(type, name)` checks directory first, then `.md`, then `.yaml`
3. **Parsing**: `.md` files split on `---` fences; YAML frontmatter becomes the skill dict, body goes in `_body`
4. **Caching**: `_cache` dict prevents re-reading the same skill file
5. **Config.json**: loaded separately via `get_model_config(name)` or `get_workflow_config(name)`
6. **Defaults**: loaded via `get_default_specs(name, action)` -- tries `defaults-{action}.json` first, then `defaults.json`

### 3.5 TAO vs Non-TAO Skills

| Aspect | TAO Skill (e.g., cosmos-rl, clip) | Non-TAO Skill (e.g., cosmos-predict-2-5, qwen-caption) |
|--------|-----------------------------------|--------------------------------------------------------|
| Container entrypoint | `container_handler` from TAO Core | Custom command (e.g., `python run_text2world_batch.py`) |
| Spec format | Nested dict written as TOML/YAML config | Flat CLI args (`--arg value`) |
| Script runner mode | `config` (writes spec file, passes `{config_path}`) | `args` (builds CLI args from dict) |
| `data_sources` | Yes -- maps spec paths to dataset URIs | No -- uses `args_mapping` or `actions.args` |
| `spec_params` | Yes -- inference functions for output_dir, resume_model | No -- paths are explicit in args |
| `entrypoint` in config | TAO Core's `container_handler` command + args template | Custom command in `actions.{action}.command` |

**Does the distinction matter?** Only for the execution path. The planner, agent runner, and SDK handle both types transparently. The key switch is `script_runner.mode`: `config` for TAO models (spec file), `args` for non-TAO (CLI args). The agent does not need to know which type a skill is.

### 3.6 Adding a New Model Skill

1. Create directory: `skill-bank/model/{name}/`
2. Create `{name}.md` with YAML frontmatter:
   ```yaml
   ---
   name: my-model
   type: model
   network_arch: my-model
   prerequisites:
     required:
       - name: train_dataset_uri
         description: "Training dataset"
     optional:
       - name: eval_dataset_uri
         description: "Evaluation dataset"
   required_credentials:
     - name: HF_TOKEN
       source: secrets.json
   docker_env_vars:
     HF_TOKEN: {source: secrets.json, required: true}
   ---
   ```
3. Create `config.json` with:
   - `network_arch`, `container_image`
   - `actions` block with command, mode (`config` or `args`), inputs, outputs
   - `data_sources` if TAO model, or `args_mapping` if non-TAO
   - `spec_params` if the model needs dynamic spec resolution
   - `gpu_spec_key` pointing to the spec path that contains GPU count
   - `spec_shorthand_keys` for user-friendly overrides
4. Create `defaults-{action}.json` for each action with the full default spec
5. Add scripts under `scripts/` if the model has preprocessing/postprocessing steps
6. Test: `planner.generate_plan(network_arch="my-model", action="train", ...)`

### 3.7 Adding a New Workflow

1. Create directory: `skill-bank/workflow/{name}/`
2. Create `{name}.md` with frontmatter defining prerequisites
3. Create `config.json` with `stages.iteration` array. Each stage is one of:
   - **Action stage**: `{"name": "...", "action": "train", "skill": "cosmos-rl", "type": "gpu"}` -- delegates to a model skill
   - **Script stage**: `{"name": "...", "script": "path/to/script.py", "image": "...", "args": {...}, "inputs": {...}, "outputs": {...}}` -- runs a custom script
   - **Skill stage**: `{"name": "...", "skill": "physics-checker"}` -- uses a model skill's `args_mapping`
4. Add scripts under `scripts/` for CPU data processing stages
5. Define `parallel` on stages that can be parallelized (e.g., `"parallel": 8` for video generation)
6. Test: `planner.generate_plan(workflow="my-workflow", ...)`

---

## 4. Data Flow

### 4.1 Single-Step Plan (e.g., Evaluate cosmos-rl)

```
1. User: "Evaluate cosmos-rl on s3://bucket/eval"

2. Agent calls Planner.generate_plan():
   a. SkillBank loads model/cosmos-rl/cosmos-rl.md (frontmatter)
   b. SkillBank loads model/cosmos-rl/config.json
   c. SkillBank loads model/cosmos-rl/defaults-evaluate.json
   d. SkillBank loads platform/lepton.md (credentials check)
   e. Planner._build_action_step():
      - Merges defaults + spec_overrides
      - Resolves script_runner config from actions.evaluate
      - Resolves image from config.container_image
   f. Planner._resolve_prerequisites() checks eval_dataset_uri is provided
   g. Planner._check_credentials() verifies LEPTON_WORKSPACE_ID, LEPTON_AUTH_TOKEN
   h. Returns plan JSON with 1 step

3. Agent renders plan, user confirms

4. Agent calls execute_step(plan, step_id=1):
   a. agent_runner resolves docker_env_vars from secrets.json
   b. agent_runner generates job_id (UUID)
   c. agent_runner auto-detects Lustre volumes, creates Mount objects
   d. agent_runner inlines script_runner.py as heredoc in entrypoint
   e. SDK._inject_datasets_into_specs() resolves dataset paths via data_sources
   f. SDK resolves spec_params (output_dir, parent_model_folder)
   g. SDK._resolve_resource_shape() queries Lepton for matching GPU shape
   h. LeptonHandler.create_job() builds LeptonJob spec and submits
   i. JobStore records job metadata in SQLite

5. Inside the container:
   a. script_runner.py parses CLI args
   b. Downloads annotation file from S3 (or hits Lustre cache)
   c. Selectively downloads only referenced videos
   d. Writes TOML config with rewritten local paths
   e. Runs: cosmos-rl-evaluate --config /results/{job_id}/spec.toml
   f. Uploads results to S3

6. Agent monitors:
   a. sdk.get_job_status() polls Lepton API
   b. sdk.get_job_logs() fetches container logs
   c. Agent checks for "Execution status: PASS/FAIL"
```

### 4.2 Multi-Step Workflow (DEFT Pipeline)

The `deft-cosmos-rl` workflow has 10 iteration stages:

```
1. Agent calls Planner.generate_plan(workflow="deft-cosmos-rl"):
   - Reads workflow/deft-cosmos-rl/config.json
   - Builds 10 steps from stages.iteration:

   Step 1: gap_analysis       (CPU, script: analyze_gaps.py)
   Step 2: caption_generation  (CPU, skill: qwen-caption, action: caption)
   Step 3: split_data          (CPU, script: split_data.py)
   Step 4: video_generation    (GPU x8, skill: cosmos-predict-2-5, parallel: 8)
   Step 5: merge_outputs       (CPU, script: merge_annotations.py)
   Step 6: prep_physics_input  (CPU, script: prep_physics_input.py)
   Step 7: physics_filter      (GPU, skill: physics-checker)
   Step 8: data_merge          (CPU, script: merge_annotations.py)
   Step 9: training            (GPU, skill: cosmos-rl, action: train)
   Step 10: evaluation         (GPU, skill: cosmos-rl, action: evaluate)

   Each step has depends_on pointing to its predecessor.

2. Agent drives execution step-by-step:
   - execute_step(plan, step_id=1) -- gap analysis
   - Waits for completion, checks logs
   - execute_step(plan, step_id=2) -- caption generation
   - ... continues through all steps

3. Context flows via storage_root:
   - All steps share s3://{bucket}/sda/exp/iter_{N}/
   - Step outputs become inputs for downstream steps
   - prev_storage_root references the prior iteration
```

### 4.3 Parallel Steps (Video Generation x8)

```
1. Step 4 has parallel: 8 in the plan

2. Agent launches 8 jobs:
   for i in range(8):
       execute_step(plan, step_id=4,
                    extra_args={"split_id": i})

3. Each job resolves remaining {split_id} templates:
   input-json: s3://bucket/sda/exp/iter_1/splits/captions_split_3.jsonl
   output-dir: s3://bucket/sda/exp/iter_1/generated/split_3/

4. Agent polls all 8 jobs:
   statuses = [sdk.get_job_status(jid) for jid in job_ids]

5. If any fail, agent retries only the failed splits:
   execute_step(plan, step_id=4, extra_args={"split_id": failed_id})
```

---

## 5. Script Runner

**File:** `tao_sdk/script_runner.py`

The script runner is a lightweight job executor that gets inlined into containers at runtime via heredoc. It replaces TAO Core's `container_handler` for skill-based execution, removing the dependency on `nvidia_tao_core` being installed in the container.

### 5.1 Two Modes

**Config mode** (`--mode config`): For TAO-style models that read a spec file.
- Receives the full spec dict as JSON
- Downloads inputs from S3, rewrites spec paths to local
- Writes spec as TOML/YAML/JSON file
- Runs command with `{config_path}` substituted
- Uploads output directories to S3

**Args mode** (`--mode args`): For non-TAO scripts that take CLI arguments.
- Receives a flat dict of arg names to values
- Downloads inputs from S3, rewrites arg values to local paths
- Builds CLI: `command --arg1 value1 --arg2 value2`
- Uploads output paths to S3

### 5.2 I/O Handling

**S3 (no mount):**
- Downloads to `/results/{job_id}/inputs/{spec_key}/`
- Uploads from `/results/{job_id}/{output_key}/`

**Lustre/NFS (with mount):**
- Maps S3 paths deterministically: `s3://bucket/path` --> `/mnt/lustre/bucket/path`
- On cache hit: uses Lustre path directly (zero download)
- On cache miss: downloads from S3 to Lustre (persists for future jobs)
- Outputs write to Lustre first (fast), then upload to S3 (durable)

**Selective download:**
- When an input declares `"selective": "annotation_key"`, the runner:
  1. Parses the annotation JSON (already downloaded)
  2. Extracts referenced file paths (e.g., `video` field in each entry)
  3. Downloads only those files from S3
  4. Avoids downloading the entire dataset folder

### 5.3 Script Inlining

Scripts from the skill bank are not available inside containers. The agent_runner handles this:

1. `_build_script_runner_entrypoint()` reads `script_runner.py` source
2. Builds a heredoc that writes it to `/tmp/script_runner.py`
3. If the step has `script_source` (from a skill bank script), writes it to `/tmp/user_script.py`
4. Installs minimal dependencies: `pip install fsspec s3fs toml pandas`
5. Runs the script runner with all args baked into the command string

The entire container command is self-contained -- no external dependencies beyond what the base image provides plus the `pip install` line.

### 5.4 Credential Flow

Credentials never appear in plan files or script arguments. The flow:

1. `secrets.json` is loaded by the SDK at runtime
2. `agent_runner.execute_step()` resolves `docker_env_vars_needed` from the skill
3. Credentials are passed as container environment variables:
   - `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_ENDPOINT_URL` (for S3/fsspec)
   - `HF_TOKEN` (for HuggingFace model downloads)
   - `TAO_API_JOB_ID` (for TAO Core status reporting)
4. `script_runner.py` uses `fsspec` which reads `AWS_*` env vars automatically

---

## 6. Platform Abstraction

### 6.1 Lepton Handler

**File:** `tao_sdk/handlers/lepton.py`

The `LeptonHandler` is the only currently implemented backend. It manages the full job lifecycle on DGX Cloud Lepton:

| Method | Purpose |
|--------|---------|
| `create_job()` | Build LeptonJob spec (container, envs, resource shape, mounts, affinity) and submit |
| `get_tao_job_status()` | Map Lepton state (Queueing, Running, Completed, Failed) to TAO status |
| `get_job_logs()` | Fetch container logs from Lepton log collection API |
| `get_job_replicas()` | Get per-replica status (node, image pull, readiness) |
| `get_failure_analysis()` | Query Lepton's failure-analysis API for root cause (OOM, node events) |
| `delete_job()` | Cancel/delete a job |
| `get_tao_image_pull_secret()` | Auto-provision NGC image pull secret |
| `get_node_group_volumes()` | Query NFS/Lustre volumes from node group spec |
| `get_storage_permissions()` | Query path prefixes for volume mounts |
| `get_available_instances()` | List GPU resource shapes across node groups |

### 6.2 Resource Shape Resolution

The SDK auto-resolves resource shapes when not explicitly provided:

**GPU steps:**
1. Extract `num_gpus` from specs using `gpu_spec_key` (e.g., `policy.parallelism.dp_shard_size`)
2. Query `handler.get_available_instances()` for shapes matching that GPU count
3. Prefer `dedicated_node_group` if specified
4. Pick closest match (exact, then smallest >= requested)

**CPU steps:**
1. Query node group shapes for `cpu.*` shapes
2. Match against `cpu_shape_preference` list from platform skill: `[cpu.medium, cpu.large, cpu.small]`
3. Pick first match

### 6.3 Volume/Mount Auto-Detection

In `agent_runner._auto_detect_mounts()`:

1. `sdk.get_volumes()` queries node group for NFS/Lustre volumes
2. Priority: lustre > filestore > first available
3. `sdk.get_storage_permissions()` fetches the correct `path_prefix` for the volume
4. Creates a `Mount` object: `from="node-nfs:{name}"`, `path={prefix}`, `mount_path=/mnt/{name}`
5. Mount is added to `backend_details["mounts"]` for the Lepton job

### 6.4 Adding a New Platform

To add a new platform handler (e.g., Docker, Kubernetes, Slurm):

1. Create `tao_sdk/handlers/{platform}.py`
2. Implement the handler interface (these methods are called by `sdk.py`):

```python
class NewHandler:
    def create_job(self, image, network, action, cloud_metadata=None,
                   specs=None, job_id="", docker_env_vars=None,
                   resource_shape=None, num_nodes=1,
                   entrypoint=None, entrypoint_args=None,
                   mounts=None, **kwargs) -> object:
        """Submit a job. Return a job object."""

    def get_tao_job_status(self, job_id) -> str | None:
        """Return TAO status string or None for completed."""

    def normalize_status(self, raw_status) -> str:
        """Map None to 'Complete', pass through others."""

    def get_job_logs(self, job_id, tail_lines=None) -> str | None:
        """Fetch container logs."""

    def delete(self, job_id) -> bool:
        """Cancel/delete a job."""

    def get_job_name(self, job_id) -> str:
        """Return the backend-specific job name."""

    # Optional:
    def get_job_replicas(self, job_id) -> list[dict]: ...
    def get_failure_analysis(self, job_id) -> dict | None: ...
    def get_available_instances(self) -> dict: ...
    def get_job_message(self, job_id) -> str: ...
```

3. Register in `sdk.py._get_handler()`:
```python
def _get_handler(self, backend_type):
    if backend_type == "lepton":
        return self._lepton_handler
    if backend_type == "docker":
        return self._docker_handler
    raise NotImplementedError(...)
```

4. Create a platform skill: `skill-bank/platform/{name}.md` with credentials and resource defaults
5. The planner, agent_runner, and SDK will work without changes -- they dispatch through `_get_handler()`

---

## 7. What We Have Built (Completed)

### Core SDK (`tao_sdk/`)

- **`sdk.py`** -- `TaoExecutionSDK`: credential loading, job creation, status/log/replica queries, cancel, resource shape resolution (GPU and CPU), dataset injection into specs, spec_params resolution, cloud metadata construction
- **`handlers/lepton.py`** -- `LeptonHandler`: full Lepton API integration (jobs, logs, replicas, failure analysis, secrets, volumes, storage permissions, resource discovery)
- **`handlers/docker.py`** -- `DockerHandler`: local Docker execution with image pull/login, named container lifecycle, GPU device requests/NVIDIA runtime handling, direct logs/status/cancel, and SDK-local state messages
- **`planner.py`** -- `Planner` + `SkillBank`: skill loading (directory + flat file), config.json parsing, default spec resolution (action-specific + generic + config defaults), key_defaults, shorthand keys, prerequisite resolution, credential checking, single-step plan generation, multi-step workflow plan generation (action/script/skill stages), parallel step support, args template resolution with partial resolver, plan rendering and updating
- **`agent_runner.py`** -- `execute_plan()` + `execute_step()`: unified execution for all step types, script_runner entrypoint building (heredoc inlining), volume auto-detection, credential injection, template placeholder resolution with validation, SIGINT cancellation handler
- **`script_runner.py`** -- Container I/O runner: config mode (TOML/YAML/JSON), args mode (CLI), S3 download/upload via fsspec, selective download from annotations, Lustre/NFS cache with hit/miss handling, upload exclude patterns
- **`job_store.py`** -- `JobStore`: SQLite with WAL mode, jobs + checkpoints tables, parent-child relationships, spec_params inference function registry (output_dir, resume_model, parent_model_folder, etc.), migration from legacy JSON state file
- **`monitor.py`** -- `JobMonitor`: background daemon thread, status polling, hook dispatch (on_complete, on_error, on_epoch_milestone), epoch progress tracking from logs, state file persistence
- **`models.py`** -- `Job`, `JobStatus`, `Checkpoint`, `CredentialError` dataclasses

### Skill Bank

- **Model skills**: `cosmos-rl` (train + evaluate with script runner, data_sources, spec_params, defaults), `clip` (defaults), `cosmos-predict-2-5` (args-mode video generation), `qwen-caption` (args-mode captioning), `physics-checker` (config + scripts), `nim-embedding` (config)
- **Workflow skills**: `deft-cosmos-rl` (10-stage iteration pipeline with script/action/skill stages, parallel video generation), `normal-train` (single-step training)
- **Platform skills**: `lepton`, `local-docker` (documentation: credentials, resource defaults, storage, monitoring, failure modes)
- **SDK skills**: `tao-execution-sdk` (complete API reference with examples)
- **Scripts**: `analyze_gaps.py`, `split_data.py`, `merge_annotations.py`, `prep_physics_input.py`

### Agent Integration

- **`CLAUDE.md`**: Complete agent instructions -- planning protocol, prerequisite resolution, credential policy, execution protocol, monitoring protocol (status + logs truth table), state file schema

### End-to-End Verified Flows

- Single-step cosmos-rl training on Lepton with script runner (config mode)
- Single-step cosmos-rl evaluation on Lepton with script runner (config mode, selective download)
- Cosmos-predict-2-5 video generation (args mode, parallel splits)
- Resource shape auto-resolution (GPU and CPU)
- Lustre mount auto-detection and caching
- Job cancellation via SIGINT
- SQLite job store with spec_params resolution
- Plan generation for full DEFT workflow (10 stages)

---

## 8. What is Left (Roadmap)

### Immediate (DEFT Pipeline Completion)

1. **End-to-end DEFT iteration execution** -- The 10-stage pipeline plan generates correctly, but full end-to-end execution across all stages (with the agent driving step-by-step) needs validation. Individual stages (gap analysis, captioning, video gen, training, eval) work, but the full loop with inter-stage data flow has not been run as a complete iteration.

2. **Parallel step orchestration in agent_runner** -- `execute_step()` handles one job at a time. The agent must loop and call it N times for parallel steps (e.g., video generation x8). Consider adding `execute_parallel_step(plan, step_id, split_count)` to simplify this.

3. **Checkpoint tracking** -- `get_checkpoints()` is a stub. Need to list S3 results_dir contents to find checkpoint files and register them in the JobStore. Required for `resume_model` spec_param resolution across training iterations.

4. **Cross-iteration continual learning** -- The DEFT workflow has `continual_model: true` and `continual_dataset: true` in `iteration_defaults`. The planner does not yet wire parent_job_id between iterations so that spec_params can resolve `resume_model` and `parent_model_folder` across iterations.

### Near-term

5. **Error recovery and retry** -- The agent can retry failed steps manually, but there is no automatic retry logic. For the DEFT pipeline, partial failures in parallel steps (e.g., 2/8 video gen jobs fail) should be retryable without re-running successful splits.

7. **Init stages for DEFT** -- The workflow config has `stages.init` (zero-shot eval, optional SFT training, SFT eval) but `_build_workflow_steps()` only reads `stages.iteration`. Need to support init stages for bootstrapping before the iterative loop.

8. **Workflow state machine** -- Currently the agent manually tracks which step to execute next. A workflow executor that manages step dependencies, parallel fan-out/fan-in, and progress persistence would reduce agent complexity.

### Medium-term

9. **Kubernetes handler** -- For on-prem clusters. Would use K8s Job API instead of Lepton. The handler interface is already defined.

10. **Slurm handler** -- For HPC clusters. Would submit via `sbatch` and poll via `squeue`/`sacct`.

11. **Dataset management** -- Currently all dataset URIs are provided directly by the user. A dataset registry (similar to FTMS's dataset service) would allow referencing datasets by name.

12. **Artifact lineage** -- The JobStore tracks parent-child relationships, but there is no full lineage graph (which dataset + which checkpoint + which config produced which result). This is important for experiment reproducibility.

13. **Cost tracking** -- Lepton jobs consume GPU-hours. Tracking cost per job and per workflow iteration would help users optimize their experiments.

### Architectural Gaps

14. **No handler base class enforcement** -- `tao_sdk/handlers/base.py` exists but handlers do not formally inherit from it. The interface is implicit (methods called by `sdk.py`). Formalizing with an ABC would prevent drift as new handlers are added.

15. **Credential rotation** -- The SDK loads credentials once at init. Long-running sessions (hours-long DEFT pipelines) may need token refresh for Lepton auth tokens.

16. **Multi-workspace support** -- Currently one workspace per SDK instance. Cross-workspace workflows (e.g., training on one cluster, inference on another) would need handler-per-workspace routing.

---

## Appendix: Key File Paths

| Component | Path |
|-----------|------|
| SDK entry point | `/Users/arahmed/tao-sdk/tao_sdk/sdk.py` |
| Planner + SkillBank | `/Users/arahmed/tao-sdk/tao_sdk/planner.py` |
| Agent Runner | `/Users/arahmed/tao-sdk/tao_sdk/agent_runner.py` |
| Script Runner | `/Users/arahmed/tao-sdk/tao_sdk/script_runner.py` |
| Lepton Handler | `/Users/arahmed/tao-sdk/tao_sdk/handlers/lepton.py` |
| Job Store | `/Users/arahmed/tao-sdk/tao_sdk/job_store.py` |
| Job Monitor | `/Users/arahmed/tao-sdk/tao_sdk/monitor.py` |
| Data Models | `/Users/arahmed/tao-sdk/tao_sdk/models.py` |
| Agent Instructions | `/Users/arahmed/tao-sdk/CLAUDE.md` |
| Skill Bank Root | `/Users/arahmed/tao-sdk/tao-skill-marketplace/plugins/tao-claw-plugin/skills/tao-claw/skill-bank/` |
| cosmos-rl config | `.../skill-bank/model/cosmos-rl/config.json` |
| DEFT workflow config | `.../skill-bank/workflow/deft-cosmos-rl/config.json` |
| Lepton platform skill | `.../skill-bank/platform/lepton.md` |
| SDK skill | `.../skill-bank/sdk/tao-execution-sdk.md` |
