# Advanced Usage

This guide covers advanced topics such as batch processing, cluster submission, and hardware configuration.

## Batch Processing

`qmri-neuropipe` provides built-in support for processing multiple subjects in parallel using the `-j / --jobs` flag.

### Basic Parallel Execution
To process multiple subjects locally:
```bash
qneuro run --config config.yaml -p sub-01 -p sub-02 --jobs 4
```
This will run 4 subjects concurrently.

### Using a Subjects File
For large batches, use a subjects file instead of listing IDs on the command line:

```bash
qneuro run --config config.yaml --subjects-file subjects.txt --jobs 8
```

The `subjects.txt` file format is simple:
```
sub-001, ses-01
sub-002, ses-01
sub-003
```
(Session is optional)

### Timeouts and Retries

Two optional settings bound each subject in a parallel run (`--jobs` 2 or
more). Both are off by default; a subject then runs once with no time limit.

```yaml
parallel:
  timeout_hours: 12   # stop a subject that runs longer than this
  retries: 1          # run a failed or timed-out subject once more
```

| Key | Default | Meaning |
| --- | --- | --- |
| `parallel.timeout_hours` | none | Hours one subject/session may run. Over the limit, the subject's worker **and every tool it started** (FSL, ANTs, MRtrix, ...) are stopped (SIGTERM, then SIGKILL after 10 s), and the subject is reported as failed with `timed_out: true`. |
| `parallel.retries` | `0` | Extra attempts for a subject that failed or timed out. Retries run after the other subjects in the batch finish. With `skip_existing: true`, a retry reuses the steps the failed attempt completed. |

What you see:

- **Log:** each retry is logged as a warning (`... failed on attempt 1 of 2; retrying`), each timeout and final failure as an error.
- **Run summary:** failed subjects list `attempts` and, for timeouts, `timed_out`.
- **Provenance:** when either setting is used, each subject's
  `logs/<log name>_provenance.json` has `runtime.scheduler`: the attempt
  number, `max_attempts`, `timeout_hours`, and the reason for each earlier
  attempt. A subject stopped by a timeout cannot write its own provenance;
  the retry that follows records the timeout.

Notes:

- With `timeout_hours` set, each subject runs in its own fresh process
  (`spawn` start method). Start-up adds a few seconds per subject.
- These settings apply to local parallel runs. A single-subject run
  (`--jobs 1`) and HTCondor jobs are not limited; for HTCondor use
  `max_retries` and `periodic_remove` in the submit file.
- Pick a timeout well above your slowest normal subject (eddy and
  FreeSurfer can take many hours).

## HTCondor Submission

To generate submit files for an HTCondor cluster instead of running locally, use the `--submit` flag.

```bash
qneuro run --config config.yaml --subjects-file subjects.txt --submit
```

This will create `submit_qmri_sub-XXX.sub` files in your output directory (or working directory). You can then submit them using `condor_submit`.

## Hardware Configuration

### CPU Configuration
- `--n-cpus`: Controls how many threads *each pipeline instance* uses (e.g., for ANTs, MRtrix).
- `--omp-nthreads`: Explicitly sets `OMP_NUM_THREADS`. If not set, it defaults to `n_cpus`.

**Recommendation for Clusters:**
Set `--n-cpus` to the number of Cores requested per job.

### GPU Configuration
To enable GPU acceleration (e.g., for `eddy_cuda`):

```bash
qmri-neuropipe ... --use-gpu
```

#### Multi-GPU processing
If you have multiple GPUs on a single node (or local machine) and want to distribute jobs across them:

```bash
qmri-neuropipe ... --jobs 4 --gpu-ids "0,1,2,3"
```
The pipeline will automatically assign each parallel worker a specific GPU ID in a round-robin fashion.
- Worker 1 -> GPU 0
- Worker 2 -> GPU 1
- ...
- Worker 5 -> GPU 0

This ensures optimal utilization of multi-GPU resources.

## Resuming From a Step

With `skip_existing: true`, existing derivatives are reused. Set `rerun_from_step` in the relevant workflow block to force that step and all later steps while keeping earlier cached outputs.

```yaml
dmri:
  preprocessing:
    rerun_from_step: eddy

anat:
  preprocessing:
    rerun_from_step: normalization

relaxometry:
  preprocessing:
    rerun_from_step: motion_correction
```

The aliases `force_from_step`, `start_at_step`, and `resume_from_step` are also accepted. See the configuration reference for the full list of common step aliases.

## Optional Extras

Install optional features via extras:

```bash
pip install -e .[all]
pip install -e .[amico]
pip install -e .[nifreeze]   # NiFreeze/SHORELine motion correction; Python >= 3.12
pip install -e .[pyafq]
pip install -e .[tracker]
pip install -e .[reporting]
```

See the [Tool Reference](../../tool_reference.md) for per-step tool lists and config keys.
