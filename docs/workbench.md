# qNeuro Workbench

The Workbench is a local app for running the pipeline, viewing images, and
reviewing QC. Start it with:

```bash
qneuro workbench            # desktop window
qneuro workbench --browser  # in your web browser at http://127.0.0.1:8051
```

It accepts connections only from this computer.

## Pipeline tab: jobs

Fill in the run configuration and press **Run pipeline** or **Dry run**. Each
press adds a job to a queue; jobs run one at a time, in the order you added
them. You can keep adding jobs while one runs.

| Control | What it does |
| --- | --- |
| **Jobs** table | The ten most recent jobs: when queued, participant, Run or Dry run, status, exit code |
| **Job** list | Pick a job to show its log. Empty = the running job, or the latest one |
| **Cancel job** | Removes the selected job if it is waiting, or stops it if it is running (with every tool it started). With no job selected, stops the running job |

Status values: `queued`, `running`, `finished`, `failed`, `cancelled`, and
`interrupted` (the Workbench closed while the job was queued or running).

**Saved logs.** Every job is saved in the derivatives directory you entered:

```text
<derivatives>/logs/workbench/
  20261210-130512_sub-01_ses-02_a1b2c3.log    command line + all output
  20261210-130512_sub-01_ses-02_a1b2c3.json   status, times, exit code
```

The list shows these saved jobs too, so earlier runs stay visible after the
Workbench restarts. Jobs started from the QC tab are listed the same way.

## QC tab: infQC decisions

Record Keep or Exclude, with a reason, for flagged diffusion volumes, then
**Save decisions**, **Dry run with decisions**, or **Run diffusion with
decisions** (the run is queued in the Pipeline tab).

Enter your name in **Reviewer** first; the Workbench keeps it for the rest of
the browser session. Each saved decision file
(`<report>-<id>_decisions.json`) records:

| Field | Content |
| --- | --- |
| `reviewer` | The name entered in Reviewer |
| `created_at` | When the decisions were saved (UTC) |
| `decisions`, `excluded` | Each decision and the resulting excluded volumes |
| `report`, `baseline` | The infQC report and settings the decisions apply to |

These are format version 2. Every save writes a new file, so earlier reviews
are kept. Version 1 files (no reviewer or time) still open and run.

## Viewer: ROI masks

ROIs drawn in the viewer are saved on the base image's grid. The file is
written next to the target and moved into place when complete, so a failed
save never damages an existing ROI.
