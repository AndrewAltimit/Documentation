---
layout: docs
title: "AI/ML: Production Pipelines & Automation"
description: "Running ComfyUI unattended: the API workflow format, a client that survives lost connections and restarts, sweeps, queue control, provenance, and one worker per GPU."
permalink: /docs/ai-ml/production-pipelines.html
---

A workflow that makes one good image by hand is a prototype. A production pipeline takes a list of jobs, runs them unattended, survives failures, and files every output with enough information to make it again. This page builds one for ComfyUI: a client of about 80 lines, the reasons behind its less obvious parts, and what changes when you add more GPUs. It assumes you can build a workflow in the [ComfyUI Guide](comfyui-guide.html), which also has a minimal one-shot client if that is all you need.

Endpoint behavior described here was checked against the ComfyUI source in December 2026 (development version 0.50).

```mermaid
flowchart LR
    subgraph Client["Pipeline client"]
        Src["Job list<br/>CSV, sweep, API"] --> Fill["Fill template,<br/>derive job id"]
        Fill --> Sub["Submit<br/>(few in flight)"]
        Res["Fetch outputs"] --> Post["Sidecar,<br/>manifest"]
    end
    subgraph Server["ComfyUI server"]
        Q["Queue"] --> Exec["Graph executor<br/>(with cache)"]
        Exec --> Hist["History"]
    end
    Sub -->|POST /prompt| Q
    Exec -.->|WebSocket events| Res
    Hist -->|GET /history, /view| Res
```

The alternative is to write the pipeline directly on Hugging Face **diffusers**. That is easier to embed in a Python service and to unit-test, but each workflow has to be rebuilt in code instead of exported.

## The API-Format Workflow

ComfyUI saves workflows in a UI format that records positions, links and widget layout. The `/prompt` endpoint takes a different **API format**: a flat JSON object keyed by node id. Export it with **Export (API)** in the workflow menu.

```json
{
  "3": {
    "class_type": "KSampler",
    "inputs": {
      "seed": 12345, "steps": 30, "cfg": 7.0,
      "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0,
      "model": ["4", 0], "positive": ["6", 0],
      "negative": ["7", 0], "latent_image": ["5", 0]
    },
    "_meta": { "title": "Main Sampler" }
  },
  "6": {
    "class_type": "CLIPTextEncode",
    "inputs": { "text": "a mountain lake at dawn", "clip": ["4", 1] },
    "_meta": { "title": "Positive" }
  }
}
```

An input is either a **literal** (`"steps": 30`), which you can parameterize, or a **link** (`"model": ["4", 0]`, meaning output 0 of node 4), which you leave alone unless you are rewiring the graph. Node ids are renumbered when a workflow is rebuilt, but `_meta.title` is whatever you named the node in the editor. Name the nodes you intend to change and look them up by title:

```python
import copy

def set_inputs(template: dict, changes: dict) -> dict:
    """changes maps (node title, input name) to a value. Returns a new workflow."""
    workflow = copy.deepcopy(template)          # never mutate the shared template
    for (title, name), value in changes.items():
        hits = [n for n in workflow.values() if n.get("_meta", {}).get("title") == title]
        if len(hits) != 1 or name not in hits[0]["inputs"]:
            raise KeyError(f"{title!r}.{name}: {len(hits)} matching nodes")
        hits[0]["inputs"][name] = value
    return workflow
```

## The ComfyUI Server API

HTTP and WebSocket share the UI's port, 8188 by default. Every route is also served under an `/api` prefix.

| Endpoint | Purpose |
|----------|---------|
| `POST /prompt` | Queue a workflow; returns `prompt_id`, `number` and `node_errors` |
| `GET /ws?clientId=...` | Execution and progress events |
| `GET /api/jobs/{id}` | One job, whatever its state; 404 if the server has never heard of it |
| `GET /api/jobs` | All jobs, with `status`, `sort_by`, `limit` and `offset` |
| `POST /api/jobs/{id}/cancel` | Cancel a job whether pending or running |
| `GET /history/{id}` | Output files and messages of a finished job |
| `GET /view` | Download a file (`filename`, `subfolder`, `type`) |
| `POST /upload/image`, `/upload/mask` | Upload inputs |
| `GET /object_info` | Inputs, types, defaults and allowed values of every installed node |
| `GET /system_stats` | Versions, devices, VRAM |
| `POST /free` | `{"unload_models": true, "free_memory": true}` releases VRAM |

The jobs routes are recent. Older clients do the same work with `GET /queue`, `POST /queue` with `{"delete": [id]}` for pending jobs, and `POST /interrupt` for the running one.

### Submitting a Prompt

Besides `prompt` and `client_id`, the body of `POST /prompt` accepts:

| Field | Effect |
|-------|--------|
| `prompt_id` | Your own job id, a lowercase hyphenated UUID |
| `front` | `true` puts the job at the head of the queue |
| `number` | Explicit priority; lower runs first |
| `extra_data` | Passed to execution, for example metadata to embed in outputs |
| `partial_execution_targets` | Run only these output nodes |

A **400** means validation failed: a missing link, a value out of range, an unknown node class, or a model file that is not installed. `node_errors` names the node and input. The same graph will fail the same way again, so report it and do not retry.

Anything else that goes wrong is ambiguous. If the connection drops after you send the request, you cannot tell whether the job was queued.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 330" role="img" aria-label="Two sequences after a lost response: a blind retry runs the job twice, a check by job id does not">
  <defs><marker id="rt-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0 0L10 5L0 10z"/></marker></defs>
  <text class="th" x="30" y="18">Blind retry</text>
  <text class="t2" x="70" y="44" text-anchor="middle">client</text>
  <text class="t2" x="300" y="44" text-anchor="middle">ComfyUI</text>
  <path class="edge" d="M70 52V300"/>
  <path class="edge" d="M300 52V300"/>
  <path class="s1" d="M74 82H286" marker-end="url(#rt-a)"/>
  <text x="185" y="75" text-anchor="middle">POST /prompt, id 7f3…</text>
  <rect class="w1" x="292" y="82" width="16" height="70" rx="2"/>
  <path class="s2 dash" d="M286 112H190"/>
  <text class="th" x="180" y="116" text-anchor="middle">×</text>
  <text class="t2" x="86" y="136">response lost, timeout</text>
  <path class="s1" d="M74 172H286" marker-end="url(#rt-a)"/>
  <text x="185" y="165" text-anchor="middle">POST /prompt, id 7f3…</text>
  <rect class="w2" x="292" y="172" width="16" height="70" rx="2"/>
  <text class="t2" x="284" y="214" text-anchor="end">queued and run again</text>
  <text class="t2" x="30" y="320">Two runs, two sets of files, one id.</text>
  <text class="th" x="390" y="18">Look, then retry</text>
  <text class="t2" x="430" y="44" text-anchor="middle">client</text>
  <text class="t2" x="660" y="44" text-anchor="middle">ComfyUI</text>
  <path class="edge" d="M430 52V300"/>
  <path class="edge" d="M660 52V300"/>
  <path class="s1" d="M434 82H646" marker-end="url(#rt-a)"/>
  <text x="545" y="75" text-anchor="middle">POST /prompt, id 7f3…</text>
  <rect class="w1" x="652" y="82" width="16" height="160" rx="2"/>
  <path class="s2 dash" d="M646 112H550"/>
  <text class="th" x="540" y="116" text-anchor="middle">×</text>
  <text class="t2" x="446" y="136">response lost, timeout</text>
  <path class="s1" d="M434 172H646" marker-end="url(#rt-a)"/>
  <text x="545" y="165" text-anchor="middle">GET /api/jobs/7f3…</text>
  <path class="s1" d="M646 204H434" marker-end="url(#rt-a)"/>
  <text x="545" y="197" text-anchor="middle">200, status in_progress</text>
  <text class="t2" x="644" y="232" text-anchor="end">nothing resubmitted</text>
  <text class="t2" x="390" y="320">404 would mean: never arrived, safe to send.</text>
</svg>
<figcaption>A client-chosen <code>prompt_id</code> does not make <code>POST /prompt</code> idempotent. The server queues whatever arrives, including a second job with the same id. What the id buys you is the ability to ask first.</figcaption>
</figure>

### Tracking Progress

The WebSocket streams events for your `client_id`:

| Event | Meaning |
|-------|---------|
| `execution_start`, `execution_cached` | Started; which nodes were reused from cache |
| `executing` | A node started. With `node: null`, the job has finished and its history is written |
| `progress` | Step `value` of `max` in the active node |
| `executed` | A node produced output; file names appear here |
| `execution_success`, `execution_error`, `execution_interrupted` | How the job ended |
| binary frame | Live preview image |

Three details cause most of the bugs in home-made clients:

- **Connect before you submit.** A fully cached job can finish before a late connection opens.
- **Wait for both endings.** `execution_success` tells you the outcome, but the server sends it *before* it writes the history entry. A client that reads `/history/{id}` at that moment sometimes finds nothing. The `executing` event with `node: null` follows after the write. Take the outcome from the first and the go-ahead from the second.
- **Do not trust the socket alone.** Events sent while you are disconnected are lost. After a reconnect, or after a long silence, ask `GET /api/jobs/{id}` for each job you think is running.

### A complete client

```python
import json
import random
import time
import urllib.error
import urllib.request
import uuid
from collections import deque
from urllib.parse import urlencode

import websocket  # pip install websocket-client

SERVER = "127.0.0.1:8188"
CLIENT_ID = str(uuid.uuid4())
ENDINGS = {"execution_success", "execution_error", "execution_interrupted"}


class GraphError(Exception):
    """The server rejected the workflow. Retrying cannot help."""


def call(path: str, payload: dict | None = None) -> bytes:
    body = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://{SERVER}{path}", data=body,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def job_id_for(params: dict) -> str:
    """The same parameters always give the same id, even in another process."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(params, sort_keys=True)))


def is_known(job_id: str) -> bool:
    try:
        call(f"/api/jobs/{job_id}")
        return True
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise


def submit(workflow: dict, job_id: str, attempts: int = 5) -> None:
    for i in range(attempts):
        try:
            if i > 0 and is_known(job_id):      # the lost request did arrive
                return
            call("/prompt", {"prompt": workflow, "client_id": CLIENT_ID, "prompt_id": job_id})
            return
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code == 400:
                raise GraphError(e.read().decode()) from e
            if i == attempts - 1:
                raise
            time.sleep(random.uniform(0, min(30, 2 ** i)))   # backoff with full jitter


def run(jobs: dict[str, dict], max_in_flight: int = 3):
    """Yield (job id, ending, detail) as each job finishes."""
    ws = websocket.create_connection(f"ws://{SERVER}/ws?clientId={CLIENT_ID}", timeout=600)
    waiting, active = deque(jobs), {}
    while waiting or active:
        while waiting and len(active) < max_in_flight:
            job_id = waiting.popleft()
            active[job_id] = ("unknown", {})
            try:
                submit(jobs[job_id], job_id)
            except GraphError as e:
                del active[job_id]
                yield job_id, "rejected", {"error": str(e)}
        if not active:
            continue
        message = ws.recv()
        if isinstance(message, bytes):          # preview image
            continue
        event = json.loads(message)
        data = event.get("data", {})
        job_id = data.get("prompt_id")
        if job_id not in active:
            continue
        if event["type"] in ENDINGS:
            active[job_id] = (event["type"], data)
        elif event["type"] == "executing" and data["node"] is None:
            yield job_id, *active.pop(job_id)   # history is written: safe to fetch


def outputs(job_id: str):
    """Yield (file record, bytes) for every file the job saved."""
    entry = json.loads(call(f"/history/{job_id}"))[job_id]
    for node in entry["outputs"].values():
        for group in node.values():             # "images", "audio", ...
            for f in group if isinstance(group, list) else []:
                if isinstance(f, dict) and "filename" in f:
                    query = urlencode({k: f[k] for k in ("filename", "subfolder", "type")})
                    yield f, call(f"/view?{query}")
```

`ws.recv()` gives up after ten minutes of silence. Treat that exception as "reconcile", not "failed": look up every active job, then carry on.

### Validating Against Node Schemas

`/object_info` lists the allowed values of every input, including the checkpoints, samplers and schedulers actually installed. Read it once at startup, and a typo in row 400 of a job list is reported before row 1 runs:

```python
info = json.loads(call("/object_info"))

def allowed(node_class: str, name: str) -> set:
    spec = info[node_class]["input"]["required"][name]
    return set(spec[1]["options"] if spec[0] == "COMBO" else spec[0])   # new and old style

ok = allowed("CheckpointLoaderSimple", "ckpt_name")
```

## Batches and Sweeps {#batch-generation}

There are two ways to make many images. **In-graph** batching (`batch_size` on the empty latent) uses the GPU best, but all images share one prompt and must fit in memory together. **Job-level** batching submits separate jobs that can differ in every parameter. ComfyUI's node cache makes the second nearly free of overhead when only the seed changes, because the model and the encoded prompts are reused.

A sweep runs every combination of a few values:

```python
from itertools import product

axes = {("Main Sampler", "cfg"): [4, 6, 8, 10],
        ("Main Sampler", "sampler_name"): ["euler", "dpmpp_2m", "uni_pc"],
        ("Main Sampler", "seed"): [42, 43]}

jobs = {}
for values in product(*axes.values()):
    changes = dict(zip(axes, values))
    params = {f"{title}.{name}": v for (title, name), v in changes.items()}
    jobs[job_id_for(params)] = set_inputs(template, changes)     # 4 x 3 x 2 = 24 jobs
```

Two rules make the result readable. **Hold the seeds fixed across every other axis**, so that a difference between two cells comes from the setting and not from the starting noise. **Repeat the winner on several new seeds**, because a setting chosen on one seed is often just a lucky image. A coarse pass over a wide range followed by a fine pass around the best cell needs far fewer images than one dense grid.

| Axis | Range worth trying | What it shows |
|------|--------------------|---------------|
| CFG | 3 to 11 for SD 1.5 and SDXL; 3 to 5 for SD 3.5 | Prompt adherence against oversaturation |
| FLUX.1 guidance | 2 to 5 on `FluxGuidance`, with KSampler `cfg` at 1 | The same trade for guidance-distilled models |
| Steps | 10, 20, 30, 50 | Where extra steps stop changing the image |
| LoRA strength | 0.4 to 1.0 in steps of 0.2 | Style strength against artifacts |
| Denoise (image to image) | 0.3 to 0.8 | Fidelity to the source against freedom |

The seed that matters is the one in the JSON you sent. The "randomize" control next to the seed widget lives in the browser and has no effect on the API.

### Contact Sheets

A sweep is useful only when all cells are visible at once:

```python
from PIL import Image, ImageDraw

def contact_sheet(images: list[Image.Image], labels: list[str], cols: int, pad: int = 28):
    w, h = images[0].size
    rows = -(-len(images) // cols)                       # ceiling division
    sheet = Image.new("RGB", (w * cols, (h + pad) * rows), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (img, label) in enumerate(zip(images, labels)):
        x, y = (i % cols) * w, (i // cols) * (h + pad)
        draw.text((x + 4, y + 6), label, fill="black")
        sheet.paste(img, (x, y + pad))
    return sheet
```

## Queue Management

By default one server process runs one workflow at a time, in order of queue number. (`--max-concurrent-workflows` raises the limit, but the extra workflows only proceed while an earlier one is waiting on asynchronous nodes such as API calls. It does not make one GPU sample two images at once.) How you feed that queue matters more than it seems.

**Keep it short.** Submitting 500 jobs at once works, until someone needs an urgent image or you want to cancel. Two or three jobs in flight keep the GPU busy, because the next job is always waiting when one ends, and leave the rest under your control. That is the `max_in_flight` argument above.

**Sort by model.** Loading a checkpoint can take longer than making an image. A queue that alternates between models reloads for every job once the models no longer fit in memory together.

<figure class="fig fig--wide">
<svg viewBox="0 0 720 240" role="img" aria-label="Two schedules of the same twelve jobs: interleaved models need twelve loads, sorted jobs need three">
  <text class="t2" x="8" y="18">12 jobs over 3 checkpoints; loading takes 20 s, an image 8 s</text>
  <text class="th" x="100" y="56" text-anchor="end">As submitted</text>
  <text class="t2" x="100" y="74" text-anchor="end">interleaved</text>
  <rect class="box" x="110" y="38" width="33.71" height="40" rx="1"/>
  <rect class="w1" x="144.71" y="38" width="12.88" height="40" rx="1"/>
  <text x="151.6" y="63" text-anchor="middle">A</text>
  <rect class="box" x="158.59" y="38" width="33.71" height="40" rx="1"/>
  <rect class="w2" x="193.29" y="38" width="12.88" height="40" rx="1"/>
  <text x="200.2" y="63" text-anchor="middle">B</text>
  <rect class="box" x="207.18" y="38" width="33.71" height="40" rx="1"/>
  <rect class="w3" x="241.88" y="38" width="12.88" height="40" rx="1"/>
  <text x="248.8" y="63" text-anchor="middle">C</text>
  <rect class="box" x="255.76" y="38" width="33.71" height="40" rx="1"/>
  <rect class="w1" x="290.47" y="38" width="12.88" height="40" rx="1"/>
  <text x="297.4" y="63" text-anchor="middle">A</text>
  <rect class="box" x="304.35" y="38" width="33.71" height="40" rx="1"/>
  <rect class="w2" x="339.06" y="38" width="12.88" height="40" rx="1"/>
  <text x="346" y="63" text-anchor="middle">B</text>
  <rect class="box" x="352.94" y="38" width="33.71" height="40" rx="1"/>
  <rect class="w3" x="387.65" y="38" width="12.88" height="40" rx="1"/>
  <text x="394.6" y="63" text-anchor="middle">C</text>
  <rect class="box" x="401.53" y="38" width="33.71" height="40" rx="1"/>
  <rect class="w1" x="436.24" y="38" width="12.88" height="40" rx="1"/>
  <text x="443.2" y="63" text-anchor="middle">A</text>
  <rect class="box" x="450.12" y="38" width="33.71" height="40" rx="1"/>
  <rect class="w2" x="484.82" y="38" width="12.88" height="40" rx="1"/>
  <text x="491.8" y="63" text-anchor="middle">B</text>
  <rect class="box" x="498.71" y="38" width="33.71" height="40" rx="1"/>
  <rect class="w3" x="533.41" y="38" width="12.88" height="40" rx="1"/>
  <text x="540.4" y="63" text-anchor="middle">C</text>
  <rect class="box" x="547.29" y="38" width="33.71" height="40" rx="1"/>
  <rect class="w1" x="582" y="38" width="12.88" height="40" rx="1"/>
  <text x="588.9" y="63" text-anchor="middle">A</text>
  <rect class="box" x="595.88" y="38" width="33.71" height="40" rx="1"/>
  <rect class="w2" x="630.59" y="38" width="12.88" height="40" rx="1"/>
  <text x="637.5" y="63" text-anchor="middle">B</text>
  <rect class="box" x="644.47" y="38" width="33.71" height="40" rx="1"/>
  <rect class="w3" x="679.18" y="38" width="12.88" height="40" rx="1"/>
  <text x="686.1" y="63" text-anchor="middle">C</text>
  <text x="693.1" y="94" text-anchor="end">336 s, 12 loads</text>
  <text class="th" x="100" y="136" text-anchor="end">Sorted</text>
  <text class="t2" x="100" y="154" text-anchor="end">by checkpoint</text>
  <rect class="box" x="110" y="118" width="33.71" height="40" rx="1"/>
  <rect class="w1" x="144.71" y="118" width="12.88" height="40" rx="1"/>
  <text x="151.6" y="143" text-anchor="middle">A</text>
  <rect class="w1" x="158.59" y="118" width="12.88" height="40" rx="1"/>
  <text x="165.5" y="143" text-anchor="middle">A</text>
  <rect class="w1" x="172.47" y="118" width="12.88" height="40" rx="1"/>
  <text x="179.4" y="143" text-anchor="middle">A</text>
  <rect class="w1" x="186.35" y="118" width="12.88" height="40" rx="1"/>
  <text x="193.3" y="143" text-anchor="middle">A</text>
  <rect class="box" x="200.24" y="118" width="33.71" height="40" rx="1"/>
  <rect class="w2" x="234.94" y="118" width="12.88" height="40" rx="1"/>
  <text x="241.9" y="143" text-anchor="middle">B</text>
  <rect class="w2" x="248.82" y="118" width="12.88" height="40" rx="1"/>
  <text x="255.8" y="143" text-anchor="middle">B</text>
  <rect class="w2" x="262.71" y="118" width="12.88" height="40" rx="1"/>
  <text x="269.6" y="143" text-anchor="middle">B</text>
  <rect class="w2" x="276.59" y="118" width="12.88" height="40" rx="1"/>
  <text x="283.5" y="143" text-anchor="middle">B</text>
  <rect class="box" x="290.47" y="118" width="33.71" height="40" rx="1"/>
  <rect class="w3" x="325.18" y="118" width="12.88" height="40" rx="1"/>
  <text x="332.1" y="143" text-anchor="middle">C</text>
  <rect class="w3" x="339.06" y="118" width="12.88" height="40" rx="1"/>
  <text x="346" y="143" text-anchor="middle">C</text>
  <rect class="w3" x="352.94" y="118" width="12.88" height="40" rx="1"/>
  <text x="359.9" y="143" text-anchor="middle">C</text>
  <rect class="w3" x="366.82" y="118" width="12.88" height="40" rx="1"/>
  <text x="373.8" y="143" text-anchor="middle">C</text>
  <text x="388.7" y="143" text-anchor="start">156 s, 3 loads</text>
  <path class="axis" d="M110 190H700"/>
  <path class="axis" d="M110.0 190v5"/>
  <text class="t2" x="110" y="210" text-anchor="middle">0 s</text>
  <path class="axis" d="M214.1 190v5"/>
  <text class="t2" x="214.1" y="210" text-anchor="middle">60 s</text>
  <path class="axis" d="M318.2 190v5"/>
  <text class="t2" x="318.2" y="210" text-anchor="middle">120 s</text>
  <path class="axis" d="M422.4 190v5"/>
  <text class="t2" x="422.4" y="210" text-anchor="middle">180 s</text>
  <path class="axis" d="M526.5 190v5"/>
  <text class="t2" x="526.5" y="210" text-anchor="middle">240 s</text>
  <path class="axis" d="M630.6 190v5"/>
  <text class="t2" x="630.6" y="210" text-anchor="middle">300 s</text>
  <rect class="box" x="110" y="220" width="14" height="14"/>
  <text class="t2" x="130" y="232">loading a checkpoint</text>
</svg>
<figcaption>Grouping by model turns 336 seconds into 156 without touching the GPU work. The 20 and 8 second figures are illustrative; measure yours. The gain is largest when jobs are short, as they are with few-step models.</figcaption>
</figure>

Sort jobs by checkpoint first, then by LoRA set, then by prompt, which is the order in which the caches are expensive to rebuild. Between phases that use different models, `POST /free` releases the VRAM explicitly.

## Error Handling and Reliability

| Failure | How it appears | Response |
|---------|----------------|----------|
| Invalid graph | HTTP 400 with `node_errors` | Never retry. Report the node and move on |
| A node raised | `execution_error`, with the traceback | Log it, mark the job failed, continue the batch |
| Out of memory | `execution_error` with an out-of-memory exception type | `POST /free`, then one retry at a smaller size |
| Connection lost | Exception from HTTP or the socket | Back off, ask for the job by id, resubmit only on 404 |
| Server restarted | 404 for a job you know you submitted | Check whether its output was already saved, then resubmit |

The last row is a trap. The queue and the history live in the server's memory, so a restart erases both, while files already written stay on disk. The only durable record of what has been done is the one you keep. Append a line to a manifest after each job's files are safely stored, and skip jobs whose id is already in it:

```python
from pathlib import Path

MANIFEST = Path("manifest.jsonl")
done = set()
if MANIFEST.exists():
    done = {json.loads(line)["job_id"] for line in MANIFEST.open(encoding="utf-8")}

todo = {job_id: wf for job_id, wf in jobs.items() if job_id not in done}
for job_id, ending, detail in run(todo):
    if ending != "execution_success":
        print(job_id, ending, detail.get("exception_message", detail.get("error", "")))
        continue
    files = []
    for record, blob in outputs(job_id):
        path = Path("archive") / f"{job_id}_{record['filename']}"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(blob)
        files.append(str(path))
    with MANIFEST.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"job_id": job_id, "files": files}) + "\n")
```

Because the id is derived from the parameters, running the script again after a crash resumes the batch, and adding rows to the job list runs only the new ones. A crash between saving the files and writing the line repeats one job, which costs seconds. The opposite order would lose one.

## Asset Management

### Naming and Folders

`filename_prefix` on `SaveImage` accepts subfolders. The server expands `%year%`, `%month%`, `%day%`, `%hour%`, `%minute%`, `%second%`, `%width%` and `%height%`. The richer `%date:yyyy-MM-dd%` and `%Node.widget%` forms are expanded by the browser, so an API client that sends them gets the text literally. Building the whole prefix in the client avoids the question. The server always adds a counter (`_00001_`), which goes up on every rerun, so do not use the file name as an identity.

### Provenance

By default ComfyUI writes the graph into each PNG as text chunks, and dropping such a file into the editor restores the workflow. The chunks do not survive conversion to JPEG or an upload to most platforms, so store a JSON sidecar or manifest record too. It should hold:

- prompt, negative prompt, seed, steps, sampler, scheduler, guidance and size
- the **hashes** of the checkpoint, LoRAs and VAE, since file names get reused
- the full API workflow and the ComfyUI and custom-node versions
- the SHA-256 of the output, which ties the record to the file

Keep one lossless master and derive JPEG, WebP and thumbnails from it. Strip private metadata from delivery copies on purpose, or start the server with `--disable-metadata`.

If you publish the output in the EU, the transparency rules of the AI Act now apply: from 2 August 2026, and from 2 December 2026 for generators that were on the market before August. [Output Formats](output-formats.html#provenance-and-ai-disclosure) covers those duties, Content Credentials, and file formats.

## Scaling and Deployment

Run **one server per GPU**, each pinned with `--cuda-device`, behind a dispatcher that owns the job list.

```mermaid
flowchart LR
    API["Job API or<br/>message queue"] --> D["Dispatcher<br/>few in flight per worker,<br/>routes by loaded model"]
    D --> W1["ComfyUI :8188<br/>GPU 0"]
    D --> W2["ComfyUI :8189<br/>GPU 1"]
    M[("Models<br/>read-only volume")] --- W1
    M --- W2
    W1 --> O[("Object storage<br/>masters + sidecars")]
    W2 --> O
```

The sorting argument carries over: send a job to a worker that already has its checkpoint loaded, and to an idle worker only when the wait would exceed the load time. If a worker dies, its unfinished jobs go to another. No coordination between workers is needed, since the dispatcher's manifest is the only state that matters.

- **Security.** ComfyUI has no authentication, and custom nodes run arbitrary Python. Keep workers on localhost (the default) or a private network, expose only the dispatcher, and pin custom nodes to versions you have reviewed.
- **Reproducibility.** Pin the versions of ComfyUI, custom nodes, PyTorch and CUDA, ideally in one container image. Even then the same seed can give slightly different pixels on a different GPU model, because kernels differ in the order they add numbers. Regenerate important assets on the hardware that made them.
- **Hosted services.** Several providers run ComfyUI workflows for you and accept the API format. Read their job API first, since routes and id rules differ from the local server.

## See also

- [ComfyUI Guide](comfyui-guide.html): building the workflows this pipeline runs
- [Optimization](optimization-guide.html): making each job faster and smaller
- [Output Formats](output-formats.html): formats, metadata and disclosure
- [MLOps](mlops-production.html): versioning, rollout and monitoring for models in general
- [Message Brokers](../event-driven/message-brokers.html): the queue in front of the dispatcher
