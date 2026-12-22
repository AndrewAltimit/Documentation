---
layout: docs
title: "AI/ML: ComfyUI"
description: "How ComfyUI executes a node graph, how to build the standard image workflows in it, and how to drive, tune and debug it."
permalink: /docs/ai-ml/comfyui-guide.html
---

ComfyUI is an open-source engine for diffusion models in which you wire the pipeline together yourself: load the model, encode the prompt, sample, decode, save. That exposes every step other tools hide, which makes it both the most flexible option and a good way to learn what the steps are. It is developed by Comfy Org under GPL-3.0, and this page describes version 0.49 (December 2026).

## How ComfyUI Works

<figure class="fig fig--wide">
<svg viewBox="0 0 720 466" role="img" aria-label="The default ComfyUI text-to-image graph drawn with node titles, widgets, typed sockets and links">
  <path class="s4" d="M170 194C194 194 184 62 208 62"/>
  <path class="s4" d="M170 194C194 194 184 170 208 170"/>
  <path class="s3" d="M388 62C434.0 62 434.0 84 480 84"/>
  <path class="s3" d="M388 170C434.0 170 434.0 106 480 106"/>
  <path class="s5" d="M388 304C434.0 304 434.0 128 480 128"/>
  <path class="s1" d="M170 172C198 172 184 115 214 115H380C440 115 432 62 480 62"/>
  <path class="s2" d="M170 216C196 216 180 385 215 385H400C450 385 440 322 480 322"/>
  <path class="s5" d="M650 62C722 62 712 242 640 242H500C440 242 440 300 480 300"/>
  <path class="s7" d="M650 300C704 300 700 353 640 353H500C445 353 445 408 480 408"/>
  <rect class="box" x="10" y="130" width="160" height="104" rx="6"/>
  <path class="grid" d="M10 154H170"/>
  <text class="th" x="20" y="147">Load Checkpoint</text>
  <rect class="box" x="208" y="20" width="180" height="82" rx="6"/>
  <path class="grid" d="M208 44H388"/>
  <text class="th" x="218" y="37">CLIP Text Encode</text>
  <rect class="box" x="208" y="128" width="180" height="82" rx="6"/>
  <path class="grid" d="M208 152H388"/>
  <text class="th" x="218" y="145">CLIP Text Encode</text>
  <rect class="box" x="208" y="262" width="180" height="66" rx="6"/>
  <path class="grid" d="M208 286H388"/>
  <text class="th" x="218" y="279">Empty Latent Image</text>
  <rect class="box" x="480" y="20" width="170" height="206" rx="6"/>
  <path class="grid" d="M480 44H650"/>
  <text class="th" x="490" y="37">KSampler</text>
  <rect class="box" x="480" y="258" width="170" height="82" rx="6"/>
  <path class="grid" d="M480 282H650"/>
  <text class="th" x="490" y="275">VAE Decode</text>
  <rect class="box" x="480" y="366" width="170" height="60" rx="6"/>
  <path class="grid" d="M480 390H650"/>
  <text class="th" x="490" y="383">Save Image</text>
  <text class="tm" x="20" y="198">sdxl_base</text>
  <text class="t2" x="160" y="176" text-anchor="end">MODEL</text>
  <text class="t2" x="160" y="198" text-anchor="end">CLIP</text>
  <text class="t2" x="160" y="220" text-anchor="end">VAE</text>
  <text class="t2" x="222" y="66">clip</text>
  <text class="tm" x="218" y="90">"lighthouse at dusk"</text>
  <text class="t2" x="222" y="174">clip</text>
  <text class="tm" x="218" y="198">"blurry, text"</text>
  <text class="tm" x="218" y="308">1024 × 1024 × 1</text>
  <text class="t2" x="494" y="66">model</text>
  <text class="t2" x="494" y="88">positive</text>
  <text class="t2" x="494" y="110">negative</text>
  <text class="t2" x="494" y="132">latent_image</text>
  <text class="tm" x="494" y="156">seed 42, steps 30</text>
  <text class="tm" x="494" y="176">cfg 6.0, dpmpp_2m</text>
  <text class="tm" x="494" y="196">karras</text>
  <text class="tm" x="494" y="216">denoise 1.00</text>
  <text class="t2" x="494" y="304">samples</text>
  <text class="t2" x="494" y="326">vae</text>
  <text class="t2" x="494" y="412">images</text>
  <circle class="f4" cx="170" cy="194" r="5"/>
  <circle class="f4" cx="208" cy="62" r="5"/>
  <circle class="f4" cx="170" cy="194" r="5"/>
  <circle class="f4" cx="208" cy="170" r="5"/>
  <circle class="f3" cx="388" cy="62" r="5"/>
  <circle class="f3" cx="480" cy="84" r="5"/>
  <circle class="f3" cx="388" cy="170" r="5"/>
  <circle class="f3" cx="480" cy="106" r="5"/>
  <circle class="f5" cx="388" cy="304" r="5"/>
  <circle class="f5" cx="480" cy="128" r="5"/>
  <circle class="f1" cx="170" cy="172" r="5"/>
  <circle class="f1" cx="480" cy="62" r="5"/>
  <circle class="f2" cx="170" cy="216" r="5"/>
  <circle class="f2" cx="480" cy="322" r="5"/>
  <circle class="f5" cx="650" cy="62" r="5"/>
  <circle class="f5" cx="480" cy="300" r="5"/>
  <circle class="f7" cx="650" cy="300" r="5"/>
  <circle class="f7" cx="480" cy="408" r="5"/>
  <circle class="f1" cx="16" cy="452" r="5"/>
  <text class="t2" x="26" y="456">MODEL</text>
  <circle class="f4" cx="95.0" cy="452" r="5"/>
  <text class="t2" x="105" y="456">CLIP</text>
  <circle class="f2" cx="165.8" cy="452" r="5"/>
  <text class="t2" x="175.8" y="456">VAE</text>
  <circle class="f3" cx="228.4" cy="452" r="5"/>
  <text class="t2" x="238.4" y="456">CONDITIONING</text>
  <circle class="f5" cx="364.79999999999995" cy="452" r="5"/>
  <text class="t2" x="374.8" y="456">LATENT</text>
  <circle class="f7" cx="451.99999999999994" cy="452" r="5"/>
  <text class="t2" x="462" y="456">IMAGE</text>
</svg>
<figcaption>The minimal graph. Outputs leave on the right of a node, inputs enter on the left, and a link joins two sockets of the same type. The one checkpoint file supplies three different models, which is why its links fan out across the whole graph.</figcaption>
</figure>

Read it backwards from the picture you want. An image needs decoding; decoding needs a finished latent; the sampler makes that from a model, two encoded prompts and an empty latent. The graph is the recipe written down.

Two programs are involved. A **browser frontend** draws the graph, and a **Python server** holds the models and executes it. Whether you click **Run** or send a request from a script, the same thing happens:

```mermaid
sequenceDiagram
    participant UI as Frontend or script
    participant S as ComfyUI server
    participant Q as Prompt queue
    participant E as Executor
    UI->>S: POST /prompt (API-format graph, client_id)
    S->>S: Validate node types, links, and inputs
    S->>Q: Enqueue and return prompt_id
    Q->>E: Dequeue
    E->>E: Walk back from output nodes and skip cached nodes
    E-->>UI: WebSocket: executing, progress, previews
    E->>S: Save outputs and record history
    UI->>S: GET /history/{prompt_id}, then GET /view
```

Three consequences matter in practice:

- **Graphs are data.** A workflow is JSON. It can be versioned, shared and submitted from code. Every image written by `Save Image` carries its workflow in the metadata, so dragging a PNG onto the canvas restores the graph that made it, seeds included.
- **Memory is managed for you.** Models are moved to the GPU when needed, and weights can be streamed from system RAM when they do not fit.
- **Only what changed is recomputed.** This is worth understanding properly.

### What gets re-run

Before a run, the executor gives each node a key made of its type, its own settings and the keys of everything upstream. If a node's key matches the last run, its stored output is used. A change therefore affects the node you touched and everything *downstream* of it, never anything upstream or beside it.

{% include lab.html id="node-cache" title="What gets re-run after an edit" caption="Pick a widget, change it, then press Run. A new prompt spares the checkpoint, the other prompt and the latent, but the sampler, which takes nearly all of the time, must run. A new filename re-runs one node. Change two things before running and the stale sets add up." %}

Practical uses of this rule: keep the seed fixed while adjusting anything after the sampler, because it costs almost nothing; and if pressing Run appears to do nothing, the seed is fixed and nothing has changed.

### When to choose something else

| Need | Suggestion |
|------|---------|
| New models soon after release, multi-stage pipelines, shareable workflows | ComfyUI |
| Single images with little setup | A ComfyUI template in App Mode, SwarmUI (a simpler interface on a ComfyUI backend), Forge or InvokeAI |
| Pipelines inside a Python program | diffusers, or ComfyUI through its [API](#automation-with-the-api) |

## Installation

| Method | Platforms | Notes |
|--------|-----------|-------|
| **Comfy Desktop** | Windows, macOS | Recommended. An installer with its own Python and the Manager |
| **Portable package** | Windows | A zip with embedded Python |
| **comfy-cli** | All | `pip install comfy-cli`, then `comfy install` |
| **Manual (git)** | All | Usual on Linux servers and in containers |

Manual install on Linux with an NVIDIA GPU:

```bash
git clone https://github.com/Comfy-Org/ComfyUI.git
cd ComfyUI
python3 -m venv .venv && source .venv/bin/activate   # Python 3.13 is the safest choice

# PyTorch first. RTX 20 series and newer need the cu130 build or later;
# AMD, Intel and Apple commands are in docs/installation.md
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu130

pip install -r requirements.txt
pip install -r manager_requirements.txt
python main.py --enable-manager           # serves http://127.0.0.1:8188
```

In a container, mount `models/`, `custom_nodes/`, `input/`, `output/` and `user/` as volumes so they survive a rebuild.

### Model folders

| Folder under `models/` | Contents | Loader node |
|------------------------|----------|-------------|
| `checkpoints/` | Model, text encoder and VAE in one file; typical for SD 1.5 and SDXL | Load Checkpoint |
| `diffusion_models/` | The denoiser alone; FLUX, Qwen-Image, Z-Image, video models | Load Diffusion Model |
| `text_encoders/` | CLIP, T5 and LLM encoders | Load CLIP, Load CLIP (Dual) |
| `vae/` | Autoencoders | Load VAE |
| `loras/` | LoRA adapters | Load LoRA |
| `controlnet/` | ControlNet and T2I-Adapter models | Load ControlNet Model |
| `upscale_models/` | Pixel upscalers of the ESRGAN family | Load Upscale Model |
| `embeddings/` | Textual inversions, used in a prompt as `embedding:name` | none |

Newer models come as **split files** so that a large text encoder can be shared between models and quantized on its own. To reuse a model folder from another program, list it in `extra_model_paths.yaml`.

## The Graph Editor

### Sockets and types

| Type | Carries | Made by |
|------|---------|------------------------|
| `MODEL` | The denoiser with any patches, such as LoRAs | Load Checkpoint, Load Diffusion Model |
| `CLIP` | Text encoder(s), whatever their real architecture | Load Checkpoint, Load CLIP |
| `VAE` | Latent encoder and decoder | Load Checkpoint, Load VAE |
| `CONDITIONING` | An encoded prompt plus extras: areas, ControlNet hints, guidance | CLIP Text Encode, Apply ControlNet |
| `LATENT` | The latent tensor, with an optional noise mask | Empty Latent Image, VAE Encode, KSampler |
| `IMAGE` | Pixels `[batch, height, width, channels]`, 0 to 1 | VAE Decode, Load Image |
| `MASK` | One channel `[batch, height, width]` | Load Image, mask editor |

`MODEL` and `CONDITIONING` pass *through* nodes that modify them. A LoRA loader takes a `MODEL` and returns a patched one; `Apply ControlNet` takes conditioning and returns it with a control attached. That is why chaining two of them stacks their effects.

### Keeping large graphs readable

- **Subgraphs** fold a selection into one node with chosen inputs and widgets exposed. Use them the way you would use a function.
- **Groups** draw a titled box around nodes so they can be moved, bypassed or muted together.
- **Bypass** passes data straight through a node; **mute** disables it and everything that depends on it. Both are good for A/B tests.
- **Templates** (Workflow menu) are maintained starter graphs for each supported model, with links to the right files. Start from one before building your own.
- **App Mode** hides the graph behind a form with only the settings you choose to expose.

### Shortcuts

| Action | Keys | Action | Keys |
|--------|------|--------|------|
| Run | `Ctrl+Enter` | Bypass | `Ctrl+B` |
| Run next | `Ctrl+Shift+Enter` | Mute | `Ctrl+M` |
| Interrupt | `Ctrl+Alt+Enter` | Group selection | `Ctrl+G` |
| Save, open | `Ctrl+S`, `Ctrl+O` | Paste with input links | `Ctrl+Shift+V` |
| Undo, redo | `Ctrl+Z`, `Ctrl+Y` | Add a node | double-click the canvas |

## Core Nodes

### KSampler

| Setting | Meaning | Typical values |
|-----------|---------|----------------|
| `seed` | Selects the starting noise | Fixed while tuning, random while exploring |
| `steps` | Number of denoising steps | 20-35; 4-9 for distilled models |
| `cfg` | Classifier-free guidance | 5-7 for SDXL; **1.0** for guidance-distilled models |
| `sampler_name` | The solver | `euler`, `dpmpp_2m`, `res_multistep` |
| `scheduler` | How noise levels are spaced | `karras` for SDXL; `simple` or `beta` for flow models |
| `denoise` | How far up the noise schedule to start | 1.0 from text; 0.3-0.8 from an image |

At `cfg` 1.0 the unconditional pass is skipped. Each step costs half as much, and the negative prompt has no effect.

**`denoise` does not reduce the number of steps.** With `steps` 20 and `denoise` 0.5 ComfyUI builds a 40-step schedule and runs the last 20. The input image is noised to the level where those 20 begin. Lower values keep more of the source because they start closer to the finished image.

`KSampler (Advanced)` takes explicit start and end steps, which lets two samplers share one schedule. `SamplerCustomAdvanced` splits noise, guider, sampler and schedule into separate nodes; most templates for new models use it.

## Standard Workflows

### Text-to-image

The graph at the top of this page is complete. Two common changes:

- **Add a LoRA.** Put a Load LoRA node between the checkpoint and *everything* that uses its `MODEL` output (and `CLIP`, with the variant that patches both). If a LoRA seems to do nothing, usually one consumer is still wired to the original loader.
- **Image-to-image.** Replace `Empty Latent Image` with `Load Image` and `VAE Encode`, and lower `denoise`. 0.3 is a retouch, 0.5 a reinterpretation, 0.8 keeps little more than the composition.

### Split-file models (FLUX and newer)

Separate files mean separate loaders. FLUX.1 [dev] also has guidance built into the model, so it is set by a `FluxGuidance` node and `cfg` stays at 1.0 (see [Guidance Distillation](flux-guide.html#guidance-distillation)):

```mermaid
flowchart LR
    UL["Load Diffusion Model<br/>flux1-dev (int8)"] -->|MODEL| KS["KSampler<br/>cfg 1.0, euler, simple"]
    DC["DualCLIPLoader<br/>clip_l + t5xxl, type flux"] -->|CLIP| TE["CLIP Text Encode"]
    TE -->|CONDITIONING| FG["FluxGuidance<br/>3.5"]
    FG -->|CONDITIONING| KS
    EL["Empty Latent Image"] -->|LATENT| KS
    KS -->|LATENT| VD["VAE Decode"]
    VL["Load VAE<br/>ae.safetensors"] -->|VAE| VD
    VD -->|IMAGE| SI["Save Image"]
```

Starting points by family. When the model card or template disagrees, follow it:

| Setting | SDXL | FLUX.1 [dev] | FLUX 3 Image Klein (distilled) | Qwen-Image | Z-Image-Turbo |
|---------|------|--------------|------------|------------|---------------|
| Text encoder | in the checkpoint | CLIP-L and T5-XXL | Qwen3-VL-4B | Qwen2.5-VL | Qwen3-4B |
| `cfg` | 5-7 | 1.0, guidance 3.5 | 1.0 | 2.5-4 | 1.0 |
| Steps | 25-35 | 20-30 | 4-16 | 20-50 | 8-9 |
| Negative prompt | Yes | No effect | No effect | Yes | No effect |

Flow-matching models also have a **shift**, set by the `ModelSampling*` nodes, which spends more steps at high noise for large images. [Stable Diffusion 3](sd3-guide.html#timestep-sampling-and-shift) explains it.

### Two-pass upscaling

Generating directly at 2048 px tends to repeat the subject, because the model has only seen images near 1 MP. Generate small, then refine:

1. Generate at the native size.
2. Enlarge the pixels: `Load Upscale Model`, then `Upscale Image (using Model)`, then `Upscale Image By` to reach the target size.
3. Refine: `VAE Encode`, KSampler at `denoise` 0.3-0.45, `VAE Decode (Tiled)`.

The second pass adds real detail, and the low `denoise` keeps it from changing the composition. If new small faces or objects appear, `denoise` is too high. Tiled and multi-stage variants are covered in [Advanced Techniques](advanced-techniques.html#multi-stage-workflows).

## Custom Nodes

Custom nodes are Python packages in `custom_nodes/`. Core ComfyUI now covers much of what once needed them, so check the built-in nodes and templates first.

| Pack | Adds |
|------|------|
| **ComfyUI-Manager** | Installs, updates and pins packs; finds the ones a loaded workflow lacks |
| **comfyui_controlnet_aux** | Preprocessors for [ControlNet](controlnet.html): pose, depth, line art |
| **ComfyUI-Impact-Pack** | Detectors, face and hand detailing, regional sampling |
| **rgthree-comfy** | Multi-LoRA loader, seed control, group switches |
| **ComfyUI-KJNodes** | Utilities, masks and batch tools |
| **ComfyUI-VideoHelperSuite** | Loading and saving video and image sequences |

> **A custom node is arbitrary code running as you.** Malicious packs have been published, including one in 2024 that stole browser credentials. Install packs with a visible maintainer and history, pin versions in production, and prefer `.safetensors` over pickle-based `.ckpt` and `.pt` model files.
{: .danger }

**Partner nodes** call paid hosted models from inside a graph and need an account. `--disable-partner-nodes` removes them, and `--offline` also stops the frontend from contacting the internet.

## Automation with the API

The server accepts the same graphs over HTTP in **API format**: a flat JSON object keyed by node ID, with `class_type` and `inputs` for each. Export it with *Workflow → Export (API)*. The normal save format also holds the layout and is not accepted by `/prompt`.

| Endpoint | Purpose |
|----------|---------|
| `POST /prompt` | Queue `{"prompt": graph, "client_id": id}`; returns `prompt_id` |
| `GET /ws?clientId=...` | WebSocket events: `executing`, `progress`, `executed`, and binary previews |
| `GET /history/{prompt_id}` | Output files of a finished run |
| `GET /view?filename=...` | Download a file |
| `POST /upload/image` | Upload an input for `Load Image` |
| `GET /queue`, `POST /interrupt` | Inspect the queue; stop the current run |
| `GET /object_info` | Inputs and outputs of every installed node |

A client that changes a workflow, queues it, waits and saves the results:

<details markdown="1">
<summary>Complete Python client</summary>

```python
import json
import urllib.parse
import urllib.request
import uuid

import websocket  # pip install websocket-client

SERVER = "127.0.0.1:8188"
CLIENT_ID = str(uuid.uuid4())


def find_node(graph, title):
    """Locate a node by its UI title rather than a hard-coded numeric ID."""
    return next(n for n in graph.values() if n.get("_meta", {}).get("title") == title)


def queue(graph):
    body = json.dumps({"prompt": graph, "client_id": CLIENT_ID}).encode()
    req = urllib.request.Request(f"http://{SERVER}/prompt", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.load(resp)["prompt_id"]


def wait(ws, prompt_id):
    while True:
        msg = ws.recv()
        if isinstance(msg, bytes):          # binary preview frame
            continue
        event = json.loads(msg)
        data = event.get("data", {})
        if event["type"] == "execution_error" and data.get("prompt_id") == prompt_id:
            raise RuntimeError(data.get("exception_message"))
        if event["type"] == "executing" and data.get("node") is None \
                and data.get("prompt_id") == prompt_id:
            return                           # this prompt has finished


def outputs(prompt_id):
    with urllib.request.urlopen(f"http://{SERVER}/history/{prompt_id}") as resp:
        history = json.load(resp)[prompt_id]
    for node_output in history["outputs"].values():
        for img in node_output.get("images", []):
            query = urllib.parse.urlencode(
                {"filename": img["filename"], "subfolder": img["subfolder"], "type": img["type"]})
            with urllib.request.urlopen(f"http://{SERVER}/view?{query}") as resp:
                yield img["filename"], resp.read()


with open("workflow_api.json") as f:
    graph = json.load(f)

ws = websocket.WebSocket()
ws.connect(f"ws://{SERVER}/ws?clientId={CLIENT_ID}")   # connect before queueing
try:
    for seed in (1, 2, 3):
        find_node(graph, "Positive Prompt")["inputs"]["text"] = "a lighthouse at dusk, oil painting"
        find_node(graph, "KSampler")["inputs"]["seed"] = seed
        pid = queue(graph)
        wait(ws, pid)
        for name, data in outputs(pid):
            with open(f"seed{seed}_{name}", "wb") as out:
                out.write(data)
finally:
    ws.close()
```

</details>

Two choices in it are deliberate. It finds nodes by **title** rather than numeric ID, so the script survives edits to the graph. And it connects the WebSocket **before** queueing, because a fully cached run can finish before a late connection opens. ([Production Pipelines](production-pipelines.html) covers serving at scale.)

> **ComfyUI has no login.** `--listen` makes it reachable from other machines, and anyone who reaches it can run graphs and read outputs. Put an authenticating proxy or a VPN in front.
{: .warning }

## Performance and Troubleshooting

### Speed and memory

The project's own advice is short: use a current PyTorch, remove launch flags, and prefer its native quantized formats. Recent versions stream weights between RAM and GPU automatically ("dynamic VRAM"), which has made much older advice obsolete.

- **`--lowvram` does nothing** while dynamic VRAM is active. Use `--reserve-vram 2` if other programs need the GPU, and `--novram` as a last resort.
- **For 8-bit weights use the int8 "convrot" files** published for ComfyUI. The README says its native formats are more than twice as fast as GGUF, which it advises removing.
- **Draft with a distilled model or LoRA**, then switch to the full model.
- **Decode large images with `VAE Decode (Tiled)`.** At high resolution the decoder, not the sampler, is often the memory peak.
- **Use Preview Image while iterating**, so that only the images you want reach `output/`.

### Launch flags

| Flag | Effect |
|------|--------|
| `--listen`, `--port 8188` | Accept connections from other machines |
| `--enable-manager` | Turn on the Manager in a manual install |
| `--preview-method auto` or `taesd` | Show the image while sampling; `taesd` is sharper |
| `--reserve-vram 2` | Leave this many GB of VRAM free |
| `--fp32-vae` | Fix black images caused by fp16 overflow in the VAE |
| `--disable-all-custom-nodes` | Find out whether a custom node is the problem |
| `--disable-metadata` | Do not embed the workflow in saved files |
| `--offline` | No partner nodes, no internet access from the frontend |

### Common problems

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| "Prompt outputs failed validation" | An input is unconnected, or a model file named in a widget is missing | Read the node outlined in red; press `R` to refresh the file lists |
| Red nodes after loading a workflow | Custom nodes are missing | Manager, Install Missing Custom Nodes, restart |
| Black image | fp16 overflow in the VAE, common with SDXL | The fp16-fix VAE, or `--fp32-vae` |
| Burnt, oversaturated image | `cfg` above 1 on a distilled model | Set `cfg` to 1.0 and use the guidance node |
| Noise or color static | Wrong text encoder type, latent node or prediction type | Use the loaders from that model's template |
| "Mismatched tensor sizes" | LoRA or ControlNet made for another base model | Match the [base model](base-models-comparison.html) |
| Out of memory | Model, resolution or batch too large | int8 weights, tiled VAE, smaller batch |
| Broke after an update | An outdated custom node | Start with `--disable-all-custom-nodes`, then add packs back |

To locate a fault, put `Preview Image` after each stage and read the server console, which prints full Python tracebacks.

### Sharing workflows

Share the JSON or a saved image. Add a note listing the exact model files and custom nodes, since neither is included. Remember that images carry your prompts and file names, so strip the metadata, or start with `--disable-metadata`, before publishing anything private.

## See also

- [Diffusion Fundamentals](stable-diffusion-fundamentals.html): what each node is doing underneath
- [ControlNet](controlnet.html): adding structure to a graph
- [Inpainting and Editing](inpainting-editing.html): masks and instruction-based edits
- [Advanced Techniques](advanced-techniques.html): multi-stage workflows and acceleration
