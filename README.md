# ComfyUI-NunchakuFluxLoraStack-and-VariousTools

<table align="center">
  <tr>
    <td align="center" bgcolor="#3478ca" width="88" height="36"><font color="#ffffff"><b>EN</b></font></td>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="zhmd/README.md"><font color="#4b5563"><b>中文</b></font></a></td>
  </tr>
</table>
<p align="center">
<img src="https://raw.githubusercontent.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/main/image.png" width="512">
</p>

This repository provides **thirteen custom nodes** for ComfyUI:

On **AMD / ROCm** (and other setups where the official `nunchaku` package cannot import), **Nunchaku FLUX–oriented features stay disabled** so this pack can still load and the **other nodes remain usable**. Guarding nunchaku imports so a missing or failed nunchaku install does not take down the whole pack was the idea of the pull-request author **[0xDELUXA](https://github.com/0xDELUXA)** ([PR #6](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/pull/6)).

1. **FLUX LoRA Loader V2** (`FluxLoraMultiLoader_10`) - Dynamic multi-LoRA loading with combo box UI for Nunchaku FLUX models
    
    <img src="png/FLUX%20LoRA%20Loader%20V2.png" width="400">

2. **LoRA Stacker V2** (`LoraStackerV2_10`) - Universal LoRA loader for standard SD models (SDXL, Flux, WAN2.2, etc.) with dynamic 10-slot UI
    
    <img src="png/LoRA%20Stacker%20V2.png" width="400">

3. **LoRA Stacker V3** (`LoraStackerV3_10`) - Same as V2 for standard SD models, plus **global `toggle_all`** and **per-slot `enabled` toggles** for quick A/B and partial stacks
    
    <img src="png/LoRA%20Stacker%20V3.png" width="400">

4. **SDNQ LoRA Stacker V2** (`SDNQLoraStackerV2_10`) - Dedicated LoRA loader for SDNQ quantized models with dynamic 10-slot UI (designed for use with [comfyui-sdnq-splited](https://github.com/ussoewwin/comfyui-sdnq-splited))
    
    <img src="png/SDNQ%20LoRA%20Stacker%20V2.png" width="400">

5. **Fast Groups Bypasser V2** (`FastGroupsBypasserV2`) - Group-based node control utility (ported from [rgthree-comfy](https://github.com/rgthree/rgthree-comfy))
    
    <img src="png/Fast%20Groups%20Bypasser%20V2.png" width="400">

6. **Universal LoRA Analyzer** (`UniversalLoRAAnalyzer`) - Analyze LoRA files (model type, trigger words, base model, Civitai/HuggingFace URLs) without loading into the graph
    
    <img src="png/loraana.png" width="400">

7. **Color Filter** (`ColorFilter`) - Strip monochrome / black-and-white wording (supporting both built-in patterns and custom user-defined exclude words) from caption text produced by vision-language tagging (e.g. Florence-2, WD14 Tagger) before feeding prompts to downstream nodes
    
    <img src="png/colorfilter.png" width="400">

8. **Florence-2** (four nodes: `hswq_DownloadAndLoadFlorence2Model`, `hswq_DownloadAndLoadFlorence2Lora`, `hswq_Florence2ModelLoader`, `hswq_Florence2Run`) — Load Florence-2–family vision-language checkpoints (Hugging Face download or local `models/LLM`), optional PEFT LoRA, then run captioning, OCR, DocVQA, grounding, segmentation, and prompt-generation tasks; outputs include `FL2MODEL`, `PEFTLORA`, annotated images, masks, and strings.

    <img src="png/Florence2.png" width="400">

9. **ControlAltAI** (11 nodes) — my Python 3.13 fork, now under `nodes/controlaltai/` (see **[ControlAltAI nodes](#controlaltai-nodes)** below).

10. **CCSR (TensorRT)** (two nodes: `LoadCCSRModelTensorRT`, `CCSR_Upscale_TRT`) - TRT-engine acceleration of the CCSR ControlNet+UNet (engine-only load, aux VAE/cond_encoder weights, ~1.4x vs fp16 PyTorch). Prebuilt engine + aux weights + ConvRot INT8 model: <https://huggingface.co/ussoewwin/CCSR-ConvRot-INT8-and-TensorRT-Engine> (see **[CCSR nodes](#ccsr-nodes)** below).

    <img src="png/ccsrtensor.png" width="400">

11. **Nunchaku Resolution Selector** (`NunchakuResolutionSelector`) — Pick width/height from Flux1-style aspect presets (or custom size), emit hires dimensions, an empty **16-channel** latent, and an info string (see **[Nunchaku Resolution Selector](#nunchaku-resolution-selector-nunchakuresolutionselector)** below).

    <img src="png/Resolution%20Selector.png" width="400">

12. **Use Everywhere** (category **everywhere**) — Integrated port of the Use Everywhere node family (`hswq_AnythingEverywhere`, `hswq_SeedEverywhere`, `hswq_ComboClone`, etc.) with full compatibility for ComfyUI frontend 1.52.7+ (see **[Use Everywhere nodes](#use-everywhere-nodes)** below).

13. **MultiGPU (DisTorch)** — Integrated fork of the MultiGPU/DisTorch2 loader family for distributing `.safetensors`/GGUF models across multiple GPUs (see **[MultiGPU nodes](#multigpu-nodes)** below).

---

## Features (V1 - Legacy Node)

- **Dynamic Slot Visibility**: LoRA widget count follows `lora_count`
- **Simple / Advanced Modes**: Toggle between single-strength and dual-strength inputs
- **Automatic Layout Sizing**: Node height expands or shrinks to match visible widgets
- **Nunchaku FLUX Ready**: Purpose-built for the Nunchaku FLUX checkpoint format

## Installation

### Standard Installation

1. Clone the repository inside your `ComfyUI/custom_nodes` directory:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker.git
   ```
2. Install dependencies into your ComfyUI environment:
   ```bash
   pip install -r requirements.txt
   ```
3. Restart ComfyUI to load the nodes.

### CCSR TensorRT Acceleration Setup (Automated)

The CCSR upscaler runs with NVIDIA TensorRT-RTX acceleration. You can install all dependencies and configure the TensorRT acceleration automatically using any of the following methods:

- **Method 1 (Requirements)**:
  Install the runtime stack from the repository root:
  ```bash
  python -m pip install -r requirements.txt
  ```
  `requirements.txt` lists the TensorRT-RTX stack unpinned (`tensorrt-rtx`, `triton-windows` / `triton`, `onnx`, `onnxscript`, `polygraphy`) so each install resolves the latest releases. `Install TensorRT CCSR.bat` additionally runs `pip install --upgrade` for these four packages.

- **Method 2 (Engine artifacts on demand)**:
  The first time **`LoadCCSRModelTensorRT`** runs, the missing engine files (`ccsr_apply_f16io.rtxplan` and `ccsr_trt_aux.safetensors`, ~2.7 GB total) are automatically streamed from Hugging Face into `nodes/CCSR/trt_engines/` with SHA256 verification. You can also place the two files there manually from the [engine repo](https://huggingface.co/ussoewwin/CCSR-ConvRot-INT8-and-TensorRT-Engine).

- **Method 3 (Verify)**:
  ```bash
  python scripts/verify_install.py
  ```

> **Notes**: the CCSR TensorRT nodes require an NVIDIA RTX GPU. The engine `ccsr_apply_f16io.rtxplan` is serialized with **TensorRT-RTX 1.8.2.18** and must match the installed `tensorrt-rtx` runtime (another runtime version rejects it with `Version tag does not match`; rebuild the engine with that version if you need a different runtime). `install.py` was removed in v2.1.4; installation is `requirements.txt` + the on-demand engine download above.

## Usage

### Basic Flow

1. Add the **Nunchaku FLUX LoRA Stack** node to your workflow.
2. Connect the Nunchaku FLUX base model to the `model` input.
3. Set `lora_count` to the number of LoRA slots you want active.
4. Choose `input_mode`:
   - **simple**: Use `lora_wt_X` for all-in-one strength control.
   - **advanced**: Use `model_str_X` and `clip_str_X` for separate strength control.
5. Pick the LoRA file in each active slot and configure the strengths.
6. Connect the output to the next node in your graph.

### Parameters

- **model**: Nunchaku FLUX base model.
- **input_mode**
  - `simple`: Display LoRA name and a single strength slider.
  - `advanced`: Display separate model and CLIP strength sliders.
- **lora_count**: Number of LoRA slots to use (1-10).
- **lora_name_X**: LoRA file for slot X.
- **lora_wt_X**: Overall LoRA strength in simple mode.
- **model_str_X** / **clip_str_X**: Individual strengths in advanced mode.

## Dynamic UI Behavior

- Toggle LoRA slots based on `lora_count`.
- Switch between strength widgets depending on `input_mode`.
- Resize node height to match the visible widget stack.
- Refresh the layout immediately when parameters change.

## Requirements

- ComfyUI (2024 builds or newer recommended)
- Nunchaku core package (`nunchaku`) installed separately in the environment
- LoRA files compatible with Nunchaku FLUX

---

## V2 Nodes (New in v1.12)

### Why V2?

V2 nodes were developed to support **ComfyUI Nodes 2.0 (Desktop version)**. The new architecture required significant changes to widget management and input handling that are incompatible with V1.

### Why Keep V1?

V1 nodes (`NunchakuFluxLoraStack`) remain available for:
- **Backward Compatibility**: Users on ComfyUI 1.x can continue using existing workflows
- **Feature Preservation**: V1's `input_mode` (simple/advanced) is still useful for some workflows
- **Gradual Migration**: Users can transition to V2 at their own pace without breaking existing projects

### V2 Node Overview

This repository now includes multiple V2 nodes with enhanced functionality:

### 1. FLUX LoRA Loader V2 (`FluxLoraMultiLoader_10`)

#### Features
- **Single Dynamic Node**: One node with adjustable slot count (1-10)
- **Combo Box Selector**: Select visible LoRA count (1-10) dynamically via dropdown
- **Auto Height Adjustment**: Node resizes automatically to fit visible slots
- **No Validation Errors**: All LoRA inputs are optional; hidden slots don't cause errors
- **Workflow Persistence**: Settings are saved and restored correctly

#### Usage
1. Add **FLUX LoRA Loader V2** node to your workflow
2. Use the **"🔢 LoRA Count"** dropdown to select how many slots you want visible
3. Configure LoRA files and strengths for visible slots only
4. Hidden slots are physically removed from UI (no padding waste)

#### Parameters
- `model`: Nunchaku FLUX base model (required)
- `🔢 LoRA Count`: Dropdown to select slot count (1-10)
- `lora_name_X`: LoRA filename (optional)
- `lora_wt_X`: LoRA strength, default 1.0 (optional)

### 2. LoRA Stacker V3 (`LoraStackerV3_10`)

Universal LoRA stacker for **standard ComfyUI `MODEL` + `CLIP` pipelines** (SDXL, Flux, WAN2.2, etc.). Same dynamic 1–10 slot UI as **LoRA Stacker V2**, with **toggle controls** for fast comparison and partial stacks.

#### Features
- **Dynamic slot count**: **🔢 LoRA Count** dropdown shows 1–10 slots; node height adjusts automatically
- **Global master switch**: `toggle_all` — when **off**, **no LoRAs are applied** (outputs pass through unchanged)
- **Per-slot switches**: `enabled_1` … `enabled_10` — when `toggle_all` is **on**, each slot can be enabled or disabled independently
- **Standard LoRA loading**: Uses ComfyUI `load_lora_for_models` (model and CLIP strengths are tied to the same value)
- **Negative strengths**: `lora_strength_X` range **-100.0 to 100.0** (step 0.01)

#### Toggle behaviour
| `toggle_all` | `enabled_X` | Slot X applied? |
|--------------|-------------|-----------------|
| Off | (any) | No |
| On | Off | No |
| On | On | Yes (if a LoRA file is selected and strength ≠ 0) |

#### Usage
1. Connect **model** and **clip** from your checkpoint loader
2. Set **🔢 LoRA Count** to the number of visible slots
3. Use **toggle_all** to bypass the entire LoRA stack, or flip individual **enabled** toggles per slot
4. Pick LoRA files and **lora_strength** values for active slots
5. Connect **MODEL** / **CLIP** outputs to the rest of the graph

#### Parameters
- `model`, `clip`: Inputs from your base loader (required)
- `toggle_all`: Master enable for all LoRA slots (default: True)
- `lora_count`: Backend slot limit (synced by UI; hidden on the node face)
- `enabled_X`: Per-slot enable (optional, default True)
- `lora_name_X`: LoRA filename or `None` (optional)
- `lora_strength_X`: Strength for slot X (optional, default 1.0)

### 3. Fast Groups Bypasser V2 (`FastGroupsBypasserV2`)

**Note:** This node is a port from the original [rgthree-comfy](https://github.com/rgthree/rgthree-comfy) implementation and is unrelated to LoRA loading functionality. It is included here as a utility feature for workflow management.

#### Features
- **Group Filtering**: Match by color codes or regex title patterns
- **Toggle Control**: Enable/disable entire node groups with checkboxes
- **Sorting Options**: Position, alphanumeric, or custom alphabet
- **Bypass/Mute Modes**: Choose effect mode
- **Restriction Modes**: Default, max one, or always one group active

#### Usage
1. Add **Fast Groups Bypasser V2** node
2. Configure filters via properties or right-click menu
3. Toggle groups using generated checkbox widgets

---

## Florence-2 nodes

Vision-language nodes built from the Florence-2 model stack bundled under `nodes/florence2/`. They appear under the ComfyUI category **Florence2**. Their class types are namespaced with the `hswq_` prefix (e.g. `hswq_Florence2Run`) to avoid `class_type` collisions with other Florence-2 packs.

### Upstream and integration

The Florence-2 implementation here started from **[kijai/ComfyUI-Florence2](https://github.com/kijai/ComfyUI-Florence2)**. A separate fork was maintained for **Sage Attention 3** support and **Transformers 5.x** APIs; that fork is **merged into this repository** under `nodes/florence2/` **to reduce my own separate-repo maintenance**.

### Compatibility

- **Transformers 5.7**: This integration is tested and maintained against **Transformers 5.x** (including **5.7**). The custom loader path (`load_model` in `nodes/florence2/nodes.py`) is used when `transformers >= 5.0`, matching current `PreTrainedModel` / `dtype` APIs and Florence-2 processor behaviour. Use the `requirements.txt` line `transformers>=4.39.0,!=4.50.*` as the minimum pin; upgrading to **5.7** is supported for these nodes.
- **Sage Attention 3**: Loader nodes expose attention modes **`sage_attention_2`** and **`sage_attention_3`** in addition to `sdpa`, `eager`, and `flash_attention_2`. When **Transformers ≥ 5.0** is installed, the custom Florence-2 attention modules can replace SDPA layers for Sage modes (see `nodes/florence2/modeling_florence2.py` and `nodes/florence2/docs/FIX_04_sage_attention_support.md`). If Sage is selected but Transformers is older than 5.0, the node falls back to **SDPA** and logs a warning.

### Model locations

- **HF download path**: `hswq_DownloadAndLoadFlorence2Model` saves weights under **`ComfyUI/models/LLM/<short_repo_name>/`** (e.g. `Florence-2-base` for `microsoft/Florence-2-base`).
- **Local path**: `hswq_Florence2ModelLoader` lists subfolders already present under **`ComfyUI/models/LLM`**.

### Node reference

| Node | Role |
|------|------|
| **hswq_DownloadAndLoadFlorence2Model** | Choose a preset Hugging Face repo, `fp16` / `bf16` / `fp32`, and **attention** backend; optional **`PEFTLORA`** input and optional `.bin` → `.safetensors` conversion. Returns **`florence2_model`** (`FL2MODEL`). |
| **hswq_DownloadAndLoadFlorence2Lora** | Downloads the fixed PixelProse LoRA repo for chaining into the loader. Returns **`lora`** (`PEFTLORA`). |
| **hswq_Florence2ModelLoader** | Same outputs as the HF downloader but **`model`** is a local directory name under `models/LLM`. |
| **hswq_Florence2Run** | Consumes **`IMAGE`**, **`FL2MODEL`**, **`text_input`**, and **`task`** (e.g. `caption`, `detailed_caption`, `ocr`, `docvqa`, `region_proposal`, …). Optional sampling controls, mask selection string, and seed. Returns **`image`**, **`mask`**, **`caption`**, **`data`** (`JSON`). |

### Requirements (Florence-2)

Install Python deps from the repository root (includes Florence-2 and shared stack):

```bash
python -m pip install -r requirements.txt
```

Florence-2–specific packages include **transformers**, **accelerate**, **peft**, **timm**, **matplotlib**, and **Pillow**, in addition to **nunchaku** used elsewhere in this pack.

## ControlAltAI nodes

Utility nodes from the ControlAltAI family (category **ControlAltAI utils** in ComfyUI). They live under `nodes/controlaltai/` in this pack.

### Upstream and integration

These nodes trace to **[gseth/ControlAltAI-Nodes](https://github.com/gseth/ControlAltAI-Nodes)** (MIT). **My Python 3.13–compatible fork** of those nodes is **merged into this pack** under `nodes/controlaltai/` **to reduce my own separate-repo maintenance** (same node set).

### Node reference

Full node list, parameters, and screenshots: **[nodes/controlaltai/controlalttai.md](nodes/controlaltai/controlalttai.md)**.

Frontend helper for **Integer Settings Advanced**: `js/integer_settings_advanced.js` (served from the pack root `js/` folder).

---

## Color Filter (`ColorFilter`)

### Purpose

Image captioning and tagging nodes (such as **Florence-2** or **WD14 Tagger**) often emit phrases like “black and white” or “monochrome” when they describe the photo. Those tokens can leak into text-to-image prompts and bias the sampler toward grayscale output. **Color Filter** is a small text utility that removes those expressions from a string so downstream workflows see cleaner conditioning text.

### When to use it

- After **Florence-2** (or similar VL caption) nodes, before string preview / prompt assembly.
- After **WD14 Tagger** (or other taggers) when tags include black-and-white-related vocabulary you do not want in the positive prompt.
- Any multiline `STRING` where you want monochrome-related wording stripped automatically.

### Inputs and outputs

| Port | Type | Description |
|------|------|-------------|
| `text` | `STRING` (multiline) | Raw caption or tag string from upstream analysis nodes. |
| `exclude_words` | `STRING` (single-line) | Optional manual words/phrases to remove (separated by commas or newlines). Default is empty. |
| `filtered_text` | `STRING` | Same text with built-in and user-defined words removed; consecutive whitespace is normalized to single spaces (newlines become spaces). |

### Behaviour notes

- Matching uses regular expressions (word-boundary aware for common English terms; non-Latin monochrome-related literals are matched as substrings). Typical English removals include e.g. `black and white`, `monochrome`, and `grayscale`; the full pattern set is defined in `nodes/color_filter/color_filter.py`.
- Custom exclude words specified in `exclude_words` are parsed dynamically (split by commas and newlines), escaped to prevent regex errors, and matched case-insensitively. They are prioritized and matched before the built-in hardcoded words.
- The node lives under category **Text/Filter** in the ComfyUI menu.

---

## CCSR nodes

Image upscaling nodes leveraging the CCSR (Creative Content Super-Resolution) architecture, located under `nodes/CCSR/`. They appear under the ComfyUI category **CCSR**.

### Upstream and integration

The CCSR code here originates from **[kijai/ComfyUI-CCSR](https://github.com/kijai/ComfyUI-CCSR)**, a ComfyUI wrapper around **[csslc/CCSR](https://github.com/csslc/CCSR)** (Apache-2.0). The upstream pack targets the ComfyUI / Python versions of its time, so a **separate fork was maintained** to keep it working on the latest ComfyUI and **Python 3.13** (import structure fixes, dependency updates). Maintaining a whole second repository just for that became wasteful, so the fork was **merged into this repository** under `nodes/CCSR/`.

After the merge the integration went further:

- **fp16 checkpoint support** (Hugging Face `real-world_ccsr-fp16.safetensors`) was added and validated, then the whole CCSR pipeline (tiled VAE encode/decode, ControlNet conditioning, UNet denoise) was verified end-to-end inside this pack.
- The **apply-model (ControlNet + UNet) was exported to ONNX** with static shapes (fixed 64x64 latent = 512 px tile, empty-text context `(1,2,1024)`), converted to **fp16 I/O**, and built into a **TensorRT-RTX 1.8.2.18 engine** (`ccsr_apply_f16io.rtxplan`). The engine runs the whole conditional denoise on the GPU without leaving the graph between ControlNet and UNet (~1.4x vs fp16 PyTorch).
- The remaining non-engine parts (VAE + cond_encoder) were packaged as **aux weights** (`ccsr_trt_aux.safetensors`) so the TRT loader needs **no full checkpoint**.
- **ConvRot INT8** quantization of the UNet/ControlNet was added for the PyTorch path, but since TensorRT turned out both **faster and lighter** than fp16 or INT8 PyTorch inference, the PyTorch nodes were **removed** - this pack now ships the **TensorRT-only** CCSR path (`LoadCCSRModelTensorRT`, `CCSR_Upscale_TRT`).

### Node reference

TensorRT execution path (engine-only, no full checkpoint required). The ControlNet+UNet denoise runs on a TensorRT engine; VAE + cond_encoder run on PyTorch fp16 via aux weights loaded beside the engine.

**Model / engine download** (Hugging Face):
- Main TensorRT Engine repo: <https://huggingface.co/ussoewwin/CCSR-TensorRT-Engine>
- Checkpoint repo: <https://huggingface.co/ussoewwin/CCSR-ConvRot-INT8-and-TensorRT-Engine>

| File | Put it in |
|------|-----------|
| `ccsr_apply_f16io.rtxplan` | `nodes/CCSR/trt_engines/` |
| `ccsr_trt_aux.safetensors` | `nodes/CCSR/trt_engines/` |

> Automatic on-demand setup: The required TensorRT-RTX stack (`tensorrt-rtx`, `triton-windows`, `onnx`, `onnxscript`, `polygraphy` - unpinned) is unified into `requirements.txt`. Missing engine files (`ccsr_apply_f16io.rtxplan`, `ccsr_trt_aux.safetensors`) are automatically downloaded from Hugging Face on demand with SHA256 verification when running the `LoadCCSRModelTensorRT` node.

`steps` is the effective diffusion step count: the t_max/t_min band design is preserved while the schedule is densified so the truncated range contains exactly `steps` timesteps.

| Node | Role |
|------|------|
| **LoadCCSRModelTensorRT** | Engine-only loader. Selects a TRT engine from `nodes/CCSR/trt_engines/*.rtxplan`; ControlNet+UNet run on TensorRT (~1.4x vs fp16 PyTorch). Aux weights are auto-loaded from the same folder. Returns **`ccsr_model`** (`CCSRMODEL`). |
| **CCSR_Upscale_TRT** | TRT-accelerated upscale (fixed tile 512 / latent 64x64 to match the static engine shape). Returns **`upscaled_image`** (`IMAGE`). |

---

## Nunchaku Resolution Selector (`NunchakuResolutionSelector`)

Resolution helper that outputs pixel sizes and an empty **16-channel** latent. Implementation: `nodes/resolution_selector.py`. Menu category: **ussoewwin/resolution**.

### Purpose

Choose a canvas size from a Flux1-oriented preset list (same aspect-ratio vocabulary as the ControlAltAI Megapixel Calculator under `nodes/controlaltai/`), or enter a custom width/height. The node outputs integer sizes, optional hires sizes via `hires_scale`, an empty **16-channel** latent (`batch × 16 × H/8 × W/8`), and a short `info` string for debugging.

### Inputs

| Widget | Type | Description |
|--------|------|-------------|
| `mode` | `Preset` / `Custom` | `Preset` uses the dropdown; `Custom` uses `custom_width` / `custom_height`. |
| `preset` | combo | Flux1 aspect patterns at **1.0 MP** (divisible by 64), plus **High** variants at **1.5 MP** (e.g. `1:1`, `2:3`, `3:4`, `4:5`, `9:16`, `16:9`, ultrawide ratios, …). |
| `custom_width` / `custom_height` | INT (step 8) | Used when `mode` is `Custom`, or as fallback if a preset string cannot be parsed. |
| `hires_scale` | FLOAT (default `1.3`) | Multiplier for `hires_width` / `hires_height` (rounded and snapped to multiples of 8). |
| `batch_size` | INT | Batch dimension of the empty latent. |

### Outputs

| Port | Type | Description |
|------|------|-------------|
| `width` / `height` | INT | Selected pixel size. |
| `hires_width` / `hires_height` | INT | Size after `hires_scale` (min 16, multiple of 8). |
| `latent` | LATENT | Empty samples tensor with **16** channels. |
| `info` | STRING | Human-readable summary (`mode`, source, sizes, scale, batch). |

### Behaviour notes

- Preset labels embed `WxH` (e.g. `4:5 (Artistic Frame) (896x1088)`); dimensions are parsed from that substring.
- Latent spatial size is `height // 8` × `width // 8`.
- Device/dtype for the empty latent follow ComfyUI `intermediate_device` / `intermediate_dtype`.

---

## Use Everywhere nodes

Broadcast and virtual routing nodes under category **everywhere** in ComfyUI (`nodes/everywhere/` and frontend scripts under `js/everywhere/`). Class types and display names carry the **`hswq_`** prefix (e.g. `hswq_AnythingEverywhere`, `hswq_SeedEverywhere`, `hswq_ComboClone`) to avoid collisions with upstream installations.

### Upstream and integration

These nodes trace to **[chrisgoringe/cg-use-everywhere](https://github.com/chrisgoringe/cg-use-everywhere)** (Apache-2.0 License).

Due to front-end architecture changes in recent ComfyUI releases (such as the deprecation of `node.comfyClass` on LiteGraph node instances, required receiver binding on `graphToPrompt`, and uncleaned dangling link references), the official upstream repository ceased working on ComfyUI frontend 1.52.7+.

To address this, I created and maintained a fork with dedicated fixes and submitted a Pull Request to upstream. However, upstream has remained completely unmaintained for three months with no sign of review or updates. Maintaining an isolated separate repository became unnecessary overhead, so the fork is **merged directly into this pack** under `nodes/everywhere/` **to reduce my own separate-repo maintenance** and guarantee reliable functionality in modern ComfyUI.

### Node reference and documentation

Because the Use Everywhere family contains a large number of nodes, routing modifiers, regex rules, and group/color filtering mechanics, documenting every single parameter here is impractical. Full functional usage, design concepts, and tutorials are available directly on the official upstream repository:

- **Official upstream documentation & usage guide**: **[chrisgoringe/cg-use-everywhere](https://github.com/chrisgoringe/cg-use-everywhere)**

---

## MultiGPU nodes

Multi-GPU model distribution for ComfyUI (DisTorch / DisTorch2): loaders with a `device` parameter so that parts of a model (UNet, CLIP, VAE, ControlNet, ...) can live on other GPUs or system RAM instead of the main compute device. Located under `nodes/multigpu/`. All node ids are namespaced with the **`hswq_`** prefix (e.g. `hswq_DeviceSelectorMultiGPU`, `hswq_UNETLoaderMultiGPU`, `hswq_CheckpointLoaderSimpleDisTorch2MultiGPU`), so this pack can be installed alongside the original `comfyui-multigpu` pack without id collisions.

### Upstream and integration

These nodes originate from **[pollockjj/ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU)** (GPL-3.0, see `nodes/multigpu/LICENSE`; originally created by [Alexander Dzhoganov](https://github.com/AlexanderDzhoganov), maintained by [pollockjj](https://github.com/pollockjj)).

**Why the original is no longer usable:** the upstream repository announced that it **is no longer maintained** and **will be archived on 30 September 2026** ("There will be no further code updates or support from the maintainer"; "future compatibility with ComfyUI, ComfyUI-Manager or other custom nodes is unsupported"). The repository is now archived (last push 2026-09-20) and **no longer supports the latest ComfyUI versions**. To keep the nodes usable on current ComfyUI, and in accordance with the upstream license (**GPL-3.0**), the code was **integrated into this pack** under `nodes/multigpu/` and **development continues here** (same pattern as the Florence-2 and CCSR nodes, see their **Upstream and integration** sections).

Changes made in this integration:

- **Namespaced node ids**: every registered node id is prefixed with `hswq_` (48 nodes), and the display names carry the `[HSWQ]` suffix. This avoids `class_type` collisions with the original `comfyui-multigpu` pack (which registers the same node ids without the prefix).
- The node documentation under `web/docs/` is renamed to `hswq_<NodeId>.md` to match the node ids.
- **License**: the vendored code is **GPL-3.0** (`nodes/multigpu/LICENSE`). The pack root remains Apache-2.0; the GPL-3.0 subtree applies to `nodes/multigpu/`.

### Node reference

Detailed node documentation (parameters, inputs/outputs, DisTorch2 allocation modes `bytes` / `ratio` / `fraction`, device selector, GGUF/DisTorch2 loaders, WanVideoWrapper nodes, etc.) is maintained on the upstream repository:

- **Official upstream documentation**: **[pollockjj/ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU)**

The following node families are included (ids in this pack are `hswq_<id>`):

| Family | Nodes |
|--------|-------|
| Device selection | `DeviceSelectorMultiGPU` |
| Standard ComfyUI loaders | `CheckpointLoaderSimple`, `CheckpointLoaderAdvanced`, `UNETLoader`, `VAELoader`, `CLIPLoader`, `DualCLIPLoader`, `TripleCLIPLoader`, `QuadrupleCLIPLoader`, `CLIPVisionLoader`, `ControlNetLoader`, `DiffusersLoader`, `DiffControlNetLoader` (+ each `*DisTorch2` variant) |
| GGUF loaders | `UnetLoaderGGUF`, `UnetLoaderGGUFAdvanced`, `CLIPLoaderGGUF`, `DualCLIPLoaderGGUF`, `TripleCLIPLoaderGGUF`, `QuadrupleCLIPLoaderGGUF` (+ `DisTorch` and `DisTorch2` variants) |
| Third-party integrations (registered when the target pack is installed) | LTXVideo, Florence-2, bitsandbytes NF4, x-flux-comfyui, MMAudio, PuLID, WanVideoWrapper, `UNetLoaderLP`, `LoadFluxControlNet` |

---

## Release History

See [Changelog](md/CHANGELOG.md) for the full release history.

## Credits

- Dynamic UI implementation based on [efficiency-nodes-comfyui](https://github.com/jags111/efficiency-nodes-comfyui)
- Fast Groups Bypasser V2 ported from [rgthree-comfy](https://github.com/rgthree/rgthree-comfy)
- Florence-2 nodes trace to [kijai/ComfyUI-Florence2](https://github.com/kijai/ComfyUI-Florence2); extended here for Sage Attention 3 and Transformers 5.x, then integrated under `nodes/florence2/` (see **Upstream and integration** above)
- ControlAltAI — see **[ControlAltAI nodes](#controlaltai-nodes)** (upstream MIT)
- CCSR nodes trace to [kijai/ComfyUI-CCSR](https://github.com/kijai/ComfyUI-CCSR); extended here for the latest ComfyUI environment and Python 3.13, then integrated under `nodes/CCSR/` (see **Upstream and integration** above)
- Use Everywhere nodes trace to [chrisgoringe/cg-use-everywhere](https://github.com/chrisgoringe/cg-use-everywhere) (Apache-2.0); updated here for modern ComfyUI frontend compatibility (1.52.7+) and integrated under `nodes/everywhere/` and `js/everywhere/` (see **[Use Everywhere nodes](#use-everywhere-nodes)** above)
- MultiGPU nodes trace to [pollockjj/ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU) (GPL-3.0); integrated under `nodes/multigpu/` and continued here after the upstream archive (see **MultiGPU nodes** above)

## License

- This repository is licensed under **Apache-2.0**
- Fast Groups Bypasser V2 is ported from [rgthree-comfy](https://github.com/rgthree/rgthree-comfy) and is licensed under **MIT License**
- Florence-2 code under `nodes/florence2/` is derived from [kijai/ComfyUI-Florence2](https://github.com/kijai/ComfyUI-Florence2) and is licensed under the **MIT License**; see `nodes/florence2/LICENSE` for the full text and copyright notice for that subtree.
- ControlAltAI code under `nodes/controlaltai/` — **MIT License** (see [ControlAltAI nodes](#controlaltai-nodes))
- CCSR code under `nodes/CCSR/` is derived from [kijai/ComfyUI-CCSR](https://github.com/kijai/ComfyUI-CCSR) (which is based on the original [csslc/CCSR](https://github.com/csslc/CCSR) Apache-2.0 implementation).
- Use Everywhere code under `nodes/everywhere/` and `js/everywhere/` is derived and ported from [chrisgoringe/cg-use-everywhere](https://github.com/chrisgoringe/cg-use-everywhere) and is licensed under the **Apache-2.0 License**; see `nodes/everywhere/LICENSE` for the full text and copyright notice for that subtree.
- MultiGPU code under `nodes/multigpu/` is derived from [pollockjj/ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU) and is licensed under the **GPL-3.0 License**; see `nodes/multigpu/LICENSE` for the full text and copyright notice for that subtree.
