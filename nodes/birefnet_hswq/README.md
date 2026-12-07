# BiRefNet (HSWQ integration)

Background removal nodes for ComfyUI, ported into this pack from
[ZHO-ZHO-ZHO/ComfyUI-BiRefNet-ZHO](https://github.com/ZHO-ZHO-ZHO/ComfyUI-BiRefNet-ZHO)
(GPL-3.0, see [LICENSE](LICENSE)), which in turn builds on
[ZhengPeng7/BiRefNet](https://github.com/zhengpeng7/birefnet).

## Why this port exists

The upstream pack registers its nodes as `BiRefNet_ModelLoader_Zho` /
`BiRefNet_Zho` and imports its vendored code through bare top-level module names
(`models`, `config`, `dataset`, `preproc`, `myutils`). Installing it alongside
this pack risks:

- **node id collision** on those two class types, and
- **module shadowing** — a second copy of top-level `models` / `config` in
  `sys.modules` breaks whichever pack imported first, and it also clobbers
  ComfyUI's own `config` module.

This port therefore uses a completely separate namespace:

| Item | Upstream | Here |
|---|---|---|
| Package | `models/ config/ dataset/ ...` (top level) | `nodes.birefnet_hswq.*` |
| Node ids | `BiRefNet_ModelLoader_Zho`, `BiRefNet_Zho` | `HSWQ_BiRefNetModelLoader`, `HSWQ_BiRefNetRemoveBackground` |
| Widget names | `birefnet_model`, `image` | `hswq_birefnet_model`, `hswq_image`, ... |
| Return type | `BRNMODEL` | `HSWQ_BIRENET_MODEL` |
| Model folder | `models/BiRefNet` | `models/BiRefNet_HSWQ` |
| Category menu | `🧹BiRefNet` | `HSWQ/BiRefNet` |

Both packs can be installed at the same time.

## Models

Place the BiRefNet checkpoint in `models/BiRefNet_HSWQ/`:

- `BiRefNet-ep480.pth` — general purpose
- `BiRefNet-DIS_ep580.pth` — DIS (dichotomous image segmentation) variant

The `pvt_v2_b2/b5` and `swin_v1_b/l` backbone checkpoints in the same folder are
not required (BiRefNet's own checkpoint carries every weight); they are only read
if you load one of those backbone files directly.

The architecture of this port is fixed to the `pvt_v2_b5` / `swin_v1_l` decision
baked into [config.py](config.py) — the same setting the upstream pack uses.

## Nodes

### HSWQ BiRefNet Model Loader — `HSWQ_BiRefNetModelLoader`

| Input | Type | Notes |
|---|---|---|
| `hswq_birefnet_model` | combo | files from `models/BiRefNet_HSWQ` |
| `hswq_device` | `auto` / `cuda` / `cpu` | `auto` prefers CUDA |

Output: `HSWQ_BIRENET_MODEL` (the loaded model, kept on the device so it can be
reused by several remove-background nodes without reloading).

### HSWQ BiRefNet Remove Background — `HSWQ_BiRefNetRemoveBackground`

| Input | Type | Notes |
|---|---|---|
| `hswq_birefnet_model` | `HSWQ_BIRENET_MODEL` | from the loader |
| `hswq_image` | `IMAGE` | batches are processed frame by frame |
| `hswq_invert_mask` | `BOOLEAN` | optional, swaps foreground/background |

Outputs:

- `image` — RGBA cut-out (alpha = mask), same size as the input
- `mask` — `MASK`, alpha in `[0, 1]`, min/max normalised per image

Inference runs at 1024x1024 internally and the mask is resized back to the
original resolution.

## Licence

The vendored code is GPL-3.0 (see [LICENSE](LICENSE)); BiRefNet itself is MIT.
