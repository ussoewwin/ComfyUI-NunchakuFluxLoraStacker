# ComfyUI-NunchakuFluxLoraStack-and-VariousTools

<table align="center">
  <tr>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="../README.md"><font color="#4b5563"><b>EN</b></font></a></td>
    <td align="center" bgcolor="#d4465e" width="88" height="36"><font color="#ffffff"><b>中文</b></font></td>
  </tr>
</table>
<p align="center">
<img src="https://raw.githubusercontent.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/main/image.png" width="300">
</p>

本仓库提供 **十三个** ComfyUI 自定义节点：

在 **AMD / ROCm**（以及其他无法导入官方 `nunchaku` 包的环境）下，**面向 Nunchaku FLUX 的功能会被禁用**，本包仍可加载，**其余节点可继续使用**。对 nunchaku 导入做保护、避免因缺少或导入失败而导致整包无法加载——这一思路来自 PR 提案者 **[0xDELUXA](https://github.com/0xDELUXA)**（[PR #6](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/pull/6)）。

1. **FLUX LoRA Loader V2** (`FluxLoraMultiLoader_10`) - 用于 Nunchaku FLUX 模型的动态多 LoRA 加载，带下拉框 UI
    
    <img src="../png/FLUX%20LoRA%20Loader%20V2.png" width="400">

2. **LoRA Stacker V2** (`LoraStackerV2_10`) - 用于标准 SD 模型（SDXL、Flux、WAN2.2 等）的通用 LoRA 加载器，带动态 10 槽位 UI
    
    <img src="../png/LoRA%20Stacker%20V2.png" width="400">

3. **LoRA Stacker V3** (`LoraStackerV3_10`) - 与 V2 相同的标准 SD 模型 LoRA 堆叠器，另增 **全局 `toggle_all`** 与 **每槽位 `enabled` 开关**，便于快速 A/B 对比与部分堆叠
    
    <img src="../png/LoRA%20Stacker%20V3.png" width="400">

4. **SDNQ LoRA Stacker V2** (`SDNQLoraStackerV2_10`) - 用于 SDNQ 量化模型的专用 LoRA 加载器，带动态 10 槽位 UI（设计用于 [comfyui-sdnq-splited](https://github.com/ussoewwin/comfyui-sdnq-splited)）
    
    <img src="../png/SDNQ%20LoRA%20Stacker%20V2.png" width="400">

5. **Fast Groups Bypasser V2** (`FastGroupsBypasserV2`) - 基于组的节点控制工具（从 [rgthree-comfy](https://github.com/rgthree/rgthree-comfy) 移植）
    
    <img src="../png/Fast%20Groups%20Bypasser%20V2.png" width="400">

6. **Universal LoRA Analyzer** (`UniversalLoRAAnalyzer`) - 分析 LoRA 文件（模型类型、触发词、基础模型、Civitai/HuggingFace URL）而无需将其加载到图中
    
    <img src="../png/loraana.png" width="400">

7. **Color Filter** (`ColorFilter`) - 从视觉语言标记（如 Florence-2、WD14 Tagger）生成的描述文本中移除单色/黑白相关词语（支持内置模式和用户自定义排除词），然后再输入下游节点
    
    <img src="../png/colorfilter.png" width="400">

8. **Florence-2**（四个节点：`DownloadAndLoadFlorence2Model`、`DownloadAndLoadFlorence2Lora`、`Florence2ModelLoader`、`Florence2Run`）— 加载 Florence-2 系列视觉语言检查点（Hugging Face 下载或本地 `models/LLM`），可选 PEFT LoRA，然后运行描述、OCR、DocVQA、定位、分割和提示生成任务；输出包括 `FL2MODEL`、`PEFTLORA`、标注图像、蒙版和字符串。

    <img src="../png/Florence2.png" width="400">

9. **ControlAltAI**（11 个节点）— 我的 Python 3.13 分支，现位于 `nodes/controlaltai/`（参见下方 **[ControlAltAI 节点](#controlaltai-节点)**）。

10. **CCSR (TensorRT)**（两个节点：`LoadCCSRModelTensorRT`、`CCSR_Upscale_TRT`）— CCSR ControlNet+UNet 的 TRT 引擎加速（纯引擎加载，VAE/cond_encoder 辅助权重，相比 fp16 PyTorch 约 1.4 倍速）。预编译引擎与辅助权重：<https://huggingface.co/ussoewwin/CCSR-TensorRT-Engine>（参见下方 **[CCSR 节点](#ccsr-节点)**）。
    
    <img src="../png/ccsr.png" width="400">

11. **Nunchaku Resolution Selector**（`NunchakuResolutionSelector`）— 从 Flux1 风格的宽高比预设（或自定义尺寸）选择宽高，输出 hires 尺寸、空 **16 通道** latent，以及 info 字符串（参见下方 **[Nunchaku Resolution Selector](#nunchaku-resolution-selector-nunchakuresolutionselector)**）。

    <img src="../png/Resolution%20Selector.png" width="400">

12. **Use Everywhere**（分类 **everywhere**）— Use Everywhere 节点系列的集成移植版本（`hswq_AnythingEverywhere`、`hswq_SeedEverywhere`、`hswq_ComboClone` 等），完全兼容 ComfyUI 前端 1.52.7+（参见下方 **[Use Everywhere 节点](#use-everywhere-节点)**）。

13. **MultiGPU（DisTorch）** — MultiGPU/DisTorch2 加载器家族的集成分支，用于将 `.safetensors`/GGUF 模型分布到多个 GPU（参见下方 **[MultiGPU 节点](#multigpu-节点)**）。

---

## 功能 (V1 - 旧版节点)

- **动态槽位可见性**: LoRA 控件数量跟随 `lora_count`
- **简单 / 高级模式**: 在单强度和双强度输入之间切换
- **自动布局调整**: 节点高度根据可见控件自动扩展或收缩
- **Nunchaku FLUX 就绪**: 专为 Nunchaku FLUX 检查点格式构建

## 安装

### 标准安装

1. 在您的 `ComfyUI/custom_nodes` 目录中克隆仓库：
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker.git
   ```
2. 在您的 ComfyUI 环境中安装依赖项：
   ```bash
   pip install -r requirements.txt
   ```
3. 重启 ComfyUI 以加载节点。

### CCSR TensorRT 加速配置（自动化）

CCSR 超分辨率放大采用 NVIDIA TensorRT-RTX 加速。您可以通过以下任一方式自动配置完整的 TensorRT 运行环境：

- **方法 1（依赖安装）**：
  在仓库根目录安装运行时栈：
  ```bash
  python -m pip install -r requirements.txt
  ```
  `requirements.txt` 列出 TensorRT-RTX 依赖栈而不固定版本（`tensorrt-rtx`、`triton-windows` / `triton`、`onnx`、`onnxscript`、`polygraphy`），每次安装都解析最新版本。`Install TensorRT CCSR.bat` 还会对这四个包执行 `pip install --upgrade`。

- **方法 2（引擎文件按需下载）**：
  首次运行 **`LoadCCSRModelTensorRT`** 时，缺失的引擎文件（`ccsr_apply_f16io.rtxplan` 与 `ccsr_trt_aux.safetensors`，共约 2.7 GB）会自动从 Hugging Face 流式下载到 `nodes/CCSR/trt_engines/` 并校验 SHA256。也可以从[引擎仓库](https://huggingface.co/ussoewwin/CCSR-ConvRot-INT8-and-TensorRT-Engine)手动放置这两个文件。

- **方法 3（验证）**：
  ```bash
  python scripts/verify_install.py
  ```

> **注意**：CCSR TensorRT 节点需要 NVIDIA RTX GPU。引擎 `ccsr_apply_f16io.rtxplan` 由 **TensorRT-RTX 1.8.2.18** 序列化，必须与已安装的 `tensorrt-rtx` 运行时版本一致（其他版本会报 `Version tag does not match`，换版本需用该版本重建引擎）。`install.py` 已在 v2.1.4 移除；安装方式为 `requirements.txt` + 上述按需引擎下载。

## 使用方法

### 基本流程

1. 将 **Nunchaku FLUX LoRA Stack** 节点添加到您的工作流中。
2. 将 Nunchaku FLUX 基础模型连接到 `model` 输入。
3. 将 `lora_count` 设置为您想要激活的 LoRA 槽位数量。
4. 选择 `input_mode`：
   - **simple**: 使用 `lora_wt_X` 进行统一强度控制。
   - **advanced**: 使用 `model_str_X` 和 `clip_str_X` 进行分别的强度控制。
5. 在每个激活的槽位中选择 LoRA 文件并配置强度。
6. 将输出连接到图中的下一个节点。

### 参数

- **model**: Nunchaku FLUX 基础模型。
- **input_mode**
  - `simple`: 显示 LoRA 名称和单个强度滑块。
  - `advanced`: 显示独立的模型强度和 CLIP 强度滑块。
- **lora_count**: 要使用的 LoRA 槽位数量 (1-10)。
- **lora_name_X**: 槽位 X 的 LoRA 文件。
- **lora_wt_X**: 简单模式下的整体 LoRA 强度。
- **model_str_X** / **clip_str_X**: 高级模式下的独立强度。

## 动态 UI 行为

- 根据 `lora_count` 切换 LoRA 槽位。
- 根据 `input_mode` 切换强度控件。
- 调整节点高度以匹配可见的控件堆栈。
- 参数更改时立即刷新布局。

## 要求

- ComfyUI（推荐 2024 版本或更新版本）
- Nunchaku 核心包 (`nunchaku`) 需单独安装到环境中
- 与 Nunchaku FLUX 兼容的 LoRA 文件

---

## V2 节点 (v1.12 新增)

### 为什么选择 V2？

V2 节点是为支持 **ComfyUI Nodes 2.0 (桌面版)** 而开发的。新架构需要对控件管理和输入处理进行重大更改，这些更改与 V1 不兼容。

### 为什么保留 V1？

V1 节点 (`NunchakuFluxLoraStack`) 仍然可用，原因如下：
- **向后兼容**: ComfyUI 1.x 的用户可以继续使用现有工作流
- **功能保留**: V1 的 `input_mode` (simple/advanced) 对某些工作流仍然有用
- **渐进迁移**: 用户可以按自己的节奏过渡到 V2，而不会破坏现有项目

### V2 节点概览

本仓库现包含多个功能增强的 V2 节点：

### 1. FLUX LoRA Loader V2 (`FluxLoraMultiLoader_10`)

#### 功能
- **单一动态节点**: 一个节点，槽位数量可调 (1-10)
- **下拉框选择器**: 通过下拉菜单动态选择可见的 LoRA 数量 (1-10)
- **自动高度调整**: 节点自动调整大小以适应可见槽位
- **无验证错误**: 所有 LoRA 输入均为可选；隐藏的槽位不会导致错误
- **工作流持久化**: 设置会正确保存和恢复

#### 使用方法
1. 将 **FLUX LoRA Loader V2** 节点添加到您的工作流
2. 使用 **"🔢 LoRA Count"** 下拉菜单选择要显示的槽位数量
3. 仅配置可见槽位的 LoRA 文件和强度
4. 隐藏的槽位从 UI 中物理移除（无填充浪费）

#### 参数
- `model`: Nunchaku FLUX 基础模型 (必需)
- `🔢 LoRA Count`: 选择槽位数量的下拉菜单 (1-10)
- `lora_name_X`: LoRA 文件名 (可选)
- `lora_wt_X`: LoRA 强度，默认 1.0 (可选)

### 2. LoRA Stacker V3 (`LoraStackerV3_10`)

适用于 **标准 ComfyUI `MODEL` + `CLIP` 流水线**（SDXL、Flux、WAN2.2 等）的通用 LoRA 堆叠器。与 **LoRA Stacker V2** 相同的动态 1–10 槽位 UI，并增加 **开关控件**，便于快速对比与部分堆叠。

#### 功能
- **动态槽位数量**：**🔢 LoRA Count** 下拉框显示 1–10 个槽位；节点高度自动调整
- **全局总开关**：`toggle_all` — **关闭** 时 **不应用任何 LoRA**（输出原样透传）
- **每槽位开关**：`enabled_1` … `enabled_10` — 当 `toggle_all` **开启** 时，各槽位可独立启用或禁用
- **标准 LoRA 加载**：使用 ComfyUI `load_lora_for_models`（模型与 CLIP 强度绑定为同一数值）
- **负强度**：`lora_strength_X` 范围 **-100.0 至 100.0**（步长 0.01）

#### 开关行为
| `toggle_all` | `enabled_X` | 槽位 X 是否应用？ |
|--------------|-------------|-------------------|
| 关 | （任意） | 否 |
| 开 | 关 | 否 |
| 开 | 开 | 是（已选择 LoRA 文件且强度 ≠ 0） |

#### 使用方法
1. 从检查点加载器连接 **model** 与 **clip**
2. 将 **🔢 LoRA Count** 设为要显示的槽位数量
3. 使用 **toggle_all** 绕过整个 LoRA 堆叠，或按槽位切换 **enabled** 开关
4. 为启用的槽位选择 LoRA 文件并设置 **lora_strength**
5. 将 **MODEL** / **CLIP** 输出连接到图的其余部分

#### 参数
- `model`、`clip`：来自基础加载器的输入（必需）
- `toggle_all`：所有 LoRA 槽位的总开关（默认：True）
- `lora_count`：后端槽位上限（由 UI 同步；节点面上隐藏）
- `enabled_X`：每槽位启用（可选，默认 True）
- `lora_name_X`：LoRA 文件名或 `None`（可选）
- `lora_strength_X`：槽位 X 的强度（可选，默认 1.0）

### 3. Fast Groups Bypasser V2 (`FastGroupsBypasserV2`)

**注意:** 此节点是从原始 [rgthree-comfy](https://github.com/rgthree/rgthree-comfy) 实现移植的，与 LoRA 加载功能无关。它作为工作流管理的实用工具包含在此处。

#### 功能
- **组过滤**: 通过颜色代码或正则表达式标题模式匹配
- **切换控制**: 使用复选框启用/禁用整个节点组
- **排序选项**: 位置、字母数字或自定义字母顺序
- **绕过/静音模式**: 选择效果模式
- **限制模式**: 默认、最多一个或始终一个组激活

#### 使用方法
1. 添加 **Fast Groups Bypasser V2** 节点
2. 通过属性或右键菜单配置过滤器
3. 使用生成的复选框控件切换组

---

## Florence-2 节点

视觉语言节点，基于 Florence-2 模型堆栈构建，位于 `nodes/florence2/` 下。它们在 ComfyUI 分类 **Florence2** 下显示。

### 上游和集成

此处的 Florence-2 实现源自 **[kijai/ComfyUI-Florence2](https://github.com/kijai/ComfyUI-Florence2)**。为支持 **Sage Attention 3** 和 **Transformers 5.x** API 维护了一个单独的分支；该分支已**合并到本仓库**的 `nodes/florence2/` 下，**以减少我自己的独立仓库维护**。

### 兼容性

- **Transformers 5.7**: 此集成针对 **Transformers 5.x** (包括 **5.7**) 进行了测试和维护。当 `transformers >= 5.0` 时，使用自定义加载器路径 (`nodes/florence2/nodes.py` 中的 `load_model`)，匹配当前的 `PreTrainedModel` / `dtype` API 和 Florence-2 处理器行为。使用 `requirements.txt` 中的行 `transformers>=4.39.0,!=4.50.*` 作为最低版本；升级到 **5.7** 对这些节点是支持的。
- **Sage Attention 3**: 加载器节点除了 `sdpa`、`eager` 和 `flash_attention_2` 外，还提供 **`sage_attention_2`** 和 **`sage_attention_3`** 注意力模式。当安装了 **Transformers ≥ 5.0** 时，自定义 Florence-2 注意力模块可以替换 SDPA 层以使用 Sage 模式（参见 `nodes/florence2/modeling_florence2.py` 和 `nodes/florence2/docs/FIX_04_sage_attention_support.md`）。如果选择了 Sage 但 Transformers 版本低于 5.0，节点将回退到 **SDPA** 并记录警告。

### 模型位置

- **HF 下载路径**: `DownloadAndLoadFlorence2Model` 将权重保存到 **`ComfyUI/models/LLM/<短仓库名>/`**（例如 `Florence-2-base` 对应 `microsoft/Florence-2-base`）。
- **本地路径**: `Florence2ModelLoader` 列出 **`ComfyUI/models/LLM`** 下已存在的子文件夹。

### 节点参考

| 节点 | 角色 |
|------|------|
| **DownloadAndLoadFlorence2Model** | 选择预设的 Hugging Face 仓库、`fp16` / `bf16` / `fp32`，以及**注意力**后端；可选的 **`PEFTLORA`** 输入和可选的 `.bin` → `.safetensors` 转换。返回 **`florence2_model`** (`FL2MODEL`)。 |
| **DownloadAndLoadFlorence2Lora** | 下载固定的 PixelProse LoRA 仓库以链接到加载器。返回 **`lora`** (`PEFTLORA`)。 |
| **Florence2ModelLoader** | 与 HF 下载器相同的输出，但 **`model`** 是 `models/LLM` 下的本地目录名。 |
| **Florence2Run** | 接收 **`IMAGE`**、**`FL2MODEL`**、**`text_input`** 和 **`task`**（如 `caption`、`detailed_caption`、`ocr`、`docvqa`、`region_proposal`……）。可选的采样控制、蒙版选择字符串和种子。返回 **`image`**、**`mask`**、**`caption`**、**`data`** (`JSON`)。 |

### 要求 (Florence-2)

从仓库根目录安装 Python 依赖（包括 Florence-2 和共享堆栈）：

```bash
python -m pip install -r requirements.txt
```

Florence-2 特定包包括 **transformers**、**accelerate**、**peft**、**timm**、**matplotlib** 和 **Pillow**，以及此包中其他地方使用的 **nunchaku**。

## ControlAltAI 节点

来自 ControlAltAI 系列的实用节点（在 ComfyUI 中分类为 **ControlAltAI utils**）。它们位于本包的 `nodes/controlaltai/` 下。

### 上游和集成

这些节点源自 **[gseth/ControlAltAI-Nodes](https://github.com/gseth/ControlAltAI-Nodes)** (MIT)。**我的 Python 3.13 兼容分支**已**合并到本包**的 `nodes/controlaltai/` 下，**以减少我自己的独立仓库维护**（相同的节点集）。

### 节点参考

完整的节点列表、参数和截图：**[zhmd/controlalttai.md](controlalttai.md)**。

**Integer Settings Advanced** 的前端辅助：`js/integer_settings_advanced.js`（从包根目录 `js/` 文件夹提供）。

---

## Color Filter (`ColorFilter`)

### 用途

图像描述和标记节点（如 **Florence-2** 或 **WD14 Tagger**）在描述照片时经常输出 "black and white" 或 "monochrome" 等短语。这些标记可能会泄漏到文本到图像的提示中，使采样器偏向灰度输出。**Color Filter** 是一个小型文本工具，可从字符串中移除这些表达，使下游工作流获得更清洁的条件文本。

### 何时使用

- 在 **Florence-2**（或类似的 VL 描述）节点之后，字符串预览/提示组装之前。
- 在 **WD14 Tagger**（或其他标记器）之后，当标签包含您不希望出现在正面提示中的黑白相关词汇时。
- 任何多行 `STRING`，您希望自动移除单色相关词语。

### 输入和输出

| 端口 | 类型 | 描述 |
|------|------|------|
| `text` | `STRING` (多行) | 来自上游分析节点的原始描述或标签字符串。 |
| `exclude_words` | `STRING` (单行) | 可选的手动词语/短语，以移除（用逗号或换行分隔）。默认为空。 |
| `filtered_text` | `STRING` | 移除内置和用户定义词语后的相同文本；连续空格标准化为单个空格（换行变为空格）。 |

### 行为说明

- 匹配使用正则表达式（常见英文术语具有词边界感知；非拉丁单色相关文字作为子字符串匹配）。典型的英文移除包括例如 `black and white`、`monochrome` 和 `grayscale`；完整的模式集在 `nodes/color_filter/color_filter.py` 中定义。
- 在 `exclude_words` 中指定的自定义排除词会被动态解析（按逗号和换行分割）、转义以防止正则表达式错误，并进行不区分大小写的匹配。它们被优先处理，在内置硬编码词之前匹配。
- 该节点位于 ComfyUI 菜单的 **Text/Filter** 分类下。

---

## CCSR 节点

基于 CCSR (Creative Content Super-Resolution) 架构的图像超分辨率放大节点，位于 `nodes/CCSR/` 下。它们在 ComfyUI 菜单的 **CCSR** 分类下显示。

### 上游和集成

此处的 CCSR 实现源自 **[kijai/ComfyUI-CCSR](https://github.com/kijai/ComfyUI-CCSR)**，一个基于 **[csslc/CCSR](https://github.com/csslc/CCSR)** (Apache-2.0) 的 ComfyUI 封装。为支持最新的 ComfyUI 环境和 **Python 3.13** 维护了一个单独的分支；该分支已**合并到本仓库**的 `nodes/CCSR/` 下，**以减少我自己的独立仓库维护**。

- 添加并验证了 **fp16 检查点支持**（Hugging Face `real-world_ccsr-fp16.safetensors`），并在本节点包内端到端验证了完整的 CCSR 流水线（分块 VAE 编码/解码、ControlNet 条件、UNet 去噪）。
- **apply-model (ControlNet + UNet) 已导出为静态形状 ONNX**（固定 64x64 latent = 512 px 瓦片，空文本上下文 `(1,2,1024)`），转换为 **fp16 I/O**，并构建为 **TensorRT-RTX 引擎**（`ccsr_apply_f16io.rtxplan`）。该引擎在 GPU 上完整运行条件去噪，且在 ControlNet 和 UNet 之间不离开计算图（相比 fp16 PyTorch 约快 1.4 倍）。
- 剩余非引擎部分（VAE + cond_encoder）被打包为**辅助权重**（`ccsr_trt_aux.safetensors`），因此 TRT 加载器**无需完整检查点**。
- UNet/ControlNet 曾为 PyTorch 路径添加了 **ConvRot INT8** 量化，但由于 TensorRT 推理比 fp16 或 INT8 PyTorch 既**更快又更轻量**，因此移除了 PyTorch 节点 —— 本仓库现提供**纯 TensorRT** CCSR 路径（`LoadCCSRModelTensorRT`, `CCSR_Upscale_TRT`）。

### 节点参考

TensorRT 执行路径（纯引擎，无需完整检查点）。ControlNet+UNet 去噪在 TensorRT 引擎上运行；VAE + cond_encoder 通过引擎同目录加载的辅助权重在 PyTorch fp16 上运行。

**模型 / 引擎下载**（Hugging Face）：
- TensorRT 引擎仓库：<https://huggingface.co/ussoewwin/CCSR-TensorRT-Engine>
- 检查点仓库：<https://huggingface.co/ussoewwin/CCSR-ConvRot-INT8-and-TensorRT-Engine>

| 文件 | 存放位置 |
|------|-----------|
| `ccsr_apply_f16io.rtxplan` | `nodes/CCSR/trt_engines/` |
| `ccsr_trt_aux.safetensors` | `nodes/CCSR/trt_engines/` |

> 自动按需配置：所需的 TensorRT-RTX 依赖栈（`tensorrt-rtx`、`triton-windows`、`onnx`、`onnxscript`、`polygraphy`，不固定版本）已统一集成至 `requirements.txt`。运行 `LoadCCSRModelTensorRT` 节点时，缺失的引擎与辅助权重文件（`ccsr_apply_f16io.rtxplan`、`ccsr_trt_aux.safetensors`）会自动从 Hugging Face 按需下载并校验 SHA256。

`steps` 为有效扩散步数：保留了 t_max/t_min 区间设计，但加密了调度采样，使截断区间恰好包含 `steps` 个时间步。

| 节点 | 角色 |
|------|------|
| **LoadCCSRModelTensorRT** | 纯引擎加载器。从 `nodes/CCSR/trt_engines/*.rtxplan` 选择 TRT 引擎；ControlNet+UNet 在 TensorRT 上运行（相比 fp16 PyTorch 约 1.4 倍速）。辅助权重从同目录自动加载。返回 **`ccsr_model`** (`CCSRMODEL`)。 |
| **CCSR_Upscale_TRT** | TRT 加速放大（固定 512 瓦片 / 64x64 latent，与静态引擎形状完全匹配）。返回 **`upscaled_image`** (`IMAGE`)。 |

---

## Nunchaku Resolution Selector (`NunchakuResolutionSelector`)

输出像素尺寸与空 **16 通道** latent 的分辨率辅助节点。实现：`nodes/resolution_selector.py`。菜单分类：**ussoewwin/resolution**。

### 用途

从面向 Flux1 的预设列表（与 `nodes/controlaltai/` 下 ControlAltAI Megapixel Calculator 相同的宽高比词汇）选择画布尺寸，或输入自定义宽高。节点输出整型尺寸、经 `hires_scale` 计算的 hires 尺寸、空 **16 通道** latent（`batch × 16 × H/8 × W/8`），以及用于调试的简短 `info` 字符串。

### 输入

| 控件 | 类型 | 说明 |
|------|------|------|
| `mode` | `Preset` / `Custom` | `Preset` 使用下拉预设；`Custom` 使用 `custom_width` / `custom_height`。 |
| `preset` | combo | Flux1 宽高比预设（**1.0 MP**，64 对齐），以及 **High** 变体（**1.5 MP**）（例如 `1:1`、`2:3`、`3:4`、`4:5`、`9:16`、`16:9`、超宽比等）。 |
| `custom_width` / `custom_height` | INT（步进 8） | `mode` 为 `Custom` 时使用；预设字符串无法解析时作为回退。 |
| `hires_scale` | FLOAT（默认 `1.3`） | `hires_width` / `hires_height` 的倍率（四舍五入并对齐到 8 的倍数）。 |
| `batch_size` | INT | 空 latent 的 batch 维。 |

### 输出

| 端口 | 类型 | 说明 |
|------|------|------|
| `width` / `height` | INT | 选定的像素尺寸。 |
| `hires_width` / `hires_height` | INT | 应用 `hires_scale` 后的尺寸（最小 16，8 的倍数）。 |
| `latent` | LATENT | **16** 通道的空 samples 张量。 |
| `info` | STRING | 可读摘要（`mode`、来源、尺寸、倍率、batch）。 |

### 行为说明

- 预设标签内嵌 `WxH`（例如 `4:5 (Artistic Frame) (896x1088)`）；尺寸从该子串解析。
- Latent 空间尺寸为 `height // 8` × `width // 8`。
- 空 latent 的设备/dtype 跟随 ComfyUI 的 `intermediate_device` / `intermediate_dtype`。

---

## Use Everywhere 节点

位于 ComfyUI **everywhere** 分类下的广播与虚拟连线路由节点（位于 `nodes/everywhere/`，前端脚本位于 `js/everywhere/`）。类名与显示名均带有 **`hswq_`** 前缀（如 `hswq_AnythingEverywhere`、`hswq_SeedEverywhere`、`hswq_ComboClone`），以避免与上游安装发生冲突。

### 上游和集成

这些节点源自 **[chrisgoringe/cg-use-everywhere](https://github.com/chrisgoringe/cg-use-everywhere)**（Apache-2.0 许可证）。

由于 ComfyUI 近期版本的前端架构变更（例如 LiteGraph 节点实例上废弃了 `node.comfyClass`、`graphToPrompt` 必须绑定接收者、以及残留的悬空链接引用），官方上游仓库在 ComfyUI 前端 1.52.7+ 下已无法正常工作。

为此，我创建并维护了一个包含针对性修复的分支，并向上游提交了 Pull Request。然而，官方上游已持续 3 个月完全处于搁置未维护状态，没有任何合并或更新迹象。为了减少单独维护独立仓库的开销，并确保在现代 ComfyUI 中获得可靠的工作环境，该分支已**直接合并到本仓库**的 `nodes/everywhere/` 下，**以减少我自己的独立仓库维护**。

### 节点参考与文档

由于 Use Everywhere 体系包含大量节点、路由修饰符、正则规则以及组/颜色过滤机制，在此逐一罗列所有参数并不切实际。完整的节点功能、设计理念和使用教程请直接参考官方上游仓库：

- **官方完整文档与使用指南**：**[chrisgoringe/cg-use-everywhere](https://github.com/chrisgoringe/cg-use-everywhere)**

---

## MultiGPU 节点

ComfyUI 的多 GPU 模型分布（DisTorch / DisTorch2）：带 `device` 参数的加载器，可让模型的一部分（UNet、CLIP、VAE、ControlNet 等）驻留在其他 GPU 或系统内存中，而不是主计算设备。位于 `nodes/multigpu/`。所有节点 ID 均带有 **`hswq_`** 前缀（如 `hswq_DeviceSelectorMultiGPU`、`hswq_UNETLoaderMultiGPU`、`hswq_CheckpointLoaderSimpleDisTorch2MultiGPU`），因此本包可以与原始 `comfyui-multigpu` 包并存安装而不发生 ID 冲突。

### 上游和集成

这些节点源自 **[pollockjj/ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU)**（GPL-3.0，参见 `nodes/multigpu/LICENSE`；最初由 [Alexander Dzhoganov](https://github.com/AlexanderDzhoganov) 创建，由 [pollockjj](https://github.com/pollockjj) 维护）。

**原版不再可用的原因**：上游仓库宣布**不再维护**并将于 **2026 年 9 月 30 日归档**（"不再有任何代码更新或维护者支持"；"对 ComfyUI、ComfyUI-Manager 或其他自定义节点的未来兼容性不再支持"）。该仓库现已归档（最后 push 2026-09-20），**不再支持最新的 ComfyUI 版本**。为了让节点能在当前 ComfyUI 上继续使用，并依据上游许可证（**GPL-3.0**），代码已**集成到本仓库**的 `nodes/multigpu/` 中，**并在此继续开发**（与 Florence-2、CCSR 节点相同的模式，参见各自的 **上游和集成** 节）。

本次集成所做的改动：

- **节点 ID 命名空间化**：所有已注册的节点 ID 加上 `hswq_` 前缀（48 个节点），显示名带上 `[HSWQ]` 后缀。避免与原始 `comfyui-multigpu` 包（注册同名但不带前缀的节点 ID）发生 `class_type` 冲突。
- `web/docs/` 下的节点文档重命名为 `hswq_<节点ID>.md` 以匹配节点 ID。
- **许可证**：集成的代码为 **GPL-3.0**（`nodes/multigpu/LICENSE`）。包根仍为 Apache-2.0；GPL-3.0 子树仅适用于 `nodes/multigpu/`。

### 节点参考

详细的节点文档（参数、输入/输出、DisTorch2 分配模式 `bytes` / `ratio` / `fraction`、设备选择器、GGUF/DisTorch2 加载器、WanVideoWrapper 节点等）维护在上游仓库：

- **官方上游文档**：**[pollockjj/ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU)**

以下节点家族已包含（本包中 ID 为 `hswq_<id>`）：

| 家族 | 节点 |
|------|------|
| 设备选择 | `DeviceSelectorMultiGPU` |
| 标准 ComfyUI 加载器 | `CheckpointLoaderSimple`、`CheckpointLoaderAdvanced`、`UNETLoader`、`VAELoader`、`CLIPLoader`、`DualCLIPLoader`、`TripleCLIPLoader`、`QuadrupleCLIPLoader`、`CLIPVisionLoader`、`ControlNetLoader`、`DiffusersLoader`、`DiffControlNetLoader`（以及各自的 `*DisTorch2` 变体） |
| GGUF 加载器 | `UnetLoaderGGUF`、`UnetLoaderGGUFAdvanced`、`CLIPLoaderGGUF`、`DualCLIPLoaderGGUF`、`TripleCLIPLoaderGGUF`、`QuadrupleCLIPLoaderGGUF`（以及 `DisTorch` 与 `DisTorch2` 变体） |
| 第三方集成（目标包安装时注册） | LTXVideo、Florence-2、bitsandbytes NF4、x-flux-comfyui、MMAudio、PuLID、WanVideoWrapper、`UNetLoaderLP`、`LoadFluxControlNet` |

---

## 发布历史

详见 [更新日志](CHANGELOG.md) 获取完整的发布历史。

## 致谢

- 动态 UI 实现基于 [efficiency-nodes-comfyui](https://github.com/jags111/efficiency-nodes-comfyui)
- Fast Groups Bypasser V2 从 [rgthree-comfy](https://github.com/rgthree/rgthree-comfy) 移植
- Florence-2 节点源自 [kijai/ComfyUI-Florence2](https://github.com/kijai/ComfyUI-Florence2)；在此扩展了 Sage Attention 3 和 Transformers 5.x 支持，然后集成到 `nodes/florence2/` 下（参见上方 **上游和集成**）
- ControlAltAI — 参见 **[ControlAltAI 节点](#controlaltai-节点)**（上游 MIT）
- CCSR 节点源自 [kijai/ComfyUI-CCSR](https://github.com/kijai/ComfyUI-CCSR)；在此扩展了最新 ComfyUI 和 Python 3.13 支持，然后集成到 `nodes/CCSR/` 下（参见上方 **上游和集成**）
- Use Everywhere 节点源自 [chrisgoringe/cg-use-everywhere](https://github.com/chrisgoringe/cg-use-everywhere)（Apache-2.0）；在此扩展了最新 ComfyUI 前端（1.52.7+）兼容性支持，然后集成到 `nodes/everywhere/` 和 `js/everywhere/` 下（参见上方 **[Use Everywhere 节点](#use-everywhere-节点)**）
- MultiGPU 节点源自 [pollockjj/ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU)（GPL-3.0）；已集成至 `nodes/multigpu/`，并在上游归档后在此继续维护（参见上方 **MultiGPU 节点**）

## 许可证

- 本仓库根据 **Apache-2.0** 许可证授权
- Fast Groups Bypasser V2 从 [rgthree-comfy](https://github.com/rgthree/rgthree-comfy) 移植，根据 **MIT 许可证** 授权
- `nodes/florence2/` 下的 Florence-2 代码源自 [kijai/ComfyUI-Florence2](https://github.com/kijai/ComfyUI-Florence2)，根据 **MIT 许可证** 授权；有关该子树的完整文本和版权声明，请参阅 `nodes/florence2/LICENSE`。
- `nodes/controlaltai/` 下的 ControlAltAI 代码 — **MIT 许可证**（参见 [ControlAltAI 节点](#controlaltai-节点)）
- `nodes/CCSR/` 下的 CCSR 代码源自 [kijai/ComfyUI-CCSR](https://github.com/kijai/ComfyUI-CCSR)（基于原始 [csslc/CCSR](https://github.com/csslc/CCSR) 的 Apache-2.0 实现）。
- `nodes/everywhere/` 与 `js/everywhere/` 下的 Use Everywhere 代码基于 **Apache-2.0 许可证** 从 [chrisgoringe/cg-use-everywhere](https://github.com/chrisgoringe/cg-use-everywhere) 衍生并移植；有关该子树的完整许可证文本，请参阅 `nodes/everywhere/LICENSE`。
- `nodes/multigpu/` 下的 MultiGPU 代码源自 [pollockjj/ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU)，根据 **GPL-3.0 许可证** 授权；有关该子树的完整许可证文本与版权声明，请参阅 `nodes/multigpu/LICENSE`。
