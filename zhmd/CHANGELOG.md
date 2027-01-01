# 更新日志

<table align="center">
  <tr>
    <td align="center" bgcolor="#e5e7eb" width="88" height="36"><a href="../md/CHANGELOG.md"><font color="#4b5563"><b>EN</b></font></a></td>
    <td align="center" bgcolor="#d4465e" width="88" height="36"><font color="#ffffff"><b>中文</b></font></td>
  </tr>
</table>

## 发布历史

- v2.1.9 - 创建并应用原创图标：绘制了本包自己的原创图标（`icon.png`，礼帽兔图案），并将 `pyproject.toml` 的 `Icon` 字段从上游 Nunchaku SVG 改为本仓库的 `icon.png`，使本包在 Comfy Registry 上显示自己的图标（以 v2.1.9 发布）。同时在 README（英文/中文）顶部新增横幅图像（`image.png`，300 px）。（[发布说明](v2.1.9.md)）
- v2.1.8 - 以 `hswq_` 前缀集成 MultiGPU（DisTorch）节点：依据上游许可证（**GPL-3.0**，`nodes/multigpu/LICENSE`），将 [pollockjj/ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU) 的 MultiGPU / DisTorch2 加载器家族集成至本仓库 `nodes/multigpu/`。原因是上游仓库**已停止维护并归档**（公告 2026 年 9 月 30 日归档；最后 push 2026-09-20），且不再支持最新的 ComfyUI 版本。全部 48 个已注册节点 ID 均加上 **`hswq_`** 前缀（如 `hswq_DeviceSelectorMultiGPU`、`hswq_UNETLoaderMultiGPU`、`hswq_CheckpointLoaderSimpleDisTorch2MultiGPU`），显示名带 `[HSWQ]` 后缀，因此本包可与原始 `comfyui-multigpu` 包并存安装而不发生 `class_type` 冲突；`web/docs/` 下的节点文档重命名为 `hswq_<节点ID>.md` 以匹配。开发在本仓库继续（与 Florence-2、CCSR 节点相同的模式）。README（英文/中文）新增 **MultiGPU 节点** 章节（上游与集成理由、GPL-3.0 许可证说明、节点家族列表、官方上游文档链接）。（[发布说明](v2.1.8.md)）

- v2.1.7 - 为 TensorRT-RTX 1.8.2.18 重建 CCSR TensorRT 引擎、安装器去除 `install.py` 依赖、TensorRT 依赖栈不再固定版本：由于旧引擎由 1.6 运行时序列化，加载时报 `Version tag does not match`，随后出现 `'NoneType' object has no attribute 'create_execution_context'`，因此使用 TensorRT-RTX 1.8.2.18 重建了 `ccsr_apply_f16io.rtxplan`（2,484,912,164 字节）；`nodes/CCSR/nodes.py` 中的 `ENGINE_SPECS` 已更新为新的文件大小与 SHA256，运行时要求提升至 `tensorrt-rtx==1.8.2.18`。`requirements.txt` 中的 TensorRT-RTX 依赖栈不再固定版本（`tensorrt-rtx`、`onnx`、`onnxscript`、`polygraphy`），`scripts/install.ps1` 始终以 `--no-deps` 将这四个包升级至最新发行版，因此每次安装都会取到当时的最新版本。`scripts/install.ps1` 不再调用已移除的 `install.py`：改为安装 `requirements.txt`、确保运行时栈、运行 `scripts/verify_install.py` 并写入 `.ccsr-trt-installed` 标记（保留 `-SkipEngine`、`-Repair`、`-PythonPath`）；`verify_install.py` 的提示文字改为指向按需引擎下载而非 `install.py`。README（英文/中文）已与现状一致：12 个节点家族、`install.py` 已移除、引擎按需下载（合计约 2.7 GB），并注明引擎与构建它的 TensorRT-RTX 运行时版本绑定。（[发布说明](v2.1.7.md)）

- v2.1.6 - 集成 Use Everywhere 节点（`hswq_` 前缀）与 ComfyUI 前端 1.52.7+ 兼容：将 Use Everywhere 广播与虚拟连线节点家族（位于 `nodes/everywhere/` 与前端脚本 `js/everywhere/`）从基于 [chrisgoringe/cg-use-everywhere](https://github.com/chrisgoringe/cg-use-everywhere) 的维护分支直接合并至本仓库，以在上游停滞 3 个月且在 ComfyUI 前端 1.52.7+ 架构下失效后减少独立仓库的维护负担。所有节点类名与显示名均赋予 **`hswq_`** 前缀（`hswq_AnythingEverywhere`、`hswq_SeedEverywhere`、`hswq_AnythingSomewhere`、`hswq_AnythingEverywhereTriplet`、`hswq_AnythingEverywherePrompts`、`hswq_ComboClone`、`hswq_SimpleString`），消除与上游插件的同名冲突。安全解耦了前端 CustomElement 自定义标签、提示框 ID 及扩展生命周期，实现对原仓库的零外部依赖。（[发布说明](v2.1.6.md)）

- v2.1.5 - 兼容 transformers 5.x 修复 Florence-2 崩溃：修复因新版 transformers（5.20+）生成策略校验加强，导致 Florence-2 节点在生成时抛出 ValueError: You have modified the pretrained model configuration to control generation 而崩溃的问题。Florence-2-PromptGen 的 config.json 携带 forced_bos_token_id: 0，而 transformers 5.x 不再允许在 model.config 上携带生成参数并在 generate() 时直接报错。模型加载器现在会从顶层 config 与语言模型（BART）config 中剥离旧式生成参数，并以正确的 BART 默认值（decoder_start_token_id=2、eos_token_id=2、pad_token_id=1、forced_bos_token_id=0、forced_eos_token_id=2）显式写入 model.generation_config。已在 transformers 5.20.2 上实测加载模型并运行 generate() 验证通过。（[发布说明](v2.1.5.md)）

- v2.1.4 - 废弃 `install.py`、统一 TensorRT 依赖至 `requirements.txt`、按需自动下载 CCSR 引擎：彻底废弃并移除 `install.py`，消除因自动下载大体积二进制文件与子进程 pip 执行导致的 Comfy Registry (CNR) 安全标记（Security Flagged）。所有 TensorRT 运行时依赖（`triton-windows` / `triton`、`tensorrt-rtx`、`onnx`、`onnxscript`、`polygraphy`）现已严格统一整合至根目录 `requirements.txt`。重构了 `LoadCCSRModelTensorRT` 节点，当在 ComfyUI 中运行该节点且本地缺失引擎文件时，会自动通过流式传输并校验 SHA256 从 Hugging Face 按需自动下载所需引擎文件（`ccsr_apply_f16io.rtxplan` 与 `ccsr_trt_aux.safetensors`）。（[发布说明](v2.1.4.md)）

- v2.1.3 - `triton-windows` 动态解析与解除版本固定：移除了 `requirements.txt`、`install.py` 及相关文档中对 `triton-windows==3.8.0.post28` 的硬编码版本绑定。安装流水线与环境配置现在会自动从 PyPI 解析并安装最新的 `triton-windows` 版本，自适应更新的 PyTorch 运行时与环境更新，无需手动维护版本。（[发布说明](v2.1.3.md)）

- v2.1.2 - 节点类命名空间化（`hswq_` 前缀）：与其他包同名的 16 个节点类类型全部改用 **`hswq_`** 前缀。Florence-2（4 个）：`hswq_DownloadAndLoadFlorence2Model`、`hswq_DownloadAndLoadFlorence2Lora`、`hswq_Florence2ModelLoader`、`hswq_Florence2Run`，消除与 `kijai/ComfyUI-Florence2`、`comfyui-tensorops`、`TBG-ETUR` 的同名 `class_type` 注册；ControlAltAI 工具（11 个注册节点＋模块映射内的 `FluxControlNetApply`）：`hswq_FluxSampler`、`hswq_FluxUnionControlNetApply`、`hswq_BooleanBasic`、`hswq_BooleanReverse`、`hswq_GetImageSizeRatio`、`hswq_IntegerSettings`、`hswq_IntegerSettingsAdvanced`、`hswq_PerturbationTexture`、`hswq_TextBridge`、`hswq_TwoWaySwitch`、`hswq_ThreeWaySwitch`，清除与 `gseth/ControlAltAI-Nodes` 的冲突条目。`MegapixelCalculatorNode` 保持原名（无冲突）。节点行为、控件、输入输出类型均不变；引用旧类类型的工作流需改用新的 `hswq_` 名称。 ([Release Notes](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/releases/tag/v2.1.2))

- v2.0.5 - 移除 Model Patch Loader：**Model Patch Loader**（`ModelPatchLoaderCustom`）已从本插件中**移除** - 该节点已完整移植至 **[ComfyUI-HSWQ-Loader-and-Tools](https://github.com/ussoewwin/ComfyUI-HSWQ-Loader-and-Tools)**（作为完全相同的节点 `HSWQModelPatchLoaderCustom`，具备相同的 CPU offload / ConvRot INT8 支持）；今后请使用该插件的 **HSWQ Model Patch Loader**。`FastGroupsBypasserV2`（同一模块）保持不变。（[发布说明](v2.0.5.md)）

- v2.0.4 - CCSR TensorRT 自动化安装器与依赖栈更新：参考 SeedVR2 安装架构对 CCSR TensorRT 的安装流水线进行了全面升级与现代化。新增根目录下的一键批处理安装脚本 `Install TensorRT CCSR.bat` 与 PowerShell 自动化脚本 `scripts/install.ps1`，自动定位 ComfyUI 内置 Python 环境（`python_embeded`），检测 PyTorch / CUDA 运行状态，使用 `--no-deps` 安全安装依赖，拉取缺失的引擎并记录完整日志至 `outputs/install.log`。将所有 TensorRT 依赖统一整合至根目录 `requirements.txt`（`triton-windows==3.8.0.post28`、`tensorrt-rtx==1.6.1.120`、`onnx==1.22.0`、`onnxscript==0.7.1`、`polygraphy==0.53.4`），并在 `install.py` 中加入了旧版本自动升级机制。实现了引擎与辅助权重文件（`ccsr_apply_f16io.rtxplan` 与 `ccsr_trt_aux.safetensors`）在缺失时自动从 Hugging Face（`ussoewwin/CCSR-TensorRT-Engine`）流式下载并放置于 `nodes/CCSR/trt_engines/`。新增了用于全面诊断运行栈与引擎实体的 `scripts/verify_install.py`，为 `LoadCCSRModelTensorRT` 增加了运行时缺失防护与引导提示，并在中英文 README 中同步了完整的安装指南。（[发布说明](v2.0.4.md)）

- v2.0.3 - CCSR 仅保留 TensorRT：CCSR 的 PyTorch 节点（`CCSR_Upscale`、`CCSR_Model_Select`、`DownloadAndLoadCCSRModel`，含 ConvRot INT8 路径）已**移除** - 本插件现在只提供 **TensorRT** 路径（`LoadCCSRModelTensorRT`、`CCSR_Upscale_TRT`）。TRT 引擎运行 ControlNet+UNet 的 apply-model（约 1.4 倍于 fp16 PyTorch），使 fp16 / INT8 的 PyTorch 推理不再必要（更慢且更占显存）。引擎 + 辅助权重（VAE/cond_encoder）发布在 Hugging Face；`install.py` 会确保 TensorRT-RTX 运行时并指向下载地址。同时清除了 kijai 上游残留文件（`nodes/CCSR/.tracking`、嵌套的 `requirements.txt`、`pyproject.toml`、示例工作流），README 文档也已改为仅描述 TRT 路径。（[发布说明](v2.0.3.md)）

- v2.0.2 - CCSR ConvRot INT8 与 TensorRT 加速：CCSR 的 fp16 节点（`CCSR_Model_Select` / `DownloadAndLoadCCSRModel`）现在支持 **ConvRot INT8** 检查点 - UNet（ConvRot Linear）与 ControlNet（普通 INT8 Conv2d）被量化（3.2 GB → 约 2.0 GB 文件，VRAM 节省约 1.1 GiB；VAE / cond_encoder 保持 fp16），通过 `comfy_quant` 自动检测并以量化加载算子构建。新增 **TensorRT** 节点（`LoadCCSRModelTensorRT`、`CCSR_Upscale_TRT`）：仅引擎加载（`nodes/CCSR/trt_engines/` 中的引擎 + 引擎旁的 aux VAE/cond_encoder 权重，无需完整检查点），ControlNet+UNet 在 TensorRT 上运行（约 1.4 倍于 fp16 PyTorch）。`steps` 现在是实际扩散步数：保留 t_max/t_min 频段设计，同时加密调度，使截断后的范围恰好包含 `steps` 个时间步。（[发布说明](v2.0.2.md)）

- v2.0.1 — Model Patch Loader 对 QwenImage 的 ConvRot INT8 支持：**Model Patch Loader**（`ModelPatchLoaderCustom`）现在将 ConvRot INT8 路径（`comfy_quant` 检测 → `mixed_precision_ops` + BF16 图）应用于 **所有** 模型补丁类型，而非仅限 Z-Image。此前加载 INT8 `QwenImageBlockWiseControlNet`（如 `qwen_image_canny_diffsynth_controlnet_convrot_int8.safetensors`）时会以 `manual_cast` + `weight_dtype()=int8` 构建图，将原始 INT8 权重作为普通 Parameter 加载，对 Nunchaku Qwen Image 产生噪声图像。现在权重以 **INT8 形式保存在 VRAM**（已验证：1136 MB vs BF16 2266 MB，约省 50%），前向走 comfy-kitchen `int8_linear` 内核（含在线 ConvRot 旋转），与 HSWQ 模型补丁加载器一致。（[发行说明](v2.0.1.md)）

- v2.0.0 — Model Patch Loader ConvRot INT8：**Model Patch Loader**（`ModelPatchLoaderCustom`）现在可加载 comfy 原生 **ConvRot INT8** 量化的 Z-Image ControlNet 检查点（如 `Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite-2601-8steps_convrot_int8.safetensors`）。通过 `comfy_quant` 元数据自动检测 INT8，以 BF16 构建模块图并由 `mixed_precision_ops` 接入量化权重，因此权重始终以 **INT8 形式保存在内存中**，推理走 comfy-kitchen 的 `int8_linear` 内核（含在线 ConvRot 激活旋转）。GPU 加载与 CPU 卸载均支持；BF16 检查点保持原有路径。修复了 `Only Tensors of floating point and complex dtype can require gradients` 崩溃（[发行说明](v2.0.0.md)）

- v1.39 – AMD / ROCm nunchaku 导入：合并 [PR #6](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/pull/6) 的 import 防护，使 `nunchaku` 导入失败时整包仍可加载；后续将 FLUX 注册限制为 `_NUNCHAKU_AVAILABLE`、不对 `standard` / `standard_v3` 包宽 try/except，并以明确错误替代 `compose_lora = None` ([发行说明](v1.39.md))

- v1.38 – CCSR 依赖：在 `requirements.txt` 中补充 CCSR 所需包（`pytorch-lightning` 及相关依赖），并新增 `install.py`，由 ComfyUI-Manager 自动安装—避免缺少 `pytorch_lightning` 时整个自定义节点包加载失败 ([发行说明](v1.38.md))

- v1.37 – Nunchaku Resolution Selector：新增 **Nunchaku Resolution Selector**（`NunchakuResolutionSelector`，菜单 `ussoewwin/resolution`）— 从 Flux1 风格宽高比预设（或自定义尺寸）选择宽高，输出 hires 尺寸、空 **16 通道** latent 与 info 字符串。预设沿用 ControlAltAI Megapixel Calculator 的比例（1.0 MP / 1.5 MP High）。README 与 zhmd README 已补充说明与截图。

- v1.36 – LoRA Stacker V3：新增标准 SD 模型用 **LoRA Stacker V3**（`LoraStackerV3_10`）— 与 V2 相同的 10 槽位堆叠，另增 **全局 `toggle_all` 总开关**（关闭时不应用任何 LoRA，输出原样透传）及 **每槽位 `enabled_1` … `enabled_10` 独立开关**，便于快速 A/B 对比与部分堆叠而无需重连。实现于 `nodes/lora/standard_v3.py`；README 与 zhmd README 已补充用法与开关真值表说明。

- v1.35 – CCSR: 在 `nodes/CCSR/` 下集成了 CCSR 放大节点（CCSR_Upscale、CCSR_Model_Select、DownloadAndLoadCCSRModel；上游源自 [kijai/ComfyUI-CCSR](https://github.com/kijai/ComfyUI-CCSR)，基于原始 [csslc/CCSR](https://github.com/csslc/CCSR) 的 Apache-2.0 实现）。添加了对 Python 3.13 和最新 ComfyUI 环境的兼容支持，实现了动态包路径解析以支持自定义安装目录名称，并在 README 中添加了节点说明和截图。

- v1.34 – Color Filter: 修复了由于过期的预编译字节码缓存（`__pycache__`）导致自定义排除词失效的问题；并实现了递归逗号折叠算法，以正确处理移除多个连续单词时的格式化问题。 ([发行说明](v1.34.md))

- v1.33 – Color Filter: 改进了用户自定义 `exclude_words` 的解析，根据单词是否包含 ASCII 字母数字字符来动态处理单词边界 (`\b`)，从而防止正则表达式错误并避免日语文本和特殊字符的匹配遗漏。 ([发行说明](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/releases/tag/v1.33))

- v1.32 – ControlAltAI: 在 `nodes/controlaltai/` 下集成了 ControlAltAI 工具节点（上游 https://github.com/gseth/ControlAltAI-Nodes，MIT）。此工具包中包含了该节点的兼容 Python 3.13 的个人分支（相同节点集），以减少维护多个独立仓库的精力。在根目录 `__init__.py` 中进行了注册；在 README 中添加了 ControlAltAI 部分（位于 Florence-2 之后）；节点详细信息仅记录在 [zhmd/controlalttai.md](controlalttai.md) 中；为 Integer Settings Advanced 提供了前端辅助脚本 `js/integer_settings_advanced.js`。

- v1.31 – Florence-2: 在 `nodes/florence2/` 下集成了 Florence-2 VLM 节点（支持 Sage Attention 2/3 和 Transformers 5.x 加载路径；合并了上游源自 [kijai/ComfyUI-Florence2](https://github.com/kijai/ComfyUI-Florence2) 的分支）。更新了 README 中的节点概览（11个节点）、Florence-2 部分、截图 `../png/Florence2.png`、致谢以及 MIT 子目录 `nodes/florence2/LICENSE` 的许可证说明。 ([发行说明](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/releases/tag/v1.31))

- v1.30 – Color Filter: 添加了 `ColorFilter` 节点 (`nodes/color_filter/`)，用于从描述和标签字符串（例如 Florence-2、WD14 Tagger）中移除单色/黑白相关词语；更新了 README 部分和截图。 ([发行说明](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/releases/tag/v1.30))

- v1.29 – LoRA Loader V2 更新: 在 FLUX LoRA Loader V2、LoRA Stacker V2 和 SDNQ LoRA Stacker V2 中启用了负数 LoRA 强度值（最小值/最大值：-100.0 到 100.0），以匹配标准的 ComfyUI 行为。 ([发行说明](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/releases/tag/v1.29))

- v1.28 – Nunchaku Flux1 PulID: 发布了针对影响上游 Nunchaku Flux1 PulID 节点的错误的缓解措施；详细信息已在发行说明中发布。 ([发行说明](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/releases/tag/v1.28))

- v1.27 – Model Patch Loader: 修复了由 ComfyUI 更新引起的错误（CPU 卸载 / CoreModelPatcher）。 ([发行说明](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/releases/tag/v1.27))

- v1.26 – Model Patch Loader: 修复了 Z-Image ControlNet 矩阵乘法形状错误；从权重文件（checkpoint）推断 control_in_dim，并在加载 state_dict 中包含仅权重文件的键，以便在延迟初始化（lazy init）下加载嵌入器（embedder）权重。 ([发行说明](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/releases/tag/v1.26))

- [v1.25](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/releases/tag/v1.25) – Universal LoRA Analyzer、图像加载（Load Image）节点、SAM3 集成；更新了 README 中的节点文档和结构。 ([发行说明](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/releases/tag/v1.25))

- [v1.24](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/releases/tag/v1.24) – 修复了 ComfyUI-nunchaku 1.1.0 下 LoRA 不工作的问题: 解决了更新到 ComfyUI-nunchaku 1.1.0 后，LoRA 未应用于最终图像输出的问题。该修复确保了正确的 MODEL 对象克隆和状态保留。

- v1.21 – Z-Image ControlNet Union 2.1 支持: 为 Z-Image ControlNet 添加了动态层数检测以支持 Union 2.1 模型。

- v1.18 – SDNQ LoRA Stacker V2: 为 SDNQ 量化模型添加了专用的 SDNQ LoRA Stacker V2 节点，带有动态 10 槽位 UI（与 [comfyui-sdnq-splited](https://github.com/ussoewwin/comfyui-sdnq-splited) 配合使用）。修复了 Z-Image ControlNet 加载以支持 Union 2.0 权重文件，并对尺寸不匹配进行了过滤。

- v1.17 – Model Patch Loader: 添加了 ModelPatchLoaderCustom 节点，支持 CPU 卸载以加载 ControlNet 和特征投影器补丁。

- v1.16 – LoRA Stacker V2: 为标准 SD 模型（SDXL、Flux、WAN2.2）添加了通用 LoRA 加载器，带有动态 10 槽位 UI。 ([发行说明](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/releases/tag/v1.16))

- v1.15 – FastGroupsBypasserV2 修复: 修复了关键的控件更新 bug，即第二次属性更改需要按 F5 刷新。 ([发行说明](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/releases/tag/v1.15))

- v1.14 – 节点简化: 移除了测试节点 (x1-x9)，仅保留 FLUX LoRA Loader V2 (x10) 作为正式节点。

- v1.13 – 清理发布: 从仓库中移除了所有备份文件，将 FluxLoraMultiLoader_10 的显示名称更新为 "FLUX LoRA Loader V2"。

- v1.12 – V2 节点发布: 带有动态下拉框 UI 的 FLUX LoRA Loader V2 以及 Fast Groups Bypasser V2。

- v1.11 – 修正了 README 中的克隆命令，以使用规范的仓库 URL。 ([问题 #3](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/issues/3))

- [v1.10](https://github.com/ussoewwin/ComfyUI-NunchakuFluxLoraStacker/releases/tag/v1.10) – LoRA 加载器修复 - 完整版本
