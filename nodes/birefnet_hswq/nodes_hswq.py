import os

import torch
import torch.nn.functional as F
import numpy as np
import folder_paths
from PIL import Image
from torchvision.transforms.functional import normalize

from nodes.birefnet_hswq.models.baseline import BiRefNet
from nodes.birefnet_hswq.config import Config

config = Config()

# Dedicated model folder so this pack never mixes with the upstream
# ComfyUI-BiRefNet-ZHO pack (which uses the plain "BiRefNet" folder).
BIREFNET_HSWQ_FOLDER = "BiRefNet_HSWQ"
folder_paths.folder_names_and_paths[BIREFNET_HSWQ_FOLDER] = (
    [os.path.join(folder_paths.models_dir, BIREFNET_HSWQ_FOLDER)],
    {".pth", ".pt", ".safetensors"},
)

# The backbone checkpoints (pvt_v2_b*/swin_v1_*) ship in the same folder.
_SAFETENSORS_OK = True
try:
    from safetensors.torch import load_file as _load_safetensors
except Exception:  # pragma: no cover - safetensors is a ComfyUI requirement
    _SAFETENSORS_OK = False


def _load_path(any_path):
    if any_path.endswith(".safetensors"):
        if not _SAFETENSORS_OK:
            raise RuntimeError("safetensors is not available but a .safetensors model was selected")
        return _load_safetensors(any_path, device="cpu")
    return torch.load(any_path, map_location="cpu")


def tensor2pil(image):
    return Image.fromarray(np.clip(255.0 * image.cpu().numpy().squeeze(), 0, 255).astype(np.uint8))


def pil2tensor(image):
    return torch.from_numpy(np.array(image).astype(np.float32) / 255.0).unsqueeze(0)


def resize_image(image):
    image = image.convert("RGB")
    model_input_size = (1024, 1024)
    image = image.resize(model_input_size, Image.BILINEAR)
    return image


def _available_models():
    names = []
    for folder in list(folder_paths.folder_names_and_paths[BIREFNET_HSWQ_FOLDER][0]):
        if not os.path.isdir(folder):
            continue
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith((".pth", ".pt", ".safetensors")):
                if f not in names:
                    names.append(f)
    return names


class HSWQBiRefNetModelLoader:
    """Loads a BiRefNet checkpoint (pvt_v2_b5 backbone) and keeps it for reuse."""

    @classmethod
    def INPUT_TYPES(cls):
        models = _available_models()
        return {
            "required": {
                "hswq_birefnet_model": (
                    models if models else ["(put a BiRefNet .pth in models/BiRefNet_HSWQ)"],
                ),
                "hswq_device": (["auto", "cuda", "cpu"], {"default": "auto"}),
            }
        }

    RETURN_TYPES = ("HSWQ_BIRENET_MODEL",)
    RETURN_NAMES = ("hswq_birefnet_model",)
    FUNCTION = "load_model"
    CATEGORY = "HSWQ/BiRefNet"

    def load_model(self, hswq_birefnet_model, hswq_device="auto"):
        if hswq_device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif hswq_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        else:
            device = hswq_device

        model_path = folder_paths.get_full_path(BIREFNET_HSWQ_FOLDER, hswq_birefnet_model)
        if model_path is None:
            raise FileNotFoundError(
                f"'{hswq_birefnet_model}' was not found under models/{BIREFNET_HSWQ_FOLDER}/"
            )

        net = BiRefNet()
        state_dict = _load_path(model_path)
        # BiRefNet checkpoints wrap the weights under a "model" key.
        if isinstance(state_dict, dict) and isinstance(state_dict.get("model"), dict):
            state_dict = state_dict["model"]
        unwanted_prefix = "_orig_mod."
        for k in list(state_dict.keys()):
            if k.startswith(unwanted_prefix):
                state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)

        own = net.state_dict()
        matched = {k: v for k, v in state_dict.items() if k in own and own[k].shape == v.shape}
        if not matched:
            raise RuntimeError(
                f"'{hswq_birefnet_model}' has no tensor matching the BiRefNet architecture"
            )
        ignored = len(state_dict) - len(matched)
        net.load_state_dict(matched, strict=False)
        if ignored:
            print(f"[HSWQ BiRefNet] loaded {len(matched)} tensors, ignored {ignored} unrelated keys")
        net.to(device)
        net.eval()
        return ({"model": net, "device": device},)


class HSWQBiRefNet:
    """Removes the background: outputs the RGBA cut-out plus its alpha mask."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "hswq_birefnet_model": ("HSWQ_BIRENET_MODEL",),
                "hswq_image": ("IMAGE",),
            },
            "optional": {
                "hswq_invert_mask": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "mask")
    FUNCTION = "remove_background"
    CATEGORY = "HSWQ/BiRefNet"

    def remove_background(self, hswq_birefnet_model, hswq_image, hswq_invert_mask=False):
        net = hswq_birefnet_model["model"]
        device = hswq_birefnet_model["device"]

        processed_images = []
        processed_masks = []

        for image in hswq_image:
            orig_image = tensor2pil(image)
            w, h = orig_image.size
            resized = resize_image(orig_image)
            im_np = np.array(resized)
            im_tensor = torch.tensor(im_np, dtype=torch.float32).permute(2, 0, 1)
            im_tensor = torch.unsqueeze(im_tensor, 0)
            im_tensor = torch.divide(im_tensor, 255.0)
            im_tensor = normalize(im_tensor, [0.5, 0.5, 0.5], [1.0, 1.0, 1.0])
            im_tensor = im_tensor.to(device)

            with torch.no_grad():
                result = net(im_tensor)[-1].sigmoid()

            result = torch.squeeze(F.interpolate(result, size=(h, w), mode="bilinear"), 0)
            ma = torch.max(result)
            mi = torch.min(result)
            if (ma - mi) > 1e-8:
                result = (result - mi) / (ma - mi)
            else:
                result = result - mi

            im_array = (result * 255).cpu().numpy().astype(np.uint8)
            mask_pil = Image.fromarray(np.squeeze(im_array))
            if hswq_invert_mask:
                mask_pil = Image.fromarray(255 - np.squeeze(im_array))

            cutout = Image.new("RGBA", orig_image.size, (0, 0, 0, 0))
            if hswq_invert_mask:
                cutout.paste(orig_image, mask=Image.fromarray(255 - np.squeeze(im_array)))
            else:
                cutout.paste(orig_image, mask=mask_pil)

            processed_images.append(pil2tensor(cutout))
            processed_masks.append(pil2tensor(mask_pil))

        return (torch.cat(processed_images, dim=0), torch.cat(processed_masks, dim=0))


NODE_CLASS_MAPPINGS = {
    "HSWQ_BiRefNetModelLoader": HSWQBiRefNetModelLoader,
    "HSWQ_BiRefNetRemoveBackground": HSWQBiRefNet,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HSWQ_BiRefNetModelLoader": "HSWQ BiRefNet Model Loader",
    "HSWQ_BiRefNetRemoveBackground": "HSWQ BiRefNet Remove Background",
}
