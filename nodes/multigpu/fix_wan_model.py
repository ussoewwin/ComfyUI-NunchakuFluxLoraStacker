import os
import sys
import torch
from safetensors.torch import load_file, save_file

# Paths from user conversation
TARGET_MODEL_PATH = r"D:\USERFILES\ComfyUI\ComfyUI\models\clip\nsfw_wan_umt5-xxl_bf16.safetensors"
DONOR_MODEL_PATH = r"D:\USERFILES\ComfyUI\ComfyUI\models\clip\umt5_xxl_fp16.safetensors"
OUTPUT_MODEL_PATH = r"D:\USERFILES\ComfyUI\ComfyUI\models\clip\nsfw_wan_umt5-xxl_bf16_fixed.safetensors"

def fix_model():
    print("=== WAN Model Tokenizer Fixer ===")
    
    # 1. Load Donor
    print(f"\n[1/4] Loading donor model: {os.path.basename(DONOR_MODEL_PATH)}")
    if not os.path.exists(DONOR_MODEL_PATH):
        print(f"Error: Donor model not found at {DONOR_MODEL_PATH}")
        return

    try:
        donor_data = load_file(DONOR_MODEL_PATH)
    except Exception as e:
        print(f"Error loading donor model: {e}")
        return

    if "spiece_model" not in donor_data:
        print("Error: Donor model does not contain 'spiece_model' key.")
        return
    
    spiece_model = donor_data["spiece_model"]
    print(f"Success: Extracted spiece_model ({spiece_model.numel()} bytes)")
    
    # Clean up donor data to save RAM
    del donor_data

    # 2. Load Target
    print(f"\n[2/4] Loading target model: {os.path.basename(TARGET_MODEL_PATH)}")
    if not os.path.exists(TARGET_MODEL_PATH):
        print(f"Error: Target model not found at {TARGET_MODEL_PATH}")
        return

    try:
        target_data = load_file(TARGET_MODEL_PATH)
    except Exception as e:
        print(f"Error loading target model: {e}")
        return
    
    # 3. Inject Tokenizer
    print(f"\n[3/4] Injecting tokenizer data...")
    if "spiece_model" in target_data:
        print("Warning: Target model already has 'spiece_model'. Overwriting...")
    
    target_data["spiece_model"] = spiece_model
    
    # 4. Save
    print(f"\n[4/4] Saving fixed model to: {os.path.basename(OUTPUT_MODEL_PATH)}")
    try:
        save_file(target_data, OUTPUT_MODEL_PATH)
        print("\nDone! File saved successfully.")
        print(f"Location: {OUTPUT_MODEL_PATH}")
        print("You can now load this '_fixed' model without any tricks.")
    except Exception as e:
        print(f"Error saving model: {e}")

if __name__ == "__main__":
    try:
        fix_model()
    except ImportError:
        print("Error: 'safetensors' library not found. Please run this script using ComfyUI's python.")
        print("Example: ..\\..\\..\\python_embeded\\python.exe fix_wan_model.py")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
    input("\nPress Enter to exit...")

