"""Post-training quantization for DistTrain.

Quantizes fine-tuned checkpoint to INT4 (GPTQ) and FP8 for serving benchmarks.
"""

import argparse
import os

import torch


def quantize_disttrain_gptq(model_path: str, output_path: str, bits: int = 4) -> str:
    """Quantize model using GPTQ (INT4)."""
    from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    quantize_config = BaseQuantizeConfig(
        bits=bits,
        group_size=128,
        desc_act=False,
        damp_percent=0.1,
    )

    model = AutoGPTQForCausalLM.from_pretrained(
        model_path,
        quantize_config=quantize_config,
        torch_dtype=torch.float16,
    )

    # Prepare calibration data
    from datasets import load_dataset
    dataset = load_dataset("Open-Orca/OpenOrca", split="train[:256]")
    texts = [
        f"### User:\n{row['question']}\n\n### Assistant:\n{row['response']}"
        for row in dataset
    ]
    calibration = [
        tokenizer(text, return_tensors="pt", max_length=2048, truncation=True)
        for text in texts
    ]

    model.quantize(calibration)
    os.makedirs(output_path, exist_ok=True)
    model.save_quantized(output_path)
    tokenizer.save_pretrained(output_path)
    print(f"GPTQ INT{bits} quantized model saved to: {output_path}")
    return output_path


def quantize_disttrain_fp8(model_path: str, output_path: str) -> str:
    """Convert model to FP8 format for TensorRT-LLM or vLLM."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # FP8 quantization via torch (requires CUDA compute capability >= 8.9)
    os.makedirs(output_path, exist_ok=True)

    if hasattr(torch, "float8_e4m3fn"):
        # Save model state dict with FP8 weights
        state_dict = {}
        for name, param in model.named_parameters():
            if param.ndim >= 2:
                scale = param.abs().max() / 448.0  # FP8 E4M3 max
                state_dict[name] = (param / scale).to(torch.float8_e4m3fn)
                state_dict[f"{name}_scale"] = scale
            else:
                state_dict[name] = param
        torch.save(state_dict, os.path.join(output_path, "model_fp8.pt"))
    else:
        print("FP8 not available on this hardware. Saving FP16 as fallback.")
        model.save_pretrained(output_path)

    tokenizer.save_pretrained(output_path)
    print(f"FP8 model saved to: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="DistTrain Model Quantization")
    parser.add_argument("--model-path", type=str, required=True, help="Path to fine-tuned model")
    parser.add_argument("--output-dir", type=str, default="./checkpoints/quantized")
    parser.add_argument("--method", type=str, choices=["gptq", "fp8", "both"], default="both")
    args = parser.parse_args()

    if args.method in ("gptq", "both"):
        quantize_disttrain_gptq(
            args.model_path,
            os.path.join(args.output_dir, "gptq-int4"),
        )

    if args.method in ("fp8", "both"):
        quantize_disttrain_fp8(
            args.model_path,
            os.path.join(args.output_dir, "fp8"),
        )


if __name__ == "__main__":
    main()
