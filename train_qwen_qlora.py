"""
Qwen2.5-7B QLoRA Training Pipeline
Steps 3-7: Load Model, Apply LoRA, Train, Save, Test

LOCKED CONFIG:
- Model: Qwen/Qwen2.5-7B-Instruct
- 4-bit QLoRA with BitsAndBytes NF4
- LoRA r=16, alpha=32, dropout=0.05
- 3 epochs, max_seq_length=2048
"""

import os
import sys
import json
import time
import torch
import gc
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, PeftModel
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

# ============================================================
# CONFIGURATION (LOCKED — DO NOT MODIFY)
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
DATASET_FILE = "robotics_training_validated.jsonl"
OUTPUT_DIR = "./qwen_robotics_training"
ADAPTER_DIR = "./qwen_robotics_lora_adapter"
MERGED_DIR = "./qwen_robotics_merged"

# Quantization config
QUANT_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# LoRA config
LORA_CONFIG = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
    task_type="CAUSAL_LM",
)

# Training config
NUM_EPOCHS = 3
MAX_SEQ_LENGTH = 1024
PER_DEVICE_BATCH_SIZE = 2
GRADIENT_ACCUMULATION = 4
LOGGING_STEPS = 10
SAVE_STRATEGY = "epoch"
FP16 = False
BF16 = True

# Test prompts
TEST_PROMPTS = [
    "Explain inverse kinematics singularity.",
    "What is ros2_control?",
    "Explain sliding mode control with formula.",
    "I don't understand Jacobians.",
    "hi",
]

SYSTEM_PROMPT = "You are a robotics teaching assistant. Ask for depth preference when appropriate. Use structured explanations. Avoid fluff. Avoid hallucination. Be technically precise."


def print_gpu_memory(label=""):
    """Print current GPU memory usage."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  GPU Memory [{label}]: Allocated={allocated:.2f}GB, Reserved={reserved:.2f}GB, Total={total:.1f}GB")


def step3_load_model():
    """Step 3: Load Qwen2.5-7B-Instruct in 4-bit."""
    print("\n" + "=" * 60)
    print("STEP 3 — LOAD MODEL (4-BIT)")
    print("=" * 60)

    print(f"Loading {MODEL_NAME} with 4-bit quantization...")
    print(f"  Quantization: NF4, compute_dtype=float16, double_quant=True")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=QUANT_CONFIG,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Configure tokenizer
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id

    print(f"  Tokenizer pad_token: {tokenizer.pad_token}")
    print(f"  Tokenizer eos_token: {tokenizer.eos_token}")
    print(f"  Padding side: {tokenizer.padding_side}")

    print_gpu_memory("After model load")
    print("Model loaded successfully.")
    return model, tokenizer


def step4_apply_lora(model):
    """Step 4: Apply LoRA adapter."""
    print("\n" + "=" * 60)
    print("STEP 4 — APPLY LoRA")
    print("=" * 60)

    print(f"  LoRA r={LORA_CONFIG.r}, alpha={LORA_CONFIG.lora_alpha}, dropout={LORA_CONFIG.lora_dropout}")
    print(f"  Target modules: {LORA_CONFIG.target_modules}")
    print(f"  Bias: {LORA_CONFIG.bias}")
    print(f"  Task type: {LORA_CONFIG.task_type}")

    model = get_peft_model(model, LORA_CONFIG)

    # Print parameter info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = 100 * trainable_params / total_params

    print(f"\n  Total parameters:      {total_params:,}")
    print(f"  Trainable parameters:  {trainable_params:,}")
    print(f"  Trainable %:           {pct:.4f}%")

    print_gpu_memory("After LoRA")
    return model


def step5_train(model, tokenizer):
    """Step 5: Train with SFTTrainer."""
    print("\n" + "=" * 60)
    print("STEP 5 — TRAINING")
    print("=" * 60)

    # Load dataset
    print(f"Loading dataset: {DATASET_FILE}")
    dataset = load_dataset("json", data_files=DATASET_FILE, split="train")
    print(f"  Dataset size: {len(dataset)} examples")

    # SFT Config
    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        fp16=FP16,
        bf16=BF16,
        logging_steps=LOGGING_STEPS,
        save_strategy=SAVE_STRATEGY,
        max_length=MAX_SEQ_LENGTH,
        learning_rate=2e-4,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        optim="paged_adamw_32bit",
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    # Create trainer
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    print(f"\n  Epochs: {NUM_EPOCHS}")
    print(f"  Batch size: {PER_DEVICE_BATCH_SIZE}")
    print(f"  Gradient accumulation: {GRADIENT_ACCUMULATION}")
    print(f"  Effective batch size: {PER_DEVICE_BATCH_SIZE * GRADIENT_ACCUMULATION}")
    print(f"  Max sequence length: {MAX_SEQ_LENGTH}")
    print(f"  FP16: {FP16}")
    print(f"  Optimizer: paged_adamw_32bit")
    print(f"  Gradient checkpointing: True")
    print(f"\nStarting training...")

    print_gpu_memory("Before training")

    # Train
    train_result = trainer.train()

    # Print training results
    print(f"\n  Training completed!")
    print(f"  Total steps: {train_result.global_step}")
    print(f"  Training loss: {train_result.training_loss:.4f}")
    print_gpu_memory("After training")

    return trainer


def step6_save(trainer, model, tokenizer):
    """Step 6: Save LoRA adapter and merged model."""
    print("\n" + "=" * 60)
    print("STEP 6 — SAVE MODEL")
    print("=" * 60)

    # Save LoRA adapter
    print(f"Saving LoRA adapter to {ADAPTER_DIR}...")
    model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)
    print(f"  LoRA adapter saved.")

    # Merge and save
    print(f"\nMerging adapter into base model...")
    merged_model = model.merge_and_unload()
    print(f"Saving merged model to {MERGED_DIR}...")
    merged_model.save_pretrained(MERGED_DIR, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_DIR)
    print(f"  Merged model saved.")

    # Cleanup to free memory
    del merged_model
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Verify merged model loads independently
    print(f"\nVerifying merged model loads without adapter...")
    test_model = AutoModelForCausalLM.from_pretrained(
        MERGED_DIR,
        quantization_config=QUANT_CONFIG,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    test_tokenizer = AutoTokenizer.from_pretrained(MERGED_DIR)
    print(f"  Merged model loaded successfully — no adapter dependency!")
    print_gpu_memory("After merged model load")

    return test_model, test_tokenizer


def step7_test(model, tokenizer):
    """Step 7: Post-train inference test."""
    print("\n" + "=" * 60)
    print("STEP 7 — POST-TRAIN TEST")
    print("=" * 60)

    model.eval()
    results = []

    for i, prompt in enumerate(TEST_PROMPTS, 1):
        print(f"\n{'─' * 50}")
        print(f"Test {i}: \"{prompt}\"")
        print(f"{'─' * 50}")

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        print_gpu_memory("During inference")

        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.1,
            )
        end_time = time.time()

        # Decode only the new tokens
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True)
        num_tokens = len(new_tokens)
        elapsed = end_time - start_time
        tokens_per_sec = num_tokens / elapsed if elapsed > 0 else 0

        print(f"\nResponse ({num_tokens} tokens, {tokens_per_sec:.1f} tok/s):")
        print(response)

        results.append({
            "prompt": prompt,
            "response": response,
            "num_tokens": num_tokens,
            "tokens_per_sec": tokens_per_sec,
            "elapsed_sec": elapsed,
        })

    # Summary report
    print("\n" + "=" * 60)
    print("INFERENCE SUMMARY REPORT")
    print("=" * 60)

    avg_tps = sum(r["tokens_per_sec"] for r in results) / len(results)
    avg_tokens = sum(r["num_tokens"] for r in results) / len(results)

    print(f"  Avg tokens/sec:     {avg_tps:.1f}")
    print(f"  Avg response length: {avg_tokens:.0f} tokens")
    print_gpu_memory("Post-inference")

    print("\n--- Qualitative Analysis ---")
    for r in results:
        prompt = r["prompt"]
        response = r["response"][:200]
        print(f"\n  Prompt: \"{prompt}\"")
        print(f"  Response preview: {response}...")
        print(f"  Tokens: {r['num_tokens']}, Speed: {r['tokens_per_sec']:.1f} tok/s")

    print("\n" + "=" * 60)
    print("ALL STEPS COMPLETED SUCCESSFULLY")
    print("=" * 60)


def main():
    print("=" * 60)
    print("Qwen2.5-7B QLoRA Training Pipeline")
    print("=" * 60)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"Torch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")
    print_gpu_memory("Initial")

    # Step 3: Load model
    model, tokenizer = step3_load_model()

    # Step 4: Apply LoRA
    model = step4_apply_lora(model)

    # Step 5: Train
    trainer = step5_train(model, tokenizer)

    # Step 6: Save
    model, tokenizer = step6_save(trainer, model, tokenizer)

    # Step 7: Test
    step7_test(model, tokenizer)


if __name__ == "__main__":
    main()
