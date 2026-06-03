"""
DeepSeek-7B-Chat QLoRA Training Pipeline
Migrated from Qwen2.5-7B-Instruct

CONFIG:
- Model: deepseek-ai/deepseek-llm-7b-chat
- 4-bit QLoRA with BitsAndBytes NF4
- LoRA r=16, alpha=32, dropout=0.05
- 3 epochs, max_seq_length=768
- Optimized for 8GB VRAM
"""

import os
import sys
import json
import time
import torch
import gc

# Fix Windows console encoding for DeepSeek's Unicode special tokens
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig

# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "deepseek-ai/deepseek-llm-7b-chat"
DATASET_FILE = "robotics_training_validated.jsonl"
OUTPUT_DIR = "./deepseek_robotics_training"
ADAPTER_DIR = "./deepseek_robotics_lora_adapter"

# Quantization config — 4-bit NF4 with double quantization
QUANT_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# LoRA config — targets all attention + MLP projections (LlamaForCausalLM arch)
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
MAX_SEQ_LENGTH = 768
PER_DEVICE_BATCH_SIZE = 2
GRADIENT_ACCUMULATION = 4
LOGGING_STEPS = 10
SAVE_STRATEGY = "no"
FP16 = False
BF16 = True

# Test prompts for post-training inference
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


def step1_load_model():
    """Step 1: Load DeepSeek-7B-Chat in 4-bit."""
    print("\n" + "=" * 60)
    print("STEP 1 — LOAD MODEL (4-BIT)")
    print("=" * 60)

    print(f"Loading {MODEL_NAME} with 4-bit quantization...")
    print(f"  Quantization: NF4, compute_dtype=bfloat16, double_quant=True")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=QUANT_CONFIG,
        device_map="auto",
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    # Disable KV cache for training (incompatible with gradient checkpointing)
    model.config.use_cache = False

    # Prepare model for k-bit training (freeze base, cast norms to float32)
    model = prepare_model_for_kbit_training(model)

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    # Configure tokenizer
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id

    print(f"  Tokenizer pad_token: '{tokenizer.pad_token}' (id={tokenizer.pad_token_id})")
    print(f"  Tokenizer eos_token: '{tokenizer.eos_token}' (id={tokenizer.eos_token_id})")
    print(f"  Padding side: {tokenizer.padding_side}")
    print(f"  Vocab size: {len(tokenizer)}")
    print(f"  use_cache: {model.config.use_cache}")

    print_gpu_memory("After model load")
    print("Model loaded successfully.")
    return model, tokenizer


def step2_apply_lora(model):
    """Step 2: Apply LoRA adapter."""
    print("\n" + "=" * 60)
    print("STEP 2 — APPLY LoRA")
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


def step3_train(model, tokenizer):
    """Step 3: Train with SFTTrainer."""
    print("\n" + "=" * 60)
    print("STEP 3 — TRAINING")
    print("=" * 60)

    # Load dataset
    print(f"Loading dataset: {DATASET_FILE}")
    dataset = load_dataset("json", data_files=DATASET_FILE, split="train")
    print(f"  Dataset size: {len(dataset)} examples")

    # Calculate training steps
    effective_batch = PER_DEVICE_BATCH_SIZE * GRADIENT_ACCUMULATION
    steps_per_epoch = len(dataset) // effective_batch
    total_steps = steps_per_epoch * NUM_EPOCHS
    est_seconds_per_step = 12
    est_total_minutes = (total_steps * est_seconds_per_step) / 60

    print(f"\n  Steps per epoch: {steps_per_epoch}")
    print(f"  Total steps (3 epochs): {total_steps}")
    print(f"  Estimated training time: ~{est_total_minutes:.0f} minutes ({est_total_minutes/60:.1f} hours)")

    # SFT Config
    sft_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        fp16=FP16,
        bf16=BF16,
        logging_steps=LOGGING_STEPS,
        logging_first_step=True,
        save_strategy="no",
        load_best_model_at_end=False,
        max_length=MAX_SEQ_LENGTH,
        learning_rate=2e-4,
        warmup_steps=20,
        lr_scheduler_type="cosine",
        optim="paged_adamw_32bit",
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_grad_norm=0.3,
        weight_decay=0.001,
        dataloader_pin_memory=False,
        eval_strategy="no",
    )

    # Create trainer
    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    # === SAFETY PRINTS ===
    print("\n" + "━" * 60)
    print("  PRE-TRAINING SAFETY CHECK")
    print("━" * 60)
    print(f"  Total training steps:          {total_steps}")
    print(f"  Number of epochs:              {NUM_EPOCHS}")
    print(f"  Estimated runtime:             ~{est_total_minutes:.0f} minutes ({est_total_minutes/60:.1f} hours)")
    print(f"  Batch size:                    {PER_DEVICE_BATCH_SIZE}")
    print(f"  Gradient accumulation:         {GRADIENT_ACCUMULATION}")
    print(f"  Effective batch size:          {PER_DEVICE_BATCH_SIZE * GRADIENT_ACCUMULATION}")
    print(f"  Max sequence length:           {MAX_SEQ_LENGTH}")
    print(f"  Optimizer:                     paged_adamw_32bit")
    print(f"  Gradient checkpointing:        True")
    print(f"  Evaluation:                    disabled")
    print(f"  Checkpoint saving:             *** DISABLED ***")
    print(f"  Save strategy:                 no")
    print(f"  Final save:                    LoRA adapter only (end of training)")
    print("━" * 60)
    print(f"\nStarting training from scratch (NO intermediate saves)...")

    print_gpu_memory("Before training")

    # Train from scratch
    start_time = time.time()
    train_result = trainer.train()
    elapsed = time.time() - start_time

    # Print training results
    print(f"\n  Training completed!")
    print(f"  Total steps: {train_result.global_step}")
    print(f"  Training loss: {train_result.training_loss:.4f}")
    print(f"  Total training time: {elapsed/60:.1f} minutes ({elapsed/3600:.2f} hours)")
    print_gpu_memory("After training")

    # Print loss trend from log history
    print("\n  --- Loss Trend ---")
    losses = [(entry.get("step"), entry.get("loss")) for entry in trainer.state.log_history if "loss" in entry]
    if losses:
        for step, loss in losses:
            print(f"    Step {step}: loss={loss:.4f}")
        first_loss = losses[0][1]
        last_loss = losses[-1][1]
        print(f"\n  First logged loss: {first_loss:.4f}")
        print(f"  Final logged loss: {last_loss:.4f}")
        print(f"  Loss delta: {last_loss - first_loss:.4f}")

    # Print grad_norm trend
    grad_norms = [(entry.get("step"), entry.get("grad_norm")) for entry in trainer.state.log_history if "grad_norm" in entry]
    if grad_norms:
        print("\n  --- Grad Norm Trend (sampled) ---")
        sample_indices = list(range(0, len(grad_norms), max(1, len(grad_norms) // 10)))
        for idx in sample_indices:
            step, gn = grad_norms[idx]
            print(f"    Step {step}: grad_norm={gn:.4f}")

    return trainer, NUM_EPOCHS


def step4_save(trainer, model, tokenizer):
    """Step 4: Save LoRA adapter weights ONLY (no optimizer/scheduler/trainer state)."""
    print("\n" + "=" * 60)
    print("STEP 4 — FINAL SAFE SAVE (ADAPTER ONLY)")
    print("=" * 60)

    # Save ONLY adapter weights via trainer.save_model()
    # This saves adapter_model.safetensors + adapter_config.json
    # Does NOT save optimizer state, trainer state, or scheduler state
    os.makedirs(ADAPTER_DIR, exist_ok=True)
    print("Training complete. Saving final LoRA adapter...")
    trainer.save_model(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)
    print("Final adapter saved successfully.")

    # Verify adapter files exist
    adapter_files = os.listdir(ADAPTER_DIR)
    print(f"  Adapter files: {adapter_files}")
    has_config = "adapter_config.json" in adapter_files
    has_weights = any(f.endswith(".safetensors") or f.endswith(".bin") for f in adapter_files)
    print(f"  adapter_config.json exists: {has_config}")
    print(f"  Weight file exists: {has_weights}")

    # Confirm no unwanted state files were saved
    unwanted = [f for f in adapter_files if f in ("optimizer.pt", "scheduler.pt", "trainer_state.json", "training_args.bin")]
    if unwanted:
        print(f"  WARNING: Unexpected state files found: {unwanted}")
    else:
        print("  Confirmed: No optimizer/scheduler/trainer state files saved.")

    if has_config and has_weights:
        print("  Adapter saved and verified successfully.")
    else:
        print("  WARNING: Adapter save may be incomplete!")

    print_gpu_memory("After save")


def step5_test(model, tokenizer):
    """Step 5: Post-train inference test."""
    print("\n" + "=" * 60)
    print("STEP 5 — POST-TRAIN TEST")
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

        try:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            # Fallback: manual prompt construction if chat template fails
            text = f"<|begin▁of▁sentence|>{SYSTEM_PROMPT}\n\nUser: {prompt}\n\nAssistant:"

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


def main():
    print("=" * 60)
    print("DeepSeek-7B-Chat QLoRA Training Pipeline")
    print("=" * 60)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"Torch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")
    print_gpu_memory("Initial")

    # Step 1: Load model
    model, tokenizer = step1_load_model()

    # Step 2: Apply LoRA
    model = step2_apply_lora(model)

    # Step 3: Train
    trainer, actual_epochs = step3_train(model, tokenizer)

    # Step 4: Save adapter
    step4_save(trainer, model, tokenizer)

    # Step 5: Test
    step5_test(model, tokenizer)

    # Final summary
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(f"  Model: {MODEL_NAME}")
    print(f"  Epochs completed: {actual_epochs}")
    print(f"  Max seq length: {MAX_SEQ_LENGTH}")
    print(f"  LoRA rank: {LORA_CONFIG.r}")
    print(f"  Adapter saved to: {ADAPTER_DIR}")
    print(f"  No CUDA OOM: True")
    print("=" * 60)
    print("ALL STEPS COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
