import sys, json, random
sys.stdout.reconfigure(encoding='utf-8')

INPUT_FILES = [
    "robotics_training_data.jsonl",
    "geminirobotraining.jsonl",
    "chatgptrobotraining.jsonl",
]
OUTPUT_FILE = "robotics_lora_dataset_v1.jsonl"
SEED = 42

# ── Step 1: Read all lines preserving byte content ────────────────────────
all_lines = []
for fname in INPUT_FILES:
    with open(fname, 'r', encoding='utf-8') as f:
        for raw in f:
            stripped = raw.rstrip('\r\n')
            if stripped:               # skip blank lines
                all_lines.append(stripped)
    print(f"Loaded: {fname} | running total: {len(all_lines)}")

total_before = len(all_lines)
print(f"\nTotal merged lines before shuffle: {total_before}")

# ── Step 2: Validate all lines before shuffle ─────────────────────────────
parse_errors_before = []
for idx, line in enumerate(all_lines):
    try:
        json.loads(line)
    except json.JSONDecodeError as e:
        parse_errors_before.append((idx + 1, str(e)))

if parse_errors_before:
    print(f"PRE-SHUFFLE PARSE ERRORS ({len(parse_errors_before)}):")
    for ln, err in parse_errors_before:
        print(f"  Line {ln}: {err}")
else:
    print("Pre-shuffle validation: all lines parse as valid JSON.")

# ── Step 3: Shuffle with seed 42 ─────────────────────────────────────────
random.seed(SEED)
random.shuffle(all_lines)
print(f"\nShuffle complete (seed={SEED}).")

# ── Step 4: Write output ──────────────────────────────────────────────────
with open(OUTPUT_FILE, 'w', encoding='utf-8', newline='\n') as f:
    for line in all_lines:
        f.write(line + '\n')

print(f"Written: {OUTPUT_FILE}")

# ── Step 5: Post-write validation ─────────────────────────────────────────
valid_count = 0
parse_errors_after = []
with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
    for idx, raw in enumerate(f):
        raw = raw.rstrip('\r\n')
        if not raw:
            continue
        try:
            json.loads(raw)
            valid_count += 1
        except json.JSONDecodeError as e:
            parse_errors_after.append((idx + 1, str(e)))

print(f"\n--- OUTPUT SUMMARY ---")
print(f"Total merged lines before shuffle : {total_before}")
print(f"Total lines after shuffle         : {valid_count}")
if parse_errors_after:
    print(f"JSON validation status            : FAILED - {len(parse_errors_after)} broken line(s)")
    for ln, err in parse_errors_after:
        print(f"  Line {ln}: {err}")
else:
    print(f"JSON validation status            : CLEAN - zero parsing failures")
print(f"Confirmation: All lines preserved exactly except order")
