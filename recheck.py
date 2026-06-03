import sys, json
sys.stdout.reconfigure(encoding='utf-8')

targets = {
    "robotics_training_data.jsonl": [378,399,417,435,452,466,483,497,514,527,541,557],
    "geminirobotraining.jsonl":     [53,87,125,140,141,147,155,157,159,169,191,204],
    "chatgptrobotraining.jsonl":    [48,59,65,69,73],
}

for fname, line_nums in targets.items():
    with open(fname, "r", encoding="utf-8") as f:
        all_lines = f.readlines()

    for ln in line_nums:
        raw = all_lines[ln - 1] if ln <= len(all_lines) else None
        print(f"--- File: {fname}  Line: {ln} ---")
        if raw is None:
            print("LINE DOES NOT EXIST IN FILE")
            print()
            continue

        # Print raw text (strip trailing newline only for display clarity)
        print(f"RAW: {raw.rstrip()}")

        # Attempt parse
        try:
            json.loads(raw)
            print("JSON PARSE: VALID - Line is valid JSON.")
        except json.JSONDecodeError as e:
            print(f"JSON PARSE: FAILED")
            print(f"  Error message : {e.msg}")
            print(f"  Position      : column {e.colno} (char offset {e.pos})")
            # Show the character at the failure position
            stripped = raw.strip()
            if e.pos < len(stripped):
                char_at = repr(stripped[e.pos])
                context_start = max(0, e.pos - 30)
                context_end   = min(len(stripped), e.pos + 30)
                context = stripped[context_start:context_end]
                print(f"  Char at pos   : {char_at}")
                print(f"  Context (~30 chars around failure): ...{context}...")
            else:
                print(f"  (position {e.pos} is beyond line length {len(stripped)})")
        print()
