"""
Step 1 — Dataset Validation for Qwen2.5-7B QLoRA Training
Validates robotics_lora_dataset_v1.jsonl and produces robotics_training_validated.jsonl
"""

import json
import re
import os

INPUT_FILE = "robotics_lora_dataset_v1.jsonl"
OUTPUT_FILE = "robotics_training_validated.jsonl"

def try_repair_json(line):
    """Attempt safe repairs on a malformed JSON line."""
    # Remove trailing commas before closing brackets/braces
    repaired = re.sub(r',\s*([}\]])', r'\1', line)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        return None

def validate_entry(entry, line_num):
    """Validate a single dataset entry. Returns (is_valid, issues)."""
    issues = []
    
    # Check for 'messages' key
    if "messages" not in entry:
        issues.append(f"Line {line_num}: Missing 'messages' key")
        return False, issues
    
    messages = entry["messages"]
    
    # Check messages is a list
    if not isinstance(messages, list):
        issues.append(f"Line {line_num}: 'messages' is not a list")
        return False, issues
    
    # Check minimum 3 messages
    if len(messages) < 3:
        issues.append(f"Line {line_num}: Only {len(messages)} messages (minimum 3 required)")
        return False, issues
    
    # Validate each message has 'role' and 'content'
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            issues.append(f"Line {line_num}, message {i}: Not a dictionary")
            return False, issues
        if "role" not in msg:
            issues.append(f"Line {line_num}, message {i}: Missing 'role'")
            return False, issues
        if "content" not in msg:
            issues.append(f"Line {line_num}, message {i}: Missing 'content'")
            return False, issues
        if msg["role"] not in ("system", "user", "assistant"):
            issues.append(f"Line {line_num}, message {i}: Invalid role '{msg['role']}'")
            return False, issues
    
    # Check for empty assistant responses
    has_empty_assistant = False
    for i, msg in enumerate(messages):
        if msg["role"] == "assistant" and (not msg["content"] or not msg["content"].strip()):
            issues.append(f"Line {line_num}, message {i}: Empty assistant response")
            has_empty_assistant = True
    
    if has_empty_assistant:
        return False, issues
    
    return True, issues

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"ERROR: {INPUT_FILE} not found!")
        return
    
    valid_entries = []
    removed_entries = []
    blank_lines = 0
    parse_errors = 0
    validation_errors = 0
    repaired_count = 0
    all_issues = []
    
    # Track user prompts for duplicate detection
    user_prompts = {}  # prompt_content -> list of line numbers
    
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            stripped = line.strip()
            
            # Skip blank lines
            if not stripped:
                blank_lines += 1
                continue
            
            # Try to parse JSON
            entry = None
            try:
                entry = json.loads(stripped)
            except json.JSONDecodeError:
                # Try repair
                entry = try_repair_json(stripped)
                if entry:
                    repaired_count += 1
                    print(f"  REPAIRED Line {line_num}: Successfully repaired JSON")
                else:
                    parse_errors += 1
                    all_issues.append(f"Line {line_num}: Malformed JSON — cannot parse or repair")
                    removed_entries.append(line_num)
                    continue
            
            # Validate entry structure
            is_valid, issues = validate_entry(entry, line_num)
            all_issues.extend(issues)
            
            if not is_valid:
                validation_errors += 1
                removed_entries.append(line_num)
                continue
            
            # Extract user prompts for duplicate detection
            for msg in entry["messages"]:
                if msg["role"] == "user":
                    prompt = msg["content"].strip()
                    if prompt not in user_prompts:
                        user_prompts[prompt] = []
                    user_prompts[prompt].append(line_num)
            
            valid_entries.append(entry)
    
    # Detect duplicates (user prompts appearing more than once)
    duplicate_prompts = {k: v for k, v in user_prompts.items() if len(v) > 1}
    duplicate_count = sum(len(v) - 1 for v in duplicate_prompts.values())
    
    # Remove duplicate entries (keep first occurrence)
    if duplicate_prompts:
        lines_to_remove = set()
        for prompt, lines in duplicate_prompts.items():
            # Keep first, remove rest
            for dup_line in lines[1:]:
                lines_to_remove.add(dup_line)
        
        # Filter out duplicate entries
        # We need to track which line each valid_entry came from
        # Re-process to track line numbers
        valid_entries_final = []
        with open(INPUT_FILE, "r", encoding="utf-8") as f:
            valid_idx = 0
            for line_num, line in enumerate(f, 1):
                stripped = line.strip()
                if not stripped:
                    continue
                if line_num in removed_entries:
                    continue
                if line_num in lines_to_remove:
                    removed_entries.append(line_num)
                    continue
                # Parse and add
                try:
                    entry = json.loads(stripped)
                except json.JSONDecodeError:
                    entry = try_repair_json(stripped)
                if entry:
                    valid_entries_final.append(entry)
        valid_entries = valid_entries_final
    
    # Write validated output
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for entry in valid_entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    
    # Print report
    print("\n" + "=" * 60)
    print("DATASET VALIDATION REPORT")
    print("=" * 60)
    print(f"Input file:              {INPUT_FILE}")
    print(f"Output file:             {OUTPUT_FILE}")
    print(f"")
    print(f"Total valid examples:    {len(valid_entries)}")
    print(f"Removed entries:         {len(removed_entries)}")
    print(f"  - Parse errors:        {parse_errors}")
    print(f"  - Validation errors:   {validation_errors}")
    print(f"  - Duplicates removed:  {duplicate_count}")
    print(f"Blank lines skipped:     {blank_lines}")
    print(f"Repaired entries:        {repaired_count}")
    print(f"")
    
    if duplicate_prompts:
        print(f"Duplicate user prompts found ({len(duplicate_prompts)}):")
        for prompt, lines in duplicate_prompts.items():
            short_prompt = prompt[:80] + "..." if len(prompt) > 80 else prompt
            print(f"  - \"{short_prompt}\"")
            print(f"    Lines: {lines} (kept line {lines[0]})")
        print()
    
    if all_issues:
        print("Issues encountered:")
        for issue in all_issues:
            print(f"  {issue}")
    else:
        print("No issues found — dataset is clean!")
    
    print("=" * 60)

if __name__ == "__main__":
    main()
