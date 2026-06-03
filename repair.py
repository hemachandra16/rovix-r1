import sys, json, re, shutil, os
sys.stdout.reconfigure(encoding='utf-8')

# ── helper: fix invalid backslash escapes in a raw JSON string ────────────
VALID_ESCAPES = set('"\\\/bfnrtu')

def fix_invalid_escapes(raw: str) -> str:
    """Double-escape any backslash that is not part of a valid JSON escape sequence."""
    result = []
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch == '\\':
            if i + 1 < len(raw):
                nxt = raw[i + 1]
                if nxt in VALID_ESCAPES:
                    result.append(ch)
                    result.append(nxt)
                    i += 2
                else:
                    # Invalid escape — double the backslash
                    result.append('\\\\')
                    i += 1
            else:
                result.append('\\\\')
                i += 1
        else:
            result.append(ch)
            i += 1
    return ''.join(result)

# ── helper: fix extra }} closing brace artifact ───────────────────────────
def fix_double_brace(raw: str) -> str:
    """Replace trailing '\"}}]}' with '\"}]}' (extra } write artifact)."""
    stripped = raw.rstrip('\r\n')
    # The file was written with Python f-string }}  which adds an extra }
    # Pattern: the string ends with  "}}]}  where one } is extra
    if stripped.endswith('"}}]}'):
        return stripped[:-5] + '"}]}\n'
    # Fallback: try to parse, if still broken return original
    return raw

# ── process each file ─────────────────────────────────────────────────────
repairs = {
    "robotics_training_data.jsonl": {
        "double_brace":   [378,399,417,435,452,466,483,497,514,527,541,557],
        "remove":         [],
        "fix_escapes":    [],
        "fix_comma":      [],
    },
    "geminirobotraining.jsonl": {
        "double_brace":   [],
        "remove":         [],
        "fix_escapes":    [87,125,140,141,147,155,157,159,169,191,204],
        "fix_comma":      [53],
    },
    "chatgptrobotraining.jsonl": {
        "double_brace":   [],
        "remove":         [48,59,65,69,73],
        "fix_escapes":    [],
        "fix_comma":      [],
    },
}

for fname, ops in repairs.items():
    print(f"\n{'='*60}")
    print(f"Processing: {fname}")
    print(f"{'='*60}")

    with open(fname, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    new_lines = []
    fixed = []
    removed = []

    remove_set     = set(ops["remove"])
    double_brace   = set(ops["double_brace"])
    fix_escapes    = set(ops["fix_escapes"])
    fix_comma      = set(ops["fix_comma"])

    for idx, raw in enumerate(lines):
        ln = idx + 1
        stripped = raw.strip()

        if not stripped:
            new_lines.append(raw)
            continue

        if ln in remove_set:
            print(f"  REMOVED line {ln}")
            removed.append(ln)
            continue

        if ln in double_brace:
            fixed_raw = fix_double_brace(raw)
            try:
                json.loads(fixed_raw)
                print(f"  FIXED   line {ln} (double-brace → valid JSON)")
                new_lines.append(fixed_raw if fixed_raw.endswith('\n') else fixed_raw + '\n')
                fixed.append(ln)
            except json.JSONDecodeError as e:
                print(f"  ERROR   line {ln}: fix_double_brace failed: {e}. Line REMOVED.")
                removed.append(ln)
            continue

        if ln in fix_escapes:
            fixed_raw = fix_invalid_escapes(stripped)
            try:
                json.loads(fixed_raw)
                print(f"  FIXED   line {ln} (LaTeX escapes → valid JSON)")
                new_lines.append(fixed_raw + '\n')
                fixed.append(ln)
            except json.JSONDecodeError as e:
                print(f"  ERROR   line {ln}: escape fix failed ({e}). Line REMOVED.")
                removed.append(ln)
            continue

        if ln in fix_comma:
            # For the specific missing-comma case in geminirobotraining line 53,
            # try fix_invalid_escapes first, then if still broken attempt comma repair
            fixed_raw = fix_invalid_escapes(stripped)
            try:
                json.loads(fixed_raw)
                print(f"  FIXED   line {ln} (delimiter/escape → valid JSON)")
                new_lines.append(fixed_raw + '\n')
                fixed.append(ln)
            except json.JSONDecodeError as e:
                # Attempt to locate the missing comma by inserting it
                # The error col points to the char after the missing comma
                col = e.pos
                candidate = fixed_raw[:col] + ',' + fixed_raw[col:]
                try:
                    json.loads(candidate)
                    print(f"  FIXED   line {ln} (inserted comma at pos {col} → valid JSON)")
                    new_lines.append(candidate + '\n')
                    fixed.append(ln)
                except json.JSONDecodeError as e2:
                    print(f"  ERROR   line {ln}: comma fix failed ({e2}). Line REMOVED.")
                    removed.append(ln)
            continue

        # Unchanged line — keep as is
        new_lines.append(raw)

    # Write repaired file
    backup = fname + '.bak'
    shutil.copy(fname, backup)
    with open(fname, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)
    print(f"\n  Backup saved: {backup}")

    # ── Full-file post-repair validation ─────────────────────────────────
    valid_count = 0
    invalid_lines = []
    with open(fname, 'r', encoding='utf-8') as f:
        for vidx, vline in enumerate(f):
            vline = vline.strip()
            if not vline:
                continue
            try:
                json.loads(vline)
                valid_count += 1
            except json.JSONDecodeError as ve:
                invalid_lines.append((vidx + 1, str(ve)))

    print(f"\n--- Repair Summary: {fname} ---")
    print(f"  Lines fixed:        {len(fixed)}  ({fixed})")
    print(f"  Lines removed:      {len(removed)}  ({removed})")
    print(f"  Final valid lines:  {valid_count}")
    if invalid_lines:
        print(f"  STILL BROKEN ({len(invalid_lines)} lines):")
        for il, ie in invalid_lines:
            print(f"    Line {il}: {ie}")
        print(f"  JSON Validation Status: INCOMPLETE - {len(invalid_lines)} line(s) still broken")
    else:
        print(f"  JSON Validation Status: CLEAN - no broken JSON remains")
