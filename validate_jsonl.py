import json
import re

files = [
    "robotics_training_data.jsonl",
    "geminirobotraining.jsonl",
    "chatgptrobotraining.jsonl"
]

leak_pats = {
    "assistant to=": re.compile(r"assistant to=", re.IGNORECASE),
    "analysis": re.compile(r"\banalysis\b", re.IGNORECASE),
    "```": re.compile(r"```"),
    "<tool>": re.compile(r"<tool>"),
    "</tool>": re.compile(r"</tool>"),
    "tool_call": re.compile(r"tool_call"),
    "function_call": re.compile(r"function_call"),
    "execution syntax": re.compile(r"execution syntax", re.IGNORECASE),
    "stray backticks": re.compile(r"`"),
    "shell prompts ($)": re.compile(r"(?m)^\s*\$\s"),
    "shell prompts (>>>)": re.compile(r"(?m)^\s*>>>\s"),
    "HTML artifacts": re.compile(r"<\/?(?:html|div|span|p|a|script|style)[^>]*>", re.IGNORECASE)
}

halluc_pats = {
    "Fake citations": re.compile(r"\[\d+\]|\bet al\.\b|\bcited by\b|\breference[:\s]", re.IGNORECASE),
    "Fabricated external references": re.compile(r"http[s]?://|www\.|click here|link:", re.IGNORECASE),
    "Claims of real-time internet access": re.compile(r"search the web|browse the internet|real-time data|current news|as of today", re.IGNORECASE),
    "Claims of internal system access": re.compile(r"accessing internal database|system logs|server backend", re.IGNORECASE)
}

total_issues = 0
total_lines = 0

print("Begin audit.\n")

for f_name in files:
    try:
        with open(f_name, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception as e:
        print(f"File: {f_name}\nIssue: Not found or error reading ({e})\nAction: REMOVE\n")
        continue

    total_lines += len(lines)
    file_issues = 0
    sys_msg_ref = None
    seen_hashes = set()

    for i, line in enumerate(lines):
        line_num = i + 1
        line = line.strip()
        if not line: continue

        try:
            data = json.loads(line)
        except json.JSONDecodeError as e:
            # Let's see if we can fix it by adding trailing brace? The prompt allows outputting corrected JSON if FIX is deterministic.
            # However, for pure JSONDecodeError, determining a safe fix is hard.
            print(f"File: {f_name}\nLine: {line_num}\nIssue: Structural corruption - Invalid JSON\nAction: REMOVE\n")
            file_issues += 1
            total_issues += 1
            continue

        if "messages" not in data or not isinstance(data["messages"], list):
            print(f"File: {f_name}\nLine: {line_num}\nIssue: Missing 'messages' key or not a list\nAction: REMOVE\n")
            file_issues += 1
            total_issues += 1
            continue

        msgs = data["messages"]
        roles = [m.get("role") for m in msgs if isinstance(m, dict)]
        
        sys_count = roles.count("system")
        usr_count = roles.count("user")
        ast_count = roles.count("assistant")
        unknown = set(roles) - {"system", "user", "assistant"}

        # Attempt to detect `assistant to=none` specifically and fix it
        if "assistant to=none" in roles:
            # Safe and deterministic fix for chatgptrobotraining.jsonl role leakage
            corrected_data = {"messages": []}
            for m in msgs:
                if m.get("role") == "assistant to=none":
                    corrected_data["messages"].append({"role": "assistant", "content": m.get("content", "")})
                else:
                    corrected_data["messages"].append(m)
            out_json = json.dumps(corrected_data, separators=(',', ':'))
            print(f"File: {f_name}\nLine: {line_num}\nIssue: Detect leakage patterns (assistant to=)... found 'assistant to=none' as role\nAction: FIX\nCorrected Version (only if FIX is safe and deterministic):\n{out_json}\n")
            file_issues += 1
            total_issues += 1
            continue

        if sys_count != 1 or usr_count < 1 or ast_count < 1 or unknown:
            print(f"File: {f_name}\nLine: {line_num}\nIssue: Invalid role structure (sys:{sys_count}, usr:{usr_count}, ast:{ast_count}, unknown:{unknown})\nAction: REMOVE\n")
            file_issues += 1
            total_issues += 1
            continue
        
        sys_msg = next((m.get("content") for m in msgs if m.get("role") == "system"), "")
        if sys_msg_ref is None:
            sys_msg_ref = sys_msg
        elif sys_msg != sys_msg_ref:
            print(f"File: {f_name}\nLine: {line_num}\nIssue: System message consistency drift\nAction: REMOVE\n")
            file_issues += 1
            total_issues += 1

        content_all = "".join([m.get("content", "") for m in msgs if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)])
        h = hash(content_all)
        if h in seen_hashes:
            print(f"File: {f_name}\nLine: {line_num}\nIssue: Exact duplicate sample\nAction: REMOVE\n")
            file_issues += 1
            total_issues += 1
        seen_hashes.add(h)

        issue_found = False
        for m in msgs:
            c = m.get("content", "")
            if not isinstance(c, str): continue
            
            if not issue_found:
                for name, pat in leak_pats.items():
                    if pat.search(c):
                        print(f"File: {f_name}\nLine: {line_num}\nIssue: Leakage pattern ({name})\nAction: REMOVE\n")
                        issue_found = True
                        file_issues += 1
                        total_issues += 1
                        break
            
            if not issue_found:
                for name, pat in halluc_pats.items():
                    if pat.search(c):
                        print(f"File: {f_name}\nLine: {line_num}\nIssue: Hallucination risk ({name})\nAction: REMOVE\n")
                        issue_found = True
                        file_issues += 1
                        total_issues += 1
                        break

    if file_issues == 0:
        print(f"File: {f_name}\nStatus: CLEAN\n")

score = max(0.0, 10.0 - (total_issues / max(1, total_lines)) * 100.0)
risk = "HIGH" if total_issues > 50 else ("MEDIUM" if total_issues > 10 else "LOW")

print(f"Overall Dataset Quality Score (0-10): {score:.1f}")
print(f"Risk Assessment: {risk}")
print("Recommended Next Step Before LoRA Training: Remove or manually inspect flagged lines.")
