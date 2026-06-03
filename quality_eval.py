import sys, json, random
sys.stdout.reconfigure(encoding='utf-8')

files = [
    "robotics_training_data.jsonl",
    "geminirobotraining.jsonl",
    "chatgptrobotraining.jsonl",
]

random.seed(42)

for fname in files:
    with open(fname, 'r', encoding='utf-8') as f:
        lines = [l.strip() for l in f if l.strip()]

    total = len(lines)
    # Sample 20 evenly spread + first 5 + last 5
    step = max(1, total // 20)
    indices = sorted(set(list(range(0,5)) + list(range(total-5,total)) + list(range(0,total,step))))
    samples = [json.loads(lines[i]) for i in indices if i < total]

    print(f"\n=== {fname} | total_lines={total} | samples_reviewed={len(samples)} ===\n")

    # Count roles, structural checks
    role_issues = 0
    sys_messages = set()
    user_msgs = []
    asst_msgs = []
    topics = []

    for s in samples:
        msgs = s.get("messages", [])
        roles = [m['role'] for m in msgs]
        if roles.count('system') != 1 or roles.count('user') < 1 or roles.count('assistant') < 1:
            role_issues += 1
        for m in msgs:
            if m['role'] == 'system':
                sys_messages.add(m['content'][:80])
            if m['role'] == 'user':
                user_msgs.append(m['content'][:120])
            if m['role'] == 'assistant':
                asst_msgs.append(m['content'][:400])

    print(f"Unique system messages: {len(sys_messages)}")
    print(f"Role structure issues in sample: {role_issues}")
    print()
    print("--- SAMPLED USER QUESTIONS ---")
    for q in user_msgs[:15]:
        print(f"  Q: {q}")
    print()
    print("--- SAMPLED ASSISTANT RESPONSE OPENINGS (first 200 chars) ---")
    for a in asst_msgs[:15]:
        print(f"  A: {a[:200]}")
        print()
