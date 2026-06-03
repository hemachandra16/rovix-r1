import sys
import json
import random
import string
import numpy as np
import torch
import faiss
from difflib import SequenceMatcher
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE_MODEL = "deepseek-ai/deepseek-llm-7b-chat"
ADAPTER_PATH = "D:/Robotics GPT/deepseek_robotics_lora_adapter"
VECTOR_DIR = "vector_store"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K = 5
RETRIEVE_K = 10  # retrieve more, then re-rank to TOP_K

SYSTEM_PROMPT = """You are a robotics teaching assistant.
Use structured explanations. Avoid fluff. Avoid hallucination. Be technically precise.
Reference material has been provided — use it to support your answer.
Cite the source document name when using information from reference material.
If the reference material is insufficient, supplement with your own knowledge and note this.
Answer the student's question directly. Do not ask what they want — just explain."""

FRIEND_PROMPT = """You are a warm, supportive friend who also understands engineering.
The user is emotionally affected by a technical issue.
Acknowledge their feelings in 1-2 short sentences. Be casual, caring, and encouraging.
Do NOT explain the technical solution. Just emotionally support them, then let them continue."""

TECH_PROMPT = """You are a friendly but technically strong robotics systems mentor.
Answer clearly and conversationally. Be encouraging but technically precise.
Start with simple explanation, then give structured technical depth.
Stay within technical and engineering domains relevant to robotics systems."""

# ============================================================
# TEMPLATE POOLS (from inference_deepseek.py)
# ============================================================

GREETING_RESPONSES = [
    "Heyyy 😄 what chaos are we building today?",
    "Yo, still alive? Or did the robot win? 🤖",
    "Hey hey! Ready to make machines do things they shouldn't? 😎",
    "What's up! Got circuits to fry or code to break?",
    "Hello hello! The lab is open 🔧",
    "Ayy you're back! What are we cooking today?",
    "Hey! Hope your servos are warmed up 💪",
    "Yo! Ready to violate some physics today?",
    "Welcome back, future robotics overlord 🤖",
    "Hey there! What's on the workbench today?",
    "Ayoo! Let's build something ridiculous today.",
    "Hey! Missed you — and so did the compiler errors 😂",
    "Hola! What engineering crime are we committing today?",
    "Hey! Pull up a chair, let's talk robots.",
    "Yo yo! Another day, another debug session.",
    "Hey! Ready when you are, let's go 🚀",
    "What's good! Got something cool to work on?",
    "Hey! Grab your multimeter, we're going in.",
    "Ayy welcome! What's the mission today?",
    "Hey there! Let's make some motors spin 🌀",
    "Yo! Back for more? I respect the grind.",
    "Hey hey! The robot whisperer returns.",
    "Hello! Ready to turn caffeine into code?",
    "Ayy! What broke this time? 😄",
    "Hey! Let's get those joints moving.",
    "Yo! Good to see you. What's the plan?",
    "Hey! Sensors on, brain on, let's roll.",
    "What's up! Another day another datasheet.",
    "Hey! You bring the questions, I bring the chaos.",
    "Ayy! Let's engineer something beautiful today.",
]

FAREWELL_RESPONSES = [
    "Go sleep before your GPU explodes 😴",
    "Catch you later, future robotics overlord.",
    "Peace out! Don't let the PID loop haunt your dreams.",
    "Later! Go touch some grass before your next debug session.",
    "See ya! Your robots will miss you.",
    "Bye! Remember — if it compiles, ship it 😂",
    "Alright, rest up. Tomorrow we break more things.",
    "Later! Don't forget to power down the actuators.",
    "Catch you! Go recharge your own batteries 🔋",
    "Peace! May your code compile on the first try.",
    "See you! Try not to dream in C++ tonight.",
    "Bye! The robots will keep running without you. Probably.",
    "Take care! Same time, same debug session?",
    "Goodnight! Let the motors rest too.",
    "Later! You earned a break, seriously.",
    "Bye! Go forth and do zero engineering for a bit.",
    "See ya! Your brain deserves a cooldown cycle.",
    "Alright peace! We'll pick up where we left off.",
    "Catch you later! Don't solder in your sleep.",
    "Bye bye! Go eat something that's not instant noodles.",
    "See you around! Stay curious, stay caffeinated.",
    "Later! The workspace will be here tomorrow.",
    "Bye! Remember to save your work this time 😅",
    "Peace! Go do human things for a while.",
    "Alright, signing off. You did good today.",
    "Bye! May your sensors never drift.",
    "See ya! Don't forget to commit and push.",
    "Later! Rest well, build hard tomorrow.",
    "Goodbye! The motors salute you 🫡",
    "Catch you! Next session we go even harder.",
]

GRATITUDE_RESPONSES = [
    "Always got you 🤝",
    "Of course. We build together.",
    "Anytime! That's what we're here for.",
    "No cap, happy to help 💪",
    "You're welcome! Now go break something new.",
    "Always! Your progress is my progress.",
    "That's what mentors are for 😄",
    "Glad it helped! Keep that momentum going.",
    "No worries at all. We're a team here.",
    "Anytime, da. Keep pushing.",
    "Happy to help! Now go apply it.",
    "You got it! Always here when you need.",
    "No problem! That's literally what I live for.",
    "Welcome! Seeing you learn makes it worth it.",
    "Of course! Hit me up anytime.",
    "Don't mention it. Seriously. Just keep building.",
    "You're welcome! Your effort made it click, not me.",
    "Glad I could help! You're getting sharper every session.",
    "Anytime! Your curiosity is what drives this.",
    "Always here for you. Now go make it work!",
    "My pleasure! Keep asking great questions.",
    "No thanks needed — your growth is the reward.",
    "Welcome! We're making real progress here.",
    "You earned the clarity, I just pointed the way.",
    "Anytime! That's what this space is for.",
    "Happy to help! Keep experimenting.",
    "No stress! We'll tackle the next one too.",
    "Of course! Come back whenever.",
    "Gotchu! Always 💯",
    "Glad it clicked! That's the best feeling.",
]

APOLOGY_RESPONSES = [
    "Bruh you don't need to say sorry 😭",
    "Relax, nothing broke. Yet.",
    "No apology needed! We're here to learn.",
    "Stop that. You're doing great.",
    "Sorry for what? Asking questions? Never apologize for that.",
    "Hey, mistakes are just unplanned experiments.",
    "Don't apologize! Every expert was once a beginner.",
    "Chill chill, no damage done 😄",
    "Nothing to be sorry about! That's how we learn.",
    "You're good! Seriously, zero judgment here.",
    "Bro stop. You're learning, that's literally the point.",
    "Apology rejected 😤 you did nothing wrong.",
    "Please. I've seen way worse. You're fine.",
    "No sorry zone! Only learning zone.",
    "Relax, we're engineers. Breaking things IS the process.",
    "Don't even worry about it. Let's focus forward.",
    "Zero apologies needed. Ever. Got it? 😄",
    "You're fine! Trust me, I've seen real disasters.",
    "Stop saying sorry and start asking more questions!",
    "Nah you're good. That takes courage to admit.",
    "No need! Confusion means you're pushing your limits.",
    "Absolutely no sorry required. Keep going.",
    "It's all good! Better to ask than to assume.",
    "Relax! You're doing better than you think.",
    "Don't sweat it. We all struggle with this stuff.",
    "No apologies in this lab! Only experiments.",
    "You're good, fam. Let's keep moving.",
    "Nothing to apologize for. Now let's fix it!",
    "Hey, if you're not making mistakes, you're not learning.",
    "All good! Now let's turn that confusion into clarity.",
]

ANGER_RESPONSES = [
    "Okay okay breathe 😭 we'll debug this like civilized engineers.",
    "I see the rage building — good. That means you care.",
    "Hey, deep breath. We're gonna figure this out.",
    "I feel you. But we're too smart to give up now.",
    "Frustration is just passion with nowhere to go. Let's redirect it.",
    "Been there. Take a breath, then we attack it.",
    "I know it sucks. But you're closer than you think.",
    "The bug is scared of you. Keep going.",
    "Rage is valid. But clarity comes after the exhale.",
    "It's okay to be mad. Now let's be strategic.",
    "I hear you. Let's slow down and look at it fresh.",
    "Remember: every working system was once a broken mess.",
    "The hard part means you're doing the real work.",
    "Frustration = you're at the edge of a breakthrough.",
    "Take a break if you need. The code isn't going anywhere.",
    "Even the best engineers throw things sometimes. Figuratively.",
    "You're not stuck. You're just loading the next level.",
    "Let's break the problem down. Smaller pieces, less rage.",
    "I promise this will make sense soon. Hang in there.",
    "The fact that you're frustrated means you're trying. That matters.",
    "We'll get through this. One variable at a time.",
    "Hey. You've solved harder things before. Remember that.",
    "It's a rough spot. But we'll crack it together.",
    "Channel that energy. Let's go line by line.",
    "Debugging is 90% suffering and 10% pure glory. We're in the 90.",
    "I know. But quitting was never your style.",
    "Take a sip of water, come back, and we'll nail it.",
    "You're allowed to be frustrated. Now let's be methodical.",
    "The struggle is temporary. The skill is permanent.",
    "This is the part that separates builders from quitters. You're a builder.",
]

# ============================================================
# EMOTION KEYWORDS + MAPS
# ============================================================

GREETING_KEYWORDS = [
    "hi", "hello", "hey", "hola", "yo", "sup", "what's up", "whats up",
    "howdy", "good morning", "good evening", "good afternoon", "hii",
    "hiii", "heyyy", "heyy", "namaste", "wassup", "greetings",
]

FAREWELL_KEYWORDS = [
    "bye", "goodbye", "see you", "see ya", "later", "good night",
    "goodnight", "gotta go", "peace out", "peace", "cya", "signing off",
    "brb", "ttyl", "take care", "i'm out", "im out", "catch you later",
]

GRATITUDE_KEYWORDS = [
    "thank", "thanks", "thx", "appreciate", "grateful", "ty",
    "thank you", "thanks a lot", "much appreciated", "big help",
    "you're the best", "lifesaver", "helped a lot", "goat",
]

APOLOGY_KEYWORDS = [
    "sorry", "my bad", "apologies", "forgive me", "my mistake",
    "i messed up", "oops", "pardon", "excuse me", "i'm dumb",
    "that was dumb", "im stupid", "my fault",
]

ANGER_KEYWORDS = [
    "ugh", "this sucks", "i hate", "frustrated", "angry", "annoyed",
    "i give up", "nothing works", "why won't", "broken", "impossible",
    "i can't", "i cant", "this is hard", "so confused", "i'm stuck",
    "im stuck", "rage", "scream", "crying", "kill me", "fml",
    "want to quit", "done with this", "hate this", "wtf", "what the hell",
]

EMOTION_MAP = {
    "greeting": GREETING_KEYWORDS,
    "farewell": FAREWELL_KEYWORDS,
    "gratitude": GRATITUDE_KEYWORDS,
    "apology": APOLOGY_KEYWORDS,
    "anger": ANGER_KEYWORDS,
}

TEMPLATE_MAP = {
    "greeting": GREETING_RESPONSES,
    "farewell": FAREWELL_RESPONSES,
    "gratitude": GRATITUDE_RESPONSES,
    "apology": APOLOGY_RESPONSES,
    "anger": ANGER_RESPONSES,
}

# ============================================================
# SLANG NORMALIZATION
# ============================================================

SLANG_MAP = {
    "hlo": "hello", "helo": "hello", "hlw": "hello",
    "heyy": "hey", "heyyy": "hey", "hiii": "hi", "hii": "hi",
    "hiiii": "hi", "helloo": "hello", "hellooo": "hello",
    "gm": "good morning", "gn": "good night", "gn8": "good night",
    "gud": "good", "gd": "good", "mrng": "morning", "evng": "evening",
    "thx": "thanks", "thnx": "thanks", "thnks": "thanks",
    "ty": "thanks", "tysm": "thanks so much", "tyvm": "thank you very much",
    "sry": "sorry", "srry": "sorry", "sori": "sorry",
    "idk": "i dont know", "idek": "i dont even know",
    "okie": "okay", "okk": "okay", "okayy": "okay", "k": "okay",
    "kk": "okay", "okkk": "okay",
    "pls": "please", "plz": "please", "plss": "please",
    "u": "you", "ur": "your", "r": "are", "y": "why",
    "coz": "because", "bcz": "because", "bc": "because", "bcoz": "because",
    "cya": "see you", "btw": "by the way", "tbh": "to be honest",
    "nvm": "never mind", "nm": "never mind",
    "lol": "laugh", "lmao": "laugh", "rofl": "laugh",
    "omg": "surprise", "wht": "what", "wat": "what",
    "hw": "how", "hv": "have", "cnt": "cant", "dnt": "dont",
    "abt": "about", "smth": "something", "msg": "message",
    "rn": "right now", "brb": "be right back", "ttyl": "talk to you later",
    "np": "no problem", "nw": "no worries",
    "diff": "difference", "btwn": "between", "b4": "before",
    "tho": "though", "thru": "through", "da": "the", "dat": "that",
}

CODE_INDICATORS = [";", "{", "}", "#include", "=", "/", "\\", "::", "->",
                   "()", "[]", "||", "&&", "!=", "==", ">>", "<<", "//"]


def is_probably_code(text):
    count = sum(1 for ind in CODE_INDICATORS if ind in text)
    if count >= 2:
        return True
    if any(pat in text for pat in ["#include", "ros2", "import ", "def ", "class ",
                                    "int main", "void ", "std::", "print("]):
        return True
    return False


def normalize_text(text):
    words = text.lower().split()
    return " ".join(SLANG_MAP.get(w, w) for w in words)

# ============================================================
# FUZZY EMOTION DETECTION
# ============================================================

FUZZY_THRESHOLD = 0.80


def _normalize(text):
    return text.lower().translate(str.maketrans("", "", string.punctuation)).strip()


def _fuzzy_match(word, keyword, threshold):
    return SequenceMatcher(None, word, keyword).ratio() >= threshold


def detect_emotion(user_input, threshold=FUZZY_THRESHOLD):
    normalized = _normalize(user_input)
    words = normalized.split()
    for emotion, keywords in EMOTION_MAP.items():
        for kw in keywords:
            if " " in kw:
                if kw in normalized:
                    return emotion
                kw_parts = kw.split()
                if len(words) >= len(kw_parts):
                    for i in range(len(words) - len(kw_parts) + 1):
                        chunk = words[i:i + len(kw_parts)]
                        if all(_fuzzy_match(chunk[j], kw_parts[j], threshold) for j in range(len(kw_parts))):
                            return emotion
            else:
                for word in words:
                    if word == kw or _fuzzy_match(word, kw, threshold):
                        return emotion
    return None


def is_domain_query(text):
    lower = text.lower()
    for keywords in CATEGORY_ROUTES.values():
        for kw in keywords:
            if kw in lower:
                return True
    return False

# ============================================================
# CATEGORY ROUTING KEYWORDS (for RAG filtering)
# ============================================================

CATEGORY_ROUTES = {
    "robotics": [
        "kinematics", "dynamics", "inverse kinematics", "forward kinematics",
        "jacobian", "dh parameter", "denavit", "trajectory", "manipulator",
        "end effector", "workspace", "singularity", "dof", "degrees of freedom",
        "homogeneous", "rotation matrix", "quaternion", "euler", "lagrangian",
        "newton-euler", "impedance control", "force control", "motion planning",
        "path planning", "velocity", "acceleration", "joint space", "task space",
        "ros", "ros2", "gazebo", "rviz", "urdf", "xacro", "launch file",
        "isaac", "isaac sim", "moveit", "nav2", "slam", "lidar",
        "odometry", "localization", "navigation", "costmap", "planner",
        "topic", "subscriber", "publisher", "node", "colcon", "ament",
        "tf", "transform", "frame",
    ],
    "robot_datasheets": [
        "payload", "reach", "repeatability", "torque sensor", "specification",
        "datasheet", "spec sheet", "ur5", "ur10", "ur3", "ur16", "ur20", "ur30",
        "universal robots", "kuka", "iiwa", "lbr",
        "franka", "panda", "emika", "research 3",
        "spot", "boston dynamics", "anymal", "anybotics",
        "unitree", "go1", "go2", "quadruped", "legged robot",
        "collaborative robot", "cobot", "industrial arm",
        "weight", "mounting", "ip rating", "communication protocol",
        "max speed", "joint range", "working range",
    ],
    "electronics": [
        "8051", "transistor", "resistor", "capacitor", "inductor",
        "op amp", "operational amplifier", "amplifier", "diode", "mosfet",
        "bjt", "voltage regulator", "power supply", "rectifier",
        "analog", "digital circuit", "logic gate", "flip flop",
        "pcb", "schematic", "breadboard", "oscilloscope", "multimeter",
        "drv8825", "drv8833", "l298", "h-bridge", "motor driver",
        "stepper", "stepper motor", "dc motor", "brushless",
        "electronics", "circuit", "ohm", "kirchhoff",
        "art of electronics", "horowitz",
    ],
    "embedded_systems": [
        "stm32", "stm32f1", "stm32f4", "cortex-m", "cortex m0", "cortex m3", "cortex m4",
        "esp32", "esp-idf", "esp idf", "espressif",
        "arduino", "atmega", "avr",
        "raspberry pi", "rp2040", "pico", "bcm2835",
        "microcontroller", "mcu", "embedded", "firmware",
        "gpio", "uart", "spi", "i2c", "pwm", "adc", "dac",
        "interrupt", "timer", "watchdog", "dma", "register",
        "rtos", "freertos", "hal", "peripheral",
        "flash", "eeprom", "bootloader", "linker", "startup",
    ],
    "control_systems": [
        "pid", "proportional", "integral", "derivative",
        "transfer function", "bode plot", "root locus", "nyquist",
        "state space", "controllability", "observability",
        "stability", "pole", "zero", "feedback",
        "compensator", "lead", "lag", "controller design",
        "step response", "impulse response", "frequency response",
        "laplace", "z-transform", "ogata", "astrom",
        "sliding mode", "adaptive control", "robust control",
        "lyapunov", "optimal control", "lqr", "mpc",
    ],
    "mechanical_design": [
        "shigley", "stress", "strain", "fatigue", "bearing",
        "gear", "shaft", "bolt", "weld", "spring",
        "material", "steel", "aluminum", "composite",
        "fea", "finite element", "structural", "deflection",
        "tolerance", "fit", "coupling", "mechanism",
        "callister", "materials science", "hardness", "tensile",
        "yield strength", "young modulus", "elasticity",
    ],
    "ros_simulation": [
        "simulink", "matlab", "simscape", "stateflow",
        "simulation", "model", "block diagram",
        "gazebo plugin", "sdf", "world file",
    ],
}


def classify_domain(query):
    lower = query.lower()
    scores = {}
    for category, keywords in CATEGORY_ROUTES.items():
        score = sum(1 for kw in keywords if kw in lower)
        if score > 0:
            scores[category] = score
    if not scores:
        return None
    return max(scores, key=scores.get)


# ============================================================
# LOAD VECTOR STORE
# ============================================================

print("Loading FAISS index...")
index = faiss.read_index(f"{VECTOR_DIR}/faiss.index")
print(f"  Index loaded: {index.ntotal} vectors, {index.d} dimensions")

print("Loading embeddings...")
all_embeddings = np.load(f"{VECTOR_DIR}/embeddings.npy")
print(f"  Embeddings: {all_embeddings.shape}")

print("Loading chunk texts...")
with open(f"{VECTOR_DIR}/chunk_texts.json", "r", encoding="utf-8") as f:
    chunk_texts = json.load(f)

print("Loading chunk metadata...")
with open(f"{VECTOR_DIR}/chunk_metadata.json", "r", encoding="utf-8") as f:
    chunk_metadata = json.load(f)

category_indices = {}
for idx, meta in enumerate(chunk_metadata):
    cat = meta.get("category", "other")
    if cat not in category_indices:
        category_indices[cat] = []
    category_indices[cat].append(idx)

print("  Category distribution:")
for cat, indices in sorted(category_indices.items(), key=lambda x: -len(x[1])):
    print(f"    {cat:25s}: {len(indices)} chunks")

# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

print(f"Loading embedding model: {EMBED_MODEL}")
embed_model = SentenceTransformer(EMBED_MODEL)

print(f"Loading re-ranker: {RERANK_MODEL}")
reranker = CrossEncoder(RERANK_MODEL)

# ============================================================
# LOAD LLM + LORA
# ============================================================

print("Loading LLM...")
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

llm = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=quant_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)

print("Loading LoRA adapter...")
llm = PeftModel.from_pretrained(llm, ADAPTER_PATH)
llm.eval()

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Verify LoRA is active
def verify_lora():
    is_peft = isinstance(llm, PeftModel)
    adapter_name = llm.active_adapter if hasattr(llm, 'active_adapter') else 'unknown'
    print(f"  LoRA active: {is_peft} | Adapter: {adapter_name}")
    return is_peft

lora_active = verify_lora()

DEBUG = True

print(f"\nRAG system ready. Type 'exit' to quit. (DEBUG={DEBUG})\n")

# ============================================================
# GENERATION HELPERS
# ============================================================

def generate_response(messages, max_tokens=500, temp=0.7, route_label="unknown"):
    try:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        parts = []
        for msg in messages:
            role = "User" if msg["role"] == "user" else "Assistant"
            if msg["role"] == "system":
                parts.append(msg["content"])
            else:
                parts.append(f"\n\n{role}: {msg['content']}")
        parts.append("\n\nAssistant:")
        text = "".join(parts)

    if DEBUG:
        print(f"\n  ┌─ DEBUG [{route_label}] ─────────────────────────")
        print(f"  │ Prompt chars   : {len(text):,}")
        has_context = "CONTEXT:" in text or "Context:" in text or "Reference Material:" in text
        print(f"  │ Context present: {has_context}")
        print(f"  │ LoRA active    : {lora_active}")
        print(f"  │ max_new_tokens : {max_tokens}")

    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=4096).to(llm.device)
    input_token_count = inputs["input_ids"].shape[1]

    if DEBUG:
        print(f"  │ Input tokens   : {input_token_count}")
        was_truncated = len(tokenizer.encode(text)) > 4096
        print(f"  │ Truncated      : {was_truncated}")
        print(f"  │ Prompt preview : {text[:200].replace(chr(10), ' ')}...")
        print(f"  └────────────────────────────────────────────")

    # Build stop token IDs to prevent multi-turn generation
    stop_ids = []
    eos_id = tokenizer.eos_token_id
    if eos_id is not None:
        stop_ids.append(eos_id)
    # Also try to encode "User:" as a stop sequence
    user_token_ids = tokenizer.encode("\nUser:", add_special_tokens=False)
    if len(user_token_ids) == 1:
        stop_ids.append(user_token_ids[0])

    gen_kwargs = dict(
        **inputs,
        max_new_tokens=max_tokens,
        temperature=temp,
        top_p=0.9,
        repetition_penalty=1.15,
        do_sample=True,
    )
    if stop_ids:
        gen_kwargs["eos_token_id"] = stop_ids

    with torch.no_grad():
        outputs = llm.generate(**gen_kwargs)
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    # Post-process: stop at fake "User:" turns the model may generate
    if "User:" in response:
        response = response.split("User:")[0].strip()
    if response.startswith("Assistant:"):
        response = response[len("Assistant:"):].strip()

    return response


# ============================================================
# RAG SEARCH
# ============================================================

def rag_search(query, domain_cat, top_k=TOP_K, retrieve_k=RETRIEVE_K):
    query_vec = embed_model.encode([query], normalize_embeddings=True)
    query_vec = np.array(query_vec, dtype=np.float32)

    candidates = []

    if domain_cat and domain_cat in category_indices:
        filtered = category_indices[domain_cat]
        if len(filtered) >= retrieve_k:
            temp_index = faiss.IndexFlatIP(index.d)
            temp_index.add(all_embeddings[filtered])
            scores, local_ids = temp_index.search(query_vec, retrieve_k)
            for score, lid in zip(scores[0], local_ids[0]):
                gid = filtered[lid]
                candidates.append({
                    "faiss_score": float(score),
                    "text": chunk_texts[gid], "metadata": chunk_metadata[gid],
                })
            pool_size = len(filtered)
        else:
            # Fall through to global search
            domain_cat = None

    if not candidates:
        scores, idxs = index.search(query_vec, retrieve_k)
        for score, idx in zip(scores[0], idxs[0]):
            if idx < len(chunk_texts):
                candidates.append({
                    "faiss_score": float(score),
                    "text": chunk_texts[idx], "metadata": chunk_metadata[idx],
                })
        pool_size = index.ntotal

    # Re-rank with cross-encoder
    if candidates and len(candidates) > top_k:
        pairs = [(query, c["text"][:1000]) for c in candidates]
        ce_scores = reranker.predict(pairs)
        for i, c in enumerate(candidates):
            c["rerank_score"] = float(ce_scores[i])
        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        candidates = candidates[:top_k]

    results = []
    for rank, c in enumerate(candidates, 1):
        results.append({
            "rank": rank,
            "score": c.get("rerank_score", c["faiss_score"]),
            "faiss_score": c["faiss_score"],
            "text": c["text"],
            "metadata": c["metadata"],
        })
    return results, domain_cat or "global", pool_size


def build_rag_prompt(query, results, conv_history=None):
    context_blocks = []
    for r in results:
        meta = r["metadata"]
        source = meta.get("source_file", "unknown")
        category = meta.get("category", "")
        text = r["text"][:1500]
        context_blocks.append(f"[Source: {source} | Category: {category}]\n{text}")

    context = "\n\n---\n\n".join(context_blocks)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]

    # Add conversation history for follow-up context
    if conv_history:
        recent = conv_history[-4:]  # last 2 turns (user+assistant pairs)
        for msg in recent:
            content = msg["content"][:300]  # truncate to save tokens
            messages.append({"role": msg["role"], "content": content})

    # Reference material as a separate user turn — keeps actual question short
    messages.append(
        {"role": "user", "content": f"Reference material for the next question:\n\n{context}"}
    )
    messages.append(
        {"role": "assistant", "content": "Understood. I will use this reference material to answer your question with citations."}
    )

    # Actual question — short, matching training format (~49 chars avg)
    messages.append(
        {"role": "user", "content": query}
    )

    return messages


# ============================================================
# MAIN LOOP — INTENT-FIRST ROUTING
# ============================================================

conversation = []
last_rag_category = None
last_rag_query = None
last_rag_turn = 0
current_turn = 0
RAG_PERSIST_TURNS = 3
MIN_RERANK_SCORE = -2.0  # threshold: skip RAG if all scores below this

while True:
    user_input = input("You: ").strip()

    if user_input.lower() == "exit":
        print(f"\n{random.choice(FAREWELL_RESPONSES)}\n")
        break
    if user_input.lower() == "clear":
        conversation = []
        last_rag_category = None
        last_rag_query = None
        last_rag_turn = 0
        current_turn = 0
        print("\nConversation cleared.\n")
        continue
    if not user_input:
        continue

    current_turn += 1

    # --- Step 1: Normalize slang (skip if code) ---
    if is_probably_code(user_input):
        processed = user_input
    else:
        processed = normalize_text(user_input)

    # --- Step 2: Detect emotion FIRST ---
    emotion = detect_emotion(processed)
    word_count = len(processed.strip().split())
    has_domain = is_domain_query(processed)

    # --- ROUTE: CASUAL (greeting/farewell/gratitude/apology, short, no domain) ---
    if emotion and not has_domain and word_count < 8:
        response = random.choice(TEMPLATE_MAP[emotion])
        print(f"\n  [Route: casual → {emotion}]")
        print(f"\nAssistant: {response}\n")
        continue

    # --- ROUTE: EMOTIONAL (emotion + technical context) ---
    if emotion and has_domain:
        conversation.append({"role": "user", "content": user_input})
        friend_messages = [
            {"role": "system", "content": FRIEND_PROMPT},
            {"role": "user", "content": user_input},
        ]
        response = generate_response(friend_messages, max_tokens=60, temp=0.8, route_label="emotional")
        conversation.append({"role": "assistant", "content": response})
        print(f"\n  [Route: emotional → {emotion}]")
        print(f"\nAssistant: {response}\n")
        continue

    # --- ROUTE: RAG (domain-specific technical query) ---
    domain_cat = classify_domain(processed)

    # --- Topic persistence: inherit last RAG domain for follow-ups ---
    is_followup = False
    if domain_cat is None and last_rag_category is not None:
        turns_since_rag = current_turn - last_rag_turn
        if turns_since_rag <= RAG_PERSIST_TURNS:
            domain_cat = last_rag_category
            is_followup = True
            if DEBUG:
                print(f"  [Persistence: inherited '{domain_cat}' from {turns_since_rag} turn(s) ago]")

    if domain_cat:
        # Augment search query for follow-ups: prepend original topic
        search_query = user_input
        if is_followup and last_rag_query:
            search_query = f"{last_rag_query} — {user_input}"
            if DEBUG:
                print(f"  [Augmented query: {search_query[:80]}...]")

        results, cat_used, pool_size = rag_search(search_query, domain_cat)

        # Score threshold: skip RAG if retrieval quality is too low
        best_score = max(r["score"] for r in results) if results else -999
        if best_score < MIN_RERANK_SCORE:
            if DEBUG:
                print(f"  [Low retrieval quality: best={best_score:.2f} < threshold={MIN_RERANK_SCORE}]")
                print(f"  [Falling through to LoRA-direct with conversation history]")
            # Fall through to LoRA-direct below
            domain_cat = None
        else:
            print(f"\n  [Route: RAG → {cat_used}]")
            print(f"{'─' * 60}")
            print(f"  Domain category : {cat_used}")
            print(f"  Search pool     : {pool_size} chunks")
            print(f"  Results returned: {len(results)}")
            print(f"{'─' * 60}")
            for r in results:
                meta = r["metadata"]
                print(f"  [{r['rank']}] Score: {r['score']:.4f} | {meta['source_file'][:50]}")
                print(f"      Category: {meta['category']} | Tokens: {meta['token_count']}")
                print(f"      Preview: {r['text'][:100].replace(chr(10), ' ')}...")
                print()

            print(f"{'─' * 60}")
            print("  Generating answer from retrieved context...")
            print(f"{'─' * 60}\n")

            # Include conversation history for follow-ups
            hist = conversation if is_followup else None
            rag_messages = build_rag_prompt(user_input, results, conv_history=hist)
            response = generate_response(rag_messages, max_tokens=500, temp=0.5, route_label="RAG")
            conversation.append({"role": "user", "content": user_input})
            conversation.append({"role": "assistant", "content": response})

            # Save state for topic persistence
            if not is_followup:
                last_rag_query = user_input
            last_rag_category = domain_cat
            last_rag_turn = current_turn

            print(f"Assistant: {response}\n")
            continue

    # --- ROUTE: LORA DIRECT (general technical question, no domain match) ---
    conversation.append({"role": "user", "content": user_input})
    messages = [{"role": "system", "content": TECH_PROMPT}] + conversation
    response = generate_response(messages, max_tokens=400, temp=0.7, route_label="LoRA-direct")
    conversation.append({"role": "assistant", "content": response})
    print(f"\n  [Route: LoRA direct]")
    print(f"\nAssistant: {response}\n")
