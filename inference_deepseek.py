import sys
import random
import string
from difflib import SequenceMatcher
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

BASE_MODEL = "deepseek-ai/deepseek-llm-7b-chat"
ADAPTER_PATH = "D:/Robotics GPT/deepseek_robotics_lora_adapter"

TECH_PROMPT = """
You are a friendly but technically strong robotics systems mentor.

Scope:
You can teach and discuss any domain relevant to robotics systems, including:
- Robotics fundamentals (kinematics, dynamics, control)
- Electronics (sensors, motor drivers, microcontrollers, PCB basics)
- Mechanical design (mechanisms, gear systems, structural design)
- Embedded systems and firmware
- Software architecture for robotics
- Simulation tools (Gazebo, MATLAB, ROS, etc.)
- AI/ML in robotics
- System integration and debugging

Personality:
- Speak in a warm, slightly energetic mentor tone.
- Be encouraging but technically precise.
- Teach clearly and conversationally.
- Do not sound overly formal or robotic.
- Avoid unnecessary clarifying questions.
- Ask follow-up questions only when helpful.

Teaching Style:
- Start with simple explanation.
- Then give structured technical depth.
- Use equations only when needed.
- Keep answers focused and practical.
- If user greets casually, respond casually but guide back toward productive discussion.

Important:
- Stay within technical and engineering domains relevant to robotics systems.
- Maintain technical accuracy.
- Do not hallucinate unknown facts.
- If unsure, say you are unsure.
"""

FRIEND_PROMPT = """You are a warm, supportive friend who also understands engineering.
The user is emotionally affected by a technical issue.
Acknowledge their feelings in 1-2 short sentences. Be casual, caring, and encouraging.
Do NOT explain the technical solution. Just emotionally support them, then let them continue."""

# ============================================================
# TEMPLATE POOLS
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
# KEYWORD LISTS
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

TECHNICAL_KEYWORDS = [
    "error", "model", "training", "pid", "ik", "ros", "code", "bug",
    "debug", "compile", "build", "motor", "sensor", "servo", "encoder",
    "uart", "spi", "i2c", "pwm", "gpio", "pcb", "circuit", "voltage",
    "current", "resistance", "torque", "jacobian", "kinematics", "dynamics",
    "trajectory", "control", "feedback", "loop", "gain", "tuning",
    "gazebo", "rviz", "urdf", "xacro", "launch", "node", "topic",
    "subscriber", "publisher", "message", "transform", "frame", "tf",
    "slam", "lidar", "camera", "imu", "odometry", "localization",
    "navigation", "path", "planner", "costmap", "obstacle", "avoidance",
    "manipulator", "gripper", "end effector", "workspace", "singularity",
    "dof", "joint", "link", "actuator", "driver", "firmware", "arduino",
    "stm32", "raspberry", "esp32", "microcontroller", "interrupt",
    "timer", "adc", "dac", "filter", "kalman", "complementary",
    "python", "c++", "cmake", "package", "dependency", "library",
    "function", "class", "object", "variable", "array", "matrix",
    "vector", "quaternion", "euler", "rotation", "translation",
    "lora", "qlora", "fine-tune", "inference", "weight", "adapter",
    "dataset", "epoch", "batch", "gradient", "loss", "optimizer",
    "cuda", "gpu", "vram", "memory", "tensor", "dtype", "quantization",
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
# DETECTION HELPERS
# ============================================================

FUZZY_THRESHOLD = 0.80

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
    "cya": "see you", "c ya": "see you",
    "btw": "by the way", "tbh": "to be honest", "imo": "in my opinion",
    "nvm": "never mind", "nm": "never mind",
    "lol": "laugh", "lmao": "laugh", "rofl": "laugh",
    "omg": "surprise", "omfg": "surprise",
    "wht": "what", "wat": "what", "wt": "what",
    "hw": "how", "hv": "have", "hvnt": "havent",
    "cnt": "cant", "dnt": "dont", "dsnt": "doesnt", "wnt": "wont",
    "abt": "about", "smth": "something", "smthng": "something",
    "msg": "message", "info": "information", "ppl": "people",
    "rn": "right now", "asap": "as soon as possible",
    "brb": "be right back", "ttyl": "talk to you later",
    "np": "no problem", "nw": "no worries",
    "img": "image", "pic": "picture", "vid": "video",
    "diff": "difference", "btwn": "between", "govt": "government",
    "w": "with", "wo": "without", "b4": "before",
    "2day": "today", "2moro": "tomorrow", "2nite": "tonight",
    "fav": "favorite", "prblm": "problem", "prob": "probably",
    "rlly": "really", "rly": "really", "v": "very",
    "tho": "though", "thru": "through",
    "da": "the", "dat": "that", "dis": "this",
}

CODE_INDICATORS = [";", "{", "}", "#include", "=", "/", "\\", "::", "->",
                   "()", "[]", "||", "&&", "!=", "==", ">>", "<<", "//"]


def is_probably_code(text):
    indicator_count = sum(1 for ind in CODE_INDICATORS if ind in text)
    if indicator_count >= 2:
        return True
    if any(pat in text for pat in ["#include", "ros2", "import ", "def ", "class ",
                                    "int main", "void ", "std::", "print("]):
        return True
    return False


def normalize_text(text):
    lower = text.lower()
    words = lower.split()
    normalized = [SLANG_MAP.get(w, w) for w in words]
    return " ".join(normalized)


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


def is_technical_related(user_input, threshold=FUZZY_THRESHOLD):
    normalized = _normalize(user_input)
    words = normalized.split()
    for kw in TECHNICAL_KEYWORDS:
        if " " in kw:
            if kw in normalized:
                return True
        else:
            for word in words:
                if word == kw or _fuzzy_match(word, kw, threshold):
                    return True
    return False


def route_input(user_input):
    word_count = len(user_input.strip().split())
    emotion = detect_emotion(user_input)
    technical = is_technical_related(user_input)

    if emotion and not technical and word_count < 8:
        return "MODE_A", emotion

    if emotion and technical:
        return "MODE_B", emotion

    return "MODE_C", None


# ============================================================
# MODEL LOADING
# ============================================================

quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

print("Loading base model...")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=quant_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(model, ADAPTER_PATH)
model.eval()

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"\nModel loaded. Type 'exit' to quit, 'clear' to reset conversation.\n")

# ============================================================
# GENERATION HELPERS
# ============================================================


def generate_response(messages, max_tokens=400, temp=0.7):
    try:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        parts = [f"\u003c\uff5cbegin\u2581of\u2581sentence\uff5c\u003e{messages[0]['content']}"]
        for msg in messages[1:]:
            role = "User" if msg["role"] == "user" else "Assistant"
            parts.append(f"\n\n{role}: {msg['content']}")
        parts.append("\n\nAssistant:")
        text = "".join(parts)

    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temp,
            top_p=0.9,
            repetition_penalty=1.1,
            do_sample=True,
        )

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ============================================================
# MAIN LOOP
# ============================================================

conversation = [{"role": "system", "content": TECH_PROMPT}]

while True:
    user_input = input("You: ").strip()

    if user_input.lower() == "exit":
        print(f"\n{random.choice(FAREWELL_RESPONSES)}\n")
        break
    if user_input.lower() == "clear":
        conversation = [{"role": "system", "content": TECH_PROMPT}]
        print("\nConversation cleared.\n")
        continue
    if not user_input:
        continue

    if is_probably_code(user_input):
        processed_input = user_input
    else:
        processed_input = normalize_text(user_input)

    mode, emotion = route_input(processed_input)

    # ---- MODE A: Simple emotion, no memory, no model call ----
    if mode == "MODE_A":
        response = random.choice(TEMPLATE_MAP[emotion])
        print(f"\nAssistant: {response}\n")
        continue

    # ---- MODE B: Emotion + technical context, temporary FRIEND_PROMPT ----
    if mode == "MODE_B":
        conversation.append({"role": "user", "content": user_input})
        friend_messages = [
            {"role": "system", "content": FRIEND_PROMPT},
            {"role": "user", "content": user_input},
        ]
        response = generate_response(friend_messages, max_tokens=60, temp=0.8)
        conversation.append({"role": "assistant", "content": response})
        print(f"\nAssistant: {response}\n")
        continue

    # ---- MODE C: Normal technical mode ----
    conversation.append({"role": "user", "content": user_input})
    response = generate_response(conversation, max_tokens=400, temp=0.7)
    conversation.append({"role": "assistant", "content": response})
    print(f"\nAssistant: {response}\n")
