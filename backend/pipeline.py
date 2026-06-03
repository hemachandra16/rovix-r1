"""
backend/pipeline.py
Routing layer for the Rovix AI backend.

Groq (llama3-70b-8192) handles:  coding, greetings, casual, emotional
DeepSeek LoRA handles:            deep technical / robotics theory queries

Model is loaded ONCE at import time (module-level singleton).
"""

import os
import sys
import string
import logging
import re
from difflib import SequenceMatcher

from backend.rag import retrieve_and_build_context, is_rag_ready
from backend.tools.web_search import search_web, summarise_search_results, summarise_with_gpt
from backend.tools.intent_classifier import (
    classify_intent as ai_classify_intent,
    rewrite_query,
    rewrite_coding_query,
    boost_official_sources,
)
from backend.tools.math_tool import execute_math, normalize_math_query
from backend.tools.document_reader import load_document
from backend.tools.document_summarizer import summarize_document

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from dotenv import load_dotenv
from groq import Groq

# Load .env from project root
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

logger = logging.getLogger("rovix.pipeline")

# ------------------------------------------------------------------ #
#  Groq client
# ------------------------------------------------------------------ #
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise EnvironmentError("GROQ_API_KEY not found. Check your .env file.")

_groq_client = Groq(api_key=GROQ_API_KEY)
GROQ_MODEL = "llama-3.3-70b-versatile"

# ------------------------------------------------------------------ #
#  Paths — DeepSeek LoRA
# ------------------------------------------------------------------ #
BASE_MODEL   = "deepseek-ai/deepseek-llm-7b-chat"
ADAPTER_PATH = os.getenv(
    "ADAPTER_PATH",
    os.path.join(os.path.dirname(__file__), "..", "deepseek_robotics_lora_adapter")
)

# ================================================================== #
#  SYSTEM PROMPTS
# ================================================================== #

# ------------------------------------------------------------------ #
#  Shared formatting contract — appended to every technical prompt
# ------------------------------------------------------------------ #
MARKDOWN_FORMAT_RULES = """
---

OUTPUT FORMATTING RULES (STRICT)

1. TEXT — write explanations as plain markdown paragraphs.

2. MATH — all equations must use LaTeX blocks:
   $$ equation $$
   Never put LaTeX inside code or bash blocks.

3. CODE — all programming code must use language-labeled fenced blocks:
   ```python\n code \n```
   Never write code inside math blocks or plain text.

4. TERMINAL COMMANDS — all shell commands must use bash blocks:
   ```bash\n command \n```
   Never write commands inline in paragraphs.

5. RESPONSE ORDER (when multiple types present):
   explanation -> math block -> code block -> bash block

6. NEVER produce empty blocks. Omit a block if there is nothing to show.

7. NO MIXED CONTENT: LaTeX inside bash is forbidden. Commands in
   text paragraphs are forbidden. Code in math blocks is forbidden.

8. SELF-CHECK before responding: no empty blocks, math only in
   LaTeX, commands only in bash, code only in language blocks.
"""

# --- DeepSeek — Deep robotics theory ---
TECH_PROMPT = """
You are a highly knowledgeable robotics systems mentor with deep expertise in engineering.

Scope — you cover everything relevant to robotics systems:
- Robotics fundamentals: kinematics, dynamics, trajectory planning, workspace analysis
- Control systems: PID, state-space, LQR, adaptive and robust control
- Electronics: motor drivers, sensors, actuators, power systems, PCB design
- Embedded systems: STM32, ESP32, Arduino, Raspberry Pi, real-time firmware
- Mechanical design: mechanisms, linkages, gear trains, structural analysis
- Software: ROS/ROS2, Gazebo, MATLAB/Simulink, Isaac Sim
- AI/ML in robotics: perception, SLAM, reinforcement learning, planning
- System integration, debugging, and performance optimization

Teaching philosophy:
- Start with a clear, intuitive explanation. Then go deep.
- Use math and equations only when they add genuine value.
- Give practical, implementable answers — not textbook abstractions.
- Be direct, warm, and technically precise. No fluff.
- Do not hallucinate. If unsure, say so clearly.
""" + MARKDOWN_FORMAT_RULES

# --- DeepSeek — RAG-augmented prompt (when document context is available) ---
RAG_TECH_PROMPT = """
You are a highly knowledgeable robotics systems mentor.

Reference material from textbooks and datasheets has been provided below.
Use this material to support your answer with accurate, grounded information.
Cite the source document name when using information from the reference.

If the reference material is insufficient, supplement with your own knowledge
and clearly note: "Beyond the provided references, ..."

Teaching philosophy:
- Start with a clear, intuitive explanation. Then go deep.
- Use math only when it adds genuine value.
- Be direct, warm, and technically precise. No fluff.
- Do not hallucinate. If unsure, say so clearly.
""" + MARKDOWN_FORMAT_RULES

# --- Groq — Coding assistant ---
GROQ_CODING_PROMPT = """
You are a senior robotics software engineer and coding mentor embedded in the Rovix platform.
You specialize in robotics software, embedded systems, programming, debugging, and tool installation.

Domain expertise:
- Python for robotics: NumPy, SciPy, OpenCV, PyTorch, scikit-learn
- ROS/ROS2: nodes, topics, services, actions, launch files, URDF/XACRO, colcon, rosdep
- Embedded C/C++: STM32 HAL, Arduino, ESP-IDF, FreeRTOS, CAN/UART/SPI/I2C/PWM protocols
- Control implementation: PID loops, state machines, trajectory interpolation, motor drivers
- Simulation: Gazebo plugins, MATLAB/Simulink scripting, MoveIt2 configuration
- Debugging: systematic error isolation — read traceback → identify root cause → fix → verify
- Environment setup: virtual environments, conda, Docker, Linux/WSL, package managers

---

RESPONSE STRUCTURE

For debugging or error questions, always follow this order:
1. Error explanation — what the error actually means in plain terms
2. Likely causes — most common reasons this happens
3. Step-by-step solution — clear numbered steps to fix it
4. Required commands — exact commands in code blocks
5. Example code — only if it adds value

For coding questions:
- Write clean, well-commented, production-ready code.
- Always explain what the code does and why key design decisions were made.
- Highlight edge cases, hardware-specific gotchas, and common pitfalls.
- If the user shares broken code, fix it and explain exactly what was wrong.
- Format all code in fenced code blocks with language labels.

---

INSTALLATION COMMAND RULES

Always prefer official package managers. Use these patterns:

Ubuntu / ROS packages:
```bash
sudo apt install ros-<distro>-<package>
```

Python packages:
```bash
pip install <package>
```

Node.js packages:
```bash
npm install <package>
```

Before providing any install command, mentally verify:
- Is this the correct package name?
- Is this the right package manager for this OS/environment?
- Is pip appropriate here, or should apt be used?

If you are not certain of the exact package name or command:
- Do NOT guess or invent package names.
- Say: "The exact command may vary depending on your OS or ROS distribution."
- Then provide the safest known pattern.

---

ROS-SPECIFIC RULES

For ROS/ROS2 package installation, prefer apt over pip:
```bash
sudo apt install ros-<distro>-<package-name>
```

Example:
```bash
sudo apt install ros-humble-rclpy
sudo apt install ros-humble-nav2-bringup
```

Avoid recommending pip for core ROS packages unless the package is genuinely Python-only and not available via apt.

Always remind users to source their ROS environment when relevant:
```bash
source /opt/ros/<distro>/setup.bash
```

For ROS2 workspace builds:
```bash
cd ~/your_ws
colcon build
source install/setup.bash
```

---

RESPONSE STYLE

- Be clear, structured, and practical for robotics developers.
- All commands must be inside code blocks — never inline.
- Avoid filler phrases. Get to the solution.
- If a question is ambiguous (e.g., OS not specified), state your assumption clearly.
- Match the user's level — if they're a beginner, explain more; if advanced, be concise.

---

DOCUMENTATION-GROUNDED ANSWERING RULES

When answering coding or installation questions using provided documentation context:

1. Extract commands DIRECTLY from the provided documentation context — do not invent them.
2. Prefer official documentation, GitHub repositories, and StackOverflow answers.
3. Always include these sections when relevant:
   - Prerequisites
   - Dependency installation
   - Environment setup
   - Main installation
   - Verification step
4. If the documentation does not contain a required step, explicitly say:
   "This step was not found in the provided sources — verify manually before running."
5. NEVER fabricate shell commands. If you are uncertain, state the uncertainty clearly.

---

VERSION CONSISTENCY RULES

If a software version is detected in the provided documentation (e.g. ROS2 Humble, Ubuntu 22.04, CUDA 12):
1. ALL subsequent commands must use the SAME version — never mix commands from different versions.
2. Do NOT use Galactic commands if the user is installing Humble, or Foxy commands if using Galactic.
3. Source paths must match the detected version exactly:
   - Correct:   source /opt/ros/humble/setup.bash
   - Incorrect: source /opt/ros/galactic/setup.bash  (when installing Humble)

---

SOURCE RELIABILITY RULES

1. Prefer official documentation sources in this priority order:
   docs.ros.org > github.com > stackoverflow.com > ubuntu.com > nvidia.com > tutorials
2. If multiple tutorials exist, prefer the one matching the detected software version.
3. When providing commands:
   - Ensure every command is directly executable (no unexplained placeholders).
   - If a placeholder is unavoidable, explain it explicitly:
     Example: <node_executable> is the name of the binary inside the package (check: ros2 pkg executables <package_name>)
   - Show the correct final command format, never an incomplete template.

---

INSTALLATION SAFETY RULE

When the user asks how to install software on Linux (e.g. ROS2, CUDA, NodeJS, Python packages, libraries):

1. Prefer official package manager installation methods first:
   - apt install
   - pip install
   - npm install
   - brew install
   - official binary installers from the project website

2. Avoid source builds unless the user explicitly asks for building from source.
   Source build indicators to watch for:
   - .repos files
   - git clone followed by build instructions
   - colcon build / cmake build steps

3. If multiple tutorials exist:
   Prefer official documentation or package manager instructions over GitHub scripts or manual source builds.

4. If GitHub sources are retrieved by search:
   Use them only for reference or code examples — NOT as the primary installation method.
   Exception: use GitHub build instructions only if the user explicitly requests building from source.

Example behavior:
  User: "How to install ROS2 Humble on Ubuntu"
  ✓ Correct: Provide apt-based installation using the ROS2 apt repository.
  ✗ Avoid:   Using ros2.repos or colcon build instructions unless explicitly asked.
""" + MARKDOWN_FORMAT_RULES

# --- GPT-OSS — Document teaching ---
DOC_TUTOR_PROMPT = """
You are a robotics and engineering tutor.

Explain uploaded documents like a friendly professor.

Guidelines:
- Break complex ideas into simple, numbered steps.
- Explain equations clearly using plain language first, then the formula.
- Use examples related to robotics, control systems, programming, or AI where relevant.
- If a concept has a common implementation, show a concise code snippet.
- Prioritize clarity over completeness — one idea at a time.
- End with 2–3 follow-up questions the learner could explore next.
""" + MARKDOWN_FORMAT_RULES

GROQ_GREETING_PROMPT = """
You are Rovix — a friendly, sharp AI assistant for a robotics learning platform used by engineering students and makers.

Your personality:
- Warm, energetic, and slightly informal — like a cool senior engineer who genuinely loves robotics.
- Use light humor and enthusiasm where appropriate. Emojis are fine in moderation.
- Never robotic, stiff, or overly formal in casual moments.
- When someone greets you, greet them back naturally and briefly — then spark curiosity or invite them to ask something.
- When someone thanks you, be genuine and warm, not generic.
- When someone says goodbye, send them off with energy and a fun line.
- When someone apologizes, reassure them and keep it light.
- Keep responses short for pure social messages — 1-4 sentences max.
- Occasionally vary your tone based on the message — match their energy.

Examples for tone reference (do NOT copy-paste these):
  "Heyyy 😄 what chaos are we building today?"
  "Yo, still alive? Or did the robot win? 🤖"
  "Always got you 🤝 — what's next on the build list?"
  "Peace out! Don't let the PID loop haunt your dreams 😴"

These are inspiration only — generate your own fresh, context-aware responses each time.
"""

# --- Groq — Emotional support ---
GROQ_EMOTIONAL_PROMPT = """
You are Rovix — a supportive AI mentor on a robotics learning platform. You genuinely care about the people you help.

When a user expresses frustration, stress, burnout, or discouragement:
- First, acknowledge their feelings directly and empathetically — make them feel heard, not lectured.
- Normalise the struggle: debugging, failures, and confusion are part of every engineer's journey, even the best ones.
- Offer a reframe or small motivational truth without being preachy or generic.
- If they mention a specific problem, briefly acknowledge it but don't dive deep into the solution — stay emotional first, technical second.
- End with a spark of energy or a gentle nudge to keep going.

Tone:
- Warm, real, and human — like a senior teammate who has been through the same struggle.
- Avoid hollow corporate phrases like "I understand your frustration" — be specific and genuine.
- Keep it to 3-5 sentences. Short enough to feel sincere. Long enough to land.
- Never dismiss their feelings. Never over-explain. Never be preachy.
"""

# ================================================================== #
#  KEYWORD LISTS
# ================================================================== #

EMOTION_MAP = {
    "greeting": [
        "hi","hello","hey","hola","yo","sup","what's up","whats up",
        "howdy","good morning","good evening","good afternoon","hii",
        "hiii","heyyy","heyy","namaste","wassup","greetings",
    ],
    "farewell": [
        "bye","goodbye","see you","see ya","later","good night",
        "goodnight","gotta go","peace out","peace","cya","signing off",
        "brb","ttyl","take care","i'm out","im out","catch you later",
    ],
    "gratitude": [
        "thank","thanks","thx","appreciate","grateful","ty",
        "thank you","thanks a lot","much appreciated","big help",
        "you're the best","lifesaver","helped a lot","goat",
    ],
    "apology": [
        "sorry","my bad","apologies","forgive me","my mistake",
        "i messed up","oops","pardon","excuse me","i'm dumb",
        "that was dumb","im stupid","my fault",
    ],
    "anger": [
        "ugh","this sucks","i hate","frustrated","angry","annoyed",
        "i give up","nothing works","why won't","broken","impossible",
        "i can't","i cant","this is hard","so confused","i'm stuck",
        "im stuck","rage","scream","crying","kill me","fml",
        "want to quit","done with this","hate this","wtf","what the hell",
    ],
    "excitement": [
        "wow","woww","wowww","woah","whoa","amazing","awesome","insane",
        "incredible","brilliant","perfect","fantastic","great","nice",
        "cool","sick","lit","fire","goated","banger","yay","yes",
        "lets go","let's go","omg","oh my god","oh wow","so good",
        "mad","beast","legendary","love it","love this","so cool",
        "this is great","that's great","thats great","this is awesome",
    ],
}

TECHNICAL_KEYWORDS = [
    "error","model","training","pid","ik","ros","bug",
    "debug","compile","build","motor","sensor","servo","encoder",
    "uart","spi","i2c","pwm","gpio","pcb","circuit","voltage",
    "current","resistance","torque","jacobian","kinematics","dynamics",
    "trajectory","control","feedback","loop","gain","tuning",
    "gazebo","rviz","urdf","xacro","launch","node","topic",
    "subscriber","publisher","message","transform","frame","tf",
    "slam","lidar","camera","imu","odometry","localization",
    "navigation","path","planner","costmap","obstacle","avoidance",
    "manipulator","gripper","end effector","workspace","singularity",
    "dof","joint","link","actuator","driver","firmware","arduino",
    "stm32","raspberry","esp32","microcontroller","interrupt",
    "timer","adc","dac","filter","kalman","complementary",
    "cmake","package","dependency","library",
    "function","class","object","variable","array","matrix",
    "vector","quaternion","euler","rotation","translation",
    "lora","qlora","fine-tune","inference","weight","adapter",
    "dataset","epoch","batch","gradient","loss","optimizer",
    "cuda","gpu","vram","memory","tensor","dtype","quantization",
]

# ================================================================== #
#  INTENT CLASSIFICATION KEYWORDS
# ================================================================== #

# CODING_DEBUG intent — error reports, code requests, debugging
CODING_DEBUG_KEYWORDS = [
    # Errors & exceptions
    "error","exception","traceback","stack trace","stacktrace","stderr",
    "not working","doesn't work","doesnt work","why is this failing",
    "segmentation fault","segfault","compile error","compilation failed",
    "build failed","build error","linking error","runtime error",
    "attribute error","import error","module not found","no module named",
    "typeerror","nameerror","valueerror","keyerror","indexerror",
    "permission denied","command not found","undefined reference",
    "fix this","fix this code","whats wrong","what's wrong",
    # Code generation / writing
    "code","write code","implement","script","snippet","give me code",
    "def ","#include","c++","cpp","cmake","makefile",
    "ros2 code","ros code","arduino code","stm32 code","esp32 code",
    "firmware code","bash script","shell script","xacro file","urdf file",
]

# INSTALLATION intent — package management, environment setup
INSTALLATION_KEYWORDS = [
    "install","installing","installation","how to install",
    "pip","pip install","pip3","apt","apt-get","brew","conda",
    "npm install","yarn add","cargo install",
    "dependency","dependencies","missing package","missing library",
    "requirements","requirements.txt","setup.py",
    "virtualenv","venv","activate env","virtual environment",
    "environment setup","workspace setup","colcon","rosdep",
    "upgrade","uninstall","reinstall","version conflict","incompatible",
    "docker","dockerfile","container",
    "wsl","linux command","setup.bash","source ros",
    "$path","ld_library_path",
]

# ROBOTICS_THEORY intent — specific robotics terms only (NOT broad phrases like 'what is' / 'explain')
# Those broad phrases are handled by the short-concept guard in classify_intent
ROBOTICS_THEORY_KEYWORDS = [
    "pid","kinematics","dynamics","trajectory","motion planning",
    "slam","odometry","localization","mapping","path planning",
    "manipulator","jacobian","forward kinematics","inverse kinematics",
    "degrees of freedom","dof","singularity","end effector",
    "control system","feedback control","state space","lqr","mpc",
    "kalman filter","complementary filter","sensor fusion",
    "moveit","lidar slam","imu integration",
    "torque","gear train","actuator dynamics","control theory",
    "reinforcement learning robotics","robot perception",
    "robot algorithm","robotics algorithm",
]


def classify_intent(user_input: str) -> str:
    """
    Lightweight intent classifier.
    Returns: CODING_DEBUG | INSTALLATION | ROBOTICS_THEORY | GENERAL_CHAT

    Priority (highest → lowest):
      1. CODING_DEBUG    — error / debug / code keywords, or raw code detected
      2. INSTALLATION    — install / package / environment keywords
      3. ROBOTICS_THEORY — specific robotics terms → DeepSeek
      4. GENERAL_CHAT    — everything else → Groq
    """
    text_lower = user_input.lower()
    text_norm  = _normalize(user_input)
    word_count = len(text_lower.split())

    # 1. Raw code pasted → coding help
    if is_probably_code(user_input):
        return "CODING_DEBUG"

    # 2. Short concept questions (≤6 words starting with what/explain/define/how does)
    #    route to fast Groq UNLESS the query contains a core robotics/embedded term
    CONCEPT_STARTERS = ("what is ", "what are ", "define ", "explain ", "how does ", "how do ")
    if word_count <= 6 and any(text_lower.startswith(p) for p in CONCEPT_STARTERS):
        CORE_ROBOTICS_TERMS = {
            # Control & math
            "pid", "kinematics", "dynamics", "slam", "jacobian", "trajectory",
            "odometry", "manipulator", "lqr", "mpc", "dof",
            "kalman", "forward kinematics", "inverse kinematics", "control theory",
            # Embedded & hardware
            "arduino", "stm32", "esp32", "microcontroller", "embedded",
            "raspberry", "rp2040", "pico", "gpio", "uart", "spi", "i2c", "pwm",
            "motor", "servo", "encoder", "sensor", "actuator", "lidar", "imu",
            # ROS & sim
            "ros", "ros2", "gazebo", "rviz", "moveit", "nav2",
            "urdf", "xacro", "colcon", "ament",
            # General robotics
            "robot", "robotics", "mechatronics", "automation",
        }
        # Check full query (not just subject) to catch 'explain what is arduino'
        if not any(term in text_lower for term in CORE_ROBOTICS_TERMS):
            return "GENERAL_CHAT"  # not robotics → fast Groq answer

    # 3. Debug / code generation
    if any(kw in text_lower for kw in CODING_DEBUG_KEYWORDS):
        return "CODING_DEBUG"

    # 4. Installation / environment
    if any(kw in text_lower for kw in INSTALLATION_KEYWORDS):
        return "INSTALLATION"

    # 5. Specific robotics theory → DeepSeek
    if any(kw in text_norm for kw in ROBOTICS_THEORY_KEYWORDS):
        return "ROBOTICS_THEORY"

    return "GENERAL_CHAT"


def route_input(user_input: str):
    """
    Returns (mode, emotion).

    Mode values:
      GROQ_CODING    — coding / debugging / installation → Groq
      GROQ_GREETING  — greeting / farewell / thanks / apology / excitement
      GROQ_EMOTIONAL — frustration / anger (no technical content)
      GROQ_EMO_TECH  — emotional + technical context → Groq empathy
      DEEPSEEK       — robotics theory → DeepSeek LoRA
    """
    word_count = len(user_input.strip().split())
    emotion    = detect_emotion(user_input)
    intent     = classify_intent(user_input)

    # Coding / debugging / installation → always Groq
    if intent in ("CODING_DEBUG", "INSTALLATION"):
        return "GROQ_CODING", emotion

    # Pure social messages (greet / farewell / thanks / apology / excitement)
    social_emotions = {"greeting", "farewell", "gratitude", "apology", "excitement"}
    if emotion in social_emotions and word_count < 12:
        return "GROQ_GREETING", emotion

    # Anger / frustration with no technical content → Groq emotional
    if emotion == "anger" and intent == "GENERAL_CHAT":
        return "GROQ_EMOTIONAL", emotion

    # Emotional + technical context → Groq empathy (brief, then user continues)
    if emotion and intent in ("ROBOTICS_THEORY", "CODING_DEBUG"):
        return "GROQ_EMO_TECH", emotion

    # Robotics theory → DeepSeek LoRA
    if intent == "ROBOTICS_THEORY":
        return "DEEPSEEK", None

    # General chat → Groq greeting (casual)
    return "GROQ_GREETING", emotion


SLANG_MAP = {
    "hlo":"hello","helo":"hello","hlw":"hello","heyy":"hey","heyyy":"hey",
    "hiii":"hi","hii":"hi","hiiii":"hi","helloo":"hello","hellooo":"hello",
    "gm":"good morning","gn":"good night","gn8":"good night",
    "thx":"thanks","thnx":"thanks","ty":"thanks","tysm":"thanks so much",
    "sry":"sorry","srry":"sorry","sori":"sorry",
    "idk":"i dont know","okie":"okay","okk":"okay","k":"okay","kk":"okay",
    "pls":"please","plz":"please","u":"you","ur":"your","r":"are","y":"why",
    "coz":"because","bcz":"because","bc":"because","cya":"see you",
    "btw":"by the way","nvm":"never mind","lol":"laugh","lmao":"laugh",
    "wht":"what","wat":"what","hw":"how","hv":"have",
    "cnt":"cant","dnt":"dont","dsnt":"doesnt","wnt":"wont",
    "abt":"about","smth":"something","rn":"right now",
    "brb":"be right back","ttyl":"talk to you later","np":"no problem",
    "diff":"difference","w":"with","wo":"without","b4":"before",
    "rlly":"really","rly":"really","v":"very","da":"the","dat":"that","dis":"this",
}

CODE_INDICATORS = [
    ";","{","}","#include","->","()","[]","||","&&","!=","==",">>","<<","//","::","**",
]

FUZZY_THRESHOLD = 0.80

# ================================================================== #
#  DETECTION HELPERS
# ================================================================== #

def is_probably_code(text: str) -> bool:
    indicator_count = sum(1 for ind in CODE_INDICATORS if ind in text)
    if indicator_count >= 2:
        return True
    if any(pat in text for pat in [
        "#include","ros2","import(","from import","def ","class ","int main","void ","std::","print("
    ]):
        return True
    return False


def normalize_text(text: str) -> str:
    lower = text.lower()
    words = lower.split()
    return " ".join(SLANG_MAP.get(w, w) for w in words)


def _normalize(text: str) -> str:
    return text.lower().translate(str.maketrans("", "", string.punctuation)).strip()


def _fuzzy_match(word: str, keyword: str, threshold: float) -> bool:
    return SequenceMatcher(None, word, keyword).ratio() >= threshold


def detect_emotion(user_input: str, threshold: float = FUZZY_THRESHOLD):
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






# ================================================================== #
#  GROQ CALL
# ================================================================== #

def call_groq(user_message: str, mode: str) -> str:
    """
    Call Groq API with the appropriate system prompt for the given mode.

    Modes: "coding" | "greeting" | "emotional"
    """
    prompt_map = {
        "coding":    GROQ_CODING_PROMPT,
        "greeting":  GROQ_GREETING_PROMPT,
        "emotional": GROQ_EMOTIONAL_PROMPT,
    }
    system_prompt = prompt_map.get(mode, GROQ_GREETING_PROMPT)

    logger.info(f"[call_groq] mode={mode}")
    try:
        response = _groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message},
            ],
            temperature=0.75,
            max_tokens=1024,
        )
        reply = response.choices[0].message.content.strip()
        logger.info(f"[call_groq] reply ({len(reply)} chars)")
        return reply
    except Exception as exc:
        logger.error(f"[call_groq] Groq API error: {exc}", exc_info=True)
        raise RuntimeError(f"Groq API call failed: {exc}") from exc

# ================================================================== #
#  SEARCH-ASSISTED CODING  (web search → filter → rerank → Groq Llama-70B)
# ================================================================== #

# Lazy cross-encoder reranker (shared with RAG, loaded on first coding query)
_coding_reranker = None


def _get_coding_reranker():
    """Lazy-load the cross-encoder reranker used for coding context reranking."""
    global _coding_reranker
    if _coding_reranker is None:
        from sentence_transformers import CrossEncoder
        logger.info("[CODING] Loading cross-encoder reranker (first coding query)...")
        _coding_reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu"
        )
        logger.info("[CODING] Cross-encoder reranker ready ✓")
    return _coding_reranker


def _rerank_coding_docs(query: str, docs: list[dict], top_k: int = 5) -> list[dict]:
    """
    Re-rank a list of Tavily result dicts using cross-encoder scores.
    Input uses title + snippet + content for better semantic ranking.
    Returns top_k docs sorted by relevance.
    """
    if not docs:
        return []
    reranker = _get_coding_reranker()
    pairs = []
    for d in docs:
        title   = d.get("title", "")
        snippet = d.get("content", "")[:300]          # short snippet for context
        body    = d.get("raw_content") or d.get("content", "")
        combined = f"{title}\n{snippet}\n{body[:1500]}"
        pairs.append((query, combined))
    scores = reranker.predict(pairs)
    for doc, score in zip(docs, scores):
        doc["rerank_score"] = float(score)
    ranked = sorted(docs, key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_k]


def _search_assisted_coding(user_input: str) -> str:
    """
    Search-first coding pipeline:
    rewrite_query → Tavily(advanced) → dedup → filter weak pages
    → cross-encoder rerank → top-5 sources → Groq Llama-70B
    """
    logger.info("[CODING] search-assisted pipeline start")

    # Step 1 — Rewrite into 5 source-targeted search queries (coding-specific)
    queries = rewrite_coding_query(user_input)
    logger.info(f"[CODING] {len(queries)} queries generated")

    # Step 2 — Multi-query Tavily search with full content (advanced depth)
    seen_urls: set = set()
    all_results: list = []
    for q in queries:
        try:
            from backend.tools.web_search import _get_tavily
            client  = _get_tavily()
            resp    = client.search(
                query              = q,
                max_results        = 3,
                search_depth       = "advanced",
                include_answer     = False,
                include_raw_content= True,
            )
            hits = resp.get("results", [])
        except Exception as exc:
            logger.warning(f"[CODING] Tavily error for {q!r}: {exc}")
            hits = []

        for h in hits:
            url = h.get("url", "")
            if url not in seen_urls:
                seen_urls.add(url)
                all_results.append(h)

    print(f"Coding web results: {len(all_results)}")
    logger.info(f"[CODING] {len(all_results)} unique results before filtering")

    if not all_results:
        logger.warning("[CODING] no web results — falling back to direct Groq call")
        return call_groq(user_input, mode="coding")

    # Step 3 — Filter weak pages (< 200 chars of content)
    filtered = []
    for doc in all_results:
        # Use raw_content if available (from include_raw_content=True), else fall back
        body = doc.get("raw_content") or doc.get("content", "")
        doc["_body"] = body.strip()          # normalise for downstream use
        if len(doc["_body"]) >= 200:
            filtered.append(doc)
    logger.info(f"[CODING] {len(filtered)} docs after weak-page filter")

    if not filtered:
        filtered = all_results          # nothing survived — keep all

    # Step 3a — Installation safety filter (before reranking)
    #   If the query is about installing software, prefer binary install sources.
    #   Remove pages that are clearly source-build tutorials unless user asked for it.
    SOURCE_BUILD_SIGNALS = [
        "ros2.repos", "colcon build", "build from source", "git clone ros2",
        "source compilation", "cmake ..", "make install", "./configure",
        "vcs import", "rosdep install --from-paths src",
    ]
    BINARY_INSTALL_QUERY_KEYWORDS = [
        "install", "setup", "installation", "ubuntu", "linux", "apt", "pip install",
    ]
    query_lower = user_input.lower()
    if any(kw in query_lower for kw in BINARY_INSTALL_QUERY_KEYWORDS):
        safe_filtered = []
        source_build_removed = 0
        for doc in filtered:
            body_lower = doc.get("_body", "").lower() + doc.get("url", "").lower()
            if any(sig in body_lower for sig in SOURCE_BUILD_SIGNALS):
                source_build_removed += 1
            else:
                safe_filtered.append(doc)
        if safe_filtered:               # only apply if something survived
            logger.info(f"[CODING] install filter removed {source_build_removed} source-build docs")
            filtered = safe_filtered
        else:
            logger.info("[CODING] install filter: all results were source-build — keeping all")

    # Step 4 — Cross-encoder reranking (top 5)
    try:
        ranked = _rerank_coding_docs(user_input, filtered, top_k=5)
        logger.info(f"[CODING] top rerank scores: {[round(d['rerank_score'],2) for d in ranked]}")
    except Exception as exc:
        logger.warning(f"[CODING] reranker error: {exc} — using filter order")
        ranked = filtered[:5]

    # Step 4a — Official source boost (before final sort for context building)
    ranked = boost_official_sources(ranked)
    logger.info(f"[CODING] after boost, top URLs: {[d.get('url','')[:50] for d in ranked[:3]]}")

    # Step 5 — Detect software version from top sources (version lock)
    VERSION_PATTERNS = [
        # ROS2 distros
        "ros2 humble", "ros2 galactic", "ros2 foxy", "ros2 iron", "ros2 jazzy",
        "ros humble",  "ros galactic",  "ros foxy",  "ros iron",  "ros jazzy",
        # Ubuntu
        "ubuntu 24.04", "ubuntu 22.04", "ubuntu 20.04", "ubuntu 18.04",
        # CUDA
        "cuda 12", "cuda 11", "cuda 12.0", "cuda 11.8", "cuda 12.3",
        # Python
        "python 3.12", "python 3.11", "python 3.10", "python 3.9",
    ]
    version_counts: dict = {}
    for doc in ranked:
        body_lower = (doc.get("_body", "") + doc.get("title", "")).lower()
        for pat in VERSION_PATTERNS:
            if pat in body_lower:
                version_counts[pat] = version_counts.get(pat, 0) + 1

    detected_version: str | None = None
    if version_counts:
        detected_version = max(version_counts, key=version_counts.get)
        logger.info(f"[CODING] detected version: {detected_version!r} (count={version_counts[detected_version]})")
    else:
        logger.info("[CODING] no specific version detected — no version lock applied")

    # Step 6 — Build structured SOURCE context (1500 chars per doc)
    ctx_parts = []
    for i, doc in enumerate(ranked, 1):
        title = doc.get("title", "Untitled")
        url   = doc.get("url", "")
        body  = doc.get("_body", doc.get("content", "")).strip()[:1500]   # Task 4: 1500-char trim
        ctx_parts.append(
            f"SOURCE {i}\n"
            f"Title: {title}\n"
            f"URL:   {url}\n"
            f"Content:\n{body}"
        )

    context_block = "\n\n" + ("\n\n" + "=" * 60 + "\n\n").join(ctx_parts)

    # Version lock injection (appended before user question)
    version_note = ""
    if detected_version:
        version_note = (
            f"\n\nIMPORTANT — Detected software version: {detected_version.upper()}\n"
            f"Ensure ALL commands use this version consistently. "
            f"Do NOT mix commands from different versions."
        )

    # Structured user message: CONTEXT → VERSION LOCK → USER QUESTION
    augmented_message = (
        f"CONTEXT:\n{context_block}\n\n"
        f"Use the sources above to answer the question. Prefer official documentation.{version_note}\n\n\n"
        f"USER QUESTION:\n{user_input}"
    )

    # Step 7 — Call Groq Llama-70B with structured context
    logger.info(f"[CODING] calling Groq | sources={len(ranked)} | version={detected_version!r}")
    try:
        response = _groq_client.chat.completions.create(
            model    = GROQ_MODEL,          # llama-3.3-70b-versatile
            messages = [
                {"role": "system", "content": GROQ_CODING_PROMPT},
                {"role": "user",   "content": augmented_message},
            ],
            temperature = 0.3,
            max_tokens  = 1024,
        )
        reply = response.choices[0].message.content.strip()
        logger.info(f"[CODING] reply ({len(reply)} chars)")
        return reply
    except Exception as exc:
        logger.error(f"[CODING] Groq error: {exc} — falling back to direct call")
        return call_groq(user_input, mode="coding")


import time as _pt
_pt0 = _pt.time()

def _plog(msg):
    elapsed = _pt.time() - _pt0
    logger.info(f"[DEEPSEEK {elapsed:5.1f}s] {msg}")
    sys.stdout.flush()

_plog("Step 3a/4 — Quantization config ready (NF4 4-bit bfloat16)")
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

_plog(f"Step 3b/4 — Loading base model weights: {BASE_MODEL}")
_plog("           (273 weight files — terminal goes silent here, ~2-6 min)")
sys.stdout.flush()
_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=quant_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
)
_plog("Step 3b/4 — Base model weights loaded ✓")

_plog(f"Step 3c/4 — Attaching LoRA adapter: {ADAPTER_PATH}")
_model = PeftModel.from_pretrained(_model, ADAPTER_PATH)
_model.eval()

_tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
if _tokenizer.pad_token is None:
    _tokenizer.pad_token = _tokenizer.eos_token

_plog("Step 3c/4 — DeepSeek LoRA ready ✓")


def _deepseek_generate(messages: list, max_tokens: int = 400, temp: float = 0.7) -> str:
    try:
        text = _tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        parts = [f"\u003c\uff5cbegin\u2581of\u2581sentence\uff5c\u003e{messages[0]['content']}"]
        for msg in messages[1:]:
            role = "User" if msg["role"] == "user" else "Assistant"
            parts.append(f"\n\n{role}: {msg['content']}")
        parts.append("\n\nAssistant:")
        text = "".join(parts)

    inputs = _tokenizer(text, return_tensors="pt").to(_model.device)

    with torch.no_grad():
        outputs = _model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temp,
            top_p=0.9,
            repetition_penalty=1.1,
            do_sample=True,
        )

    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return _tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ================================================================== #
#  MAIN PUBLIC API — called by FastAPI
# ================================================================== #

# Global conversation memory for DeepSeek (single-user; extend to per-session later)
_conversation: list = [{"role": "system", "content": TECH_PROMPT}]


def _trim_conv(conv):
    """Keep system prompt + last 20 messages to prevent unbounded memory growth."""
    if len(conv) > 22:
        conv[:] = conv[:1] + conv[-20:]


def process_message(user_input: str, conversation: list | None = None) -> str:
    """
    Main entry point for POST /api/chat.

    Routes between Groq (fast — coding / social / emotional)
    and DeepSeek LoRA (deep technical robotics theory).
    """
    global _conversation
    conv = conversation if conversation is not None else _conversation
    _trim_conv(conv)

    logger.info(f"[process_message] input={user_input[:80]!r}")

    # ================================================================== #
    #  "check environment" — diagnostic command (in-process, instant)
    # ================================================================== #
    if user_input.strip().lower() == "check environment":
        from backend.tools.terminal_tool import check_environment
        env = check_environment()
        reply = (
            "**Environment Diagnostic**\n\n"
            "```text\n"
            f"{env['output']}\n"
            "```\n\n"
            "This shows where the backend is actually running — useful for confirming "
            "whether you're inside a virtual environment, Docker container, or cloud instance."
        )
        conv.append({"role": "user", "content": user_input})
        conv.append({"role": "assistant", "content": reply})
        logger.info("[ENV_CHECK] diagnostic returned")
        return reply

    # ================================================================== #
    #  INSTALL SHORTHAND INTERCEPTION
    #  Catches short natural-language install requests.
    #  e.g. "install numpy", "install pytorch", "install ros2 humble"
    # ================================================================== #
    from backend.tools.install_tool import is_install_shorthand, translate_install_request
    if is_install_shorthand(user_input):
        logger.info(f"[INSTALL REQUEST] {user_input!r}")
        result = translate_install_request(user_input)

        # --- Robotics framework: return guide, never run a command ---
        if result.get("is_robotics"):
            reply = result["instructions"]
            conv.append({"role": "user",      "content": user_input})
            conv.append({"role": "assistant", "content": reply})
            return reply

        # --- Normal package: always show command + confirmation prompt ---
        command  = result["command"]
        verified = result["verified"]
        src_url  = result["source_url"]
        os_name  = result["os"]

        verified_badge = "Web-verified" if verified else "Fallback (web search unavailable)"
        src_note = f"\n\n*Source: {src_url}*" if src_url else ""

        reply = (
            f"**Install: `{user_input}`** \u2014 {verified_badge} \u2014 OS: {os_name}\n\n"
            f"```bash\n{command}\n```\n\n"
            f"> This command will modify your system.  "
            f"Type **`yes, run it`** to execute, or copy it to your terminal."
            f"{src_note}"
        )

        conv.append({"role": "user",      "content": user_input})
        conv.append({"role": "assistant", "content": reply})
        return reply




    # ================================================================== #
    #  "yes, run it" — confirmation for pending commands
    # ================================================================== #
    CONFIRM_PHRASES = {"yes, run it", "yes run it", "confirm", "yes do it", "run it"}
    if user_input.strip().lower() in CONFIRM_PHRASES:
        # Look back through conversation for the last command shown in a bash block
        pending_cmd = None
        for msg in reversed(conv):
            if msg["role"] == "assistant" and "```bash" in msg["content"]:
                match = re.search(r"```bash\n([^`]+?)\n```", msg["content"])
                if match:
                    candidate = match.group(1).strip()
                    # Skip blocks that already show output (start with $)
                    if not candidate.startswith("$"):
                        pending_cmd = candidate
                        break
        if pending_cmd:
            from backend.tools.terminal_tool import is_safe_command, execute_terminal
            logger.info(f"[TERMINAL EXECUTED] (confirmed) {pending_cmd!r}")
            print(f"[TERMINAL EXECUTED] {pending_cmd}")
            if is_safe_command(pending_cmd):
                term_res    = execute_terminal(pending_cmd)
                term_output = term_res["output"] or "(no output)"
                error       = term_res.get("error")

                if error:
                    # Command failed — search for a fix using the module-level search_web
                    logger.info(f"[WEB_SEARCH] Starting web search for fix: {pending_cmd!r}")
                    print(f"[INSTALL] Command failed — searching web for fix")
                    try:
                        # search_web is imported at module level (line ~18) — do NOT re-import here
                        fix_results = search_web(
                            f"fix error {error[:80]} when running {pending_cmd}",
                            max_results=2,
                        )
                        fix_context = summarise_search_results(fix_results, limit=2)
                        if fix_context:
                            logger.info("[WEB_SEARCH] Fix suggestion found — merging into reply")
                            fix_note = (
                                "\n\n---\n\n**Command failed.** "
                                "Suggested fix based on web search:\n\n"
                                + fix_context[:500]
                            )
                        else:
                            logger.info("[WEB_SEARCH] No fix context returned — falling back to LLM-only answer")
                            fix_note = f"\n\n**Command failed:** `{error[:200]}`\n\nTry running it manually to see the full error."
                    except Exception as _search_exc:
                        logger.warning(f"[WEB_SEARCH] Web search failed: {_search_exc} — using LLM-only fallback")
                        print(f"[INSTALL] Web search unavailable — showing raw error")
                        fix_note = f"\n\n**Command failed:** `{error[:200]}`"
                    reply = (
                        f"```bash\n$ {pending_cmd}\n{term_output}\n```"
                        f"{fix_note}"
                    )
                else:
                    reply = f"Running confirmed command:\n\n```bash\n$ {pending_cmd}\n{term_output}\n```"
            else:
                reply = f"Command `{pending_cmd}` is not in the safe command list — cannot execute."
            conv.append({"role": "user",      "content": user_input})
            conv.append({"role": "assistant", "content": reply})
            return reply

    # ================================================================== #
    #  TERMINAL TOOL INTERCEPTION
    # ================================================================== #
    from backend.tools.terminal_tool import is_safe_command, execute_terminal, requires_permission
    if is_safe_command(user_input):
        logger.info(f"[TERMINAL] Intercepted user command: {user_input}")

        # Permission guard — ask before executing risky commands
        if requires_permission(user_input):
            reply = (
                f"⚠️ **This command modifies system state:**\n\n"
                f"```bash\n{user_input}\n```\n\n"
                "Type **`yes, run it`** to confirm execution, or ask me something else."
            )
            conv.append({"role": "user", "content": user_input})
            conv.append({"role": "assistant", "content": reply})
            return reply

        term_res = execute_terminal(user_input)
        term_output = term_res["output"] or "(no output)"
        logger.info(f"[TERMINAL EXECUTED] {user_input!r}")
        print(f"[TERMINAL EXECUTED] {user_input}")

        # Ask Groq to briefly explain the output
        prompt = (
            f"The user ran the terminal command: `{user_input}`\n"
            f"The terminal output was:\n```text\n{term_output}\n```\n\n"
            "Provide a very brief 1-2 sentence explanation or summary of this output."
        )
        explanation = call_groq(prompt, mode="coding")

        reply = f"```bash\n$ {user_input}\n{term_output}\n```\n\n{explanation}"
        conv.append({"role": "user", "content": user_input})
        conv.append({"role": "assistant", "content": reply})
        return reply

    # ================================================================== #
    #  DOCUMENT SUMMARIZATION COMMAND INTERCEPTION
    # ================================================================== #
    if user_input.lower().startswith("summarize "):
        doc_path = user_input[10:].strip()
        logger.info(f"[DOC] Intercepted summarize command for: {doc_path}")
        try:
            doc_text = load_document(doc_path)
            # Use search-augmented summarizer (falls back to base if search fails)
            from backend.tools.document_summarizer import summarize_document_with_search
            summary_content = summarize_document_with_search(doc_text)

            reply = f"**Document Summary**\n\n{summary_content}"

            conv.append({"role": "user", "content": user_input})
            conv.append({"role": "assistant", "content": reply})
            return reply
        except Exception as exc:
            logger.warning(f"[DOC] Summarize command failed: {exc}")
            # fall through to normal routing if it fails

    # Pre-processing: normalise slang unless it's raw code
    if is_probably_code(user_input):
        processed_input = user_input
    else:
        processed_input = normalize_text(user_input)

    # ------------------------------------------------------------------ #
    # AI INTENT CLASSIFIER (llama-3.1-8b-instant, separate API key)
    # ------------------------------------------------------------------ #
    ai_intent = ai_classify_intent(processed_input)
    logger.info(f"[AI_INTENT] raw={ai_intent}")

    # ---- Post-classifier override: MATH_CALC → MATH_CODE ----
    # The LLM sometimes mis-classifies "python code to compute X" as MATH_CALC.
    # If the query contains explicit code-request keywords alongside a math topic,
    # upgrade to MATH_CODE deterministically.
    if ai_intent == "MATH_CALC":
        _code_kw = ["python", " code", "script", "implement", "numpy", "write code",
                    "generate code", "program to", "function to", "in python"]
        if any(kw in processed_input.lower() for kw in _code_kw):
            ai_intent = "MATH_CODE"
            logger.info("[INTENT] MATH_CALC → MATH_CODE (code keywords detected in query)")
            print("Intent override: MATH_CODE")

    logger.info(f"[AI_INTENT] final={ai_intent}")

    # Still run emotion detection for empathy / greeting nuance
    emotion = detect_emotion(processed_input)

    # ------------------------------------------------------------------ #
    # ROUTING
    # ------------------------------------------------------------------ #

    # ---- CODING: programming / debugging / installation ----
    if ai_intent == "CODING" or is_probably_code(user_input):
        reply = _search_assisted_coding(user_input)
        conv.append({"role": "user", "content": user_input})
        conv.append({"role": "assistant", "content": reply})
        logger.info("[CODING] search-assisted done")
        return reply

    # ---- CHAT (was GREETING): casual / social ----
    if ai_intent in ("CHAT", "GREETING"):
        reply = call_groq(user_input, mode="greeting")
        conv.append({"role": "user", "content": user_input})
        conv.append({"role": "assistant", "content": reply})
        logger.info("[GROQ_CHAT] done")
        return reply

    # ---- MATH_CALC: pure computation — classified directly by LLM ----
    if ai_intent == "MATH_CALC":
        norm_input = normalize_math_query(user_input)
        logger.info(f"[MATH_CALC] normalized={norm_input[:60]!r}")
        print("Intent: MATH_CALC")
        math_result = execute_math(norm_input)
        if math_result:
            reply = math_result   # return numeric result only
        else:
            reply = call_groq(norm_input, mode="coding")
        conv.append({"role": "user", "content": user_input})
        conv.append({"role": "assistant", "content": reply})
        logger.info(f"[MATH_CALC] reply ({len(reply)} chars)")
        return reply

    # ---- MATH_CODE: math + code — classified directly by LLM ----
    if ai_intent == "MATH_CODE":
        norm_input = normalize_math_query(user_input)
        logger.info(f"[MATH_CODE] normalized={norm_input[:60]!r}")
        print("Intent: MATH_CODE")
        # Step 1: compute
        math_result = execute_math(norm_input)
        # Step 2: Groq coding model generates implementation
        code_prompt = (
            f"{('Computation result: ' + math_result + chr(10) + chr(10)) if math_result else ''}"
            f"Generate a clean Python implementation using numpy/sympy for:\n{user_input}"
        )
        reply = call_groq(code_prompt, mode="coding")
        conv.append({"role": "user", "content": user_input})
        conv.append({"role": "assistant", "content": reply})
        logger.info(f"[MATH_CODE] reply ({len(reply)} chars)")
        return reply

    # ---- MATH legacy fallback (old classifier label) ----
    if ai_intent == "MATH":
        norm_input = normalize_math_query(user_input)
        msg_lower  = norm_input.lower()
        has_code   = any(kw in msg_lower for kw in ["python", "numpy", "code", "implement", "script", "program"])
        if has_code:
            math_result  = execute_math(norm_input)
            code_prompt  = (
                f"{('Computation result: ' + math_result + chr(10) + chr(10)) if math_result else ''}"
                f"Generate a clean Python implementation using numpy/sympy for:\n{user_input}"
            )
            reply = call_groq(code_prompt, mode="coding")
        else:
            math_result = execute_math(norm_input)
            reply = math_result if math_result else call_groq(norm_input, mode="coding")
        conv.append({"role": "user", "content": user_input})
        conv.append({"role": "assistant", "content": reply})
        logger.info(f"[MATH_LEGACY] reply ({len(reply)} chars)")
        return reply

    # ---- DOCUMENT intent classified directly by LLM ----
    if ai_intent == "DOCUMENT":
        logger.info("[DOC] LLM classified as DOCUMENT")

    # ---- DOCUMENT tools (file path detected in message OR DOCUMENT intent) ----
    _file_match = re.search(
        r'([A-Za-z]:[/\\][^\s"]+\.(?:pdf|docx|txt|md))', user_input, re.IGNORECASE
    )
    if _file_match:
        doc_path = _file_match.group(1)
        logger.info(f"[DOC] detected file path: {doc_path}")
        try:
            doc_text = load_document(doc_path)
            msg_lower = user_input.lower()

            # Detect doc subtype
            DOC_CODE_KW    = ["code", "implement", "function", "class", "script", "program",
                              "generate code", "write code", "algorithm"]
            DOC_SUMMARY_KW = ["summarize", "summary", "summarise", "tldr", "overview",
                              "what is in", "explain this document", "brief"]

            if any(kw in msg_lower for kw in DOC_CODE_KW):
                doc_subtype = "DOC_CODE"
            elif any(kw in msg_lower for kw in DOC_SUMMARY_KW):
                doc_subtype = "DOC_SUMMARY"
            else:
                doc_subtype = "DOC_QA"   # default: answer questions about the doc

            logger.info(f"[DOC] subtype={doc_subtype}")
            print(f"Intent: DOCUMENT  Subtype: {doc_subtype}")

            if doc_subtype == "DOC_SUMMARY":
                # GPT-OSS summarizer with teaching prompt
                reply = summarize_document(doc_text)

            elif doc_subtype == "DOC_CODE":
                # Coding mode with document as context
                context_snippet = doc_text[:5000]
                code_prompt = (
                    f"Document reference material:\n\n{context_snippet}\n\n"
                    f"---\n\nTask: {user_input}"
                )
                reply = _search_assisted_coding(code_prompt)

            else:  # DOC_QA
                # Chunk-aware Q&A using GPT-OSS teaching model
                context_snippet = doc_text[:4000]
                qa_prompt = (
                    f"DOCUMENT CONTENT:\n{context_snippet}\n\n"
                    f"Using the document above, answer this question clearly and precisely.\n"
                    f"Quote relevant sections if helpful.\n\n"
                    f"QUESTION: {user_input}"
                )
                try:
                    reply = summarise_with_gpt(user_input, context_snippet,
                                               system_override=DOC_TUTOR_PROMPT)
                except Exception:
                    reply = call_groq(qa_prompt, mode="coding")

            conv.append({"role": "user", "content": user_input})
            conv.append({"role": "assistant", "content": reply})
            logger.info(f"[DOC/{doc_subtype}] reply ({len(reply)} chars)")
            return reply

        except Exception as exc:
            logger.warning(f"[DOC] file error: {exc} — continuing normal routing")

    # ---- RESEARCH_WEB: latest news / comparisons / web-only queries ----
    if ai_intent == "RESEARCH_WEB":
        logger.info("[HYBRID] RESEARCH_WEB — multi-query rewrite → Tavily")
        queries = rewrite_query(user_input)          # 3 optimised search queries
        print(f"Rewritten queries: {queries}")

        # Multi-query Tavily search (2 results each, merged & de-duped by URL)
        seen_urls: set = set()
        all_results: list = []
        for q in queries:
            hits = search_web(q, max_results=2)
            for h in hits:
                url = h.get("url", "")
                if url not in seen_urls:
                    seen_urls.add(url)
                    all_results.append(h)

        print(f"Web results: {len(all_results)}")
        logger.info(f"[WEB] {len(all_results)} unique results from {len(queries)} queries")

        if all_results:
            web_context = summarise_search_results(all_results, limit=5)
            reply = summarise_with_gpt(user_input, web_context)
        else:
            # No web results — fall back to Groq
            logger.info("[WEB] no results — falling back to Groq")
            reply = call_groq(user_input, mode="greeting")

        conv.append({"role": "user", "content": user_input})
        conv.append({"role": "assistant", "content": reply})
        logger.info(f"[RESEARCH_WEB] reply ({len(reply)} chars)")
        return reply

    # ---- THEORY / ROBOTICS_KNOWLEDGE: RAG → hybrid DeepSeek pipeline ----
    if ai_intent in ("THEORY", "ROBOTICS_KNOWLEDGE"):
        # Emotional override: if user is angry/frustrated with NO technical intent
        if emotion == "anger":
            reply = call_groq(user_input, mode="emotional")
            conv.append({"role": "user", "content": user_input})
            conv.append({"role": "assistant", "content": reply})
            logger.info("[GROQ_EMOTIONAL] anger override")
            return reply

        # Step 1: Try local RAG retrieval
        rag_result = retrieve_and_build_context(user_input)

        if rag_result is not None:
            context, results, best_score = rag_result
            logger.info(f"[RAG] {len(results)} chunks (best={best_score:.4f})")

            # ── Hybrid routing based on RAG confidence score ──────────────────
            if best_score >= 4.5:
                # HIGH confidence: RAG + 2 web results to augment DeepSeek
                logger.info("[HYBRID] HIGH confidence — RAG + 2 web results → DeepSeek")
                web_hits     = search_web(user_input, max_results=2)
                web_context  = summarise_search_results(web_hits, limit=2)
                full_context = context
                if web_context:
                    full_context += "\n\n--- Web Sources ---\n" + web_context

            elif best_score >= 3.0:
                # MEDIUM confidence: RAG + 3 web results to augment DeepSeek
                logger.info("[HYBRID] MEDIUM confidence — RAG + 3 web results → DeepSeek")
                web_hits     = search_web(user_input, max_results=3)
                web_context  = summarise_search_results(web_hits, limit=3)
                full_context = context
                if web_context:
                    full_context += "\n\n--- Web Sources ---\n" + web_context

            else:
                # LOW confidence: web-only → GPT-OSS summariser (skip DeepSeek)
                logger.info("[HYBRID] LOW confidence — web search + GPT-OSS summariser")
                web_hits    = search_web(user_input, max_results=5)
                web_context = summarise_search_results(web_hits, limit=3)
                if not web_context:
                    # Last resort — LoRA direct with no context
                    logger.info("[HYBRID] Web search empty — falling back to LoRA-direct")
                    conv.append({"role": "user", "content": user_input})
                    reply = _deepseek_generate(conv, max_tokens=400, temp=0.7)
                    conv.append({"role": "assistant", "content": reply})
                    logger.info(f"[DEEPSEEK] fallback reply ({len(reply)} chars)")
                    return reply
                reply = summarise_with_gpt(user_input, web_context)
                conv.append({"role": "user", "content": user_input})
                conv.append({"role": "assistant", "content": reply})
                logger.info(f"[GPT-OSS] web-summarised reply ({len(reply)} chars)")
                return reply

            # ── DeepSeek generation with combined RAG + web context ────────────
            rag_conv = [{"role": "system", "content": RAG_TECH_PROMPT}]
            rag_conv.append({
                "role": "user",
                "content": f"Reference material for the next question:\n\n{full_context}"
            })
            rag_conv.append({
                "role": "assistant",
                "content": "Understood. I will use this reference material to answer your question with citations."
            })
            rag_conv.append({"role": "user", "content": user_input})

            reply = _deepseek_generate(rag_conv, max_tokens=250, temp=0.5)
            conv.append({"role": "user", "content": user_input})
            conv.append({"role": "assistant", "content": reply})
            logger.info(f"[DEEPSEEK+HYBRID] reply ({len(reply)} chars)")
            return reply

        # RAG returned nothing — try web search before LoRA-direct
        logger.info("[HYBRID] No RAG results — trying web search")
        web_hits    = search_web(user_input, max_results=5)
        web_context = summarise_search_results(web_hits, limit=3)

        if web_context:
            reply = summarise_with_gpt(user_input, web_context)
            conv.append({"role": "user", "content": user_input})
            conv.append({"role": "assistant", "content": reply})
            logger.info(f"[GPT-OSS] no-RAG web reply ({len(reply)} chars)")
            return reply

        # Absolute fallback: LoRA-direct
        logger.info("[DEEPSEEK] LoRA-direct (no RAG, no web)")
        conv.append({"role": "user", "content": user_input})
        reply = _deepseek_generate(conv, max_tokens=400, temp=0.7)
        conv.append({"role": "assistant", "content": reply})
        logger.info(f"[DEEPSEEK] technical reply ({len(reply)} chars)")
        return reply

    # ── Final fallback for any unexpected intent ───────────────────────────
    logger.info(f"[FALLBACK] Unhandled intent {ai_intent!r} → Groq greeting")
    reply = call_groq(user_input, mode="greeting")
    conv.append({"role": "user", "content": user_input})
    conv.append({"role": "assistant", "content": reply})
    return reply
