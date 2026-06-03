<div align="center">

# Rovix R1

**AI-Powered Robotics Engineering Assistant**

An open-source platform that combines LLM-based chat, autonomous ROS2 workspace management, and text-to-CAD generation into a unified robotics development environment.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-19-61DAFB.svg)](https://react.dev)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## What is Rovix R1?

Rovix R1 is a multi-model AI assistant built specifically for robotics engineers. It routes user queries through specialized pipelines:

| Feature | Description | Models Used |
|---------|-------------|-------------|
| **Chat** | General coding help, greetings, casual conversation | Groq LLaMA-3.3-70B |
| **Robotics Theory** | Deep technical Q&A on ROS2, kinematics, control theory | DeepSeek-7B QLoRA + RAG |
| **Code Search** | Search-augmented coding with source ranking | Tavily + CrossEncoder + Groq 70B |
| **ROS Agent** | Autonomous ROS2 workspace setup and task execution | Groq GPT-OSS-120B + Tavily |
| **CAD Generator** | Text-to-3D: describe a part → get STEP/STL/URDF files | Groq 70B + CadQuery |
| **Math Executor** | Matrix operations, symbolic math, equation solving | NumPy + SymPy |
| **Install Agent** | OS-aware package installation with safety checks | Groq + subprocess |

---

## Hardware Requirements

> **⚠️ Be honest with yourself about your hardware before setting up.**

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **GPU** | NVIDIA with 6GB VRAM | NVIDIA with 8GB+ VRAM |
| **RAM** | 16GB | 32GB |
| **Disk** | 20GB free (model downloads) | 40GB free |
| **Python** | 3.10+ | 3.11 |

### What happens without an NVIDIA GPU?

The DeepSeek-7B QLoRA model requires CUDA. Without a GPU:
- The server **still starts** (the pipeline import is wrapped in try/except)
- Chat requests return **503 "AI pipeline not available"**
- **CAD Generator still works** (uses Groq cloud API)
- **ROS Agent still works** (uses Groq cloud API)
- **Web search, math, document tools still work**

If you don't have a GPU, you can still use every feature except the main chat pipeline.

---

## Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/hemachandra16/rovix-r1.git
cd rovix-r1
```

### 2. Backend Setup

```bash
# Create a virtual environment
python -m venv venv
source venv/bin/activate    # Linux/macOS
venv\Scripts\activate       # Windows

# Install dependencies
pip install -r backend/requirements.txt

# Copy and fill in your API keys
cp .env.example .env
# Edit .env with your keys (see API Keys section below)
```

### 3. Frontend Setup

```bash
cd robo-gpt-ui
npm install

# Copy and fill in your Firebase config
cp .env.example .env
# Edit .env with your Firebase project details

cd ..
```

### 4. Run

```bash
# Terminal 1 — Backend
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000

# Terminal 2 — Frontend
cd robo-gpt-ui
npm run dev
```

Open `http://localhost:5173` in your browser.

> **First run note:** The DeepSeek-7B model (~14GB) downloads from HuggingFace on first startup. The terminal will appear frozen for 2-6 minutes — this is normal.

---

## API Keys

You need accounts on two services:

### Groq (required)
1. Go to [console.groq.com](https://console.groq.com)
2. Create an API key
3. **You can use the same key for all 4 Groq variables** in `.env`:
   ```
   GROQ_API_KEY=gsk_your_key
   GROQ_CLASSIFIER_API_KEY=gsk_your_key
   GROQ_cadgenerator_API_KEY=gsk_your_key
   GROQ_ROS_API_KEY=gsk_your_key
   ```
   Separate keys are optional — useful only if you hit rate limits.

### Tavily (required for web search)
1. Go to [tavily.com](https://tavily.com)
2. Create an API key
3. Add to `.env`:
   ```
   TAVILY_API_KEY=tvly-your_key
   ```

### Firebase (required for auth)
1. Go to [Firebase Console](https://console.firebase.google.com)
2. Create a new project
3. Enable **Authentication** → Email/Password + Google sign-in
4. Enable **Cloud Firestore** (for chat history)
5. Go to Project Settings → Your Apps → Add Web App
6. Copy the config values into `robo-gpt-ui/.env`

---

## DeepSeek LoRA Adapter

The fine-tuned LoRA adapter for robotics theory is **included in this repo** (~71MB) at:
```
rovix-r1/
└── deepseek_robotics_lora_adapter/
    ├── adapter_config.json
    ├── adapter_model.safetensors   ← 71MB QLoRA weights
    ├── tokenizer.json
    ├── tokenizer_config.json
    └── training_args.bin
```

To use a custom adapter path instead:
```bash
ADAPTER_PATH=/path/to/your/adapter
```

> **Note:** The adapter requires the base model `deepseek-ai/deepseek-llm-7b-chat` (~14GB) which downloads automatically on first run.
>
> **Without a GPU:** The server starts but chat returns 503. CAD, ROS, and all other features still work.

---

## Vector Store (RAG)

The FAISS vector store for robotics documentation retrieval is **not included** (too large for git).

**Without it:** The system falls back to web search via Tavily. You still get good answers, just not RAG-augmented ones.

**To rebuild it yourself:**
```bash
# The rebuild script processes documents in RAG dataset/ and processed_chunks/
python rag_rebuild.py
```

---

## CAD Generator Setup (Optional)

The text-to-CAD pipeline runs CadQuery in a **separate Python 3.11 environment** because CadQuery's OCP bindings require specific Python versions.

```bash
# Create the cad_env (must be Python 3.11)
python3.11 -m venv cad_env

# Activate it
source cad_env/bin/activate    # Linux/macOS
cad_env\Scripts\activate       # Windows

# Install CadQuery dependencies
pip install cadquery trimesh numpy

# Deactivate (the main server calls it via subprocess)
deactivate
```

> **Note:** On Linux/macOS, you may need to update the Python path in `backend/cad/cad_generator.py` line 31 from `Scripts/python.exe` to `bin/python`.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    React Frontend                        │
│  Login → Chat │ ROS Agent │ CAD Generator │ Simulation   │
└──────┬───────────────┬──────────────┬───────────────────┘
       │ POST /api/chat│ WS /ws/ros   │ POST /api/cad/generate
       ▼               ▼              ▼
┌──────────────────────────────────────────────────────────┐
│                   FastAPI Backend                         │
│                                                          │
│  Intent Classifier (Groq 8B)                             │
│       │                                                  │
│       ├── CODING ──────→ Tavily + CrossEncoder + Groq 70B│
│       ├── THEORY ──────→ FAISS RAG + DeepSeek 7B QLoRA   │
│       ├── CHAT ────────→ Groq 70B                        │
│       ├── MATH ────────→ NumPy / SymPy sandbox           │
│       ├── DOCUMENT ────→ PDF reader + Groq summarizer    │
│       └── RESEARCH ────→ Tavily + GPT-OSS summarizer     │
│                                                          │
│  ROS Agent ──→ Groq GPT-OSS-120B + subprocess + WSL     │
│  CAD Pipeline ──→ Groq 70B + CadQuery subprocess         │
└──────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
rovix-r1/
├── .env.example                    # Backend env template
├── backend/
│   ├── main.py                     # FastAPI entry point
│   ├── pipeline.py                 # Core AI routing (1487 lines)
│   ├── rag.py                      # FAISS + CrossEncoder RAG
│   ├── requirements.txt            # Python dependencies
│   ├── tools/
│   │   ├── intent_classifier.py    # AI intent classification
│   │   ├── web_search.py           # Tavily + GPT-OSS
│   │   ├── install_tool.py         # Package install handler
│   │   ├── terminal_tool.py        # Sandboxed terminal
│   │   ├── math_tool.py            # NumPy/SymPy executor
│   │   ├── document_reader.py      # PDF/DOCX/TXT reader
│   │   └── document_summarizer.py  # Chunk-then-combine summarizer
│   ├── cad/
│   │   ├── cad_generator.py        # CadQuery pipeline
│   │   ├── cad_router.py           # CAD API endpoints
│   │   ├── urdf_generator.py       # STL → URDF converter
│   │   └── CAD_SKILL.md            # System prompt for CAD LLM
│   └── ros/
│       ├── ros_agent.py            # Autonomous ROS2 agent
│       └── ros_router.py           # WebSocket endpoint
├── robo-gpt-ui/                    # React frontend
│   ├── .env.example                # Frontend env template
│   ├── src/
│   │   ├── App.jsx                 # Root component
│   │   ├── firebase/config.js      # Firebase init (env vars)
│   │   ├── components/             # UI components
│   │   └── pages/                  # Chat, ROS, CAD, Sim pages
│   ├── package.json
│   └── vite.config.js
└── README.md
```

---

## Deployment

For deployment beyond localhost:

1. **Backend:** Set `CORS_ORIGINS` in `.env`:
   ```
   CORS_ORIGINS=http://localhost:5173,https://your-domain.com
   ```

2. **Frontend:** Set `VITE_API_URL` in `robo-gpt-ui/.env`:
   ```
   VITE_API_URL=https://your-api-domain.com
   ```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python, FastAPI, Uvicorn |
| AI Models | Groq (LLaMA-3.3-70B, GPT-OSS-120B), DeepSeek-7B QLoRA |
| RAG | FAISS, BGE embeddings, CrossEncoder reranking |
| Web Search | Tavily API |
| CAD | CadQuery, trimesh (separate Python 3.11 env) |
| Frontend | React 19, Vite 7, Tailwind CSS 4 |
| 3D Viewer | Three.js + STLLoader |
| Terminal | xterm.js |
| Auth | Firebase Authentication + Firestore |
| Animations | Framer Motion |

---

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

**Built by Hemachandra Agnihotram**

*Rovix R1 — Making robotics development accessible through AI*

</div>
