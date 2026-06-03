# Rovix R1 — ROS Agent Test

Minimal test environment for the ROS Workspace agent.

## Setup (in Codespace terminal)

```bash
pip install -r requirements.txt
```

## Create .env file

```bash
echo 'GROQ_ROS_API_KEY=your_key_here' > .env
echo 'TAVILY_API_KEY=your_key_here' >> .env
echo 'GROQ_API_KEY=your_key_here' >> .env
```

## Run

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Then forward port 8000 in the Codespace Ports tab.
