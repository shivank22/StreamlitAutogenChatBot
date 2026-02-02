# Streamlit AutoGen ChatBot

A Streamlit UI that drives an AutoGen agent team. User prompts are routed to a planning agent and a code-executing agent that generates Python, runs it locally, and returns results (stdout, images, and files) back into the chat UI.

## What it does
- Streamlit chat interface (`StreamLitChatBot/basic.py`)
- AutoGen team with a planning agent + code-executing agent (`StreamLitChatBot/AgenticModeIndependentURL.py`)
- Executes model-generated Python in a local working directory and shows outputs (including images)

> Security note: this app executes model-generated code locally. Only run it in a trusted environment.

## Requirements
- Python 3.10+ recommended
- An OpenAI API key set in the environment (or in a `.env` file)

## Setup
1) Create a virtual environment (recommended):

```bash
python -m venv .venv
source .venv/bin/activate
```

2) Install dependencies:

```bash
pip install streamlit python-dotenv pandas pillow autogen-agentchat autogen-core autogen-ext
```

3) Set your API key (either of these):

```bash
export OPENAI_API_KEY="YOUR_KEY"
```

Or create a `.env` file in the repo root:

```env
OPENAI_API_KEY=YOUR_KEY
```

## Run the app
From the repo root:

```bash
streamlit run StreamLitChatBot/basic.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

## Files
- `StreamLitChatBot/basic.py`: Streamlit UI and chat loop
- `StreamLitChatBot/AgenticModeIndependentURL.py`: AutoGen agents + execution flow
- `StreamLitChatBot/streamlit_console.py`: Streamlit rendering of agent outputs
- `MultiModalMessage.py`: standalone multimodal agent example (not wired to the UI)
