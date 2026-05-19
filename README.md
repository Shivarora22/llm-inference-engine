# LLM Inference Engine

A local LLM inference engine built from scratch in Python, with an autoregressive decode loop, KV cache, top-p sampling, and a FastAPI server.

---

## Architecture

```
POST /generate
      │
      ▼
  FastAPI (server.py)
      │
      ▼
User Prompt
      │
      ▼
Tokenizer          ← encode raw text to token IDs (once per request)
      │
      ▼
┌─────────────────────────────────────────┐
│           Decode Loop (per token)        │
│                                         │
│  Model Forward Pass                     │
│  (input_ids → logits)                   │
│       │                                 │
│       ▼                                 │
│  KV Cache  ◄── stores past attention    │
│       │                                 │
│       ▼                                 │
│  Sampler                                │
│  (temp · top-p → next token)            │
│       │                                 │
│       ▼                                 │
│  Stop Check                             │
│  (EOS or max_tokens?)                   │
│       │                                 │
│  no ──┘  yes ──►                        │
└─────────────────────────────────────────┘
      │
      ▼
Tokenizer          ← decode token IDs → text
      │
      ▼
Generated Text
```

---

## Project Structure

```
llm-inference/
├── engine/
│   ├── tokenizer.py       # Tokenizer wrapper
│   ├── modelLoader.py     # Model weight loader
│   ├── sampler.py         # Top-p sampler
│   └── engine.py          # Core inference engine
│
├── apiClient/
│   ├── server.py          # FastAPI server
│   └── model/
│       └── model.py       # Pydantic request schema
│
├── conf/
│   └── modelConfig.json   # Model config (model name, temperature, top_p)
│
├── requirements.txt
└── README.md
```

---

## Setup

**1. Create and activate virtual environment**
```bash
python3 -m venv venv
source venv/bin/activate
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Configure model**

Edit `conf/modelConfig.json`:
```json
{
    "model_name": "gpt2",
    "temperature": 0.8,
    "top_p": 0.9
}
```

---

## Running the Server

```bash
cd apiClient
fastapi dev server.py
```

Server starts at `http://localhost:8000`. The model loads once at startup and stays in memory.

---

## API Usage

**Endpoint:** `POST /generate`

**Request body:**
```json
{
    "prompt": "Once upon a time",
    "max_new_tokens": 100,
    "temperature": 0.8,
    "top_p": 0.9
}
```

`temperature`, `top_p`, and `max_new_tokens` are optional — defaults come from `modelConfig.json`.

**Example:**
```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Once upon a time"}'
```

**Response:**
```json
{
    "output": "Once upon a time there was a..."
}
```