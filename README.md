# ⬡ LLM Studio

A local-first workspace for running, managing, and fine-tuning LLMs — with repository-aware dataset creation and a clean browser UI.

---

## Features

| Category | What you get |
|----------|-------------|
| **Models** | Pull/manage Ollama models, browse HuggingFace Hub, manage local GGUF/safetensors files |
| **Repositories** | Clone any public/private Git repo, link local directories, browse files in-browser |
| **Datasets** | Auto-extract code/text datasets from repos, filter by extension |
| **Training** | QLoRA, LoRA, and full fine-tuning via HuggingFace Trainer (or simulation mode if no GPU) |
| **Inference** | Chat UI against any local Ollama model with temperature/system prompt control |
| **System** | Live CPU/RAM/GPU monitoring, Ollama status |

---

## Quick Start

### 1. Install dependencies

```bash
cd llm-studio
pip install -r requirements.txt
```

### 2. Install & start Ollama (for inference)

```bash
# macOS / Linux
curl -fsSL https://ollama.ai/install.sh | sh
ollama serve &

# Pull a model
ollama pull llama3.2:3b
```

### 3. (Optional) Install training stack

For real training (requires GPU with 8GB+ VRAM for 7B models):

```bash
# CUDA GPU
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers datasets peft bitsandbytes accelerate

# CPU only (slow, for small models)
pip install torch transformers datasets peft
```

Without these, training runs in **simulation mode** which generates realistic dummy loss curves — great for testing the UI.

### 4. Run LLM Studio

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000** in your browser.

---

## Training Methods

| Method | VRAM needed | Speed | Quality |
|--------|-------------|-------|---------|
| **QLoRA** | ~5–8 GB for 7B | Fast | ★★★★ |
| **LoRA** | ~14 GB for 7B | Medium | ★★★★★ |
| **Full fine-tune** | ~28 GB for 7B | Slow | ★★★★★ |

QLoRA is recommended for most consumer GPUs (RTX 3090, 4090, A100 40GB).

---

## Workflow Example

```
1. Repos page  → Clone https://github.com/your-org/your-codebase
2. Repos page  → "Make Dataset" → select .py, .ts files
3. Datasets    → Verify sample count
4. Training    → New job: base=codellama:7b, method=qlora, 3 epochs
5. Inference   → Load fine-tuned model, chat about your codebase
```

---

## Project Structure

```
llm-studio/
├── main.py              # FastAPI backend
├── requirements.txt
├── static/
│   └── index.html       # Single-page frontend
├── repos/               # Cloned/linked repositories
├── datasets/            # Generated .jsonl datasets
├── training_jobs/       # Job configs + auto-generated training scripts
└── models/              # Local model files (.gguf, .safetensors)
```

---

## API Reference

The REST API is self-documenting. Visit **http://localhost:8000/docs** for Swagger UI.

Key endpoints:
- `GET  /api/models/local` — list all models
- `POST /api/models/pull` — pull Ollama model
- `GET  /api/repos` — list repositories
- `POST /api/repos/clone` — clone a repo
- `POST /api/datasets/from-repo` — create dataset from repo
- `POST /api/training/start` — launch training job
- `GET  /api/training/jobs/{id}/logs` — stream training logs
- `POST /api/chat` — single-turn inference

---

## Requirements

- Python 3.10+
- Ollama (for inference)
- PyTorch + transformers (for training, optional)
- GPU recommended for training (CUDA or Apple MPS)
