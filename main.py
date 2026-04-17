"""
LLM Studio — Local LLM Training & Repository Manager
Run with: uvicorn main:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import subprocess, os, json, asyncio, time, uuid, threading
from pathlib import Path
import psutil
import requests as req

app = FastAPI(title="LLM Studio", version="1.0.0")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent
REPOS_DIR   = BASE / "repos"
DATASETS_DIR= BASE / "datasets"
JOBS_DIR    = BASE / "training_jobs"
MODELS_DIR  = BASE / "models"
for d in [REPOS_DIR, DATASETS_DIR, JOBS_DIR, MODELS_DIR]:
    d.mkdir(exist_ok=True)

# ── In-memory state ────────────────────────────────────────────────────────────
training_jobs: Dict[str, Dict] = {}
job_logs: Dict[str, List[str]] = {}

# ═══════════════════════════════════════════════════════════════════════════════
#  MODELS
# ═══════════════════════════════════════════════════════════════════════════════

def ollama_available() -> bool:
    try:
        r = req.get("http://localhost:11434/api/tags", timeout=2)
        return r.status_code == 200
    except Exception:
        return False

def ollama_models() -> List[Dict]:
    try:
        r = req.get("http://localhost:11434/api/tags", timeout=5)
        if r.status_code == 200:
            return r.json().get("models", [])
    except Exception:
        pass
    return []

@app.get("/api/models/local")
def list_local_models():
    """List models from Ollama and local model directory."""
    ollama = ollama_models()
    # Scan local GGUF / safetensors models
    local_files = []
    for ext in ["*.gguf", "*.bin", "*.safetensors"]:
        for p in MODELS_DIR.glob(ext):
            local_files.append({
                "name": p.name,
                "path": str(p),
                "size_mb": round(p.stat().st_size / 1024 / 1024, 1),
                "source": "local_file"
            })
    return {
        "ollama_available": ollama_available(),
        "ollama_models": ollama,
        "local_files": local_files
    }

class OllamaPull(BaseModel):
    model_name: str

@app.post("/api/models/pull")
async def pull_model(body: OllamaPull):
    """Pull a model via Ollama."""
    if not ollama_available():
        raise HTTPException(400, "Ollama not running. Start with: ollama serve")
    try:
        r = req.post("http://localhost:11434/api/pull",
                     json={"name": body.model_name, "stream": False}, timeout=300)
        return {"status": "ok", "detail": r.text[:500]}
    except Exception as e:
        raise HTTPException(500, str(e))

@app.delete("/api/models/{model_name}")
def delete_model(model_name: str):
    if not ollama_available():
        raise HTTPException(400, "Ollama not running")
    r = req.delete("http://localhost:11434/api/delete",
                   json={"name": model_name}, timeout=15)
    return {"status": "deleted", "model": model_name}

# ═══════════════════════════════════════════════════════════════════════════════
#  INFERENCE
# ═══════════════════════════════════════════════════════════════════════════════

class ChatRequest(BaseModel):
    model: str
    prompt: str
    system: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 512

@app.post("/api/chat")
def chat(body: ChatRequest):
    if not ollama_available():
        raise HTTPException(400, "Ollama not running. Start: ollama serve")
    payload = {
        "model": body.model,
        "prompt": body.prompt,
        "stream": False,
        "options": {"temperature": body.temperature, "num_predict": body.max_tokens}
    }
    if body.system:
        payload["system"] = body.system
    try:
        r = req.post("http://localhost:11434/api/generate", json=payload, timeout=120)
        data = r.json()
        return {
            "response": data.get("response", ""),
            "eval_count": data.get("eval_count", 0),
            "eval_duration_s": round(data.get("eval_duration", 0) / 1e9, 2),
            "tokens_per_second": round(
                data.get("eval_count", 0) / max(data.get("eval_duration", 1) / 1e9, 0.001), 1
            )
        }
    except Exception as e:
        raise HTTPException(500, str(e))

# ═══════════════════════════════════════════════════════════════════════════════
#  REPOSITORIES
# ═══════════════════════════════════════════════════════════════════════════════

class RepoClone(BaseModel):
    url: str
    name: Optional[str] = None

class LocalRepoAdd(BaseModel):
    path: str
    name: str

@app.get("/api/repos")
def list_repos():
    repos = []
    for d in REPOS_DIR.iterdir():
        if d.is_dir():
            meta_file = d / ".llm_studio_meta.json"
            meta = {}
            if meta_file.exists():
                try:
                    meta = json.loads(meta_file.read_text())
                except Exception:
                    pass
            # Count files
            files = list(d.rglob("*"))
            code_files = [f for f in files if f.is_file() and f.suffix in
                          {".py", ".js", ".ts", ".go", ".rs", ".java", ".cpp", ".c", ".h", ".md", ".txt"}]
            repos.append({
                "id": d.name,
                "name": meta.get("name", d.name),
                "source": meta.get("source", "local"),
                "url": meta.get("url", ""),
                "path": str(d),
                "file_count": len(code_files),
                "total_files": len([f for f in files if f.is_file()]),
                "cloned_at": meta.get("cloned_at", ""),
            })
    return repos

@app.post("/api/repos/clone")
def clone_repo(body: RepoClone, background_tasks: BackgroundTasks):
    name = body.name or body.url.rstrip("/").split("/")[-1].replace(".git", "")
    target = REPOS_DIR / name
    if target.exists():
        raise HTTPException(400, f"Repo '{name}' already exists")

    def do_clone():
        try:
            result = subprocess.run(
                ["git", "clone", "--depth", "1", body.url, str(target)],
                capture_output=True, text=True, timeout=120
            )
            meta = {
                "name": name,
                "source": "git",
                "url": body.url,
                "cloned_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "clone_ok": result.returncode == 0,
                "error": result.stderr if result.returncode != 0 else ""
            }
            (target / ".llm_studio_meta.json").write_text(json.dumps(meta, indent=2))
        except Exception as e:
            target.mkdir(exist_ok=True)
            (target / ".llm_studio_meta.json").write_text(
                json.dumps({"name": name, "error": str(e), "source": "git", "url": body.url})
            )

    background_tasks.add_task(do_clone)
    return {"status": "cloning", "name": name, "url": body.url}

@app.post("/api/repos/local")
def add_local_repo(body: LocalRepoAdd):
    path = Path(body.path)
    if not path.exists():
        raise HTTPException(400, f"Path does not exist: {body.path}")
    target = REPOS_DIR / body.name
    # Create a symlink or meta-only entry
    meta = {
        "name": body.name,
        "source": "local_symlink",
        "real_path": str(path),
        "url": "",
        "cloned_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    target.mkdir(exist_ok=True)
    (target / ".llm_studio_meta.json").write_text(json.dumps(meta, indent=2))
    return {"status": "added", "name": body.name}

@app.delete("/api/repos/{repo_id}")
def delete_repo(repo_id: str):
    target = REPOS_DIR / repo_id
    if not target.exists():
        raise HTTPException(404, "Repo not found")
    import shutil
    shutil.rmtree(target)
    return {"status": "deleted"}

@app.get("/api/repos/{repo_id}/files")
def list_repo_files(repo_id: str, path: str = ""):
    repo_path = REPOS_DIR / repo_id
    if not repo_path.exists():
        raise HTTPException(404, "Repo not found")
    target = repo_path / path if path else repo_path
    if not target.exists():
        raise HTTPException(404, "Path not found")
    items = []
    for item in sorted(target.iterdir()):
        if item.name.startswith("."):
            continue
        items.append({
            "name": item.name,
            "type": "dir" if item.is_dir() else "file",
            "size": item.stat().st_size if item.is_file() else 0,
            "ext": item.suffix
        })
    return {"path": path, "items": items}

@app.get("/api/repos/{repo_id}/file")
def read_file(repo_id: str, path: str):
    repo_path = REPOS_DIR / repo_id
    file_path = repo_path / path
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(404, "File not found")
    try:
        content = file_path.read_text(encoding="utf-8", errors="replace")
        return {"content": content[:50000], "truncated": len(content) > 50000}
    except Exception as e:
        raise HTTPException(500, str(e))

# ═══════════════════════════════════════════════════════════════════════════════
#  DATASETS
# ═══════════════════════════════════════════════════════════════════════════════

class DatasetCreate(BaseModel):
    name: str
    description: str = ""
    repo_id: Optional[str] = None
    file_extensions: List[str] = [".py", ".js", ".md", ".txt"]

@app.get("/api/datasets")
def list_datasets():
    datasets = []
    for f in DATASETS_DIR.glob("*.jsonl"):
        meta_f = DATASETS_DIR / (f.stem + "_meta.json")
        meta = {}
        if meta_f.exists():
            try:
                meta = json.loads(meta_f.read_text())
            except Exception:
                pass
        lines = sum(1 for _ in f.open())
        datasets.append({
            "id": f.stem,
            "name": meta.get("name", f.stem),
            "description": meta.get("description", ""),
            "size_mb": round(f.stat().st_size / 1024 / 1024, 2),
            "samples": lines,
            "created_at": meta.get("created_at", ""),
            "source_repo": meta.get("source_repo", ""),
        })
    return datasets

@app.post("/api/datasets/from-repo")
def create_dataset_from_repo(body: DatasetCreate):
    if not body.repo_id:
        raise HTTPException(400, "repo_id required")
    repo_path = REPOS_DIR / body.repo_id
    if not repo_path.exists():
        raise HTTPException(404, "Repo not found")

    dataset_id = body.name.lower().replace(" ", "_") + "_" + str(int(time.time()))[-4:]
    out_file = DATASETS_DIR / f"{dataset_id}.jsonl"
    count = 0

    with out_file.open("w") as out:
        for ext in body.file_extensions:
            for fp in repo_path.rglob(f"*{ext}"):
                if fp.is_file() and fp.stat().st_size < 100_000:
                    try:
                        text = fp.read_text(encoding="utf-8", errors="replace")
                        if len(text.strip()) > 50:
                            sample = {
                                "text": text,
                                "source": str(fp.relative_to(repo_path)),
                                "ext": ext
                            }
                            out.write(json.dumps(sample) + "\n")
                            count += 1
                    except Exception:
                        pass

    meta = {
        "name": body.name,
        "description": body.description,
        "source_repo": body.repo_id,
        "file_extensions": body.file_extensions,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sample_count": count
    }
    (DATASETS_DIR / f"{dataset_id}_meta.json").write_text(json.dumps(meta, indent=2))
    return {"id": dataset_id, "name": body.name, "samples": count}

@app.delete("/api/datasets/{dataset_id}")
def delete_dataset(dataset_id: str):
    for suffix in [".jsonl", "_meta.json"]:
        f = DATASETS_DIR / (dataset_id + suffix)
        if f.exists():
            f.unlink()
    return {"status": "deleted"}

# ═══════════════════════════════════════════════════════════════════════════════
#  TRAINING JOBS
# ═══════════════════════════════════════════════════════════════════════════════

class TrainingConfig(BaseModel):
    name: str
    base_model: str
    dataset_id: str
    method: str = "qlora"          # qlora | lora | full
    epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 2e-4
    max_seq_len: int = 2048
    output_dir: Optional[str] = None
    use_hf_trainer: bool = True    # True = HuggingFace Trainer, False = custom loop
    hf_token: Optional[str] = None

def run_training(job_id: str, config: TrainingConfig):
    """Background training runner — generates training script and executes it."""
    logs = job_logs.setdefault(job_id, [])
    job = training_jobs[job_id]
    job["status"] = "running"
    job["started_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    output_dir = config.output_dir or str(MODELS_DIR / f"{job_id}_output")
    dataset_file = DATASETS_DIR / f"{config.dataset_id}.jsonl"

    if not dataset_file.exists():
        logs.append("[ERROR] Dataset file not found")
        job["status"] = "failed"
        return

    # Write training script
    script_path = JOBS_DIR / f"{job_id}_train.py"
    script = f'''#!/usr/bin/env python3
"""Auto-generated training script for job {job_id}"""
import os, json, time, sys
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
JOB_ID       = "{job_id}"
BASE_MODEL   = "{config.base_model}"
DATASET_FILE = "{dataset_file}"
OUTPUT_DIR   = "{output_dir}"
METHOD       = "{config.method}"
EPOCHS       = {config.epochs}
BATCH_SIZE   = {config.batch_size}
LR           = {config.learning_rate}
MAX_SEQ_LEN  = {config.max_seq_len}
HF_TOKEN     = "{config.hf_token or ""}"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"[{{time.strftime('%H:%M:%S')}}] LLM Studio Training Job {{JOB_ID}}")
print(f"[{{time.strftime('%H:%M:%S')}}] Base model : {{BASE_MODEL}}")
print(f"[{{time.strftime('%H:%M:%S')}}] Method     : {{METHOD}}")
print(f"[{{time.strftime('%H:%M:%S')}}] Epochs     : {{EPOCHS}}")
print(f"[{{time.strftime('%H:%M:%S')}}] Batch size : {{BATCH_SIZE}}")
print(f"[{{time.strftime('%H:%M:%S')}}] LR         : {{LR}}")

# ── Load dataset ──────────────────────────────────────────────────────────────
samples = []
with open(DATASET_FILE) as f:
    for line in f:
        try:
            samples.append(json.loads(line.strip()))
        except Exception:
            pass
print(f"[{{time.strftime('%H:%M:%S')}}] Loaded {{len(samples)}} samples from dataset")
sys.stdout.flush()

# ── Try importing training libs ───────────────────────────────────────────────
try:
    import torch
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer,
        TrainingArguments, Trainer, DataCollatorForLanguageModeling
    )
    from datasets import Dataset
    HAS_TORCH = True
    print(f"[{{time.strftime('%H:%M:%S')}}] PyTorch {{torch.__version__}} detected")
    print(f"[{{time.strftime('%H:%M:%S')}}] CUDA available: {{torch.cuda.is_available()}}")
    sys.stdout.flush()
except ImportError:
    HAS_TORCH = False
    print("[WARNING] PyTorch/transformers not installed — running in simulation mode")
    print("[INFO]    Install: pip install torch transformers datasets peft bitsandbytes")
    sys.stdout.flush()

if not HAS_TORCH:
    # ── Simulation mode (no GPU required) ─────────────────────────────────────
    print(f"[{{time.strftime('%H:%M:%S')}}] === SIMULATION MODE ===")
    total_steps = EPOCHS * max(1, len(samples) // BATCH_SIZE)
    for step in range(1, total_steps + 1):
        loss = 2.5 * (0.97 ** step) + 0.05
        if step % max(1, total_steps // 20) == 0 or step == total_steps:
            pct = step / total_steps * 100
            print(f"[{{time.strftime('%H:%M:%S')}}] Step {{step:4d}}/{{total_steps}} | loss: {{loss:.4f}} | {{pct:.0f}}%")
            sys.stdout.flush()
        time.sleep(0.05)
    print(f"[{{time.strftime('%H:%M:%S')}}] Training complete (simulation)")

else:
    # ── Real training ──────────────────────────────────────────────────────────
    if HF_TOKEN:
        from huggingface_hub import login
        login(HF_TOKEN)

    print(f"[{{time.strftime('%H:%M:%S')}}] Loading tokenizer...")
    sys.stdout.flush()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[{{time.strftime('%H:%M:%S')}}] Loading model...")
    sys.stdout.flush()

    load_kwargs = dict(trust_remote_code=True, device_map="auto")
    if METHOD in ("qlora", "lora"):
        try:
            from transformers import BitsAndBytesConfig
            import bitsandbytes
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True
            )
            print(f"[{{time.strftime('%H:%M:%S')}}] Using 4-bit quantization (QLoRA)")
        except ImportError:
            print("[WARNING] bitsandbytes not found — skipping quantization")
        sys.stdout.flush()

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **load_kwargs)

    if METHOD in ("qlora", "lora"):
        try:
            from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training
            if METHOD == "qlora":
                model = prepare_model_for_kbit_training(model)
            lora_cfg = LoraConfig(
                r=16, lora_alpha=32, target_modules="all-linear",
                lora_dropout=0.05, bias="none", task_type=TaskType.CAUSAL_LM
            )
            model = get_peft_model(model, lora_cfg)
            model.print_trainable_parameters()
        except ImportError:
            print("[WARNING] peft not installed — running full fine-tune instead")

    # Tokenize
    print(f"[{{time.strftime('%H:%M:%S')}}] Tokenizing dataset...")
    sys.stdout.flush()
    texts = [s.get("text", "") for s in samples]
    hf_dataset = Dataset.from_dict({{"text": texts}})

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=MAX_SEQ_LEN, padding="max_length")

    tokenized = hf_dataset.map(tokenize, batched=True, remove_columns=["text"])

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        learning_rate=LR,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(model=model, args=args, train_dataset=tokenized, data_collator=collator)
    print(f"[{{time.strftime('%H:%M:%S')}}] Starting training...")
    sys.stdout.flush()
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"[{{time.strftime('%H:%M:%S')}}] Model saved to {{OUTPUT_DIR}}")

# ── Finalize ──────────────────────────────────────────────────────────────────
summary = {{
    "job_id": JOB_ID, "base_model": BASE_MODEL, "method": METHOD,
    "samples": len(samples), "epochs": EPOCHS, "output_dir": OUTPUT_DIR,
    "completed_at": time.strftime("%Y-%m-%d %H:%M:%S")
}}
with open(os.path.join(OUTPUT_DIR, "training_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(f"[{{time.strftime('%H:%M:%S')}}] === JOB COMPLETE ===")
'''
    script_path.write_text(script)
    script_path.chmod(0o755)

    # Run script
    logs.append(f"[{time.strftime('%H:%M:%S')}] Starting training job {job_id}")
    try:
        proc = subprocess.Popen(
            ["python3", str(script_path)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1
        )
        job["pid"] = proc.pid
        for line in proc.stdout:
            line = line.rstrip()
            logs.append(line)
            job["last_log"] = line
            if len(logs) > 2000:
                logs.pop(0)
        proc.wait()
        job["status"] = "completed" if proc.returncode == 0 else "failed"
        job["return_code"] = proc.returncode
    except Exception as e:
        logs.append(f"[ERROR] {e}")
        job["status"] = "failed"

    job["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

@app.post("/api/training/start")
def start_training(config: TrainingConfig, background_tasks: BackgroundTasks):
    dataset_file = DATASETS_DIR / f"{config.dataset_id}.jsonl"
    if not dataset_file.exists():
        raise HTTPException(400, f"Dataset '{config.dataset_id}' not found")

    job_id = str(uuid.uuid4())[:8]
    training_jobs[job_id] = {
        "id": job_id,
        "name": config.name,
        "base_model": config.base_model,
        "method": config.method,
        "dataset_id": config.dataset_id,
        "epochs": config.epochs,
        "status": "queued",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pid": None
    }
    job_logs[job_id] = []

    # Save config
    (JOBS_DIR / f"{job_id}_config.json").write_text(
        config.model_dump_json(indent=2)
    )

    background_tasks.add_task(run_training, job_id, config)
    return {"job_id": job_id, "status": "queued"}

@app.get("/api/training/jobs")
def list_jobs():
    return list(training_jobs.values())

@app.get("/api/training/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in training_jobs:
        raise HTTPException(404, "Job not found")
    return training_jobs[job_id]

@app.get("/api/training/jobs/{job_id}/logs")
def get_logs(job_id: str, offset: int = 0):
    logs = job_logs.get(job_id, [])
    return {"logs": logs[offset:], "total": len(logs)}

@app.delete("/api/training/jobs/{job_id}")
def cancel_job(job_id: str):
    job = training_jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job.get("pid") and job["status"] == "running":
        try:
            import signal
            os.kill(job["pid"], signal.SIGTERM)
        except Exception:
            pass
    job["status"] = "cancelled"
    return {"status": "cancelled"}

# ═══════════════════════════════════════════════════════════════════════════════
#  SYSTEM
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/api/system")
def system_info():
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage("/")
    cpu = psutil.cpu_percent(interval=0.2)
    info = {
        "cpu_percent": cpu,
        "cpu_count": psutil.cpu_count(),
        "ram_total_gb": round(mem.total / 1024**3, 1),
        "ram_used_gb":  round(mem.used  / 1024**3, 1),
        "ram_percent": mem.percent,
        "disk_total_gb": round(disk.total / 1024**3, 1),
        "disk_used_gb":  round(disk.used  / 1024**3, 1),
        "disk_percent": disk.percent,
        "ollama": ollama_available(),
        "python": os.sys.version.split()[0],
    }
    # GPU
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5
        )
        if r.returncode == 0:
            parts = [p.strip() for p in r.stdout.strip().split(",")]
            info["gpu"] = {
                "name": parts[0],
                "vram_used_mb": int(parts[1]),
                "vram_total_mb": int(parts[2]),
                "utilization": int(parts[3])
            }
    except Exception:
        pass
    return info

# ═══════════════════════════════════════════════════════════════════════════════
#  HuggingFace Hub Search
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/api/hub/search")
def search_hub(q: str = "", limit: int = 10):
    try:
        from huggingface_hub import list_models
        filters = {"task": "text-generation", "limit": limit}
        if q:
            filters["search"] = q
        models = []
        for m in list_models(**filters):
            models.append({
                "id": m.id,
                "downloads": getattr(m, "downloads", 0),
                "likes": getattr(m, "likes", 0),
                "tags": getattr(m, "tags", [])[:5],
                "pipeline_tag": getattr(m, "pipeline_tag", ""),
            })
        return {"models": models}
    except Exception as e:
        raise HTTPException(500, str(e))

# ═══════════════════════════════════════════════════════════════════════════════
#  SERVE FRONTEND
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
def index():
    html_file = BASE / "static" / "index.html"
    if html_file.exists():
        return HTMLResponse(html_file.read_text())
    return HTMLResponse("<h1>LLM Studio — place index.html in static/</h1>")

app.mount("/static", StaticFiles(directory=str(BASE / "static")), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
