
# DDP training script for Qwen2.5 7B maternity LoRA on Kaggle T4x2.
# Launch on Kaggle with: torchrun --standalone --nproc_per_node=2 scripts/train_qwen_lora_ddp.py

import os
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
import math
import inspect
import random
import torch

LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
RANK = int(os.environ.get("RANK", "0"))
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
IS_MAIN = RANK == 0

if torch.cuda.is_available():
    torch.cuda.set_device(LOCAL_RANK)

# Import Unsloth before Transformers / TRL heavy usage.
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template
from datasets import Dataset
from huggingface_hub import login
from transformers import TrainingArguments
from trl import SFTTrainer
try:
    from trl import SFTConfig
except Exception:
    SFTConfig = None

# =========================
# User config
# =========================
MODEL_NAME = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
TRAIN_DATASET_PATH = "/kaggle/input/datasets/gudmood/train-data/qwen25_7b_maternity_lora_train.jsonl"
VAL_DATASET_PATH = "/kaggle/input/datasets/gudmood/train-data/qwen25_7b_maternity_lora_test_validation.jsonl"
OUTPUT_DIR = "/kaggle/working/qwen25_7b_maternity_qlora"
ADAPTER_DIR = "/kaggle/working/qwen25_7b_maternity_qlora_adapter"
MAX_SEQ_LENGTH = 2048
SEED = 42

PER_DEVICE_BATCH = 1
GRAD_ACCUM = 4 if WORLD_SIZE >= 2 else 8  # T4x2 effective batch = 1*4*2 = 8
EPOCHS = 2
LEARNING_RATE = 1e-4
LORA_R = 16
LORA_ALPHA = 32

if not os.path.exists(TRAIN_DATASET_PATH):
    raise FileNotFoundError(f"Train dataset not found: {TRAIN_DATASET_PATH}")
if VAL_DATASET_PATH and not os.path.exists(VAL_DATASET_PATH):
    raise FileNotFoundError(f"Validation dataset not found: {VAL_DATASET_PATH}")
HF_TOKEN = os.environ.get("HF_TOKEN")
if HF_TOKEN:
    login(token=HF_TOKEN, add_to_git_credential=False)

random.seed(SEED)
torch.manual_seed(SEED)

if IS_MAIN:
    print(f"DDP world size: {WORLD_SIZE}")
    print(f"Local rank: {LOCAL_RANK} | Rank: {RANK}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU {LOCAL_RANK}: {torch.cuda.get_device_name(LOCAL_RANK)}")
    print(f"Train dataset: {TRAIN_DATASET_PATH}")
    print(f"Validation dataset: {VAL_DATASET_PATH or 'auto split from train'}")

# =========================
# Load model + LoRA
# =========================
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
    token=HF_TOKEN,
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

try:
    tokenizer = get_chat_template(
        tokenizer,
        chat_template="qwen-2.5",
        mapping={
            "role": "role",
            "content": "content",
            "user": "user",
            "assistant": "assistant",
            "system": "system",
        },
    )
except Exception as e:
    if IS_MAIN:
        print("Using tokenizer built-in chat template. Detail:", repr(e))

model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=LORA_ALPHA,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=SEED,
    use_rslora=False,
    loftq_config=None,
)

# =========================
# Dataset formatting
# =========================
def read_jsonl_messages(path):
    """Read JSONL manually so PyArrow does not infer mixed metadata schemas."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception as e:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {e}") from e
            messages = row.get("messages", row.get("message"))
            rows.append({"messages": messages, "sample_id": row.get("id", str(line_no))})
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return Dataset.from_list(rows)


def load_and_format_jsonl(path, split_name):
    raw_ds = read_jsonl_messages(path)
    cols = raw_ds.column_names
    message_col = "messages" if "messages" in cols else ("message" if "message" in cols else None)
    if message_col is None:
        raise ValueError(f"Dataset must contain a 'messages' or 'message' column. Found columns: {cols}")

    VALID_ROLES = {"system", "user", "assistant"}

    def normalize_messages(convo):
        if isinstance(convo, str):
            try:
                convo = json.loads(convo)
            except Exception:
                return None
        if isinstance(convo, dict) and "messages" in convo:
            convo = convo["messages"]
        if not isinstance(convo, list):
            return None

        cleaned = []
        has_user = False
        has_assistant = False
        for m in convo:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).strip().lower()
            content = m.get("content", "")
            if role not in VALID_ROLES:
                continue
            if content is None:
                continue
            content = str(content).strip()
            if not content:
                continue
            cleaned.append({"role": role, "content": content})
            has_user = has_user or role == "user"
            has_assistant = has_assistant or role == "assistant"

        if not cleaned or not has_user or not has_assistant:
            return None
        return cleaned

    def to_text_batch(examples):
        texts = []
        valid = []
        for convo in examples[message_col]:
            messages = normalize_messages(convo)
            if messages is None:
                texts.append("")
                valid.append(False)
                continue
            try:
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            except Exception:
                joined = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
                text = joined + tokenizer.eos_token
            if tokenizer.eos_token and not text.endswith(tokenizer.eos_token):
                text += tokenizer.eos_token
            texts.append(text)
            valid.append(True)
        return {"text": texts, "valid": valid}

    formatted = raw_ds.map(
        to_text_batch,
        batched=True,
        remove_columns=cols,
        desc=f"Formatting {split_name} conversations",
    )
    formatted = formatted.filter(lambda x: x["valid"] and len(x["text"].strip()) > 0)
    formatted = formatted.remove_columns(["valid"])
    return formatted

train_dataset = load_and_format_jsonl(TRAIN_DATASET_PATH, "train")
if len(train_dataset) == 0:
    raise RuntimeError("After formatting, train dataset is empty. Check your JSONL messages format.")

if VAL_DATASET_PATH:
    eval_dataset = load_and_format_jsonl(VAL_DATASET_PATH, "validation")
    if len(eval_dataset) == 0:
        eval_dataset = None
else:
    split = train_dataset.train_test_split(test_size=0.05, seed=SEED)
    train_dataset = split["train"]
    eval_dataset = split["test"]

if IS_MAIN:
    print(f"Train samples: {len(train_dataset)}")
    print(f"Eval samples : {0 if eval_dataset is None else len(eval_dataset)}")
    print("Sample text preview:\n", train_dataset[0]["text"][:1000])

# =========================
# Trainer compatibility helper
# =========================
def accepted_kwargs(callable_obj, kwargs):
    sig = inspect.signature(callable_obj)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}

ArgClass = SFTConfig if SFTConfig is not None else TrainingArguments

training_kwargs = dict(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=PER_DEVICE_BATCH,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=GRAD_ACCUM,
    warmup_steps=10,  # about 4-5% warmup for 2 epochs on 1000 samples with effective batch 8
    num_train_epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    fp16=not is_bfloat16_supported(),
    bf16=is_bfloat16_supported(),
    logging_steps=5,
    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="linear",
    seed=SEED,
    report_to="none",
    save_strategy="epoch",
    eval_strategy="epoch" if eval_dataset is not None else "no",
    do_eval=eval_dataset is not None,
    remove_unused_columns=False,
    dataloader_num_workers=0,
    ddp_find_unused_parameters=False if WORLD_SIZE > 1 else None,
)
training_kwargs = {k: v for k, v in training_kwargs.items() if v is not None}

if SFTConfig is not None:
    training_kwargs.update(dict(
        dataset_text_field="text",
        packing=False,
        max_length=MAX_SEQ_LENGTH,
    ))
else:
    training_kwargs.update(dict(
        max_seq_length=MAX_SEQ_LENGTH,
    ))

try:
    args = ArgClass(**accepted_kwargs(ArgClass, training_kwargs))
except TypeError:
    # Compatibility fallback for older Transformers using evaluation_strategy instead of eval_strategy.
    if "eval_strategy" in training_kwargs:
        training_kwargs["evaluation_strategy"] = training_kwargs.pop("eval_strategy")
    args = ArgClass(**accepted_kwargs(ArgClass, training_kwargs))

trainer_kwargs = dict(
    model=model,
    tokenizer=tokenizer,              # old TRL
    processing_class=tokenizer,       # new TRL
    args=args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    packing=False,
)

trainer = SFTTrainer(**accepted_kwargs(SFTTrainer.__init__, trainer_kwargs))

# Prefer learning only from assistant responses instead of memorizing user/system prompts.
try:
    from unsloth.chat_templates import train_on_responses_only
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    if IS_MAIN:
        print("Enabled assistant-response-only loss masking.")
except Exception as e:
    if IS_MAIN:
        print("Could not enable assistant-response-only loss masking; continuing with full-text SFT. Detail:", repr(e))

if IS_MAIN:
    print("Trainer ready. Starting training...")

train_result = trainer.train()

if IS_MAIN:
    print("Training finished.")
    print(train_result.metrics)

if eval_dataset is not None:
    metrics = trainer.evaluate()
    if IS_MAIN:
        eval_loss = metrics.get("eval_loss")
        ppl = math.exp(eval_loss) if eval_loss is not None and eval_loss < 20 else float("inf")
        metrics["perplexity"] = ppl
        print("Eval metrics:", metrics)

# Save adapter/tokenizer. Trainer handles main-process saving in distributed training.
trainer.save_model(ADAPTER_DIR)
if IS_MAIN:
    tokenizer.save_pretrained(ADAPTER_DIR)
    print("Saved LoRA adapter/tokenizer to:", ADAPTER_DIR)

# Make sure rank 0 finishes writing before subprocess exits.
if torch.distributed.is_available() and torch.distributed.is_initialized():
    torch.distributed.barrier()
