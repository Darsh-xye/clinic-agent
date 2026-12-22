"""Fine-tune XLM-RoBERTa base with LoRA to predict the caller's intent.

    uv sync --group train
    uv run python train/train_lora.py

Runs on a CPU (slow, minutes) or a GPU (free Colab T4: see train/lora_colab.ipynb).

- Data: data/intent/train.jsonl (synthetic, de-duplicated against dev and test by
  train/generate_data.py). Dev (data/intent/dev.tsv) picks the best epoch. The test set
  is not read here at all.
- LoRA: the 278M base weights stay frozen. Small low-rank matrices are added to the
  attention's query and value projections and trained with the classification head:
  under 1% of the parameters, so it fits a free GPU and the saved adapter is a few MB.
- Output: models/intent-lora/ (adapter and training_info.json, small enough for git).
"""

import json
import platform
import random
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
from clinic_agent.intent_model import BASE_MODEL, INTENTS, read_jsonl, read_tsv  # noqa: E402

OUT = ROOT / "models" / "intent-lora"
SEED = 42
EPOCHS = 15
BATCH = 16
LR = 5e-4
MAX_LEN = 64


def hardware() -> str:
    if torch.cuda.is_available():
        return f"GPU: {torch.cuda.get_device_name(0)}"
    return f"CPU: {platform.processor() or platform.machine()}, {torch.get_num_threads()} threads"


def batches(rows, tokenizer, shuffle):
    label = {intent: i for i, intent in enumerate(INTENTS)}

    def collate(chunk):
        enc = tokenizer([r["text"] for r in chunk], padding=True, truncation=True,
                        max_length=MAX_LEN, return_tensors="pt")  # fmt: skip
        enc["labels"] = torch.tensor([label[r["intent"]] for r in chunk])
        return enc

    return DataLoader(rows, batch_size=BATCH, shuffle=shuffle, collate_fn=collate)


@torch.no_grad()
def accuracy(model, loader, device) -> float:
    model.eval()
    right = total = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        predicted = model(**{k: v for k, v in batch.items() if k != "labels"}).logits.argmax(-1)
        right += (predicted == batch["labels"]).sum().item()
        total += len(predicted)
    return right / total


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = read_jsonl(ROOT / "data" / "intent" / "train.jsonl")
    dev = read_tsv(ROOT / "data" / "intent" / "dev.tsv")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(INTENTS),
        id2label=dict(enumerate(INTENTS)),
        label2id={intent: i for i, intent in enumerate(INTENTS)},
    )
    lora = LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.1,
                      target_modules=["query", "value"])  # fmt: skip
    model = get_peft_model(model, lora).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"{hardware()}; trainable parameters {trainable:,} of {total:,}")

    train_loader = batches(train, tokenizer, shuffle=True)
    dev_loader = batches(dev, tokenizer, shuffle=False)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    steps = EPOCHS * len(train_loader)
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)

    started = time.perf_counter()
    history, best = [], -1.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            loss_sum += loss.item()
        dev_acc = accuracy(model, dev_loader, device)
        history.append({"epoch": epoch, "train_loss": loss_sum / len(train_loader),
                        "dev_accuracy": dev_acc})  # fmt: skip
        print(f"epoch {epoch}: loss {loss_sum / len(train_loader):.4f}, dev accuracy {dev_acc:.3f}")
        if dev_acc > best:  # keep the epoch that does best on dev
            best = dev_acc
            model.save_pretrained(OUT)  # the adapter only (a few MB); tokenizer = base model's

    info = {
        "base_model": BASE_MODEL,
        "intents": INTENTS,
        "train_examples": len(train),
        "dev_examples": len(dev),
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "learning_rate": LR,
        "lora": {"r": 8, "alpha": 16, "dropout": 0.1, "target_modules": ["query", "value"]},
        "trainable_parameters": trainable,
        "total_parameters": total,
        "hardware": hardware(),
        "training_seconds": round(time.perf_counter() - started),
        "history": history,
        "best_dev_accuracy": best,
        "seed": SEED,
    }
    (OUT / "training_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
