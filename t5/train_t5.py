#nohup python3 train_t5.py > nohup_t5.log 2>&1 &
# Jetson compatibility (JetPack 6 torch 2.5 container):
#  - Container ships TF + Keras 3, which transformers rejects -> disable TF.
#  - NVIDIA's Jetson torch is built without torch.distributed, but Seq2SeqTrainer
#    imports FSDP at module level -> stub it (FSDP is never used on one GPU).
#  Requires: transformers<5 (5.x needs torch>=2.6), numpy<2, datasets<4.5.
import os, sys, types
os.environ.setdefault("USE_TF", "0")
import torch
if not torch.distributed.is_available():
    # transformers (FSDP) and accelerate (DTensor) import these unconditionally,
    # only to do isinstance checks -> empty stand-in classes are enough.
    for _mod, _cls in [("torch.distributed.fsdp", "FullyShardedDataParallel"),
                       ("torch.distributed.tensor", "DTensor"),
                       ("torch.distributed._tensor", "DTensor")]:
        _m = types.ModuleType(_mod)
        setattr(_m, _cls, type(_cls, (), {}))
        sys.modules[_mod] = _m

import numpy as np, pandas as pd, evaluate
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq,
                          Seq2SeqTrainingArguments, Seq2SeqTrainer)

CSV = "/home/mechcam/text-to-sign/data/unlock-the-power-of-english-asl-with-aslg-pc12-c/versions/2/train.csv"
MODEL = "t5-small"          # then t5-base / google/flan-t5-base
PREFIX = "translate English to ASL Gloss: "
MAX_LEN = 128

# --- load + clean ---
df = pd.read_csv(CSV, encoding="utf-8-sig").dropna()
for c in ["text", "gloss"]:
    df[c] = df[c].str.replace("\ufeff", "", regex=False).str.strip()
df = df[(df.text != "") & (df.gloss != "")]

ds = Dataset.from_pandas(df, preserve_index=False).train_test_split(test_size=0.04, seed=42)
val_test = ds["test"].train_test_split(test_size=0.5, seed=42)
train_ds, val_ds, test_ds = ds["train"], val_test["train"], val_test["test"]

# --- tokenize ---
tok = AutoTokenizer.from_pretrained(MODEL)
def preprocess(b):
    enc = tok([PREFIX + t for t in b["text"]], max_length=MAX_LEN, truncation=True)
    enc["labels"] = tok(text_target=b["gloss"], max_length=MAX_LEN, truncation=True)["input_ids"]
    return enc
cols = train_ds.column_names
train_ds = train_ds.map(preprocess, batched=True, remove_columns=cols)
val_ds   = val_ds.map(preprocess,   batched=True, remove_columns=cols)

# --- model + metric ---
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)
bleu = evaluate.load("sacrebleu")
def compute_metrics(p):
    preds, labels = p
    preds = np.where(preds != -100, preds, tok.pad_token_id)
    labels = np.where(labels != -100, labels, tok.pad_token_id)
    dp = tok.batch_decode(preds, skip_special_tokens=True)
    dl = tok.batch_decode(labels, skip_special_tokens=True)
    return {"bleu": bleu.compute(predictions=dp, references=[[l] for l in dl])["score"]}

args = Seq2SeqTrainingArguments(
    output_dir="checkpoints/t5-aslg",
    learning_rate=3e-4,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,
    num_train_epochs=5,
    weight_decay=0.01,
    warmup_ratio=0.03,
    bf16=True,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="bleu",
    predict_with_generate=True,
    generation_max_length=MAX_LEN,
    logging_steps=100,
    dataloader_num_workers=4,
    report_to="none",
)

trainer = Seq2SeqTrainer(
    model=model, args=args,
    train_dataset=train_ds, eval_dataset=val_ds.select(range(min(2000, len(val_ds)))),  # generation-based eval is slow
    data_collator=DataCollatorForSeq2Seq(tok, model=model),
    processing_class=tok,     # older transformers versions: tokenizer=tok
    compute_metrics=compute_metrics,
)
trainer.train()
trainer.save_model("models/t5-aslg")
tok.save_pretrained("models/t5-aslg")