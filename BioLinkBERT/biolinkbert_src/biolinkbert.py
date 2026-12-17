from functools import partial
import math

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed)

from .data import load_blurb_dataset, load_team_dataset
from .metrics import compute_blurb_prf1

# learning rate, số epoch, max length, micro-batch
TEAM = {
    "chemprot": (3e-5, 10, 256, 16),
    "gad": (3e-5, 10, 128, 8),
    "ddi": (2e-5, 5, 256, 16)}

REPRO = {
    "chemprot": (3e-5, 10, 512, 8),
    "gad": (3e-5, 10, 512, 8),
    "ddi": (2e-5, 5, 256, 16)}


def tokenize_batch(batch, tokenizer, max_length):
    return tokenizer(batch["text"], truncation=True, max_length=max_length)


def compute_metrics(eval_pred, num_labels):
    logits = eval_pred.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    return compute_blurb_prf1(
        np.argmax(logits, axis=1), eval_pred.label_ids, num_labels)


def fine_tune(name, output_dir, reproduce=False, seed=42, checkpoint="michiyasunaga/BioLinkBERT-base"):
    set_seed(seed)
    lr, epochs, max_length, micro = (REPRO if reproduce else TEAM)[name]

    loader = load_blurb_dataset if reproduce else load_team_dataset
    dataset, label2id, id2label = loader(name)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=["id", "text"],
        fn_kwargs={"tokenizer": tokenizer, "max_length": max_length})

    num_labels = len(label2id)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, num_labels=num_labels, id2label=id2label, label2id=label2id)

    steps = math.ceil(len(tokenized["train"]) / 32) * epochs
    strategy = "no" if reproduce else "epoch"
    args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=lr,
        num_train_epochs=epochs,
        per_device_train_batch_size=micro,
        gradient_accumulation_steps=32 // micro,
        per_device_eval_batch_size=32,
        warmup_steps=0 if reproduce else round(steps * 0.1),
        weight_decay=0.0 if reproduce else 0.01,
        optim="adamw_torch",
        eval_strategy=strategy,
        save_strategy=strategy,
        load_best_model_at_end=not reproduce,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        dataloader_pin_memory=torch.cuda.is_available(),
        report_to="none",
        seed=seed,
        data_seed=seed)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["dev"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=partial(compute_metrics, num_labels=num_labels))

    trainer.train()
    return trainer, trainer.predict(tokenized["test"])
