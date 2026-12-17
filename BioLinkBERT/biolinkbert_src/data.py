import json
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict

ROOT = Path(__file__).resolve().parents[1]

GAD_LABELS = {"0": 0, "1": 1}
DDI_TEAM_LABELS = {"false": 0, "advise": 1, "effect": 2, "int": 3, "mechanism": 4}


def load_csv_splits(
    base: Path, files: dict[str, str], text_col: str, label_col: str, label2id: dict[str, int]):
    splits = {}
    for split, filename in files.items():
        df = pd.read_csv(base / filename)
        splits[split] = Dataset.from_dict({
            "id": df["id"].astype(str).tolist(),
            "text": df[text_col].astype(str).tolist(),
            "label": [label2id[str(lbl)] for lbl in df[label_col]]})
    id2label = {idx: lbl for lbl, idx in label2id.items()}
    return DatasetDict(splits), label2id, id2label


def load_jsonl_splits(name: str) -> tuple[DatasetDict, dict[str, int], dict[int, str]]:
    base = ROOT / "data" / "processed" / f"{name}_blurb"
    files = {split: base / f"{split}.json" for split in ("train", "dev", "test")}
    raw = {}
    for split, path in files.items():
        with open(path, "r", encoding="utf-8") as f:
            raw[split] = [json.loads(line) for line in f if line.strip()]

    label_list = sorted({str(r["label"]) for r in raw["train"]})
    assert label_list[0] == "0", f"Expected negative label '0' at index 0, got {label_list}"
    label2id = {lbl: idx for idx, lbl in enumerate(label_list)}
    id2label = {idx: lbl for lbl, idx in label2id.items()}

    splits = {
        split: Dataset.from_dict({
            "id": [str(r["id"]) for r in rows],
            "text": [str(r["sentence"]) for r in rows],
            "label": [label2id[str(r["label"])] for r in rows]})
        for split, rows in raw.items()}
    return DatasetDict(splits), label2id, id2label


def load_team_dataset(name: str) -> tuple[DatasetDict, dict[str, int], dict[int, str]]:
    if name == "gad":
        return load_csv_splits(
            ROOT / "data" / "raw" / "gad",
            {"train": "train.csv", "dev": "val.csv", "test": "test.csv"},
            text_col="text", label_col="labels", label2id=GAD_LABELS)
    if name == "ddi":
        return load_csv_splits(
            ROOT / "data" / "raw" / "ddi",
            {"train": "ddi_train.csv", "dev": "ddi_val.csv", "test": "ddi_test.csv"},
            text_col="text_dummy", label_col="label", label2id=DDI_TEAM_LABELS)
    if name == "chemprot":
        return load_jsonl_splits("chemprot")
    raise ValueError(f"Unsupported dataset: {name}")


def load_blurb_dataset(name: str) -> tuple[DatasetDict, dict[str, int], dict[int, str]]:
    if name in ("chemprot", "ddi"):
        return load_jsonl_splits(name)
    if name == "gad":
        return load_team_dataset("gad")


def baseline_data(name: str):
    dataset, _, labels = load_team_dataset(name)
    frames = [
        pd.DataFrame({
            "id": dataset[split]["id"],
            "text": dataset[split]["text"],
            "label": [labels[i] for i in dataset[split]["label"]]})
        for split in ("train", "dev", "test")]
    return (*frames, labels[0])
