# Tạo cửa sổ 85 token quanh hai thực thể, gán từ loại và học Word2Vec trên train

import csv
import re
import subprocess
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "baselines_3" / "data"
SPLITS = ("train", "dev", "test")
MAX_LEN = 85


def read_split(ds: str, split: str) -> list[dict]:
    with (DATA / f"{ds}_{split}.csv").open() as f:
        return list(csv.DictReader(f))

# 2 cái Drug -> phân biệt 2 thực thể
def load_ddi_roles(split: str) -> list[list[int]]:
    suffix = "val" if split == "dev" else split
    with (ROOT / "data" / "raw" / "ddi" / f"ddi_{suffix}.csv").open() as f:
        return [
            [int(g) - 1 for g in re.findall(r"\[E([12])\]", row["text_marked"])]
            for row in csv.DictReader(f)]

def window_indices(n_words: int, anchors: list[list[int]]) -> list[int]:
    left = min(min(group) for group in anchors)
    right = max(max(group) for group in anchors)
    span = right - left + 1
    if span <= MAX_LEN:
        start = max(0, min(left - (MAX_LEN - span) // 2, n_words - MAX_LEN))
        return list(range(start, min(start + MAX_LEN, n_words)))
    refs = anchors[0] + anchors[1]
    nearest = sorted(range(n_words), key=lambda i: min(abs(i - j) for j in refs))
    return sorted(nearest[:MAX_LEN])

# token đã chuẩn hóa + dist(e1, e2)
def tokenize(text: str, roles=None):
    words, anchors = [], [[], []]
    role_iter = iter(roles) if roles is not None else None
    second_entity = "@DISEASE$" if "@DISEASE$" in text else "@GENE$"

    for tok in re.findall(r"@[A-Z-]+\$|[A-Za-z]+(?:[-\'][A-Za-z]+)*|\d+|[^\s]", text):
        if tok == "@CHEM-GENE$":
            anchors[0].append(len(words))
            anchors[1].append(len(words))
            tok = "ChemGene"
        elif tok == "@DRUG$":
            role = next(role_iter)
            anchors[role].append(len(words))
            tok = "DrugA" if role == 0 else "DrugB"
        elif tok in ("@GENE$", "@CHEMICAL$", "@DISEASE$"):
            role = int(tok == second_entity)
            anchors[role].append(len(words))
            tok = tok[1:-1].title()
        elif tok.isdigit():
            tok = "0"
        else:
            tok = tok.lower()
        words.append(tok)

    indices = window_indices(len(words), anchors)
    dist = [
        [i - min(group, key=lambda j: abs(i - j)) for i in indices]
        for group in anchors]
    return [words[i] for i in indices], dist

def vectors(sentences, dim: int):
    model = Word2Vec(
        sentences=sentences, vector_size=dim, min_count=1, window=5, epochs=5, seed=42)
    vocab = {word: i + 2 for i, word in enumerate(model.wv.index_to_key)}
    matrix = np.vstack([
        np.zeros((1, dim), dtype="f"),
        model.wv.vectors.mean(0, keepdims=True),
        model.wv.vectors])
    return vocab, matrix

def tag_pos(docs: dict, tagger: str) -> dict[str, list[str]]:
    unique_sents = list(dict.fromkeys(
        " ".join(words) for _, samples in docs.values() for words, _ in samples))
    output = subprocess.run(
        [tagger], input="\n".join(unique_sents) + "\n",
        text=True, stdout=subprocess.PIPE, check=True).stdout.splitlines()
    return {sent: tags.split() for sent, tags in zip(unique_sents, output)}


def prepare(ds: str, tagger: str):
    docs = {}
    for split in SPLITS:
        rows = read_split(ds, split)
        roles_list = load_ddi_roles(split) if ds == "ddi" else [None] * len(rows)
        samples = [tokenize(row["text"], roles) for row, roles in zip(rows, roles_list)]
        docs[split] = (rows, samples)

    pos_lookup = tag_pos(docs, tagger)

    train_samples = docs["train"][1]
    word_vocab, word_matrix = vectors([words for words, _ in train_samples], 200)
    pos_vocab, pos_matrix = vectors([pos_lookup[" ".join(words)] for words, _ in train_samples], 10)

    neg = "false" if ds == "ddi" else "0"
    labels = [neg] + sorted({row["label"] for row in docs["train"][0]} - {neg})
    data = {"word": word_matrix, "pos": pos_matrix, "classes": np.array(labels)}

    for split, (rows, samples) in docs.items():
        arr = np.zeros((len(rows), MAX_LEN, 4), dtype=np.int32)
        for i, (words, dist) in enumerate(samples):
            tok = arr[i, : len(words)]
            tok[:, 0] = [word_vocab.get(w, 1) for w in words]
            tok[:, 1] = [pos_vocab.get(p, 1) for p in pos_lookup[" ".join(words)]]
            # Dịch khoảng cách [-84, +84] sang [1, 169] (0 cho padding, 85 là vị trí thực thể)
            tok[:, 2:] = np.clip(np.array(dist).T, -84, 84) + MAX_LEN
        data[split] = arr
        if split != "test":
            data[split + "_y"] = np.array([labels.index(row["label"]) for row in rows])
    return data, word_vocab, pos_vocab
