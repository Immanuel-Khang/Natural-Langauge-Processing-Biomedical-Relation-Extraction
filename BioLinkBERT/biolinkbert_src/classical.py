"""TF-IDF + cosine k-NN và Linear SVM theo vùng."""

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

TOKEN_RE = re.compile(r"@[a-z-]+\$|[a-z0-9]+(?:[-'][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return ["<num>" if t.isdigit() else t for t in TOKEN_RE.findall(text.lower())]


def ngrams(seq: list[str], tag: str, n_max: int) -> list[str]:
    out = []
    for n in range(1, n_max + 1):
        for i in range(len(seq) - n + 1):
            phrase = " ".join(seq[i : i + n])
            out.append(f"{tag}:{phrase}")
    return out


def tfidf(analyzer) -> TfidfVectorizer:
    return TfidfVectorizer(analyzer=analyzer, min_df=2, sublinear_tf=True)


def micro_f1(labels, preds, negative):
    tp = sum(y == p and p != negative for y, p in zip(labels, preds))
    pred_pos = sum(p != negative for p in preds)
    gold_pos = sum(y != negative for y in labels)
    return 2 * tp / (pred_pos + gold_pos) if (pred_pos + gold_pos) else 0.0


# TF-IDF + cosine k-NN 

def bow_tokens(text: str) -> list[str]:
    return ngrams(tokenize(text), "W", 2)


def neighbors(mat, y, neg, X, enc, k):
    preds = []
    for start in range(0, mat.shape[0], 128):
        sim = (mat[start : start + 128] @ X.T).toarray()
        top_ids = np.argsort(-sim, axis=1, kind="stable")[:, :k]
        scores = np.zeros((len(top_ids), len(enc.classes_)))
        rows = np.arange(len(top_ids))
        for col in top_ids.T:
            scores[rows, y[col]] += sim[rows, col]
        preds.extend(np.where(scores.max(1) > 0, scores.argmax(1), neg))
    return enc.inverse_transform(preds)


def knn(train, dev, test, negative):
    vec = tfidf(bow_tokens)
    x_train = vec.fit_transform(train.text)
    x_dev = vec.transform(dev.text)
    enc = LabelEncoder()
    y = enc.fit_transform(train.label)
    neg = enc.transform([negative])[0]

    best_score, best_k = -1, None
    for k in (1, 3, 5, 9, 15, 31):
        preds = neighbors(x_dev, y, neg, x_train, enc, k)
        score = micro_f1(dev.label, preds, negative)
        if score > best_score:
            best_score, best_k = score, k

    test_preds = neighbors(vec.transform(test.text), y, neg, x_train, enc, best_k)
    return test_preds, best_k


# Linear SVM (feature-based) 

SVM_GRID = [
    {"C": c, "class_weight": w}
    for c in (0.01, 0.03, 0.1, 0.3, 1, 3)
    for w in (None, "balanced")]
MARKER_RE = re.compile(r"^@[a-z-]+\$$")
WIN = 3  # số token lấy ở cửa sổ trước/sau

def dist_bucket(d: int) -> str:
    for lim, name in ((0, "0"), (2, "1-2"), (5, "3-5"), (10, "6-10"), (20, "11-20")):
        if d <= lim:
            return name
    return ">20"

def segment_features(text: str) -> list[str]:
    toks = tokenize(text)
    pos = [i for i, t in enumerate(toks) if MARKER_RE.match(t)]
    feats = ngrams([t for t in toks if not MARKER_RE.match(t)], "W", 1)

    if len(pos) >= 2:
        i, j = pos[0], pos[1]
        mid = toks[i + 1 : j]
        feats += (
            ngrams(toks[max(0, i - WIN) : i], "L", 2)
            + ngrams(mid, "M", 3)
            + ngrams(toks[j + 1 : j + 1 + WIN], "R", 2))
        feats += [f"TYPES:{toks[i]}>{toks[j]}", f"DIST:{dist_bucket(len(mid))}"]
        feats += [f"NMARK_BETWEEN:{sum(1 for t in mid if MARKER_RE.match(t))}"]
        if len(mid) <= 4:
            feats.append(f"MID_FULL:{' '.join(mid)}")
    elif len(pos) == 1:  # ChemProt @CHEM-GENE$: một thực thể vừa là hóa chất vừa là gene
        i = pos[0]
        feats += (
            [f"SINGLE:{toks[i]}"]
            + ngrams(toks[max(0, i - WIN) : i], "L", 2)
            + ngrams(toks[i + 1 : i + 1 + WIN], "R", 2))
    return feats


def linear(train, dev, test, negative, seed=42):
    vectorizer = tfidf(segment_features)
    x_train = vectorizer.fit_transform(train.text)
    x_dev = vectorizer.transform(dev.text)

    best, chosen, fitted = -1, None, None
    for params in SVM_GRID:
        classifier = LinearSVC(max_iter=20000, random_state=seed, **params)
        classifier.fit(x_train, train.label)
        score = micro_f1(dev.label, classifier.predict(x_dev), negative)
        if score > best:
            best, chosen, fitted = score, params, classifier
    return fitted.predict(vectorizer.transform(test.text)), chosen
