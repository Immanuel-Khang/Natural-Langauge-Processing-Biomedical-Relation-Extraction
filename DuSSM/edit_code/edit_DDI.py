#!/usr/bin/env python
"""
DuSSM-style relation classifier for DDI-2013 -- re-run with a fair protocol.

Without --variant, keep the original edited DDI architecture. Explicit
--variant plain/dussm selects the encoder comparison notebook's architecture.

Changes relative to CNN_transformer-mamba.py:
  1. NO selection on the test set. Checkpoint and threshold are chosen on DEV.
     The test set is evaluated once per seed.
  2. NO silent Mamba fallback. If mamba_ssm is missing, the run stops with an error.
  3. Reports positive-class micro P/R/F1, positive-class Macro-4 F1,
     and paper-style Macro-5 F1.
  4. Uses one configurable random seed.
  5. Keeps the original CNN + Mamba architecture.
  6. Validates all entity markers and preserves them during truncation.
  7. Optional fp16, dynamic padding, and leakage report.

Preprocessing and output:
  * Projection: Linear + GELU, following paper Eq. 2.
  * Entity blinding replaces entity surface text with @DRUG$ while preserving
    the entity markers. @DRUG$ is tokenized normally, not registered as special.
  * --tag distinguishes output files between runs.

Architecture and training settings:
  * Projection dimension: 256
  * CNN kernel size: 3
  * Mamba: d_model=256, d_state=16, d_conv=4, expand=2
  * Fusion: CNN/Mamba representations at entity start markers + original CLS
  * Focal loss gamma=2, class weights [1, 2.5, 2.5, 2.5, 3]
  * BERT layers 0-5 and embeddings frozen
  * AdamW, weight decay 0.01, 10% warmup
"""

import argparse
import hashlib
import json
import os
import random
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    classification_report,
)
from tqdm.auto import tqdm
from transformers import (
    AutoModel,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


try:
    from mamba_ssm import Mamba
except ImportError:
    Mamba = None


# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

LABEL_MAP = {
    'DDI-false': 0,
    'DDI-effect': 1,
    'DDI-mechanism': 2,
    'DDI-advise': 3,
    'DDI-int': 4,
}

CLASS_ORDER = list(LABEL_MAP.keys())
POS = [1, 2, 3, 4]

MARKERS = ['[E1]', '[/E1]', '[E2]', '[/E2]']
BLIND_TOKEN = '@DRUG$'

CLASS_WEIGHTS = [1.0, 2.5, 2.5, 2.5, 3.0]
DROPOUT = 0.3
PATIENCE = 6
LR_BERT = 2e-5
LR_HEAD = 1e-4
LR_MARKERS = 1e-3
WEIGHT_DECAY = 1e-2


# ------------------------------------------------------------------
# Text preprocessing
# ------------------------------------------------------------------

def clean_tag_spaces(text):
    """
    Remove whitespace immediately inside entity boundaries.

    Preserve whitespace outside the markers so surrounding words
    do not accidentally become concatenated.
    """
    text = re.sub(r'(\[E\d+\])\s+', r'\1', text)
    text = re.sub(r'\s+(\[/E\d+\])', r'\1', text)
    return text


_MARKER_SPLIT = re.compile(r'(\[/?E[12]\])')


def blind_entities(text):
    """Blind entity surface text while preserving all four entity markers.

    Supports nested and crossing/overlapping E1/E2 spans. Text is assigned
    to the innermost currently open entity; each entity receives one token.
    """
    parts = _MARKER_SPLIT.split(text)
    expected = ['[/E1]', '[/E2]', '[E1]', '[E2]']
    if sorted(parts[1::2]) != expected:
        raise ValueError(
            f'Expected exactly one of each [E1] [/E1] [E2] [/E2]: {text}'
        )

    stack = []
    done = {'E1': False, 'E2': False}
    out = []

    for i, piece in enumerate(parts):
        if i % 2 == 0:
            # Ordinary text: preserve it outside entities. Inside an entity,
            # retain only the first text segment as the generic placeholder.
            if not stack:
                out.append(piece)
            elif not done[stack[-1]]:
                out.append(BLIND_TOKEN)
                done[stack[-1]] = True
        else:
            name = piece.strip('[]/')
            if piece.startswith('[/'):
                if name not in stack:
                    raise ValueError(f'Closing {piece} without opening: {text}')
                if not done[name]:
                    # Handles empty spans and outer spans containing only a
                    # nested entity.
                    out.append(BLIND_TOKEN)
                    done[name] = True
                stack.remove(name)
            else:
                stack.append(name)
            out.append(piece)

    if stack:
        raise ValueError(f'Unclosed entity marker(s) {stack}: {text}')

    return ''.join(out)

def strip_tags(text):
    """Normalize text for sentence-overlap checks."""
    return re.sub(r'\s+', ' ', re.sub(r'\[/?E\d+\]', ' ', text)).strip().lower()


def crop_window(body_len, marker_positions, win):
    if body_len <= win:
        return 0

    lo = min(marker_positions)
    hi = max(marker_positions)

    if hi - lo + 1 > win:
        raise ValueError(
            f'Entity markers span {hi - lo + 1} tokens, '
            f'but the available window is only {win} tokens.'
        )

    # Valid window starts must retain both the first and last marker.
    min_start = max(0, hi - win + 1)
    max_start = min(lo, body_len - win)

    if min_start > max_start:
        raise ValueError('Could not find a truncation window retaining all entity markers.')

    center = (lo + hi) // 2
    desired_start = center - win // 2

    return min(max(desired_start, min_start), max_start)

# ------------------------------------------------------------------
# Dataset
# ------------------------------------------------------------------

class DDIDataset(Dataset):
    """
    Tokenizes the dataset once and stores unpadded token IDs.
    Dynamic padding is performed by the collate function.
    """

    def __init__(self, df, tokenizer, max_len, name=''):
        marker_ids = {marker: tokenizer.convert_tokens_to_ids(marker) for marker in MARKERS}
        cls_id = tokenizer.cls_token_id
        sep_id = tokenizer.sep_token_id

        if cls_id is None or sep_id is None:
            raise ValueError('Tokenizer must define CLS and SEP token IDs.')

        if max_len < 3:
            raise ValueError('max_len must be at least 3.')

        df = df.reset_index(drop=True)
        texts = [clean_tag_spaces(str(s)) for s in df['sentence']]
        texts = [blind_entities(text) for text in texts]

        all_ids = tokenizer(texts,add_special_tokens=True)['input_ids']
        token_lengths = [len(ids) for ids in all_ids]
        print(
            f'[{name}] tokenized lengths: '
            f'min={min(token_lengths)} '
            f'max={max(token_lengths)} '
            f'mean={np.mean(token_lengths):.1f}'
        )

        self.items = []
        n_trunc = 0

        for i, ids in enumerate(all_ids):
            # Validate that every marker occurs exactly once.
            positions = {}

            for marker, marker_id in marker_ids.items():
                found = [j for j, token_id in enumerate(ids) if token_id == marker_id]

                if len(found) != 1:
                    raise ValueError(
                        f'[{name}] row {i}: expected exactly one {marker}, '
                        f'found {len(found)}.'
                    )

                positions[marker] = found[0]

            # Validate entity marker order.
            if not (positions['[E1]'] < positions['[/E1]'] and positions['[E2]'] < positions['[/E2]']):
                raise ValueError(
                    f'[{name}] row {i}: invalid entity marker order.'
                )

            e1 = positions['[E1]']
            e2 = positions['[E2]']

            if len(ids) > max_len:
                n_trunc += 1
                body = ids[1:-1]
                win = max_len - 2

                # Convert marker positions to body-relative positions.
                body_marker_positions = [positions[m] - 1 for m in MARKERS]

                start = crop_window(len(body), body_marker_positions, win,)

                body = body[start:start + win]

                # Verify all markers survived truncation.
                for marker, marker_id in marker_ids.items():
                    if marker_id not in body:
                        raise ValueError(f'[{name}] row {i}: truncation removed {marker}.')

                e1_new = e1 - 1 - start
                e2_new = e2 - 1 - start
                ids = [cls_id] + body + [sep_id]
                e1 = e1_new + 1
                e2 = e2_new + 1

            self.items.append({
                'ids': ids,
                'e1': e1,
                'e2': e2,
                'label': LABEL_MAP[df['label'].iloc[i]],
            })

        lens = [len(item['ids']) for item in self.items]

        print(
            f'[{name}] n={len(self.items)} '
            f'mean_len={np.mean(lens):.1f} '
            f'max_len={max(lens)} '
            f'truncated={n_trunc}'
        )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collate(pad_id):

    def collate(batch):
        L = max(len(item['ids']) for item in batch)
        ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)

        for i, item in enumerate(batch):
            n = len(item['ids'])

            if n > L:
                raise ValueError(f'Sequence length {n} exceeds padding length {L}.')

            ids[i, :n] = torch.tensor(item['ids'])
            mask[i, :n] = 1

        return {
            'input_ids': ids,
            'attention_mask': mask,
            'e1_pos': torch.tensor([item['e1'] for item in batch]),
            'e2_pos': torch.tensor([item['e2'] for item in batch]),
            'labels': torch.tensor([item['label'] for item in batch]),
        }

    return collate


# ------------------------------------------------------------------
# Leakage report
# ------------------------------------------------------------------

def leakage_report(tr, dv, te):
    sets = {name: set(strip_tags(s)for s in df['sentence']) for name, df in (('train', tr),('dev', dv),('test', te))}

    out = {f'{a}&{b}_sentences': len(sets[a] & sets[b]) for a, b in (('train', 'dev'), ('train', 'test'),('dev', 'test'))}

    if all('doc_id' in df.columns for df in (tr, dv, te)):
        docs = {name: set(df['doc_id']) for name, df in (('train', tr), ('dev', dv), ('test', te))}

        out.update({
            f'{a}&{b}_doc_ids': len(docs[a] & docs[b])
            for a, b in (('train', 'dev'), ('train', 'test'), ('dev', 'test'))
        })

    print('Leakage check (counts of shared items; ideally all 0):')

    for key, value in out.items():
        suffix = '  (CHECK)' if value else ''
        print(f'   {key}: {value}{suffix}')

    return out


# ------------------------------------------------------------------
# Model
# ------------------------------------------------------------------

class MarkerEmbeddingAdapter(nn.Module):
    """Learn small embedding adjustments for only the entity marker tokens."""

    def __init__(self, embedding, marker_ids):
        super().__init__()
        self.embedding = embedding
        self.register_buffer(
            'marker_ids', torch.tensor(marker_ids, dtype=torch.long), persistent=False
        )
        self.delta = nn.Parameter(torch.zeros(len(marker_ids), embedding.embedding_dim))

    def forward(self, input_ids):
        base = self.embedding(input_ids)
        matches = input_ids.unsqueeze(-1).eq(self.marker_ids).to(base.dtype)
        return base + matches @ self.delta.to(base.dtype)


class Permute(nn.Module):
    """Permute tensor dimensions inside an nn.Sequential block."""

    def __init__(self, *dims):
        super().__init__()
        self.dims = dims

    def forward(self, x):
        return x.permute(*self.dims)


class RelModel(nn.Module):

    def __init__(self, model_path, vocab_size, dropout, marker_ids, variant=None):
        super().__init__()
        self.variant = variant

        if variant != 'plain' and Mamba is None:
            raise ImportError(
                "DuSSM requires mamba_ssm. Install it with: "
                "pip install causal-conv1d mamba-ssm --no-build-isolation."
            )
        if variant != 'plain' and not torch.cuda.is_available():
            raise RuntimeError('mamba_ssm kernels require a CUDA GPU.')

        self.bert = AutoModel.from_pretrained(model_path)

        # Include all registered special tokens in the embedding matrix.
        self.bert.resize_token_embeddings(vocab_size)
        embeddings = self.bert.get_input_embeddings()
        if variant is None:
            self.bert.set_input_embeddings(MarkerEmbeddingAdapter(embeddings, marker_ids))
        else:
            # The notebook learns four replacement vectors outside frozen BERT.
            self.new_start = vocab_size - len(marker_ids)
            if sorted(marker_ids) != list(range(self.new_start, vocab_size)):
                raise ValueError('Expected the four markers at the end of the vocabulary.')
            old = embeddings.weight.detach()[:self.new_start]
            noise = torch.randn(len(marker_ids), old.size(1), device=old.device)
            self.new_tok_emb = nn.Parameter(
                (old.mean(0) + 0.1 * old.std(0) * noise).to(old.dtype)
            )

        H = self.bert.config.hidden_size # Hidden size 
        P = 256 # projection

        # Paper Eq. 2: Linear projection followed by GELU.
        
        self.projector = nn.Sequential(
            nn.Linear(H, P),
            nn.GELU(),
        )
        
        ent_dim = P
        if variant != 'plain':
            norm = [Permute(0, 2, 1), nn.LayerNorm(P)] if variant is None else [nn.BatchNorm1d(P)]
            self.cnn_branch = nn.Sequential(
                nn.Conv1d(P, P, kernel_size=3, padding=1),
                *norm,
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.mamba = Mamba(d_model=P, d_state=16, d_conv=4, expand=2)
            self.norm_mamba = nn.LayerNorm(P)
            ent_dim = 2 * P

        self.classifier = nn.Sequential(
            nn.Linear(H + 2 * ent_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, len(LABEL_MAP)),
        )

    def encode(self, input_ids, attention_mask):
        if self.variant is None:
            return self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

        emb = self.bert.get_input_embeddings()(input_ids)
        idx = (input_ids - self.new_start).clamp(min=0)
        emb = torch.where(
            (input_ids >= self.new_start).unsqueeze(-1),
            self.new_tok_emb[idx].to(emb.dtype),
            emb,
        )
        return self.bert(inputs_embeds=emb, attention_mask=attention_mask).last_hidden_state

    def forward(self, input_ids, attention_mask, e1_pos, e2_pos):
        h = self.encode(input_ids, attention_mask)

        # Original BERT CLS representation.
        cls = h[:, 0]

        # Project the complete sequence.
        x = self.projector(h)
        if self.variant == 'plain':
            seq = x.float()
        else:
            # Only the original edited DDI model masks the projection and branches.
            if self.variant is None:
                mask = attention_mask.unsqueeze(-1).to(dtype=x.dtype)
                x = x * mask
            cnn_out = self.cnn_branch(x.transpose(1, 2))
            if self.variant == 'dussm':
                cnn_out = cnn_out.transpose(1, 2)
            with torch.autocast(device_type='cuda', enabled=False):
                mamba_out = self.norm_mamba(self.mamba(x.float().contiguous()))
            if self.variant is None:
                cnn_out = cnn_out * mask
                mamba_out = mamba_out * mask.float()
            seq = torch.cat((cnn_out.float(), mamba_out), dim=2)
        b = torch.arange(x.size(0), device=x.device)

        # Extract representations at the two entity start markers.
        e1_repr = seq[b, e1_pos]
        e2_repr = seq[b, e2_pos]

        feats = torch.cat([cls.float(),e1_repr,e2_repr,],dim=1)

        return self.classifier(feats)

# ------------------------------------------------------------------
# Loss
# ------------------------------------------------------------------

class FocalLoss(nn.Module):

    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()

        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):

        ce = F.cross_entropy(logits,targets,reduction='none')

        loss = ((1 - torch.exp(-ce)) ** self.gamma) * ce

        if self.alpha is not None:
            loss = loss * self.alpha.to(logits.device)[targets]

        return loss.mean()

# ------------------------------------------------------------------
# Freezing BERT layers
# ------------------------------------------------------------------

def freeze_lower(model, n_frozen=6):

    for name, param in model.bert.named_parameters():
        if name.startswith('embeddings'):
            param.requires_grad = False

        elif name.startswith('encoder.layer.'):
            layer_id = int(name.split('.')[2])

            if layer_id < n_frozen:
                param.requires_grad = False

# ------------------------------------------------------------------
# Metrics and threshold selection
# ------------------------------------------------------------------

def compute_metrics(y_true, y_pred):

    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=POS, average='micro', zero_division=0,)

    p5, r5, f5, _ = precision_recall_fscore_support(y_true, y_pred,
        labels=[0, 1, 2, 3, 4],
        average='macro',
        zero_division=0,
    )

    return {
        'micro_P': p,
        'micro_R': r,
        'micro_F1': f,

        'macro4_F1': f1_score(y_true, y_pred, labels=POS, average='macro', zero_division=0),

        'macro5_P': p5,
        'macro5_R': r5,
        'macro5_F1': f5,
    }


def distance_report(dataset, y_true, y_pred):
    """Notebook test micro-F1 by token distance between the opening markers."""
    distances = np.array([abs(item['e1'] - item['e2']) for item in dataset.items])
    report = {}
    for lower, upper in ((0, 10), (10, 25), (25, 50), (50, np.inf)):
        mask = (distances > lower) & (distances <= upper)
        name = f'{lower + 1}-{upper}' if np.isfinite(upper) else f'>{lower}'
        report[name] = {
            'n': int(mask.sum()),
            'n_pos': int((y_true[mask] != 0).sum()),
            'micro_F1': compute_metrics(y_true[mask], y_pred[mask])['micro_F1'] if mask.any() else None,
        }
    return report


def apply_threshold(probs, t):
    """
    Predict DDI-false if P(False) > threshold.
    Otherwise predict the most probable positive DDI class.
    """
    return np.where(probs[:, 0] > t, 0, np.argmax(probs[:, 1:], axis=1) + 1)

def tune_threshold(probs, y):

    best_t = None
    best_f = -1.0

    for t in np.arange(0.30, 0.951, 0.05):

        predictions = apply_threshold(probs, t)

        f = compute_metrics(y, predictions)['micro_F1']

        if f > best_f:
            best_t = round(float(t), 2)
            best_f = f

    return best_t, best_f

# ------------------------------------------------------------------
# Training utilities
# ------------------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_dev(batch, dev):

    return [batch[key].to(dev)
        for key in ('input_ids', 'attention_mask', 'e1_pos', 'e2_pos')
    ]

@torch.no_grad()
def predict_probs(model, loader, dev, amp):

    model.eval()

    probs = []
    ys = []

    for batch in loader:

        with torch.autocast(device_type=dev.type,dtype=torch.float16, enabled=amp):
            logits = model(*to_dev(batch, dev))

        probs.append(torch.softmax(logits.float(),dim=1).cpu().numpy())
        ys.append(batch['labels'].numpy())

    return (np.concatenate(probs), np.concatenate(ys))


def make_scaler(amp):

    try:
        return torch.amp.GradScaler('cuda', enabled=amp,)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=amp)

# ------------------------------------------------------------------
# One seed
# ------------------------------------------------------------------

def run_seed(seed, args, tok, loaders, dev, amp):

    train_loader, dev_loader, test_loader = loaders

    print(
        f'\n=== run={args.tag} '
        f'seed={seed} '
        f'dropout={args.dropout} '
        f'lr_bert={args.lr} '
        f'entity_blinding=True ==='
    )

    set_seed(seed)

    marker_ids = [tok.convert_tokens_to_ids(marker) for marker in MARKERS]
    model = RelModel(args.model_path, len(tok), args.dropout, marker_ids, args.variant).to(dev)

    freeze_lower(model)
    if args.variant is None:
        model.bert.get_input_embeddings().delta.requires_grad_(True)

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    n_all = sum(p.numel() for p in model.parameters())

    print(f'params: total={n_all / 1e6:.1f}M ' f'trainable={n_train / 1e6:.1f}M')

    bert_p = [p for p in model.bert.parameters() if p.requires_grad]

    head_p = [
        p for name, p in model.named_parameters()
        if not name.startswith('bert.') and name != 'new_tok_emb' and p.requires_grad
    ]
    groups = [{'params': bert_p, 'lr': args.lr}, {'params': head_p, 'lr': LR_HEAD}]
    if args.variant is not None:
        groups.append({'params': [model.new_tok_emb], 'lr': LR_MARKERS, 'weight_decay': 0.0})
    opt = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)

    total = len(train_loader) * args.epochs

    sched = get_linear_schedule_with_warmup(opt,int(0.1 * total), total)

    crit = FocalLoss(2.0, torch.tensor(CLASS_WEIGHTS, dtype=torch.float32))

    scaler = make_scaler(amp)

    best_f = -1.0
    best_state = None
    bad = 0
    hist = []

    # training loop
    for ep in range(args.epochs):
        t0 = time.time()
        model.train()

        loss_sum = 0.0
        n_b = 0
        for batch in tqdm(train_loader, desc=f'ep{ep + 1}', leave=False):

            opt.zero_grad(set_to_none=True)

            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                logits = model(*to_dev(batch, dev))

            loss = crit(logits.float(),batch['labels'].to(dev),)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)

            nn.utils.clip_grad_norm_(model.parameters(),1.0,)
            scaler.step(opt)
            scaler.update()
            sched.step()

            loss_sum += loss.item()
            n_b += 1

        # DEV evaluation only.
        dev_probs, dev_y = predict_probs(model, dev_loader, dev, amp)

        dev_metrics = compute_metrics(dev_y, dev_probs.argmax(1))

        hist.append({
            'epoch': ep + 1,
            'train_loss': loss_sum / max(n_b, 1),
            'dev_micro_F1': dev_metrics['micro_F1'],
        })

        print(
            f"ep{ep + 1}: "
            f"loss={hist[-1]['train_loss']:.4f} "
            f"dev micro-F1(argmax)="
            f"{dev_metrics['micro_F1']:.4f} "
            f"({time.time() - t0:.0f}s)"
        )

        # Select checkpoint using DEV only.
        if dev_metrics['micro_F1'] > best_f:

            best_f = dev_metrics['micro_F1']
            bad = 0

            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

        else:

            bad += 1

            if bad >= PATIENCE:
                print('early stop')
                break

    if best_state is None:
        raise RuntimeError('No model checkpoint was selected.')

    model.load_state_dict(best_state)

    # ------------------------- threshold selection on DEV

    dev_probs, dev_y = predict_probs(model, dev_loader, dev, amp)

    thr, dev_thr_f = tune_threshold(dev_probs, dev_y)

    # final TEST evaluation
    # Test is evaluated once after checkpoint and threshold selection.
    test_probs, test_y = predict_probs(model, test_loader, dev, amp)

    res = {
        'seed': seed,
        'variant': args.variant or 'dussm',
        'threshold_from_dev': thr,
        'dev_micro_F1_argmax': best_f,
        'dev_micro_F1_thresholded': dev_thr_f,

        'test_argmax': compute_metrics(test_y, test_probs.argmax(1)),
        'test_thresholded': compute_metrics(test_y, apply_threshold(test_probs, thr)),

        'history': hist,
        'params_total': n_all,
        'params_trainable': n_train,
    }

    if args.variant is not None:
        res['distance_report'] = distance_report(test_loader.dataset, test_y, test_probs.argmax(1))

    pred_thr = apply_threshold(test_probs, thr)

    res['confusion_matrix_thresholded'] = confusion_matrix(
        test_y,
        pred_thr,
        labels=[0, 1, 2, 3, 4],
    ).tolist()

    res['report_thresholded'] = classification_report(
        test_y, pred_thr, labels=list(LABEL_MAP.values()), target_names=CLASS_ORDER,
        digits=4, zero_division=0,
    )

    for tag in ('test_argmax', 'test_thresholded'):

        m = res[tag]

        print(
            f"{tag}: "
            f"micro P/R/F1 = "
            f"{m['micro_P']:.4f}/"
            f"{m['micro_R']:.4f}/"
            f"{m['micro_F1']:.4f} | "
            f"macro4 F1 = {m['macro4_F1']:.4f} | "
            f"macro5 F1 (paper-style) = "
            f"{m['macro5_F1']:.4f}"
        )

    print(f'threshold (from dev) = {thr}')

    output_tag = args.tag

    np.save(
        os.path.join(args.out_dir, f'{output_tag}_seed{seed}_test_probs.npy'),
        test_probs,
    )

    np.save(
        os.path.join(args.out_dir, 'test_labels.npy'),
        test_y,
    )

    del model, opt, best_state

    if torch.cuda.is_available(): torch.cuda.empty_cache()

    return res


# ------------------------------------------------------------------
# Results summary
# ------------------------------------------------------------------

def summarize(results, key):

    names = [
        'micro_P',
        'micro_R',
        'micro_F1',
        'macro4_F1',
        'macro5_F1',
    ]

    out = {}

    for name in names:

        values = np.array([result[key][name] for result in results])

        out[name] = (
            float(values.mean()),
            float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        )

    return out


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def data_fingerprint(data_dir):
    """Identify the splits so runs on different DDI releases stay separate."""
    digest = hashlib.sha256()
    for split in ('train', 'dev', 'test'):
        with open(os.path.join(data_dir, split + '.tsv'), 'rb') as stream:
            digest.update(stream.read().replace(b'\r\n', b'\n'))
    return digest.hexdigest()


def main(argv=None):

    ap = argparse.ArgumentParser()

    ap.add_argument('--data_dir',default='./data/ddi2013ms-yz')
    ap.add_argument('--model_path', default='microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext')
    ap.add_argument('--out_dir', default='/kaggle/working/results' if os.path.exists('/kaggle') else './results')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--max_len', type=int, default=300)
    ap.add_argument('--dropout', type=float, default=DROPOUT)
    ap.add_argument('--lr', type=float, default=LR_BERT, help='BERT learning rate')
    ap.add_argument('--variant', choices=('plain', 'dussm'),
                    help='Use the 2x2 notebook architecture and trainable marker vectors.')
    ap.add_argument('--tag', help='Run name used for output files')

    args = ap.parse_args(argv)
    args.tag = args.tag or (f'encoder_{args.variant}' if args.variant else 'dussm')

    os.makedirs(args.out_dir, exist_ok=True)

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    amp = dev.type == 'cuda'

    print(f'device={dev} amp={amp} architecture={args.variant or "original edit_DDI"} seed={args.seed}')

    # ------------------------- tokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path)
    tok.add_special_tokens({'additional_special_tokens': MARKERS})

    # Confirm that every registered special token maps to exactly one token ID.
    for special in MARKERS:
        token_id = tok.convert_tokens_to_ids(special)
        encoded = tok.encode(special, add_special_tokens=False)

        if len(encoded) != 1 or encoded[0] != token_id:
            raise ValueError(
                f'{special} was not registered as a single special token.'
            )

    print('Special token IDs:', {s: tok.convert_tokens_to_ids(s) for s in MARKERS})

    # ------------------------- data

    def read_tsv(name):
        return pd.read_csv(os.path.join(args.data_dir, name), sep='\t')

    fingerprint = data_fingerprint(args.data_dir)
    tr = read_tsv('train.tsv')
    dv = read_tsv('dev.tsv')
    te = read_tsv('test.tsv')

    print(f'rows: train={len(tr)} dev={len(dv)} test={len(te)}')

    for name, df in (('train', tr), ('dev', dv), ('test', te)):
        print(name, dict(df['label'].value_counts()))

    example = clean_tag_spaces(str(tr['sentence'].iloc[0]))
    print('example input  :', example[:160])
    print('after blinding :', blind_entities(example)[:160])
    leak = leakage_report(tr, dv, te)

    # ------------------------- DataLoaders
    coll = make_collate(tok.pad_token_id)

    def make_loader(df, name, shuffle):
        dataset = DDIDataset(df, tok, args.max_len, name)

        return DataLoader(
            dataset, 
            batch_size=args.batch_size, 
            shuffle=shuffle,
            drop_last=shuffle,
            collate_fn=coll,
            pin_memory=dev.type == 'cuda'
        )

    loaders = (make_loader(tr, 'train', True), make_loader(dv, 'dev', False), make_loader(te, 'test', False))

    # ------------------------- runs

    results = [run_seed(args.seed, args, tok, loaders, dev, amp)]

    # ------------------------- summary

    summary = {
        'variant': args.variant or 'dussm',
        'args': vars(args),
        'data_sha256': fingerprint,
        'split_sizes': {'train': len(tr), 'dev': len(dv), 'test': len(te)},
        'leakage': leak,

        'test_thresholded_mean_std': summarize(results, 'test_thresholded'),
        'test_argmax_mean_std': summarize(results, 'test_argmax'),

        'runs': results,
    }

    output_tag = args.tag

    summary_path = os.path.join(args.out_dir, f'summary_{output_tag}.json')

    # A completed summary is also the grid's signal to skip this seed.
    with open(summary_path + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, default=float)
    os.replace(summary_path + '.tmp', summary_path)

    for key, label in (('test_argmax_mean_std','ARGMAX (primary)'), ('test_thresholded_mean_std', 'threshold chosen on DEV')):
        print(
            f'\n##### {output_tag}: '
            f'mean +- std over {len(results)} seed(s), '
            f'test, {label}'
        )

        for metric, (mean, std) in summary[key].items():
            print(f'  {metric:10s} ' f'{100 * mean:6.2f} ' f'+- {100 * std:4.2f}')

    print('Saved:', summary_path)


if __name__ == '__main__':
    main()
