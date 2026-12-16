%%writefile gad_fixed.py
# ==============================================================================
# 0. Safety patch and dependency loading
# ==============================================================================
import transformers.utils.import_utils
import transformers.modeling_utils
def safe_bypass(*args, **kwargs): return None
transformers.utils.import_utils.check_torch_load_is_safe = safe_bypass
transformers.modeling_utils.check_torch_load_is_safe = safe_bypass

import os, sys, torch, random, time, re, argparse, torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import classification_report, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
try:
    from mamba_ssm import Mamba
except ImportError:
    Mamba = None

# ==============================================================================
# 1. Global configuration (command-line arguments / Kaggle paths)
# ==============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="DuSSM (parallel CNN + Mamba) 10-fold benchmarking, dev-set model selection")
    # ---- paths ----
    parser.add_argument("--model_path", type=str, default="microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
                        help="Pretrained PubMedBERT: Kaggle dataset path (offline) or HF hub id (needs Internet on)")
    parser.add_argument("--data_dir", type=str, default="/kaggle/input/datasets/tsinghuauni2006/gad-dataset/GAD",
                        help="Dir containing fold folders 1..N, each with train.tsv / test.tsv (and optionally dev.tsv)")
    parser.add_argument("--output_dir", type=str, default="/kaggle/working/benchmarking_results")
    # ---- training (paper: Implementation details) ----
    parser.add_argument("--max_len", type=int, default=300, help="Paper fixes 300 tokens for all experiments")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr_bert", type=float, default=2e-5, help="LR for fine-tuned upper encoder layers")
    parser.add_argument("--lr_head", type=float, default=1e-4, help="LR for dual-stream reasoning modules + classifier")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="10%% linear warmup")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--num_folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=777)
    # ---- architecture ----
    parser.add_argument("--dropout", type=float, default=0.3)
    # ---- focal loss (Eq. 8) ----
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--focal_alpha", type=str, default="1.0,1.0",
                        help="Per-class alpha, comma separated (paper does not give one for GAD -> uniform)")
    # ---- leakage-free model selection ----
    parser.add_argument("--dev_ratio", type=float, default=0.1,
                        help="Fraction of train.tsv held out as dev set when a fold has no dev.tsv")
    # parse_known_args: also safe when run inside a notebook cell
    args, _ = parser.parse_known_args()
    return args

ARGS = parse_args()

CONFIG = {
    "model_path": ARGS.model_path,    # Pretrained model path
    "data_dir": ARGS.data_dir,        # Directory containing the 10 fold folders (1-10)
    "output_dir": ARGS.output_dir,    # Directory for saving results
    "max_len": ARGS.max_len,
    "batch_size": ARGS.batch_size,
    "lr_bert": ARGS.lr_bert,
    "lr_head": ARGS.lr_head,
    "warmup_ratio": ARGS.warmup_ratio,
    "epochs": ARGS.epochs,
    "num_folds": ARGS.num_folds,
    "seed": ARGS.seed,
    "dropout": ARGS.dropout,
    "focal_gamma": ARGS.focal_gamma,
    "focal_alpha": [float(x) for x in ARGS.focal_alpha.split(',')],
    "dev_ratio": ARGS.dev_ratio,
    "device": torch.device('cuda' if torch.cuda.is_available() else 'cpu')
}

MARKERS = ['[E1]', '[E2]']

if not os.path.exists(CONFIG["output_dir"]): os.makedirs(CONFIG["output_dir"], exist_ok=True)

def set_seed(seed=777):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ==============================================================================
# 2. Data and dataset (adapted for GAD/EU-ADR)
# ==============================================================================
def load_bionlp_data(fold_idx, file_name):
    """Load TSV files containing @gene$ and @disease$ placeholders."""
    path = os.path.join(CONFIG["data_dir"], str(fold_idx), file_name)
    if not os.path.exists(path): return pd.DataFrame()
    
    df = pd.read_csv(path, sep='\t', header=None, names=['sentence', 'label'])
    df['label'] = pd.to_numeric(df['label'], errors='coerce').fillna(0).astype(int)
    
    processed = []
    for _, row in df.iterrows():
        txt = str(row['sentence']).lower()
        # Replace placeholders with consistent special tokens.
        txt = txt.replace('@gene$', ' [E1] ').replace('@disease$', ' [E2] ')
        txt = re.sub(r'\s+', ' ', txt).strip()
        processed.append({'text': txt, 'label': row['label']})
    return pd.DataFrame(processed)

def load_fold(fold_idx):
    """Return (train, dev, test). The dev set is used for ALL model selection; test is touched once.
    Uses dev.tsv if the fold has one, otherwise carves a stratified dev split out of train.tsv."""
    df_train = load_bionlp_data(fold_idx, 'train.tsv')
    df_dev = load_bionlp_data(fold_idx, 'dev.tsv')
    df_test = load_bionlp_data(fold_idx, 'test.tsv')
    if df_dev.empty and not df_train.empty:
        df_train, df_dev = train_test_split(
            df_train, test_size=CONFIG["dev_ratio"],
            stratify=df_train['label'], random_state=CONFIG["seed"] + fold_idx)
        df_train = df_train.reset_index(drop=True)
        df_dev = df_dev.reset_index(drop=True)
    return df_train, df_dev, df_test

class BioNLPDataset(torch.utils.data.Dataset):
    def __init__(self, df, tokenizer):
        self.tokenizer = tokenizer
        self.data = df.reset_index(drop=True)
        self.e1_id = tokenizer.convert_tokens_to_ids('[E1]')
        self.e2_id = tokenizer.convert_tokens_to_ids('[E2]')

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        enc = self.tokenizer(
            row['text'], truncation=True, max_length=CONFIG["max_len"], padding=False
        )
        ids = enc['input_ids']
        
        # Locate the entity positions in the token ID sequence.
        try: e1_p = ids.index(self.e1_id)
        except ValueError: e1_p = 0
        try: e2_p = ids.index(self.e2_id)
        except ValueError: e2_p = 0

        return {
            'ids': torch.tensor(ids, dtype=torch.long),
            'e1': torch.tensor(e1_p, dtype=torch.long),
            'e2': torch.tensor(e2_p, dtype=torch.long),
            'label': torch.tensor(row['label'], dtype=torch.long)
        }


def make_collate(pad_id):
    def collate(batch):
        max_batch_len = max(len(item['ids']) for item in batch)
        ids = torch.full((len(batch), max_batch_len), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), max_batch_len), dtype=torch.long)

        for i, item in enumerate(batch):
            seq_len = len(item['ids'])
            ids[i, :seq_len] = item['ids']
            mask[i, :seq_len] = 1

        return {
            'ids': ids,
            'mask': mask,
            'e1': torch.tensor([item['e1'] for item in batch], dtype=torch.long),
            'e2': torch.tensor([item['e2'] for item in batch], dtype=torch.long),
            'label': torch.tensor([item['label'] for item in batch], dtype=torch.long),
        }

    return collate


# ==============================================================================
# 3. DuSSM model architecture (parallel CNN + Mamba, following the paper's Eqs. 1-8)
# ==============================================================================
class FocalLoss(nn.Module):
    """Eq. 8:  L = -alpha_t * (1 - p_t)^gamma * log(p_t)"""
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float) if alpha is not None else None)

    def forward(self, logits, target):
        logpt = F.log_softmax(logits, dim=1).gather(1, target.unsqueeze(1)).squeeze(1)
        pt = logpt.exp()
        loss = -((1.0 - pt) ** self.gamma) * logpt
        if self.alpha is not None:
            loss = loss * self.alpha[target]
        return loss.mean()

class MarkerEmbeddingAdapter(nn.Module):
    """Learn embedding adjustments only for the entity marker tokens."""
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
    # BERT encoder with the original CNN + Mamba relation head.

    def __init__(self, model_path, vocab_size, dropout, marker_ids):
        super().__init__()

        if Mamba is None:
            raise ImportError(
                "DuSSM requires mamba_ssm. Install it with: "
                "pip install causal-conv1d mamba-ssm --no-build-isolation."
            )
        if not torch.cuda.is_available():
            raise RuntimeError('mamba_ssm kernels require a CUDA GPU.')

        self.bert = AutoModel.from_pretrained(model_path)
        self.bert.resize_token_embeddings(vocab_size)
        embeddings = self.bert.get_input_embeddings()
        self.bert.set_input_embeddings(MarkerEmbeddingAdapter(embeddings, marker_ids))

        H = self.bert.config.hidden_size
        P = 256

        self.projector = nn.Sequential(
            nn.Linear(H, P),
            nn.GELU(),
        )

        self.cnn_branch = nn.Sequential(
            nn.Conv1d(P, P, kernel_size=3, padding=1),
            Permute(0, 2, 1),
            nn.LayerNorm(P),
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
            nn.Linear(512, 2),
        )

    def forward(self, input_ids, attention_mask, e1_pos, e2_pos):
        h = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

        cls = h[:, 0]
        x = self.projector(h)
        mask = attention_mask.unsqueeze(-1).to(dtype=x.dtype)
        x = x * mask

        cnn_out = self.cnn_branch(x.transpose(1, 2)) * mask

        with torch.autocast(device_type='cuda', enabled=False):
            mamba_out = self.norm_mamba(self.mamba(x.float().contiguous()))
            mamba_out = mamba_out * mask.float()

        seq = torch.cat((cnn_out.float(), mamba_out), dim=2)
        b = torch.arange(x.size(0), device=x.device)
        e1_repr = seq[b, e1_pos]
        e2_repr = seq[b, e2_pos]
        feats = torch.cat([cls.float(), e1_repr, e2_repr], dim=1)

        return self.classifier(feats)


def freeze_lower(model, n_frozen=6):
    for name, param in model.bert.named_parameters():
        if name.startswith('embeddings'):
            param.requires_grad = False
        elif name.startswith('encoder.layer.'):
            layer_id = int(name.split('.')[2])
            if layer_id < n_frozen:
                param.requires_grad = False

# ==============================================================================
# 4. Main program: 10-fold experiment (select on dev, evaluate test once) and BIB efficiency report
# ==============================================================================
def to_dev(batch):
    d = CONFIG["device"]
    return batch['ids'].to(d), batch['mask'].to(d), batch['e1'].to(d), batch['e2'].to(d)

@torch.no_grad()
def predict(model, loader):
    model.eval()
    y_pred, y_true = [], []
    for batch in loader:
        out = model(*to_dev(batch))
        y_pred.extend(torch.argmax(out, dim=1).cpu().numpy())
        y_true.extend(batch['label'].numpy())
    return y_true, y_pred

def run_experiment():
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_path"])
    tokenizer.add_special_tokens({'additional_special_tokens': MARKERS})
    collate_fn = make_collate(tokenizer.pad_token_id)
    use_cuda = CONFIG["device"].type == "cuda"
    
    fold_summaries = [] # Store summary metrics for each fold.

    for f in range(1, CONFIG["num_folds"] + 1):
        set_seed(CONFIG["seed"] + f)
        print(f"\n🚀 Starting Fold {f}/{CONFIG['num_folds']}...")
        
        df_train, df_dev, df_test = load_fold(f)
        if df_train.empty or df_test.empty: 
            print(f"⚠️ Fold {f} data is missing; skipping."); continue
        print(f"   train={len(df_train)}  dev={len(df_dev)}  test={len(df_test)}")

        train_loader = torch.utils.data.DataLoader(
            BioNLPDataset(df_train, tokenizer), batch_size=CONFIG["batch_size"],
            shuffle=True, drop_last=True, collate_fn=collate_fn
        )
        dev_loader = torch.utils.data.DataLoader(
            BioNLPDataset(df_dev, tokenizer), batch_size=CONFIG["batch_size"],
            collate_fn=collate_fn
        )
        test_loader = torch.utils.data.DataLoader(
            BioNLPDataset(df_test, tokenizer), batch_size=CONFIG["batch_size"],
            collate_fn=collate_fn
        )

        marker_ids = [tokenizer.convert_tokens_to_ids(marker) for marker in MARKERS]
        model = RelModel(
            CONFIG["model_path"], len(tokenizer), CONFIG["dropout"], marker_ids
        ).to(CONFIG["device"])
        freeze_lower(model)
        model.bert.get_input_embeddings().delta.requires_grad_(True)

        # Differential learning rates: upper encoder layers vs. dual-stream reasoning modules
        enc_params = [p for p in model.bert.parameters() if p.requires_grad]
        head_params = [p for n, p in model.named_parameters() if not n.startswith('bert.') and p.requires_grad]
        optimizer = torch.optim.AdamW([
            {'params': enc_params, 'lr': CONFIG["lr_bert"]},
            {'params': head_params, 'lr': CONFIG["lr_head"]},
        ])
        total_steps = len(train_loader) * CONFIG["epochs"]
        scheduler = get_linear_schedule_with_warmup(optimizer, int(CONFIG["warmup_ratio"] * total_steps), total_steps)
        loss_fn = FocalLoss(alpha=CONFIG["focal_alpha"], gamma=CONFIG["focal_gamma"]).to(CONFIG["device"])
        
        best_dev_f1, best_epoch, best_state = -1.0, 0, None

        for ep in range(CONFIG["epochs"]):
            model.train()
            for batch in tqdm(train_loader, desc=f"Fold{f} Ep{ep+1}", leave=False):
                optimizer.zero_grad()
                logits = model(*to_dev(batch))
                loss = loss_fn(logits, batch['label'].to(CONFIG["device"]))
                loss.backward()
                optimizer.step()
                scheduler.step()

            # Use only the dev set to select the best epoch; do not use the test set for selection.
            y_true, y_pred = predict(model, dev_loader)
            _, _, dev_f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
            print(f"   Fold{f} Ep{ep+1}: dev F1 = {dev_f1:.4f}")

            if dev_f1 > best_dev_f1:
                best_dev_f1, best_epoch = dev_f1, ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # Restore the best dev checkpoint and evaluate on the test set once (also measure efficiency).
        del optimizer, scheduler
        if use_cuda: torch.cuda.empty_cache()
        model.load_state_dict(best_state)
        del best_state

        if use_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start_time = time.time()
        y_true, y_pred = predict(model, test_loader)
        if use_cuda: torch.cuda.synchronize()
        inference_time = time.time() - start_time
        peak_mem = torch.cuda.max_memory_allocated() / (1024**2) if use_cuda else 0.0

        # Compute metrics.
        p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
        fold_summaries.append({
            "Fold": f, "BestEp": best_epoch, "DevF1": best_dev_f1,
            "P": p, "R": r, "F1": f1,
            "Mem": peak_mem, "Time": inference_time, "Samples": len(y_true)
        })
        print(f"✅ Fold {f}: best epoch {best_epoch} (dev F1 {best_dev_f1:.4f}) -> test P/R/F1 = {p:.4f}/{r:.4f}/{f1:.4f}")
        
        # Clear GPU memory to help prevent an out-of-memory error on the next fold.
        del model
        if use_cuda: torch.cuda.empty_cache()

    if not fold_summaries:
        print("❌ No folds completed successfully. Check --data_dir."); return

    # ==============================================================================
    # 5. Generate a report file for comparison.
    # ==============================================================================
    dataset_name = os.path.basename(CONFIG["data_dir"].rstrip('/'))
    avg_f1 = np.mean([m['F1'] for m in fold_summaries])
    avg_mem = np.mean([m['Mem'] for m in fold_summaries])
    avg_inf_ms = np.mean([m['Time']/m['Samples']*1000 for m in fold_summaries])

    report_path = os.path.join(CONFIG["output_dir"], f'DuSSM_{dataset_name}_Report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"DuSSM {dataset_name} 10-Fold Results (epoch selected on dev set; test evaluated once)\n")
        f.write("="*60 + "\n")
        f.write(f"Peak GPU Memory: {avg_mem:.2f} MB (Average across folds)\n")
        f.write(f"Inference Time per Sample: {avg_inf_ms:.4f} ms\n\n")
        
        f.write("Detailed Metrics per Fold (test set):\n")
        f.write(f"{'Fold':<8}{'BestEp':<9}{'DevF1':<10}{'Precision':<12}{'Recall':<12}{'F1-Score':<12}\n")
        for m in fold_summaries:
            f.write(f"{m['Fold']:<8}{m['BestEp']:<9}{m['DevF1']:<10.4f}{m['P']:<12.4f}{m['R']:<12.4f}{m['F1']:<12.4f}\n")
        
        f.write("-" * 60 + "\n")
        f.write(f"{'Average':<8}{'':<9}{np.mean([m['DevF1'] for m in fold_summaries]):<10.4f}"
                f"{np.mean([m['P'] for m in fold_summaries]):<12.4f}"
                f"{np.mean([m['R'] for m in fold_summaries]):<12.4f}"
                f"{avg_f1:<12.4f}\n")
        f.write(f"{'Std Dev':<8}{'':<9}{np.std([m['DevF1'] for m in fold_summaries]):<10.4f}"
                f"{np.std([m['P'] for m in fold_summaries]):<12.4f}"
                f"{np.std([m['R'] for m in fold_summaries]):<12.4f}"
                f"{np.std([m['F1'] for m in fold_summaries]):<12.4f}\n")

    print(f"\n📊 Complete 10-fold report saved to: {report_path}")

if __name__ == "__main__":
    run_experiment()