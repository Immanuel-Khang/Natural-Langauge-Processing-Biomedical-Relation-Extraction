import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

SEED = 42
EPOCHS = 131
BATCH = 128


class AttBLSTM(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.words = nn.Embedding.from_pretrained(
            torch.tensor(data["word"]), freeze=False, padding_idx=0)
        self.pos = nn.Embedding.from_pretrained(
            torch.tensor(data["pos"]), freeze=False, padding_idx=0)
        self.dist = nn.ModuleList(
            [nn.Embedding(170, 10, padding_idx=0) for _ in range(2)])
        self.bilstm = nn.LSTM(230, 230, bidirectional=True, batch_first=True)
        self.linear = nn.Linear(460, len(data["classes"]))

    def attend(self, x):
        word_emb = self.words(x[:, :, 0])
        mask = x[:, :, 0].ne(0)
        targets = x[:, :, 2:].eq(85).to(word_emb.dtype)
        targets = targets / targets.sum(1, keepdim=True)
        queries = torch.bmm(targets.transpose(1, 2), word_emb)
        scores = torch.bmm(word_emb, queries.transpose(1, 2)) / word_emb.size(-1)
        weights = scores.masked_fill(~mask.unsqueeze(-1), -torch.inf).softmax(dim=1)
        return word_emb * weights.mean(-1, keepdim=True), weights

    def forward(self, x, lengths):
        attended, _ = self.attend(x)
        features = torch.cat([
            attended,
            self.pos(x[:, :, 1]),
            self.dist[0](x[:, :, 2]),
            self.dist[1](x[:, :, 3])], -1)
        packed = pack_padded_sequence(
            features, lengths, batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.bilstm(packed)
        return self.linear(torch.cat([hidden[0], hidden[1]], 1))


def load_split(data, split: str):
    x = torch.from_numpy(data[split]).long()
    lengths = x[:, :, 0].ne(0).sum(1)
    return x, lengths


def iter_batches(x, lengths, device, shuffle=False):
    order = torch.randperm(len(x)) if shuffle else torch.arange(len(x))
    for ids in order.split(BATCH):
        batch_len = lengths[ids]
        yield ids, x[ids, : int(batch_len.max())].to(device), batch_len


@torch.no_grad()
def predict(model, x, lengths, device):
    model.eval()
    preds = [model(bx, blen).argmax(1) for _, bx, blen in iter_batches(x, lengths, device)]
    return torch.cat(preds).cpu().numpy()


def positive_f1(gold, preds) -> float:
    tp = ((preds == gold) & (preds > 0)).sum()
    denom = max(1, (preds > 0).sum() + (gold > 0).sum())
    return float(200.0 * tp / denom)


def fit(data, device="cpu", seed=SEED, epochs=EPOCHS):
    torch.manual_seed(seed)
    model = AttBLSTM(data).to(device)
    opt = torch.optim.RMSprop(model.parameters(), lr=0.001, alpha=0.9, eps=1e-7)
    loss_fn = nn.CrossEntropyLoss()

    train_x, train_len = load_split(data, "train")
    dev_x, dev_len = load_split(data, "dev")
    train_y = torch.from_numpy(data["train_y"]).long()
    dev_y = data["dev_y"]

    best_f1, best_epoch, best_state = -1.0, 0, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for ids, bx, blen in iter_batches(train_x, train_len, device, shuffle=True):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(bx, blen), train_y[ids].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()

        f1 = positive_f1(dev_y, predict(model, dev_x, dev_len, device))
        history.append(f1)
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_x, test_len = load_split(data, "test")
    test_preds = predict(model, test_x, test_len, device)
    return model, data["classes"][test_preds], best_epoch, history
