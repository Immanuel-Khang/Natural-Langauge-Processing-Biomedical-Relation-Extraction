"""Offline checks for the DDI grid. No pretrained weights or GPU required."""

import json
import zipfile
from unittest.mock import patch

import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertModel

import ddi_encoder_2x2 as grid
import edit_DDI


def test_plain_learns_markers_with_frozen_embeddings():
    bert = BertModel(BertConfig(vocab_size=12, hidden_size=16, intermediate_size=32,
                                num_attention_heads=2, num_hidden_layers=1))
    with patch.object(edit_DDI.AutoModel, 'from_pretrained', return_value=bert):
        model = edit_DDI.RelModel('tiny', 16, 0.3, [12, 13, 14, 15], 'plain')
    edit_DDI.freeze_lower(model)
    model.eval()
    ids = torch.tensor([[2, 12, 4, 13, 14, 5, 15, 3]])
    logits = model(ids, torch.ones_like(ids), torch.tensor([1]), torch.tensor([4]))
    assert logits.shape == (1, 5)
    logits.sum().backward()
    assert model.new_tok_emb.grad.abs().sum() > 0
    assert bert.get_input_embeddings().weight.grad is None


def test_prepare_zip_and_detect_changed_data(tmp_path):
    source = tmp_path / 'ddi.zip'
    data = tmp_path / 'ddi_tsv'
    with zipfile.ZipFile(source, 'w') as archive:
        for filename in grid.FILES.values():
            archive.writestr(filename, 'text_marked,label,document_id\n'
                             '"[E1] A [/E1] + [E1]B[/E1] and [E2]C[/E2]\r\n",effect,d1\n')
    grid.prepare_data(source, data)
    grid.prepare_data(source, data)
    frame = pd.read_csv(data / 'train.tsv', sep='\t')
    assert frame.iloc[0].tolist() == ['[E1]A + B[/E1] and [E2]C[/E2]\r\n', 'DDI-effect', 'd1']
    for filename in grid.FILES.values():
        frame.assign(label='DDI-false').to_csv(tmp_path / filename, index=False)
    with pytest.raises(ValueError, match='Data mismatch'):
        grid.prepare_data(tmp_path, data)


def test_resume_and_pair_by_seed(tmp_path, capsys):
    for filename in grid.FILES.values():
        (tmp_path / filename).write_text('sentence,label,doc_id\n[E1]A[/E1] [E2]B[/E2],DDI-int,d1\n')
    grid.prepare_data(tmp_path, tmp_path / 'ddi_tsv')
    fingerprint = edit_DDI.data_fingerprint(tmp_path / 'ddi_tsv')
    encoder = 'PubMedBERT'
    for head, seed, score in [('plain', 41, .80), ('plain', 42, .81), ('plain', 43, .50),
                              ('dussm', 41, .81), ('dussm', 42, .84)]:
        metrics = dict.fromkeys(grid.METRICS, score)
        summary = {
            'data_sha256': fingerprint,
            'args': dict(model_path=grid.ENCODERS[encoder], variant=head, epochs=10, dropout=.3, lr=2e-5),
            'runs': [dict(seed=seed, variant=head, history=[{}],
                          test_argmax=metrics, test_thresholded=metrics)],
        }
        path = tmp_path / f'summary_{grid.tag(encoder, head, seed)}.json'
        path.write_text(json.dumps(summary))
    with patch.object(edit_DDI, 'main') as train:
        grid.run_grid(tmp_path, tmp_path, [encoder], grid.HEADS, grid.SEEDS)
        train.assert_called_once()
        assert 'PubMedBERT_dussm_Seed43' in train.call_args.args[0]
    results = grid.collect_results([tmp_path, tmp_path])
    assert len(results) == 10
    grid.report(results)
    output = capsys.readouterr().out
    assert 'micro-F1 +2.00' in output and 'seeds=[41, 42]' in output
