"""Run and summarize the DDI encoder × classification head experiment."""

import argparse
import json
import zipfile
from itertools import product
from pathlib import Path

import pandas as pd
from scipy import stats


ENCODERS = {
    'PubMedBERT': 'microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext',
    'BioLinkBERT': 'michiyasunaga/BioLinkBERT-base',
}
HEADS = ('plain', 'dussm')
SEEDS = (41, 42, 43)
FILES = {'train': 'ddi_train.csv', 'dev': 'ddi_val.csv', 'test': 'ddi_test.csv'}
METRICS = ['micro_P', 'micro_R', 'micro_F1', 'macro4_F1', 'macro5_F1']


def merge_discontinuous(text):
    """Keep the first opening and last closing marker of each split entity."""
    for entity in ('E1', 'E2'):
        start, end = f'[{entity}]', f'[/{entity}]'
        if text.count(start) == text.count(end) > 1:
            first = text.index(start) + len(start)
            text = text[:first] + text[first:].replace(start, '')
            last = text.rindex(end)
            text = text[:last].replace(end, '') + text[last:]
    return text


def prepare_data(source, destination):
    from edit_DDI import LABEL_MAP, blind_entities, clean_tag_spaces

    destination.mkdir(parents=True, exist_ok=True)
    for split, filename in FILES.items():
        if source.is_dir():
            frame = pd.read_csv(source / filename)
        else:
            with zipfile.ZipFile(source) as archive, archive.open(filename) as stream:
                frame = pd.read_csv(stream)

        if 'sentence' not in frame:
            frame = frame.rename(columns={'text_marked': 'sentence', 'document_id': 'doc_id'})
        data = frame[['sentence', 'label', 'doc_id']].copy()
        data['label'] = data.label.astype(str).str.strip().map(
            lambda label: label if label.startswith('DDI-') else 'DDI-' + label
        )
        unknown = set(data.label) - set(LABEL_MAP)
        if unknown:
            raise ValueError(f'{filename}: unknown DDI labels {unknown}')
        raw = data.sentence.astype(str).map(clean_tag_spaces)
        data['sentence'] = raw.map(merge_discontinuous)
        for row, text in enumerate(data.sentence, start=2):
            try:
                blind_entities(text)  # Validate before starting any training runs.
            except ValueError as exc:
                raise ValueError(f'{filename}, row {row}: {exc}') from exc
        path = destination / f'{split}.tsv'
        # Preserve embedded CRLF inside quoted sentences when resuming on Windows.
        content = data.to_csv(sep='\t', index=False, lineterminator='\n').encode('utf-8')
        if path.exists():
            if path.read_bytes() != content:
                raise ValueError(f'Data mismatch for {path}. Choose a separate --out_dir.')
        else:
            path.write_bytes(content)
        print(f'{split}: {len(data)} rows, {(raw != data.sentence).sum()} merged spans')


def tag(encoder, head, seed):
    return f'{encoder}_{head}_Seed{seed}'


def load_run(path, encoder, head, seed):
    summary = json.loads(path.read_text(encoding='utf-8'))
    run, = summary['runs']
    args = summary['args']
    if (run['seed'] != seed or run['variant'] != head or args['variant'] != head
            or args['model_path'] != ENCODERS[encoder] or args['epochs'] != 10
            or args['dropout'] != 0.3 or args.get('lr_bert', args.get('lr')) != 2e-5
            or not args.get('train_markers', True)):
        raise ValueError(f'Unexpected experiment settings in {path}')
    return summary.get('data_sha256'), run


def existing_runs(directories):
    """Prefer the current output over earlier exports for the same run."""
    for encoder, head, seed in product(ENCODERS, HEADS, SEEDS):
        filename = f'summary_{tag(encoder, head, seed)}.json'
        for directory in directories:
            path = directory / filename
            if path.is_file():
                fingerprint, run = load_run(path, encoder, head, seed)
                yield (encoder, head, seed), fingerprint, run
                break


def run_grid(source, out, encoders, heads, seeds, previous=()):
    import edit_DDI

    data = out / 'ddi_tsv'
    prepare_data(source, data)
    fingerprint = edit_DDI.data_fingerprint(data)
    completed = set()
    for key, saved_hash, _ in existing_runs([out, *previous]):
        if saved_hash != fingerprint:
            raise ValueError(f'Data mismatch or missing hash for {tag(*key)}. Use separate directories.')
        completed.add(key)
    for encoder, head, seed in product(encoders, heads, seeds):
        name = tag(encoder, head, seed)
        if (encoder, head, seed) in completed:
            print(f'Skipping completed run {name}')
            continue
        edit_DDI.main([
            '--data_dir', str(data), '--out_dir', str(out), '--tag', name,
            '--model_path', ENCODERS[encoder], '--variant', head, '--seed', str(seed),
            '--epochs', '10', '--dropout', '0.3', '--lr', '2e-5',
        ])
        completed.add((encoder, head, seed))


def collect_results(directories):
    rows = []
    fingerprints = set()
    for (encoder, head, seed), fingerprint, run in existing_runs(directories):
        fingerprints.add(fingerprint)
        if len(fingerprints) > 1:
            raise ValueError('Different or missing dataset hashes. Keep each dataset separate.')
        for mode in ('argmax', 'thresholded'):
            metrics = run['test_' + mode]
            rows.append({
                'encoder': encoder, 'head': head, 'seed': seed, 'mode': mode,
                'epochs_run': len(run['history']),
                **{key: 100 * metrics[key] for key in METRICS},
            })
    if not rows:
        raise ValueError('No 2x2 summaries found in the specified directories.')
    if None in fingerprints:
        print('Notebook summaries have no dataset hash. Verify they use the same splits.')
    return pd.DataFrame(rows)


def report(results):
    print(results[results['mode'] == 'argmax'].groupby(['encoder', 'head']).seed.count().unstack())
    for mode, group in results.groupby('mode'):
        print(f'\n{mode.upper()} (%)')
        print(group.groupby(['encoder', 'head'])[METRICS].agg(['mean', 'std']).round(2).to_string())
        wide = group.pivot(index='seed', columns=['encoder', 'head'], values=METRICS)
        pub, bio = ENCODERS
        pairs = [
            ((pub, 'dussm'), (pub, 'plain')), ((bio, 'dussm'), (bio, 'plain')),
            ((bio, 'plain'), (pub, 'plain')), ((bio, 'dussm'), (pub, 'dussm')),
        ]
        f1 = wide['micro_F1']
        for left, right in pairs:
            if left not in f1 or right not in f1:
                continue
            diff = (f1[left] - f1[right]).dropna()
            name = f'{" ".join(left)} - {" ".join(right)}'
            if len(diff) < 2:
                print(f'{name}: need at least two shared seeds')
                continue
            macro = wide['macro5_F1']
            p = stats.ttest_1samp(diff, 0).pvalue
            print(f'{name}: micro-F1 {diff.mean():+.2f} (sd {diff.std():.2f}, p={p:.3f}), '
                  f'macro5 {(macro[left] - macro[right]).mean():+.2f}, seeds={list(diff.index)}')
        if len(f1.columns) == 4:
            gain = f1.xs('dussm', axis=1, level='head') - f1.xs('plain', axis=1, level='head')
            interaction = (gain[bio] - gain[pub]).dropna()
            if len(interaction) >= 2:
                print(f'Interaction micro-F1 {interaction.mean():+.2f} '
                      f'(sd {interaction.std():.2f}), seeds={list(interaction.index)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='CSV directory or ddi.zip. Omit to summarize only.')
    parser.add_argument('--out_dir', type=Path, required=True)
    parser.add_argument('--previous', type=Path, action='append', default=[],
                        help='Additional directory of summaries from an earlier session.')
    parser.add_argument('--encoder', nargs='+', choices=list(ENCODERS), default=list(ENCODERS))
    parser.add_argument('--head', nargs='+', choices=HEADS, default=HEADS)
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if args.data:
        run_grid(args.data, args.out_dir, args.encoder, args.head, args.seeds, args.previous)
    results = collect_results([args.out_dir, *args.previous])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out_dir / 'scores_2x2.csv', index=False)
    print(f'{len(results) // 2}/12 runs')
    report(results)


if __name__ == '__main__':
    main()
