"""Synthetic checks and single-split EEG evaluation."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from models import MODELS, MASKED_MODELS, build_model
from utils.dataset import EEGDataset
from utils.metrics import compute_metrics_binary, interictal_hours
from utils.postprocessing import attach_prob_to_meta, audit_event_meta, eval_alarm
from utils.preprocessing import make_stft_feature, get_chs_for_patient_original, _norm_ch


def forward(model, name, x, mask=None):
    return model(x, mask) if name in MASKED_MODELS else model(x)


class TestModels(unittest.TestCase):
    def check_model(self, name):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if name == 'rgmnet' and (device.type != 'cuda' or importlib.util.find_spec('mamba_ssm') is None):
            self.skipTest('RGMNet forward requires a working CUDA/Mamba1 installation')
        torch.manual_seed(1337)
        model = build_model(name).to(device).eval()
        x = torch.randn(2, 1, 22, 29, 114, device=device)
        mask = torch.ones(2, 22, device=device, dtype=torch.bool)
        y = forward(model, name, x, mask)
        self.assertEqual(tuple(y.shape), (2,))
        self.assertTrue(torch.isfinite(y).all().item())
        y.square().mean().backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(g).all().item() for g in gradients))
        if name == 'rgmnet':
            self.assertIsNotNone(model.adj_logits.grad)
            self.assertTrue(torch.isfinite(model.adj_logits.grad).all().item())

    def test_cnn(self): self.check_model('cnn')
    def test_resnet(self): self.check_model('resnet')
    def test_rda(self): self.check_model('rda')
    def test_cnn_lstm(self): self.check_model('cnn_lstm')
    def test_gat_tcn(self): self.check_model('gat_tcn')
    def test_gatformer(self): self.check_model('gatformer')
    def test_rgmnet(self): self.check_model('rgmnet')


class TestUtilities(unittest.TestCase):
    def test_channel_names(self):
        self.assertEqual(_norm_ch('EEG T8-P8-0'), 'T8-P8')
        self.assertEqual(len(get_chs_for_patient_original('01')), 22)
        self.assertEqual(len(get_chs_for_patient_original('13')), 17)

    @unittest.skipUnless(importlib.util.find_spec('stft') is not None, 'stft package not installed')
    def test_stft(self):
        x = np.random.default_rng(1337).normal(size=(15*256, 22)) * 50
        z = make_stft_feature(x, 'ictal', 'float32')
        self.assertEqual(tuple(z.shape), (1, 1, 22, 29, 114))
        self.assertTrue(np.isfinite(z).all())

    def test_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'test.h5'
            with h5py.File(p, 'w') as f:
                f['X'] = np.ones((2, 1, 17, 29, 114), dtype=np.float16)
                f['y'] = [0, 1]
            with EEGDataset(p) as ds:
                x, y = ds[1]
                self.assertEqual(tuple(x.shape), (1, 22, 29, 114))
                self.assertEqual(y, 1)
                self.assertEqual(int(ds.node_mask.sum()), 17)
                self.assertEqual(float(x[:, 17:].sum()), 0.0)

    def test_window_metrics(self):
        m = compute_metrics_binary(np.array([0, 0, 1, 1]), np.array([.1, .8, .7, .9]), .5)
        for k, v in {'acc': .75, 'sen': 1., 'spe': .5, 'auc': .75}.items():
            self.assertAlmostEqual(m[k], v)

    def test_kofn_event_metrics(self):
        # One correctly predicted seizure and one false alarm in 150 s of interictal data.
        rows = []
        for filename, label, sid, onset in [('positive', 1, 1, 600), ('negative', 0, -1, -1)]:
            for i in range(10):
                rows.append(dict(file_name=filename, window_start_sec=i*15.,
                    window_center_sec=i*15.+7.5, seizure_id=sid, seizure_onset_sec=onset,
                    eval_y=label, prob=.9))
        m, alarms = eval_alarm(pd.DataFrame(rows), threshold=.50, k=8, n=10,
            refractory_min=30, sop_min=30, sph_min=5, numts_sec=15)
        self.assertEqual(len(alarms), 2)
        self.assertEqual(m['n_predicted_seizures'], 1)
        self.assertEqual(m['n_false_alarms'], 1)
        self.assertAlmostEqual(m['event_sen'], 1.)
        self.assertAlmostEqual(m['fpr_per_hour'], 24.)
        self.assertTrue((alarms.alarm_time_sec == 142.5).all())


def evaluate(args):
    device = torch.device(args.device)
    kwargs = json.loads(args.model_kwargs)
    if not isinstance(kwargs, dict):
        raise ValueError('--model-kwargs must be a JSON object')
    with EEGDataset(args.data_path) as ds:
        steps, freq = ds.steps, ds.freq
        if args.model in ('gat_tcn', 'gatformer') and kwargs.get('layout', 'tf') == 'legacy':
            steps, freq = freq, steps
        model = build_model(args.model, steps=steps, freq=freq, **kwargs).to(device)
        state = torch.load(args.checkpoint, map_location=device, weights_only=True)
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        model.load_state_dict(state, strict=True)
        model.eval()
        probs, labels = [], []
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
        with torch.inference_mode():
            for x, y in loader:
                x = x.to(device)
                mask = ds.node_mask.to(device).expand(x.size(0), -1)
                logits = forward(model, args.model, x, mask)
                if not torch.isfinite(logits).all():
                    raise ValueError('Non-finite model logits')
                probs.append(logits.float().sigmoid().cpu().numpy())
                labels.append(y.numpy())
        p, y = np.concatenate(probs), np.concatenate(labels)
        result = {'model': args.model, 'n_samples': len(y), 'probability': 'raw_sigmoid',
                  'model_kwargs': kwargs, 'window': compute_metrics_binary(y, p, args.threshold)}
        if args.meta_path:
            df = attach_prob_to_meta(Path(args.meta_path), p, y)
            if 'numts_sec' in df and not np.allclose(df['numts_sec'], args.window_seconds):
                raise ValueError('Metadata window duration does not match --window-seconds')
            if interictal_hours(df, args.window_seconds) <= 0:
                raise ValueError('Event FPR/h requires positive interictal duration')
            result['metadata_audit'] = audit_event_meta(df, args.window_seconds, print, 'test')
            m, alarms = eval_alarm(df, threshold=args.threshold, k=args.alarm_k, n=args.alarm_n,
                refractory_min=args.refractory_min, sop_min=args.sop_min, sph_min=args.sph_min,
                numts_sec=args.window_seconds)
            result['event'] = m
            if args.output:
                args.output.mkdir(parents=True, exist_ok=True)
                alarms.to_csv(args.output / 'alarms.csv', index=False)
        def clean(obj):
            if isinstance(obj, dict): return {k: clean(v) for k, v in obj.items()}
            if isinstance(obj, (float, np.floating)) and not np.isfinite(obj): return None
            return obj
        report = json.dumps(clean(result), indent=2, allow_nan=False)
        print(report)
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / 'metrics.json').write_text(report + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['demo', 'evaluate'], default='demo')
    p.add_argument('--model', choices=MODELS, default='rgmnet')
    p.add_argument('--model-kwargs', default='{}', help='JSON model constructor overrides')
    p.add_argument('--data_path', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--meta_path', type=Path, help='Optional test_meta.csv for event evaluation')
    p.add_argument('--output', type=Path)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--threshold', type=float, default=.50)
    p.add_argument('--window-seconds', type=float, default=15.)
    p.add_argument('--alarm-k', type=int, default=8)
    p.add_argument('--alarm-n', type=int, default=10)
    p.add_argument('--refractory-min', type=float, default=30.)
    p.add_argument('--sop-min', type=float, default=30.)
    p.add_argument('--sph-min', type=float, default=5.)
    args = p.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    if args.mode == 'demo':
        suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() else 1)
    if not args.data_path or not args.checkpoint:
        p.error('evaluate requires --data_path and --checkpoint')
    if not 0 <= args.threshold <= 1 or not 1 <= args.alarm_k <= args.alarm_n:
        p.error('Invalid threshold or K-of-N settings')
    if args.batch_size < 1 or min(args.window_seconds, args.sop_min) <= 0 or min(args.sph_min, args.refractory_min) < 0:
        p.error('Invalid batch size or time settings')
    evaluate(args)


if __name__ == '__main__':
    main()
