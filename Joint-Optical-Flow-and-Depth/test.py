import os
import sys
import json
import time
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_SEQS = ['indoor_flying1', 'indoor_flying2', 'indoor_flying3']
CROP_SIZE = (240, 320)
MAX_FLOW = 20.0
VOXEL_BINS = 5


def build_dataset(root_path, sequence, image_source='blended', stereo=True):
    from datasets.MVSEC.MVSECProvider import MVSECProvider
    config = {
        'name': 'mvsec',
        'task': 'flow',
        'SequenceClass': 'MVSECSequence_flow_with_image',
        'SequenceNames': [sequence],
        'root_path': root_path,
        'split': 'test',
        'location': 'left',
        'dt': 1,
        'voxel_bins': VOXEL_BINS,
        'crop_size': [CROP_SIZE[0], CROP_SIZE[1]],
        'augment': False,
        'stereo': stereo,
        'image_source': image_source,
        'rectify_events': True,
        'max_flow': MAX_FLOW
    }
    return MVSECProvider(config).get_datasets()


def collate(batch):
    keys = ['voxel_0', 'voxel_1', 'target', 'valid', 'rgb_0', 'rgb_1',
            'depth', 'depth_valid', 'dmax']
    return {k: torch.stack([b[k] for b in batch]) for k in keys}


def flow_metrics(pred, gt, valid):
    diff = (pred - gt) * MAX_FLOW
    epe = torch.sqrt((diff ** 2).sum(1, keepdim=True) + 1e-8)
    n = valid.sum().item()
    ones = valid.expand_as(epe)
    return (epe * ones).sum().item() / max(n, 1e-6), \
        ((epe < 1) & (ones > 0.5)).sum().item() / max(n, 1e-6) * 100, \
        ((epe < 2) & (ones > 0.5)).sum().item() / max(n, 1e-6) * 100, \
        ((epe < 3) & (ones > 0.5)).sum().item() / max(n, 1e-6) * 100, \
        ((epe > 3) & (ones > 0.5)).sum().item() / max(n, 1e-6) * 100, n


def depth_metrics(pred_norm, gt_depth, valid, dmax):
    scale = torch.log1p(dmax)
    pred_m = torch.expm1(pred_norm * scale)
    gt_m = torch.expm1(gt_depth * scale)
    valid = valid.expand_as(pred_m)
    n = valid.sum().item()
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    ad = torch.abs(pred_m - gt_m) * valid
    rel = ad / gt_m.clamp(min=1e-4)
    return ad.sum().item() / n * 100, \
        np.sqrt((ad ** 2).sum().item() / n) * 100, \
        (rel * valid).sum().item() / n, \
        ((rel > 0.25) & (valid > 0.5)).sum().item() / n * 100, n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project_root', type=str, default=SCRIPT_DIR)
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--ckpt', type=str, default=None)
    parser.add_argument('--seqs', type=str, nargs='+', default=DEFAULT_SEQS)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--max_batches', type=int, default=0)
    parser.add_argument('--image_source', type=str, default='blended')
    parser.add_argument('--out_json', type=str, default='test_joint_flow_depth_metrics.json')
    parser.add_argument('--out_txt', type=str, default='test_joint_flow_depth_report.txt')
    args = parser.parse_args()

    project_root = os.path.abspath(args.project_root)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from EventDepthFlowNet import EventDepthFlowNet

    data_dir = args.data_dir or os.path.join(project_root, 'Data', 'data_hdf5')
    root_path = os.path.dirname(os.path.abspath(data_dir).rstrip('\\/'))
    ckpt_path = args.ckpt or os.path.join(project_root, 'checkpoints_joint_flow_depth', 'best_model_rgb.pth')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device: %s' % device)

    model = EventDepthFlowNet(type('Config', (), {'no_batch_norm': False, 'use_rgb': True}))
    if not os.path.exists(ckpt_path):
        print('checkpoint not found: %s' % ckpt_path)
        sys.exit(1)

    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = checkpoint.get('model', checkpoint)
    if len(state_dict) > 0 and list(state_dict.keys())[0].startswith('module.'):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    model = model.to(device).eval()
    print('loaded %s (missing=%d unexpected=%d)' % (os.path.basename(ckpt_path), len(missing), len(unexpected)))

    final = {}
    for sequence in args.seqs:
        dataset = build_dataset(root_path, sequence, image_source=args.image_source)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, collate_fn=collate, pin_memory=True)

        sums = [0.0] * 5
        depth_sums = [0.0] * 4
        n_flow = n_depth = 0.0
        start = time.time()

        with torch.no_grad():
            for step, batch in enumerate(tqdm(loader, leave=False, desc=sequence)):
                if args.max_batches and step >= args.max_batches:
                    break
                voxel_0 = batch['voxel_0'].to(device)
                voxel_1 = batch['voxel_1'].to(device)
                rgb = batch['rgb_0'].to(device)
                gt_flow = batch['target'].to(device)
                flow_valid = batch['valid'].to(device)
                gt_depth = batch['depth'].to(device)
                depth_valid = batch['depth_valid'].to(device)
                dmax = batch['dmax'].to(device)

                out = model(voxel_0, voxel_1, rgb, rgb)

                epe, p1, p2, p3, outlier, nf = flow_metrics(out['flow'], gt_flow, flow_valid)
                mae, rmse, absrel, d1, nd = depth_metrics(out['depth'], gt_depth, depth_valid, dmax[0])

                count = voxel_0.shape[0]
                for i, value in enumerate([epe, p1, p2, p3, outlier]):
                    sums[i] += value * count
                for i, value in enumerate([mae, rmse, absrel, d1]):
                    depth_sums[i] += value * count
                n_flow += count
                n_depth += count

        if n_flow == 0:
            continue

        flow = [v / n_flow for v in sums]
        depth = [v / n_depth for v in depth_sums]
        final[sequence] = {
            'flow': {'EPE': flow[0], '1pe': flow[1], '2pe': flow[2], '3pe': flow[3], 'Outlier': flow[4]},
            'depth': {'MAE_cm': depth[0], 'RMSE_cm': depth[1], 'AbsRel': depth[2], 'D1': depth[3]},
            'num_samples': int(n_flow),
            'elapsed_s': round(time.time() - start, 1)
        }
        print('%s (%d samples): EPE=%.4f 1pe=%.2f%% Outlier=%.2f%% | MAE=%.2fcm RMSE=%.2fcm AbsRel=%.4f D1=%.2f%%'
              % (sequence, int(n_flow), flow[0], flow[1], flow[4], depth[0], depth[1], depth[2], depth[3]))

    if not final:
        print('no sequence evaluated')
        return

    count = len(final)
    final['AVERAGE'] = {
        'flow': {k: sum(v['flow'][k] for v in final.values()) / count
                 for k in ['EPE', '1pe', '2pe', '3pe', 'Outlier']},
        'depth': {k: sum(v['depth'][k] for v in final.values()) / count
                  for k in ['MAE_cm', 'RMSE_cm', 'AbsRel', 'D1']}
    }

    with open(args.out_json, 'w', encoding='utf-8') as f:
        json.dump(final, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append('=' * 70)
    lines.append('joint flow and depth evaluation')
    lines.append('checkpoint: %s' % ckpt_path)
    lines.append('sequences: %s    batch_size=%d    max_batches=%s'
                 % (', '.join(args.seqs), args.batch_size, args.max_batches or 'ALL'))
    lines.append('=' * 70)
    lines.append('')
    lines.append('Flow (EPE in px, lower is better; 1pe/2pe/3pe = %% of valid pixels below threshold; Outlier = %% above 3 px)')
    lines.append('%-16s%10s%10s%10s%10s%10s' % ('seq', 'EPE', '1pe', '2pe', '3pe', 'Outlier'))
    for name, value in final.items():
        f_ = value['flow']
        lines.append('%-16s%10.4f%10.2f%10.2f%10.2f%10.2f'
                     % (name, f_['EPE'], f_['1pe'], f_['2pe'], f_['3pe'], f_['Outlier']))
    lines.append('')
    lines.append('Depth (MAE/RMSE in cm, lower is better; D1 = %% of valid pixels with relative error above 0.25)')
    lines.append('%-16s%10s%10s%10s%10s' % ('seq', 'MAE', 'RMSE', 'AbsRel', 'D1'))
    for name, value in final.items():
        d_ = value['depth']
        lines.append('%-16s%10.2f%10.2f%10.4f%10.2f'
                     % (name, d_['MAE_cm'], d_['RMSE_cm'], d_['AbsRel'], d_['D1']))
    lines.append('')

    report = '\n'.join(lines)
    print('\n' + report)
    with open(args.out_txt, 'w', encoding='utf-8') as f:
        f.write(report + '\n')
    print('saved %s' % args.out_json)


if __name__ == '__main__':
    main()
