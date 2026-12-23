import os
import sys
import argparse
import logging
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def ensure_init_files():
    init_paths = [
        os.path.join(PROJECT_ROOT, 'datasets', '__init__.py'),
        os.path.join(PROJECT_ROOT, 'datasets', 'MVSEC', '__init__.py')
    ]
    for path in init_paths:
        if not os.path.exists(path):
            with open(path, 'w') as f:
                f.write('# Package marker\n')


ensure_init_files()

from datasets.MVSEC.MVSECProvider import MVSECProvider
from EventDepthFlowNet import EventDepthFlowNet

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

CROP_SIZE = (240, 320)
MAX_FLOW = 20.0
VOXEL_BINS = 5


def build_dataset(root_path, sequence, split, augment=False, image_source='blended', stereo=True):
    config = {
        'name': 'mvsec',
        'task': 'flow',
        'SequenceClass': 'MVSECSequence_flow_with_image',
        'SequenceNames': [sequence],
        'root_path': root_path,
        'split': split,
        'location': 'left',
        'dt': 1,
        'voxel_bins': VOXEL_BINS,
        'crop_size': [CROP_SIZE[0], CROP_SIZE[1]],
        'augment': augment,
        'stereo': stereo,
        'image_source': image_source,
        'rectify_events': True,
        'max_flow': MAX_FLOW
    }
    provider = MVSECProvider(config)
    return provider.get_datasets()


def collate(batch):
    keys = ['voxel_0', 'voxel_1', 'target', 'valid', 'rgb_0', 'rgb_1',
            'depth', 'depth_valid', 'dmax']
    out = {k: torch.stack([b[k] for b in batch]) for k in keys}
    out['frame'] = [b['frame'] for b in batch]
    return out


def depth_metric(pred_norm, dmax):
    scale = torch.log1p(dmax).view(-1, 1, 1, 1)
    return torch.expm1(pred_norm * scale)


def masked_l1(pred, gt, mask, eps=1e-6):
    return (torch.abs(pred - gt) * mask).sum() / (mask.sum() + eps)


def flow_robust(pred, gt, mask, eps=1e-6):
    # both tensors are normalised by MAX_FLOW, convert back to pixels before the robust term
    e = torch.sqrt(((pred - gt) ** 2).sum(1, keepdim=True) + 1e-8) * MAX_FLOW
    loss = torch.where(e < 1.0, 0.5 * e ** 2, e - 0.5)
    return (loss * mask).sum() / (mask.sum() + eps)


def multi_scale_loss(depth_preds, flow_preds, gt_depth, depth_valid, gt_flow, flow_valid, dmax, gamma):
    k_scales = len(depth_preds)
    gt_depth_m = depth_metric(gt_depth, dmax)
    gt_depth_m = torch.minimum(gt_depth_m.clamp(min=0.0), dmax.view(-1, 1, 1, 1))

    depth_loss = gt_depth_m.new_zeros(())
    flow_loss = gt_depth_m.new_zeros(())
    for k in range(k_scales):
        weight = gamma ** (k_scales - 1 - k)
        pred_d = depth_preds[k]
        pred_f = flow_preds[k]
        size = pred_d.shape[-2:]

        pred_m = depth_metric(pred_d, dmax)
        g_m = F.interpolate(gt_depth_m, size=size, mode='bilinear', align_corners=True)
        m_d = F.interpolate(depth_valid, size=size, mode='nearest')
        depth_loss = depth_loss + weight * masked_l1(pred_m, g_m, m_d)

        g_f = F.interpolate(gt_flow, size=size, mode='bilinear', align_corners=True)
        m_f = F.interpolate(flow_valid, size=size, mode='nearest')
        flow_loss = flow_loss + weight * flow_robust(pred_f, g_f, m_f)

    return depth_loss / k_scales, flow_loss / k_scales


def compute_depth_smooth_loss(depth_pred):
    dx = torch.abs(depth_pred[:, :, :, :-1] - depth_pred[:, :, :, 1:])
    dy = torch.abs(depth_pred[:, :, :-1, :] - depth_pred[:, :, 1:, :])
    return dx.mean() + dy.mean()


@torch.no_grad()
def evaluate(model, loader, device, max_batches=0):
    model.eval()
    epe_sum = mae_sum = 0.0
    n_flow = n_depth = 0.0
    for step, batch in enumerate(loader):
        if max_batches and step >= max_batches:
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
        epe = torch.sqrt(((out['flow'] - gt_flow) ** 2).sum(1, keepdim=True) + 1e-8) * MAX_FLOW
        epe_sum += (epe * flow_valid).sum().item()
        n_flow += flow_valid.sum().item()

        pred_m = depth_metric(out['depth'], dmax)
        gt_m = depth_metric(gt_depth, dmax)
        mae_sum += (torch.abs(pred_m - gt_m) * depth_valid).sum().item()
        n_depth += depth_valid.sum().item()

    return epe_sum / max(n_flow, 1e-6), mae_sum / max(n_depth, 1e-6) * 100.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default=os.path.join(PROJECT_ROOT, 'Data', 'data_hdf5'))
    parser.add_argument('--train_seqs', nargs='+',
                        default=['outdoor_day2', 'outdoor_day1', 'indoor_flying3'])
    parser.add_argument('--val_seq', type=str, default='indoor_flying3')
    parser.add_argument('--val_ratio', type=float, default=0.15)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--lr_stage1', type=float, default=1e-4)
    parser.add_argument('--lr_stage2', type=float, default=1.2e-5)
    parser.add_argument('--lr_depth_head', type=float, default=6e-5)
    parser.add_argument('--num_epochs_stage1', type=int, default=10)
    parser.add_argument('--num_epochs_stage2', type=int, default=200)
    parser.add_argument('--flow_loss_weight', type=float, default=3.0)
    parser.add_argument('--depth_loss_weight', type=float, default=8.0)
    parser.add_argument('--depth_smooth_weight', type=float, default=0.1)
    parser.add_argument('--ms_gamma', type=float, default=0.8)
    parser.add_argument('--patience', type=int, default=25)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--image_source', type=str, default='blended')
    parser.add_argument('--checkpoint_dir', type=str,
                        default=os.path.join(PROJECT_ROOT, 'checkpoints_joint_flow_depth'))
    parser.add_argument('--val_max_batches', type=int, default=30)
    parser.add_argument('--max_steps', type=int, default=0)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--resume', type=str, default='')
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info('device: %s', device)

    root_path = os.path.dirname(args.data_dir.rstrip('\\/'))

    datasets = []
    for sequence in args.train_seqs:
        dataset = build_dataset(root_path, sequence, 'train', augment=True,
                                image_source=args.image_source)
        logging.info('%s: %d samples', sequence, len(dataset))
        datasets.append(dataset)
    combined = ConcatDataset(datasets)

    sizes = [len(d) for d in datasets]
    average = sum(sizes) / float(len(sizes))
    weights = []
    for dataset in datasets:
        weights.extend([average / len(dataset)] * len(dataset))
    sampler = torch.utils.data.WeightedRandomSampler(weights, len(combined), replacement=True)

    loader = DataLoader(combined, batch_size=args.batch_size, sampler=sampler,
                        num_workers=args.workers, collate_fn=collate, drop_last=True,
                        pin_memory=True)

    val_dataset = build_dataset(root_path, args.val_seq, 'train', augment=False,
                                image_source=args.image_source)
    val_start = int(len(val_dataset) * (1.0 - args.val_ratio))
    val_loader = DataLoader(torch.utils.data.Subset(val_dataset, list(range(val_start, len(val_dataset)))),
                            batch_size=args.batch_size, shuffle=False, num_workers=0,
                            collate_fn=collate, pin_memory=True)

    model = EventDepthFlowNet(type('Config', (), {'no_batch_norm': False, 'use_rgb': True}))
    model = model.to(device)

    if args.resume and os.path.exists(args.resume):
        checkpoint = torch.load(args.resume, map_location=device)
        state_dict = checkpoint.get('model', checkpoint)
        model.load_state_dict(state_dict, strict=False)
        logging.info('resumed from %s', args.resume)

    def run_epoch(optimizer, tag):
        model.train()
        sums = {'loss': 0.0, 'depth': 0.0, 'flow': 0.0}
        count = 0
        pbar = tqdm(enumerate(loader), total=len(loader), desc=tag)
        for step, batch in pbar:
            if args.max_steps and step >= args.max_steps:
                break
            voxel_0 = batch['voxel_0'].to(device)
            voxel_1 = batch['voxel_1'].to(device)
            rgb = batch['rgb_0'].to(device)
            gt_flow = batch['target'].to(device)
            flow_valid = batch['valid'].to(device)
            gt_depth = batch['depth'].to(device)
            depth_valid = batch['depth_valid'].to(device)
            dmax = batch['dmax'].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(voxel_0, voxel_1, rgb, rgb)
            depth_loss, flow_loss = multi_scale_loss(out['depth_preds'], out['flow_preds'],
                                                     gt_depth, depth_valid, gt_flow, flow_valid,
                                                     dmax, args.ms_gamma)
            smooth_loss = compute_depth_smooth_loss(out['depth'])
            loss = (args.depth_loss_weight * depth_loss +
                    args.flow_loss_weight * flow_loss +
                    args.depth_smooth_weight * smooth_loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            sums['loss'] += loss.item()
            sums['depth'] += depth_loss.item()
            sums['flow'] += flow_loss.item()
            count += 1

            if count % 20 == 0:
                pbar.set_postfix(loss='%.4f' % (sums['loss'] / count),
                                 depth='%.3f' % (sums['depth'] / count),
                                 flow='%.3f' % (sums['flow'] / count))

        count = max(count, 1)
        return {k: v / count for k, v in sums.items()}

    logging.info('STAGE 1: training image encoder and output heads')
    for param in model.parameters():
        param.requires_grad = False
    for module in [model.rgb_encoder, model.depth_output, model.flow_output]:
        for param in module.parameters():
            param.requires_grad = True

    optimizer_stage1 = optim.Adam([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr_stage1, weight_decay=1e-5)

    best_score = float('inf')
    for epoch in range(args.num_epochs_stage1):
        start = time.time()
        stats = run_epoch(optimizer_stage1, 'Stage1 %d/%d' % (epoch + 1, args.num_epochs_stage1))
        epe, mae = evaluate(model, val_loader, device, args.val_max_batches)
        score = mae / 10.0 + epe
        logging.info('Stage1 epoch %d: loss=%.4f depth=%.4f flow=%.4f val_epe=%.4f val_mae=%.2fcm (%.0fs)',
                     epoch + 1, stats['loss'], stats['depth'], stats['flow'], epe, mae, time.time() - start)
        if score < best_score:
            best_score = score
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, 'stage1_best.pth'))

    logging.info('STAGE 2: fine-tuning all parameters')
    for param in model.parameters():
        param.requires_grad = True

    backbone_params, rgb_params, depth_head_params, flow_head_params, other_params = [], [], [], [], []
    for name, param in model.named_parameters():
        if 'rgb_encoder' in name:
            rgb_params.append(param)
        elif 'depth_output' in name:
            depth_head_params.append(param)
        elif 'flow_output' in name:
            flow_head_params.append(param)
        elif 'encoder' in name:
            backbone_params.append(param)
        else:
            other_params.append(param)

    optimizer_stage2 = optim.Adam([
        {'params': backbone_params, 'lr': args.lr_stage2},
        {'params': rgb_params, 'lr': args.lr_stage2},
        {'params': depth_head_params, 'lr': args.lr_depth_head},
        {'params': flow_head_params, 'lr': args.lr_stage2},
        {'params': other_params, 'lr': args.lr_stage2}
    ], weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer_stage2,
                                                     T_max=args.num_epochs_stage2, eta_min=1e-7)

    best_score = float('inf')
    patience_counter = 0
    for epoch in range(args.num_epochs_stage2):
        start = time.time()
        stats = run_epoch(optimizer_stage2, 'Stage2 %d/%d' % (epoch + 1, args.num_epochs_stage2))
        scheduler.step()
        epe, mae = evaluate(model, val_loader, device, args.val_max_batches)
        score = mae / 10.0 + epe
        logging.info('Stage2 epoch %d: loss=%.4f depth=%.4f flow=%.4f val_epe=%.4f val_mae=%.2fcm (%.0fs)',
                     epoch + 1, stats['loss'], stats['depth'], stats['flow'], epe, mae, time.time() - start)

        if score < best_score:
            best_score = score
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, 'best_model_rgb.pth'))
            logging.info('saved best_model_rgb.pth (epe=%.4f mae=%.2fcm)', epe, mae)
        else:
            patience_counter += 1

        if (epoch + 1) % 20 == 0:
            torch.save(model.state_dict(),
                       os.path.join(args.checkpoint_dir, 'model_stage2_epoch_%d.pth' % (epoch + 1)))

        if patience_counter >= args.patience:
            logging.info('early stopping at epoch %d', epoch + 1)
            break

    logging.info('training finished, best score %.3f', best_score)


if __name__ == '__main__':
    main()
