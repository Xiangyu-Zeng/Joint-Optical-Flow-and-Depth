import os
import numpy as np
import torch
import cv2
from torch.utils.data import Dataset

from .utils.EventToVoxel import events_to_voxel
from .preLoader.mvsec import MVSEC

cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

Valid_Index_ForTrain = {
    'indoor_flying1': [314, 2199],
    'indoor_flying2': [314, 2199],
    'indoor_flying3': [314, 2199],
    'outdoor_day2': [1950, 28500],
    'outdoor_day1': [10167, 10954]
}
Valid_Index_ForTest = {
    'indoor_flying1': [314, 2199],
    'indoor_flying2': [314, 2199],
    'indoor_flying3': [314, 2199],
    'indoor_flying4': [196, 570],
    'outdoor_day1': [10167, 10954],
    'outdoor_day2': [1950, 28500]
}

_TS_BLOCK = 4096
_TS_CHUNK = 1 << 20


class EventTimeIndex():
    # Supports timestamp lookups without keeping the full event timestamp column in memory.
    def __init__(self, mv):
        self.mv = mv
        self.offsets = None
        self.timestamps = None

    def build(self):
        n = self.mv.len_event()
        offsets, stamps = [], []
        for start in range(0, n, _TS_CHUNK):
            stop = min(n, start + _TS_CHUNK)
            block = np.asarray(self.mv.event_data[start:stop, 2], dtype=np.float64)
            local = np.arange(0, len(block), _TS_BLOCK, dtype=np.int64)
            if len(local):
                offsets.append(start + local)
                stamps.append(block[local])
        self.offsets = np.concatenate(offsets) if offsets else np.zeros(0, np.int64)
        self.timestamps = np.concatenate(stamps) if stamps else np.zeros(0, np.float64)

    def find(self, t):
        if self.timestamps is None:
            self.build()
        i = int(np.searchsorted(self.timestamps, t, side='left'))
        lo = int(self.offsets[max(0, i - 1)])
        hi = min(int(self.offsets[min(len(self.offsets) - 1, i + 1)] + _TS_BLOCK), self.mv.len_event())
        block = np.asarray(self.mv.event_data[lo:hi, 2], dtype=np.float64)
        return lo + int(np.searchsorted(block, t, side='left'))


class MVSECSequence_flow_with_image(Dataset):

    def __init__(self, cfgs, name):
        self.root_path = cfgs['root_path']
        self.location = cfgs['location']
        self.name = name
        self.mvsec = MVSEC(os.path.join(self.root_path, 'data_hdf5'), name, self.location,
                           preload_event_ts=False)
        self.mvsec_right = None
        self.right_index = None

        self.crop_size = cfgs['crop_size']
        self.voxel_bins = cfgs['voxel_bins']
        self.dt = cfgs['dt']
        self.augmentor = cfgs.get('augment', False)
        self.max_flow = float(cfgs.get('max_flow', 20.0))
        self.stereo = bool(cfgs.get('stereo', True))
        self.image_source = cfgs.get('image_source', 'blended')
        self.use_rectified_events = bool(cfgs.get('rectify_events', True))

        self.split = cfgs['split']
        if self.split == 'train':
            lo, hi = Valid_Index_ForTrain[name]
        else:
            lo, hi = Valid_Index_ForTest[name]

        self.h, self.w = self.crop_size
        self.crop_y0 = max(0, (260 - self.h) // 2)
        self.crop_x0 = max(0, (346 - self.w) // 2)

        self.image_ts = np.asarray(self.mvsec.image_ts[:], dtype=np.float64)
        depth_ts = np.asarray(self.mvsec.gt_depth_ts[:], dtype=np.float64)
        self.n_gt = min(len(depth_ts), len(self.mvsec.gt_depth), len(self.mvsec.gt_timestamps))

        lo = max(1, lo)
        hi = min(hi, len(self.image_ts) - 1)
        frame_idx = np.arange(lo, hi, dtype=np.int64)
        # the last GT frame has no successor, drop images beyond it
        frame_idx = frame_idx[self.image_ts[frame_idx] < depth_ts[self.n_gt - 2]]
        self.frame_idx = frame_idx

        ts = self.image_ts[frame_idx]
        j = np.clip(np.searchsorted(depth_ts, ts, side='right') - 1, 0, self.n_gt - 2)
        right_closer = np.abs(depth_ts[j + 1] - ts) < np.abs(depth_ts[j] - ts)
        self.depth_idx = (j + right_closer.astype(np.int64)).astype(np.int64)

        self.start_no = lo
        self.data_len = len(self.frame_idx)

        self.left_index = EventTimeIndex(self.mvsec)

        self.dmax = 20.0 if 'indoor' in self.name else 200.0
        self.depth_scale = np.log1p(self.dmax)

    def _get_right(self):
        if self.mvsec_right is None:
            self.mvsec_right = MVSEC(os.path.join(self.root_path, 'data_hdf5'), self.name, 'right',
                                     preload_event_ts=False)
            self.right_index = EventTimeIndex(self.mvsec_right)
        return self.mvsec_right

    def _lut(self, side):
        calib = self.mvsec.calibration
        m = calib.left_map if side == 'left' else calib.right_map
        return np.ascontiguousarray(m.astype(np.float32))

    @staticmethod
    def _rectify(events, lut):
        if len(events) == 0:
            return events
        x = np.rint(events[:, 0]).astype(np.int64)
        y = np.rint(events[:, 1]).astype(np.int64)
        ok = (x >= 0) & (x < 346) & (y >= 0) & (y < 260)
        x, y = x[ok], y[ok]
        t, p = events[ok, 2], events[ok, 3]
        xr = np.rint(lut[y, x, 0]).astype(np.int64)
        yr = np.rint(lut[y, x, 1]).astype(np.int64)
        keep = (xr >= 0) & (xr < 346) & (yr >= 0) & (yr < 260)
        out = np.empty((int(keep.sum()), 4), dtype=np.float64)
        out[:, 0], out[:, 1], out[:, 2], out[:, 3] = xr[keep], yr[keep], t[keep], p[keep]
        return out

    def _events(self, mv, index, t0, t1):
        e0 = max(0, min(int(index.find(t0)), mv.len_event()))
        e1 = max(0, min(int(index.find(t1)), mv.len_event()))
        if e1 <= e0:
            return np.zeros((0, 4), dtype=np.float64)
        return np.asarray(mv.event_data[e0:e1])

    def _hist(self, events):
        if len(events) == 0:
            return np.zeros((260, 346, 2), np.float32)
        voxel = events_to_voxel(events, self.voxel_bins, 260, 346).transpose(1, 2, 0)
        pos = np.clip(voxel, 0, None).sum(axis=2, keepdims=True)
        neg = np.clip(-voxel, 0, None).sum(axis=2, keepdims=True)
        hist = np.concatenate([pos, neg], axis=2)
        m = hist.max()
        if m > 0:
            hist = hist / m
        return hist.astype(np.float32)

    def _crop(self, arr):
        return arr[self.crop_y0:self.crop_y0 + self.h, self.crop_x0:self.crop_x0 + self.w]

    def __getitem__(self, index):
        index = int(index)
        i = int(self.frame_idx[index])
        k = int(self.depth_idx[index])
        t0 = self.image_ts[i]
        t1 = self.image_ts[i + 1]

        lut_left = self._lut('left')
        if self.stereo:
            lut_right = self._lut('right')
            right = self._get_right()
            ev_left = self._events(self.mvsec, self.left_index, t0, t1)
            ev_right = self._events(right, self.right_index, t0, t1)
            if self.use_rectified_events:
                ev_left = self._rectify(ev_left, lut_left)
                ev_right = self._rectify(ev_right, lut_right)
            voxel_0 = self._crop(self._hist(ev_left))
            voxel_1 = self._crop(self._hist(ev_right))
        else:
            ev_pre = self._events(self.mvsec, self.left_index, self.image_ts[i - 1], t0)
            ev_mid = self._events(self.mvsec, self.left_index, t0, t1)
            if self.use_rectified_events:
                ev_pre = self._rectify(ev_pre, lut_left)
                ev_mid = self._rectify(ev_mid, lut_left)
            voxel_0 = self._crop(self._hist(ev_pre))
            voxel_1 = self._crop(self._hist(ev_mid))

        flow = np.asarray(self.mvsec.estimate_flow(t0, t1), dtype=np.float32)
        if self.use_rectified_events:
            flow = cv2.remap(flow, lut_left[..., 0], lut_left[..., 1], cv2.INTER_LINEAR)
        flow = self._crop(flow)
        fx, fy = flow[..., 0], flow[..., 1]
        valid = (np.linalg.norm(flow, axis=2) > 0) & (np.abs(fx) < 1000) & (np.abs(fy) < 1000)
        if self.name == 'outdoor_day1' or self.name == 'outdoor_day2':
            valid[193 - self.crop_y0:, :] = False
        flow = np.clip(flow, -self.max_flow, self.max_flow) / self.max_flow

        depth = np.asarray(self.mvsec.get_depth(k), dtype=np.float32)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        depth = self._crop(depth)
        depth_valid = np.isfinite(depth) & (depth > 0.1) & (depth <= self.dmax)
        depth_norm = np.log1p(np.clip(depth, 0.0, self.dmax)) / self.depth_scale
        depth_norm = np.where(depth_valid, depth_norm, 0.0).astype(np.float32)

        if self.image_source == 'blended':
            rgb = np.asarray(self.mvsec.get_blended_image(k))
            if rgb.ndim == 2:
                rgb = np.tile(rgb[..., None], (1, 1, 3))
        else:
            rgb = np.asarray(self.mvsec.get_image(k))
            if rgb.ndim == 2:
                rgb = np.tile(rgb[..., None], (1, 1, 3))
            if self.use_rectified_events:
                rgb = cv2.remap(rgb, lut_left[..., 0], lut_left[..., 1], cv2.INTER_LINEAR)
        rgb = self._crop(rgb)

        if self.augmentor:
            voxel_0, voxel_1, flow, valid, rgb, depth_norm, depth_valid = self._flip(
                voxel_0, voxel_1, flow, valid, rgb, depth_norm, depth_valid)

        batch = {'voxel_0': torch.from_numpy(np.ascontiguousarray(voxel_0.transpose(2, 0, 1))).float(),
                 'voxel_1': torch.from_numpy(np.ascontiguousarray(voxel_1.transpose(2, 0, 1))).float(),
                 'target': torch.from_numpy(np.ascontiguousarray(flow.transpose(2, 0, 1))).float(),
                 'valid': torch.from_numpy(np.ascontiguousarray(valid)).float().unsqueeze(0),
                 'rgb_0': torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255.0,
                 'rgb_1': torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255.0,
                 'depth': torch.from_numpy(np.ascontiguousarray(depth_norm)).float().unsqueeze(0),
                 'depth_valid': torch.from_numpy(np.ascontiguousarray(depth_valid)).float().unsqueeze(0),
                 'dmax': torch.tensor(self.dmax, dtype=torch.float32),
                 'frame': int(k)}

        return batch

    def _flip(self, voxel_0, voxel_1, flow, valid, rgb, depth_norm, depth_valid):
        if np.random.rand() < 0.5:
            voxel_0 = voxel_0[:, ::-1]
            voxel_1 = voxel_1[:, ::-1]
            flow = flow[:, ::-1] * np.array([-1.0, 1.0], dtype=np.float32)
            valid = valid[:, ::-1]
            rgb = rgb[:, ::-1]
            depth_norm = depth_norm[:, ::-1]
            depth_valid = depth_valid[:, ::-1]
        return (np.ascontiguousarray(voxel_0), np.ascontiguousarray(voxel_1),
                np.ascontiguousarray(flow), np.ascontiguousarray(valid),
                np.ascontiguousarray(rgb), np.ascontiguousarray(depth_norm),
                np.ascontiguousarray(depth_valid))

    def __len__(self):
        return self.data_len
