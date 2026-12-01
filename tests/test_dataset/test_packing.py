# Copyright (c) OpenMMLab. All rights reserved.
import pickle
from unittest import TestCase

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from mmengine.dataset import default_collate, pseudo_collate
from mmengine.dataset.packing import PackedBatch
from mmengine.structures import BaseDataElement, InstanceData, PixelData


def _sample(i, shape=(3, 32, 24)):
    g = torch.Generator().manual_seed(i)
    img = torch.randint(0, 255, shape, dtype=torch.uint8, generator=g)
    ds = BaseDataElement(metainfo=dict(id=i, flip_indices=[0, 2, 1]))
    ds.gt_instances = InstanceData(
        keypoints=np.full((1, 3, 2), i, dtype=np.float32),
        weights=torch.rand(1, 3, generator=g),
        labels=torch.randint(0, 9, (1, 3), generator=g))
    ds.gt_fields = PixelData(heatmaps=torch.rand(3, 8, 6, generator=g))
    ds.score = torch.tensor(float(i))
    return dict(inputs=img, data_samples=ds, extra=[torch.arange(i + 1)])


class _DS(Dataset):

    def __init__(self, shapes):
        self.shapes = shapes

    def __len__(self):
        return len(self.shapes)

    def __getitem__(self, i):
        return _sample(i, self.shapes[i])


class _FixedDS(_DS):
    """Samples that ``default_collate`` can stack."""

    def __getitem__(self, i):
        sample = super().__getitem__(i)
        sample['extra'] = [torch.arange(3) + i]
        return sample


def _special():
    g = torch.Generator().manual_seed(0)
    base = torch.arange(24.).view(4, 6)
    t = torch.rand(3, generator=g)
    sample = BaseDataElement()
    sample.items_ = InstanceData(
        a=torch.rand(2, generator=g), b=torch.rand(2, generator=g))
    return dict(
        inputs=[base[:2], base[2:]],  # views of one storage
        transposed=base.t(),  # not contiguous
        grad=torch.rand(2, generator=g).requires_grad_(),
        shared=torch.ones(5).share_memory_(),
        twice=[t, t],  # one object twice
        samples=[sample, sample],  # one data element twice
        empty=torch.empty(0, 3),
        scalar=torch.tensor(7, dtype=torch.int64),
        named=(torch.rand(2, generator=g), 'name'),
        text='abc')


def _special_collate(data_batch):
    return PackedBatch(_special())


def _special_loader():
    return DataLoader(
        _DS([(3, 4, 4)]),
        batch_size=1,
        num_workers=1,
        collate_fn=_special_collate)


def _same_tensor(case, x, y):
    case.assertIs(type(x), type(y))
    case.assertEqual(x.dtype, y.dtype)
    case.assertEqual(x.shape, y.shape)
    case.assertEqual(x.stride(), y.stride())
    case.assertTrue(torch.equal(x, y))


def _assert_same_batch(case, a, b):
    case.assertIs(type(a), type(b))
    case.assertEqual(list(a), list(b))
    for x, y in zip(a['inputs'], b['inputs']):
        _same_tensor(case, x, y)
    for x, y in zip(a['extra'][0], b['extra'][0]):
        _same_tensor(case, x, y)
    for x, y in zip(a['data_samples'], b['data_samples']):
        case.assertIs(type(x), type(y))
        case.assertEqual(x.metainfo, y.metainfo)
        np.testing.assert_array_equal(x.gt_instances.keypoints,
                                      y.gt_instances.keypoints)
        _same_tensor(case, x.gt_instances.weights, y.gt_instances.weights)
        _same_tensor(case, x.gt_instances.labels, y.gt_instances.labels)
        _same_tensor(case, x.gt_fields.heatmaps, y.gt_fields.heatmaps)
        _same_tensor(case, x.score, y.score)


class TestPackedBatch(TestCase):

    def test_main_process_is_unchanged(self):
        batch = pseudo_collate([_sample(i) for i in range(4)])
        self.assertIs(type(batch), dict)

    def test_pickle_round_trip(self):
        shapes = [(3, 32, 24), (3, 40, 24), (3, 32, 24)]
        ref = pseudo_collate([_sample(i, s) for i, s in enumerate(shapes)])
        batch = pseudo_collate([_sample(i, s) for i, s in enumerate(shapes)])
        before = pickle.dumps(batch)
        out = pickle.loads(pickle.dumps(PackedBatch(batch)))
        self.assertIs(type(out), dict)
        _assert_same_batch(self, out, ref)
        # tensors of one dtype now share one buffer
        ptrs = {t.untyped_storage().data_ptr() for t in out['inputs']}
        self.assertEqual(len(ptrs), 1)
        self.assertTrue(all(t._base is None for t in out['inputs']))
        # packing did not change the batch it was given
        self.assertEqual(pickle.dumps(batch), before)

    def test_tensors_sent_as_they_are(self):
        for out in (pickle.loads(pickle.dumps(PackedBatch(_special()))),
                    next(iter(_special_loader()))):
            batch = _special()
            self.assertEqual(list(out), list(batch))
            for key in ('transposed', 'grad', 'shared', 'empty', 'scalar'):
                _same_tensor(self, out[key], batch[key])
            self.assertTrue(out['grad'].requires_grad)
            for x, y in zip(out['inputs'], batch['inputs']):
                _same_tensor(self, x, y)
            self.assertIs(out['twice'][0], out['twice'][1])
            self.assertIs(out['samples'][0], out['samples'][1])
            _same_tensor(self, out['samples'][0].items_.a,
                         batch['samples'][0].items_.a)
            self.assertIs(type(out['named']), tuple)
            _same_tensor(self, out['named'][0], batch['named'][0])
            self.assertEqual(out['named'][1], 'name')
            self.assertEqual(out['text'], 'abc')
        # views of one storage still share it after the transfer from a
        # worker (plain pickle does not keep this, packed or not)
        self.assertEqual(out['inputs'][0].untyped_storage().data_ptr(),
                         out['inputs'][1].untyped_storage().data_ptr())

    def test_with_workers(self):
        shapes = [(3, 32, 24)] * 6 + [(3, 16, 16)] * 2
        ds = _DS(shapes)
        ref = [
            pseudo_collate([ds[i] for i in range(j, j + 4)])
            for j in range(0, 8, 4)
        ]
        loader = DataLoader(
            ds, batch_size=4, num_workers=2, collate_fn=pseudo_collate)
        got = list(loader)
        self.assertEqual(len(got), len(ref))
        for a, b in zip(got, ref):
            _assert_same_batch(self, a, b)
            # sent as one buffer per dtype
            ptrs = {t.untyped_storage().data_ptr() for t in a['inputs']}
            self.assertEqual(len(ptrs), 1)
        loader = DataLoader(
            ds,
            batch_size=4,
            num_workers=2,
            collate_fn=pseudo_collate,
            pin_memory=torch.cuda.is_available())
        for a, b in zip(loader, ref):
            _assert_same_batch(self, a, b)

    def test_default_collate_with_workers(self):
        # default_collate stacks the inputs (in shared memory, as PyTorch's
        # collate does in a worker) and packs the data sample tensors
        ds = _FixedDS([(3, 32, 24)] * 8)
        ref = [
            default_collate([ds[i] for i in range(j, j + 4)])
            for j in range(0, 8, 4)
        ]
        self.assertNotIsInstance(ref[0], PackedBatch)
        for pin in (False, torch.cuda.is_available()):
            loader = DataLoader(
                ds,
                batch_size=4,
                num_workers=2,
                collate_fn=default_collate,
                pin_memory=pin)
            got = list(loader)
            self.assertEqual(len(got), len(ref))
            for a, b in zip(got, ref):
                self.assertIs(type(a), dict)
                _same_tensor(self, a['inputs'], b['inputs'])
                _same_tensor(self, a['extra'][0], b['extra'][0])
                for x, y in zip(a['data_samples'], b['data_samples']):
                    self.assertEqual(x.metainfo, y.metainfo)
                    _same_tensor(self, x.gt_instances.weights,
                                 y.gt_instances.weights)
                    _same_tensor(self, x.gt_fields.heatmaps,
                                 y.gt_fields.heatmaps)
                    _same_tensor(self, x.score, y.score)
                if not pin:
                    # the data sample tensors arrive in one buffer per dtype
                    ptrs = {
                        x.score.untyped_storage().data_ptr()
                        for x in a['data_samples']
                    }
                    self.assertEqual(len(ptrs), 1)
