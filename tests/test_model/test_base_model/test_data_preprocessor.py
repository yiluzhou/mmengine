# Copyright (c) OpenMMLab. All rights reserved.
import pickle
import unittest
from collections import namedtuple
from collections.abc import Mapping, Sequence
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from mmengine.dataset.packing import PackedBatch
from mmengine.model import BaseDataPreprocessor, ImgDataPreprocessor
from mmengine.structures import BaseDataElement, InstanceData
from mmengine.testing import assert_allclose


class TestBaseDataPreprocessor(TestCase):

    def test_init(self):
        base_data_preprocessor = BaseDataPreprocessor()
        self.assertEqual(base_data_preprocessor._device.type, 'cpu')
        self.assertEqual(base_data_preprocessor._non_blocking, False)

        base_data_preprocessor = BaseDataPreprocessor(True)
        self.assertEqual(base_data_preprocessor._device.type, 'cpu')
        self.assertEqual(base_data_preprocessor._non_blocking, True)

    def test_forward(self):
        # Test cpu forward with list of data samples.
        base_data_preprocessor = BaseDataPreprocessor()
        input1 = torch.randn(1, 3, 5)
        input2 = torch.randn(1, 3, 5)
        label1 = torch.randn(1)
        label2 = torch.randn(1)

        # Test with dict of batch inputs and batch data samples
        data = dict(inputs=[input1, input2], data_sample=[label1, label2])
        output = base_data_preprocessor(data)
        batch_inputs, batch_labels = output['inputs'], output['data_sample']
        self.assertTrue(torch.is_floating_point(batch_inputs[0]))
        self.assertEqual(batch_inputs[0].shape, (1, 3, 5))

        assert_allclose(input1, batch_inputs[0])
        assert_allclose(input2, batch_inputs[1])
        assert_allclose(label1, batch_labels[0])
        assert_allclose(label2, batch_labels[1])

        # Test with tuple of batch inputs and batch data samples
        data = (torch.stack([input1, input2]), (label1, label2))
        batch_inputs, batch_labels = base_data_preprocessor(data)
        self.assertTrue(torch.is_floating_point(batch_inputs))
        self.assertEqual(batch_inputs[0].shape, (1, 3, 5))
        self.assertEqual(batch_inputs[1].shape, (1, 3, 5))
        self.assertTrue(torch.is_floating_point(batch_inputs[0]))

        # Test cuda forward
        if torch.cuda.is_available():
            # Test with list of data samples.
            data = dict(inputs=[input1, input2], data_sample=[label1, label2])
            base_data_preprocessor = base_data_preprocessor.cuda()
            output = base_data_preprocessor(data)
            batch_inputs, batch_labels = output['inputs'], output[
                'data_sample']
            self.assertTrue(torch.is_floating_point(batch_inputs[0]))
            self.assertEqual(batch_inputs[0].device.type, 'cuda')

            # Fallback to test with cpu.
            base_data_preprocessor = base_data_preprocessor.cpu()
            output = base_data_preprocessor(data)
            batch_inputs, batch_labels = output['inputs'], output[
                'data_sample']
            self.assertTrue(torch.is_floating_point(batch_inputs[0]))
            self.assertEqual(batch_inputs[0].device.type, 'cpu')

            # Test `base_data_preprocessor` can be moved to cuda again.
            base_data_preprocessor = base_data_preprocessor.to('cuda:0')
            output = base_data_preprocessor(data)
            batch_inputs, batch_labels = output['inputs'], output[
                'data_sample']
            self.assertTrue(torch.is_floating_point(batch_inputs[0]))
            self.assertEqual(batch_inputs[0].device.type, 'cuda')

            # device of `base_data_preprocessor` is cuda, output should be
            # cuda tensor.
            self.assertEqual(batch_inputs[0].device.type, 'cuda')
            self.assertEqual(batch_labels[0].device.type, 'cuda')

        # Test forward with string value
        data = dict(string='abc')
        base_data_preprocessor(data)


class TestImgDataPreprocessor(TestBaseDataPreprocessor):

    def test_init(self):
        # Initiate processor without arguments
        data_processor = ImgDataPreprocessor()
        self.assertFalse(data_processor._channel_conversion)
        self.assertFalse(hasattr(data_processor, 'mean'))
        self.assertFalse(hasattr(data_processor, 'std'))
        self.assertEqual(data_processor.pad_size_divisor, 1)
        assert_allclose(data_processor.pad_value, torch.tensor(0))

        # Initiate model with bgr2rgb, mean, std .etc..
        data_processor = ImgDataPreprocessor(
            bgr_to_rgb=True,
            mean=[0, 0, 0],
            std=[255, 255, 255],
            pad_size_divisor=16,
            pad_value=10)
        self.assertTrue(data_processor._enable_normalize)
        self.assertTrue(data_processor._channel_conversion, True)
        assert_allclose(data_processor.mean,
                        torch.tensor([0, 0, 0]).view(-1, 1, 1))
        assert_allclose(data_processor.std,
                        torch.tensor([255, 255, 255]).view(-1, 1, 1))
        assert_allclose(data_processor.pad_value, torch.tensor(10))
        self.assertEqual(data_processor.pad_size_divisor, 16)

        with self.assertRaisesRegex(AssertionError, '`mean` should have'):
            ImgDataPreprocessor(mean=(1, 2), std=(1, 2, 3))

        with self.assertRaisesRegex(AssertionError, '`std` should have'):
            ImgDataPreprocessor(mean=(1, 2, 3), std=(1, 2))

        with self.assertRaisesRegex(AssertionError, '`bgr2rgb` and `rgb2bgr`'):
            ImgDataPreprocessor(bgr_to_rgb=True, rgb_to_bgr=True)

        with self.assertRaisesRegex(AssertionError, 'mean and std should be'):
            ImgDataPreprocessor(
                bgr_to_rgb=True,
                mean=None,
                std=[255, 255, 255],
                pad_size_divisor=16,
                pad_value=10)

        data_processor = ImgDataPreprocessor(
            bgr_to_rgb=True, pad_size_divisor=16, pad_value=10)
        self.assertFalse(data_processor._enable_normalize)

    def test_forward(self):
        # Test `pad_value`, `to_rgb`, `pad_size_divisor`.
        data_preprocessor = ImgDataPreprocessor(
            mean=[127.5],
            std=[1, 2, 3],
            pad_size_divisor=16,
            pad_value=10,
            rgb_to_bgr=True,
        )
        inputs1 = torch.randn(3, 10, 10)
        inputs2 = torch.randn(3, 15, 15)
        data_sample1 = InstanceData(bboxes=torch.randn(5, 4))
        data_sample2 = InstanceData(bboxes=torch.randn(5, 4))

        data = dict(
            inputs=[inputs1.clone(), inputs2.clone()],
            data_sample=[data_sample1.clone(),
                         data_sample2.clone()])

        std = torch.tensor([1, 2, 3]).view(-1, 1, 1)
        target_inputs1 = (inputs1.clone()[[2, 1, 0], ...] - 127.5) / std
        target_inputs2 = (inputs2.clone()[[2, 1, 0], ...] - 127.5) / std

        target_inputs1 = F.pad(target_inputs1, (0, 6, 0, 6), value=10)
        target_inputs2 = F.pad(target_inputs2, (0, 1, 0, 1), value=10)

        target_inputs = [target_inputs1, target_inputs2]
        output = data_preprocessor(data, True)
        inputs, data_samples = output['inputs'], output['data_sample']
        self.assertTrue(torch.is_floating_point(inputs))

        target_data_samples = [data_sample1, data_sample2]
        for input_, data_sample, target_input, target_data_sample in zip(
                inputs, data_samples, target_inputs, target_data_samples):
            assert_allclose(input_, target_input)
            assert_allclose(data_sample.bboxes, target_data_sample.bboxes)

        # Test image without normalization.
        data_preprocessor = ImgDataPreprocessor(
            pad_size_divisor=16,
            pad_value=10,
            rgb_to_bgr=True,
        )
        target_inputs1 = (inputs1.clone()[[2, 1, 0], ...])
        target_inputs2 = (inputs2.clone()[[2, 1, 0], ...])
        target_inputs1 = F.pad(target_inputs1, (0, 6, 0, 6), value=10)
        target_inputs2 = F.pad(target_inputs2, (0, 1, 0, 1), value=10)

        target_inputs = [target_inputs1, target_inputs2]
        output = data_preprocessor(data, True)
        inputs, data_samples = output['inputs'], output['data_sample']
        self.assertTrue(torch.is_floating_point(inputs))

        target_data_samples = [data_sample1, data_sample2]
        for input_, data_sample, target_input, target_data_sample in zip(
                inputs, data_samples, target_inputs, target_data_samples):
            assert_allclose(input_, target_input)
            assert_allclose(data_sample.bboxes, target_data_sample.bboxes)

        # Test gray image with 3 dim mean will raise error
        data_preprocessor = ImgDataPreprocessor(
            mean=(127.5, 127.5, 127.5), std=(127.5, 127.5, 127.5))
        data = dict(
            inputs=[torch.ones(10, 10), torch.ones(10, 10)], data_sample=None)
        with self.assertRaisesRegex(AssertionError,
                                    'If the mean has 3 values'):
            data_preprocessor(data)

        data = dict(
            inputs=[torch.ones(10, 10), torch.ones(10, 10)], data_sample=None)
        with self.assertRaisesRegex(AssertionError,
                                    'If the mean has 3 values'):
            data_preprocessor(data)

        # Test stacked batch inputs and batch data samples
        data_preprocessor = ImgDataPreprocessor(
            mean=(127.5, 127.5, 127.5),
            std=(127.5, 127.5, 127.5),
            rgb_to_bgr=True,
            pad_size_divisor=16)
        _batch_inputs = torch.randn(2, 3, 10, 10)
        _batch_labels = [torch.randn(1), torch.randn(1)]
        data = dict(inputs=_batch_inputs, data_sample=_batch_labels)
        output = data_preprocessor(data)
        inputs, data_samples = output['inputs'], output['data_sample']
        target_batch_inputs = _batch_inputs[:, [2, 1, 0], ...]
        target_batch_inputs = (target_batch_inputs - 127.5) / 127.5
        target_batch_inputs = F.pad(target_batch_inputs, (0, 6, 0, 6), value=0)
        self.assertEqual(inputs.shape, torch.Size([2, 3, 16, 16]))
        self.assertTrue(torch.is_floating_point(inputs))
        assert_allclose(target_batch_inputs, inputs)

        # Test batch inputs without convert channel order and pad
        data_preprocessor = ImgDataPreprocessor(
            mean=(127.5, 127.5, 127.5), std=(127.5, 127.5, 127.5))
        _batch_inputs = torch.randn(2, 3, 10, 10)
        _batch_labels = [torch.randn(1), torch.randn(1)]
        data = dict(inputs=_batch_inputs, data_sample=_batch_labels)
        output = data_preprocessor(data)
        inputs, data_samples = output['inputs'], output['data_sample']
        target_batch_inputs = (_batch_inputs - 127.5) / 127.5
        self.assertEqual(inputs.shape, torch.Size([2, 3, 10, 10]))
        self.assertTrue(torch.is_floating_point(inputs))
        assert_allclose(target_batch_inputs, inputs)

        # Test empty `data_sample`
        data = dict(
            inputs=[inputs1.clone(), inputs2.clone()], data_sample=None)
        output = data_preprocessor(data, True)
        inputs, data_samples = output['inputs'], output['data_sample']
        self.assertIsNone(data_samples)
        self.assertTrue(torch.is_floating_point(inputs))


def _reference_cast_data(data, device, non_blocking=False):
    """``BaseDataPreprocessor.cast_data`` before the batched copies."""
    if isinstance(data, Mapping):
        return {
            key: _reference_cast_data(data[key], device, non_blocking)
            for key in data
        }
    elif isinstance(data, (str, bytes)) or data is None:
        return data
    elif isinstance(data, tuple) and hasattr(data, '_fields'):
        return type(data)(*(_reference_cast_data(sample, device, non_blocking)
                            for sample in data))
    elif isinstance(data, Sequence):
        return type(data)(
            _reference_cast_data(sample, device, non_blocking)
            for sample in data)
    elif isinstance(data, (torch.Tensor, BaseDataElement)):
        return data.to(device, non_blocking=non_blocking)
    else:
        return data


class _WithProperty(BaseDataElement):
    """A field behind a property, like the data samples of the OpenMMLab
    libraries."""

    @property
    def gt(self):
        return self._gt

    @gt.setter
    def gt(self, value):
        self.set_field(value, '_gt', dtype=InstanceData)


class _OwnTo(BaseDataElement):

    def to(self, *args, **kwargs):
        new = super().to(*args, **kwargs)
        new.set_metainfo(dict(own_to=True))
        return new


_Pair = namedtuple('_Pair', ['first', 'second'])


def _batch(pinned=False):
    g = torch.Generator().manual_seed(0)
    base = torch.arange(24.).view(4, 6)
    shared = torch.rand(10, generator=g)
    twice = torch.rand(3, generator=g)
    samples = []
    for i, shape in enumerate([(3, 8, 6), (3, 8, 6), (3, 10, 6)]):
        sample = _WithProperty(
            metainfo=dict(id=i, ann=dict(box=[1.0, 2.0], ids=[i])))
        sample.gt = InstanceData(
            weights=torch.rand(1, 3, generator=g),
            labels=torch.randint(0, 9, (1, 3), generator=g),
            boxes=np.zeros((1, 4), dtype=np.float32))
        sample.heatmaps = torch.rand(3, 4, 4, generator=g)
        sample.extras = [torch.rand(2, generator=g)]  # no `to`: stays on CPU
        sample.own = _OwnTo(x=torch.rand(2, generator=g))
        samples.append(sample)
    inputs = [
        torch.randint(0, 255, s, dtype=torch.uint8, generator=g)
        for s in [(3, 8, 6), (3, 8, 6), (3, 10, 6)]
    ]
    if pinned:
        inputs = [t.pin_memory() for t in inputs]
    return dict(
        inputs=inputs,
        data_samples=samples,
        overlapping=[shared[:6], shared[4:]],
        transposed=base.t(),
        grad=torch.rand(2, generator=g).requires_grad_(),
        twice=[twice, twice],
        pair=_Pair(torch.rand(2, generator=g), 'b'),
        scalar=torch.tensor(3),
        empty=torch.empty(0, 2),
        text='abc',
        nothing=None)


class TestBatchedCastData(TestCase):
    """``cast_data`` copies CPU tensors to CUDA in a few transfers; the result
    must be the same as copying each tensor with ``to``."""

    def _assert_same(self, out, ref, tensors):
        self.assertIs(type(out), type(ref))
        if isinstance(ref, torch.Tensor):
            self.assertEqual(out.device, ref.device)
            self.assertEqual(out.dtype, ref.dtype)
            self.assertEqual(out.shape, ref.shape)
            self.assertEqual(out.stride(), ref.stride())
            self.assertEqual(out.requires_grad, ref.requires_grad)
            self.assertEqual(out.grad_fn is None, ref.grad_fn is None)
            self.assertTrue(
                torch.equal(out.detach().cpu(),
                            ref.detach().cpu()))
            tensors.append(out)
        elif isinstance(ref, Mapping):
            self.assertEqual(list(out), list(ref))
            for key in ref:
                self._assert_same(out[key], ref[key], tensors)
        elif isinstance(ref, (list, tuple)):
            self.assertEqual(len(out), len(ref))
            for x, y in zip(out, ref):
                self._assert_same(x, y, tensors)
        elif isinstance(ref, BaseDataElement):
            self.assertEqual(out.metainfo, ref.metainfo)
            self.assertEqual(out._metainfo_fields, ref._metainfo_fields)
            self.assertEqual(out._data_fields, ref._data_fields)
            self.assertEqual(sorted(out.keys()), sorted(ref.keys()))
            for key in ref.keys():
                self._assert_same(out.get(key), ref.get(key), tensors)
        elif isinstance(ref, np.ndarray):
            np.testing.assert_array_equal(out, ref)
        else:
            self.assertEqual(out, ref)

    def _check(self, data, non_blocking=False):
        preprocessor = BaseDataPreprocessor(non_blocking=non_blocking)
        preprocessor.cuda()
        ref = _reference_cast_data(data, preprocessor.device, non_blocking)
        out = preprocessor.cast_data(data)
        torch.cuda.synchronize()
        tensors = []
        self._assert_same(out, ref, tensors)
        # as with ``to``, no two results overlap in memory
        spans = sorted(
            (t.data_ptr(), t.data_ptr() + t.numel() * t.element_size())
            for t in tensors if t.is_cuda and t.numel() > 0)
        for (_, end), (start, _) in zip(spans, spans[1:]):
            self.assertLessEqual(end, start)
        return out

    @unittest.skipIf(not torch.cuda.is_available(), 'requires CUDA')
    def test_same_as_tensor_to(self):
        self._check(_batch())
        self._check(_batch(), non_blocking=True)
        self._check(_batch(pinned=True))
        self._check(_batch(pinned=True), non_blocking=True)
        data = _batch()
        out = self._check(data)
        # the metainfo is a deep copy, as with ``to``
        self.assertIsNot(out['data_samples'][0].ann,
                         data['data_samples'][0].ann)
        self.assertIsInstance(out['data_samples'][0].gt, InstanceData)
        self.assertTrue(out['data_samples'][0].gt.weights.is_cuda)
        # the images were copied in one transfer
        ptrs = {t.untyped_storage().data_ptr() for t in out['inputs']}
        self.assertEqual(len(ptrs), 1)
        # one object found twice gives two tensors, as with ``to``
        self.assertIsNot(out['twice'][0], out['twice'][1])
        self.assertTrue(out['data_samples'][0].own.metainfo['own_to'])

    @unittest.skipIf(not torch.cuda.is_available(), 'requires CUDA')
    def test_packed_batch(self):
        # tensors that are views of one buffer per dtype, as pseudo_collate
        # sends them from data loader workers
        batch = _batch()
        for key in ('overlapping', 'transposed', 'grad', 'twice'):
            batch.pop(key)
        packed = pickle.loads(pickle.dumps(PackedBatch(batch)))
        ptrs = {t.untyped_storage().data_ptr() for t in packed['inputs']}
        self.assertEqual(len(ptrs), 1)
        out = self._check(packed)
        ptrs = {t.untyped_storage().data_ptr() for t in out['inputs']}
        self.assertEqual(len(ptrs), 1)
        self._check(packed, non_blocking=True)

    @unittest.skipIf(not torch.cuda.is_available(), 'requires CUDA')
    def test_subclass_with_own_cast_data(self):
        seen = []

        class Own(BaseDataPreprocessor):

            def cast_data(self, data):
                seen.append(type(data))
                return super().cast_data(data)

        preprocessor = Own().cuda()
        ref = _reference_cast_data(_batch(), preprocessor.device)
        out = preprocessor.cast_data(_batch())
        self._assert_same(out, ref, [])
        # called for the nested items too, as before
        self.assertIn(torch.Tensor, seen)

    def test_cpu_is_unchanged(self):
        preprocessor = BaseDataPreprocessor()
        data = _batch()
        out = preprocessor.cast_data(data)
        self.assertIs(out['inputs'][0], data['inputs'][0])


class TestImgDataPreprocessorStack(TestCase):
    """Images of one size are processed as one batch; the result must be the
    same as processing them one by one."""

    def _compare(self, inputs, **kwargs):
        preprocessor = ImgDataPreprocessor(**kwargs)
        if inputs[0].is_cuda:
            preprocessor.cuda()
        out = preprocessor(dict(inputs=list(inputs)))['inputs']
        with patch.object(ImgDataPreprocessor, '_can_stack',
                          lambda self, inputs: False):
            ref = preprocessor(dict(inputs=list(inputs)))['inputs']
        self.assertEqual(out.shape, ref.shape)
        self.assertEqual(out.dtype, ref.dtype)
        self.assertEqual(out.stride(), ref.stride())
        self.assertTrue(torch.equal(out, ref))

    def test_same_as_one_by_one(self):
        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
        for device in devices:
            g = torch.Generator().manual_seed(0)
            same = [
                torch.randint(
                    0, 255, (3, 30, 22), generator=g,
                    dtype=torch.uint8).to(device) for _ in range(4)
            ]
            for kwargs in (dict(),
                           dict(
                               mean=[123.675, 116.28, 103.53],
                               std=[58.395, 57.12, 57.375],
                               bgr_to_rgb=True),
                           dict(
                               mean=[127.5],
                               std=[127.5],
                               pad_size_divisor=32,
                               pad_value=3)):
                self._compare(same, **kwargs)
                self._compare(same[:1], **kwargs)
                self._compare([t.float() for t in same], **kwargs)
                mixed = same[:2] + [same[2][:, :20]]
                self._compare(mixed, **kwargs)

    def test_checks_are_kept(self):
        preprocessor = ImgDataPreprocessor(mean=[0, 0, 0], std=[1, 1, 1])
        gray = [torch.zeros(1, 4, 4), torch.zeros(1, 4, 4)]
        with self.assertRaisesRegex(AssertionError, 'shape of'):
            preprocessor(dict(inputs=gray))
