# Copyright (c) OpenMMLab. All rights reserved.
import copy
import math
from collections import Counter
from typing import Dict, List, Mapping, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmengine.registry import MODELS
from mmengine.structures import BaseDataElement
from mmengine.utils import is_seq_of
from ..utils import stack_batch

CastData = Union[tuple, dict, BaseDataElement, torch.Tensor, list, bytes, str,
                 None]


@MODELS.register_module()
class BaseDataPreprocessor(nn.Module):
    """Base data pre-processor used for copying data to the target device.

    Subclasses inherit from ``BaseDataPreprocessor`` could override the
    forward method to implement custom data pre-processing, such as
    batch-resize, MixUp, or CutMix.

    Args:
        non_blocking (bool): Whether block current process
            when transferring data to device.
            New in version 0.3.0.

    Note:
        Data dictionary returned by dataloader must be a dict and at least
        contain the ``inputs`` key.
    """

    def __init__(self, non_blocking: Optional[bool] = False):
        super().__init__()
        self._non_blocking = non_blocking
        self._device = torch.device('cpu')

    def cast_data(self, data: CastData) -> CastData:
        """Copying data to the target device.

        On CUDA devices the CPU tensors in ``data`` are copied in a few
        large transfers (one per shared buffer, as
        :func:`~mmengine.dataset.pseudo_collate` delivers them from data
        loader workers, and one per dtype for the others) instead of one
        blocking copy per tensor. The result is the same: each tensor is
        replaced by a tensor on the device with the same shape, strides,
        dtype and values, which shares no memory with the other tensors.

        Args:
            data (dict): Data returned by ``DataLoader``.

        Returns:
            CollatedResult: Inputs and data sample at target device.
        """
        if type(self).cast_data is not BaseDataPreprocessor.cast_data:
            # A subclass customizes ``cast_data``: keep the recursion through
            # its method, one tensor at a time.
            return self._cast_data(data, None)
        moved: Dict[int, torch.Tensor] = {}
        if self.device.type == 'cuda':
            found: List[torch.Tensor] = []
            _find_cpu_tensors(data, found)
            # a tensor object found twice gets two copies, as before
            counts = Counter(id(t) for t in found)
            found = [t for t in found if counts[id(t)] == 1]
            if len(found) > 1:
                moved = _copy_to_device(found, self.device,
                                        bool(self._non_blocking))
        return self._cast_data(data, moved)

    def _cast_data(self, data: CastData,
                   moved: Optional[Dict[int, torch.Tensor]]) -> CastData:
        """The recursion of :meth:`cast_data`.

        Tensors already moved by :func:`_copy_to_device` are looked up in
        ``moved`` by ``id``. With ``moved=None`` it recurses through
        :meth:`cast_data`, one tensor at a time.
        """

        def cast(item):
            if moved is None:
                return self.cast_data(item)
            return self._cast_data(item, moved)

        # fast paths for the plain containers, same as the branches below
        if type(data) is list:
            return [cast(sample) for sample in data]  # type: ignore
        elif type(data) is tuple:
            return tuple(cast(sample) for sample in data)  # type: ignore
        elif type(data) is dict:
            return {key: cast(value)
                    for key, value in data.items()}  # type: ignore
        elif isinstance(data, Mapping):
            return {key: cast(data[key]) for key in data}
        elif isinstance(data, (str, bytes)) or data is None:
            return data
        elif isinstance(data, tuple) and hasattr(data, '_fields'):
            # namedtuple
            return type(data)(*(cast(sample) for sample in data))  # type: ignore  # noqa: E501  # yapf:disable
        elif isinstance(data, Sequence):
            return type(data)(cast(sample) for sample in data)  # type: ignore  # noqa: E501  # yapf:disable
        elif isinstance(data, torch.Tensor):
            new = moved.get(id(data)) if moved else None
            if new is not None:
                return new
            return data.to(self.device, non_blocking=self._non_blocking)
        elif isinstance(data, BaseDataElement):
            if moved and type(data).to is BaseDataElement.to:
                return self._data_element_to(data, moved)
            return data.to(self.device, non_blocking=self._non_blocking)
        else:
            return data

    def _data_element_to(self, data: BaseDataElement,
                         moved: Dict[int, torch.Tensor]) -> BaseDataElement:
        """:meth:`BaseDataElement.to` with the moved tensors.

        ``BaseDataElement.to`` builds the copy with ``new()``, which sets
        every field again through ``__setattr__`` and its checks. For data
        elements that use the base class's machinery, the copy is built
        directly instead: same class, a deep copy of the metainfo (as
        ``new()`` makes), the same field names, and the same data values
        except the moved ones, which have the shapes of the values they
        replace.
        """
        cls = type(data)
        if not _is_plain_element(cls) or any(
                isinstance(getattr(cls, k, None), property)
                for k in data._metainfo_fields):
            return self._data_element_to_by_api(data, moved)
        values = data.__dict__
        new_data = object.__new__(cls)
        new_values = new_data.__dict__
        new_values['_metainfo_fields'] = set(data._metainfo_fields)
        new_values['_data_fields'] = set(data._data_fields)
        new_values.update(
            copy.deepcopy({k: values[k]
                           for k in data._metainfo_fields}))
        for k in data.keys():
            v = getattr(data, k)
            if hasattr(v, 'to'):
                if isinstance(v, torch.Tensor) and id(v) in moved:
                    v = moved[id(v)]
                elif (isinstance(v, BaseDataElement)
                      and type(v).to is BaseDataElement.to):
                    v = self._data_element_to(v, moved)
                else:
                    v = v.to(self.device, non_blocking=self._non_blocking)
            if isinstance(getattr(cls, k, None), property):
                setattr(new_data, k, v)  # through the property's setter
            else:
                new_values[k] = v
        return new_data

    def _data_element_to_by_api(
            self, data: BaseDataElement,
            moved: Dict[int, torch.Tensor]) -> BaseDataElement:
        """:meth:`BaseDataElement.to` with the moved tensors, through the data
        element's own ``new`` and ``set_data``."""
        new_data = data.new()
        for k, v in data.items():
            if hasattr(v, 'to'):
                if isinstance(v, torch.Tensor) and id(v) in moved:
                    v = moved[id(v)]
                elif (isinstance(v, BaseDataElement)
                      and type(v).to is BaseDataElement.to):
                    v = self._data_element_to(v, moved)
                else:
                    v = v.to(self.device, non_blocking=self._non_blocking)
                new_data.set_data({k: v})
        return new_data

    def forward(self, data: dict, training: bool = False) -> Union[dict, list]:
        """Preprocesses the data into the model input format.

        After the data pre-processing of :meth:`cast_data`, ``forward``
        will stack the input tensor list to a batch tensor at the first
        dimension.

        Args:
            data (dict): Data returned by dataloader
            training (bool): Whether to enable training time augmentation.

        Returns:
            dict or list: Data in the same format as the model input.
        """
        return self.cast_data(data)  # type: ignore

    @property
    def device(self):
        return self._device

    def to(self, *args, **kwargs) -> nn.Module:
        """Overrides this method to set the :attr:`device`

        Returns:
            nn.Module: The model itself.
        """

        # Since Torch has not officially merged
        # the npu-related fields, using the _parse_to function
        # directly will cause the NPU to not be found.
        # Here, the input parameters are processed to avoid errors.
        if args and isinstance(args[0], str) and 'npu' in args[0]:
            args = tuple(
                [list(args)[0].replace('npu', torch.npu.native_device)])
        if kwargs and 'npu' in str(kwargs.get('device', '')):
            kwargs['device'] = kwargs['device'].replace(
                'npu', torch.npu.native_device)

        device = torch._C._nn._parse_to(*args, **kwargs)[0]
        if device is not None:
            self._device = torch.device(device)
        return super().to(*args, **kwargs)

    def cuda(self, *args, **kwargs) -> nn.Module:
        """Overrides this method to set the :attr:`device`

        Returns:
            nn.Module: The model itself.
        """
        self._device = torch.device(torch.cuda.current_device())
        return super().cuda()

    def musa(self, *args, **kwargs) -> nn.Module:
        """Overrides this method to set the :attr:`device`

        Returns:
            nn.Module: The model itself.
        """
        self._device = torch.device(torch.musa.current_device())
        return super().musa()

    def npu(self, *args, **kwargs) -> nn.Module:
        """Overrides this method to set the :attr:`device`

        Returns:
            nn.Module: The model itself.
        """
        self._device = torch.device(torch.npu.current_device())
        return super().npu()

    def mlu(self, *args, **kwargs) -> nn.Module:
        """Overrides this method to set the :attr:`device`

        Returns:
            nn.Module: The model itself.
        """
        self._device = torch.device(torch.mlu.current_device())
        return super().mlu()

    def cpu(self, *args, **kwargs) -> nn.Module:
        """Overrides this method to set the :attr:`device`

        Returns:
            nn.Module: The model itself.
        """
        self._device = torch.device('cpu')
        return super().cpu()


_PLAIN_ELEMENTS: Dict[type, bool] = {}


def _is_plain_element(cls: type) -> bool:
    """Whether a data element class copies itself with BaseDataElement's own
    methods, which ``_data_element_to`` reproduces."""
    plain = _PLAIN_ELEMENTS.get(cls)
    if plain is None:
        from mmengine.structures import InstanceData, PixelData
        names = ('__init__', 'new', 'to', 'set_metainfo', 'set_data',
                 'set_field', 'keys', 'items', 'metainfo_keys',
                 'metainfo_items')
        plain = (
            all(getattr(cls, n) is getattr(BaseDataElement, n)
                for n in names) and cls.__setattr__
            in (BaseDataElement.__setattr__, InstanceData.__setattr__,
                PixelData.__setattr__)
            and not any('__slots__' in vars(c)
                        for c in cls.__mro__ if c is not object))
        _PLAIN_ELEMENTS[cls] = plain
    return plain


def _can_batch_copy(t: torch.Tensor) -> bool:
    """Whether a copy of ``t`` made by :func:`_copy_to_device` is the same as
    ``t.to(device)``."""
    return (type(t) is torch.Tensor and t.device.type == 'cpu'
            and t.layout == torch.strided and not t.requires_grad
            and not t.is_quantized and not t.is_conj() and not t.is_neg()
            and t.numel() > 0 and t.is_contiguous())


def _find_cpu_tensors(data, out: List[torch.Tensor]) -> None:
    """Collect the CPU tensors that :meth:`BaseDataPreprocessor.cast_data`
    moves with ``Tensor.to`` and that :func:`_copy_to_device` can copy."""
    cls = type(data)
    if cls is list or cls is tuple:  # fast paths, same branches as below
        for item in data:
            _find_cpu_tensors(item, out)
    elif cls is dict:
        for value in data.values():
            _find_cpu_tensors(value, out)
    elif isinstance(data, Mapping):
        for key in data:
            _find_cpu_tensors(data[key], out)
    elif isinstance(data, (str, bytes)) or data is None:
        return
    elif isinstance(data, Sequence):
        for item in data:
            _find_cpu_tensors(item, out)
    elif isinstance(data, torch.Tensor):
        if _can_batch_copy(data):
            out.append(data)
    elif isinstance(data, BaseDataElement):
        # ``BaseDataElement.to`` moves the values that have ``to``; only
        # the tensors and data elements among them are looked into
        if type(data).to is BaseDataElement.to:
            for value in data.values():
                if isinstance(value, (torch.Tensor, BaseDataElement)):
                    _find_cpu_tensors(value, out)


def _copy_to_device(tensors: List[torch.Tensor], device: torch.device,
                    non_blocking: bool) -> Dict[int, torch.Tensor]:
    """Copy contiguous CPU tensors to ``device`` in a few transfers.

    Tensors that are disjoint views of one storage (and use at least half
    of it) are copied with their whole storage; the others are concatenated
    per dtype (into pinned memory if they are all pinned) and copied at
    once. Each result has the shape and strides of its source.

    Returns:
        dict: ``id(tensor)`` to its copy on ``device``.
    """
    moved: Dict[int, torch.Tensor] = {}
    by_storage: Dict[int, List[torch.Tensor]] = {}
    for t in tensors:
        by_storage.setdefault(t.untyped_storage().data_ptr(), []).append(t)

    loose: Dict[torch.dtype, List[torch.Tensor]] = {}
    for group in by_storage.values():
        storage = group[0].untyped_storage()
        spans = sorted((t.storage_offset() * t.element_size(),
                        t.numel() * t.element_size()) for t in group)
        disjoint = all(start + size <= next_start
                       for (start, size), (next_start,
                                           _) in zip(spans, spans[1:]))
        used = sum(size for _, size in spans)
        if len(group) > 1 and disjoint and 2 * used >= storage.nbytes():
            raw = torch.empty(0, dtype=torch.uint8).set_(storage)
            gpu_storage = raw.to(
                device, non_blocking=non_blocking).untyped_storage()
            for t in group:
                moved[id(t)] = torch.empty(
                    0, dtype=t.dtype,
                    device=device).set_(gpu_storage, t.storage_offset(),
                                        t.shape, t.stride())
        else:
            for t in group:
                loose.setdefault(t.dtype, []).append(t)

    for dtype, group in loose.items():
        if len(group) == 1:
            t = group[0]
            moved[id(t)] = t.to(device, non_blocking=non_blocking)
            continue
        flat = [t.reshape(-1) for t in group]
        total = sum(t.numel() for t in flat)
        pinned = all(t.is_pinned() for t in group)
        host = torch.empty(total, dtype=dtype, pin_memory=pinned)
        torch.cat(flat, out=host)
        gpu_storage = host.to(
            device, non_blocking=non_blocking).untyped_storage()
        offset = 0
        for t in group:
            moved[id(t)] = torch.empty(
                0, dtype=dtype, device=device).set_(gpu_storage, offset,
                                                    t.shape, t.stride())
            offset += t.numel()
    return moved


@MODELS.register_module()
class ImgDataPreprocessor(BaseDataPreprocessor):
    """Image pre-processor for normalization and bgr to rgb conversion.

    Accepts the data sampled by the dataloader, and preprocesses it into the
    format of the model input. ``ImgDataPreprocessor`` provides the
    basic data pre-processing as follows

    - Collates and moves data to the target device.
    - Converts inputs from bgr to rgb if the shape of input is (3, H, W).
    - Normalizes image with defined std and mean.
    - Pads inputs to the maximum size of current batch with defined
      ``pad_value``. The padding size can be divisible by a defined
      ``pad_size_divisor``
    - Stack inputs to batch_inputs.

    For ``ImgDataPreprocessor``, the dimension of the single inputs must be
    (3, H, W).

    Note:
        ``ImgDataPreprocessor`` and its subclass is built in the
        constructor of :class:`BaseDataset`.

    Args:
        mean (Sequence[float or int], optional): The pixel mean of image
            channels. If ``bgr_to_rgb=True`` it means the mean value of R,
            G, B channels. If the length of `mean` is 1, it means all
            channels have the same mean value, or the input is a gray image.
            If it is not specified, images will not be normalized. Defaults
            None.
        std (Sequence[float or int], optional): The pixel standard deviation of
            image channels. If ``bgr_to_rgb=True`` it means the standard
            deviation of R, G, B channels. If the length of `std` is 1,
            it means all channels have the same standard deviation, or the
            input is a gray image.  If it is not specified, images will
            not be normalized. Defaults None.
        pad_size_divisor (int): The size of padded image should be
            divisible by ``pad_size_divisor``. Defaults to 1.
        pad_value (float or int): The padded pixel value. Defaults to 0.
        bgr_to_rgb (bool): whether to convert image from BGR to RGB.
            Defaults to False.
        rgb_to_bgr (bool): whether to convert image from RGB to RGB.
            Defaults to False.
        non_blocking (bool): Whether block current process
            when transferring data to device.
            New in version v0.3.0.

    Note:
        if images do not need to be normalized, `std` and `mean` should be
        both set to None, otherwise both of them should be set to a tuple of
        corresponding values.
    """

    def __init__(self,
                 mean: Optional[Sequence[Union[float, int]]] = None,
                 std: Optional[Sequence[Union[float, int]]] = None,
                 pad_size_divisor: int = 1,
                 pad_value: Union[float, int] = 0,
                 bgr_to_rgb: bool = False,
                 rgb_to_bgr: bool = False,
                 non_blocking: Optional[bool] = False):
        super().__init__(non_blocking)
        assert not (bgr_to_rgb and rgb_to_bgr), (
            '`bgr2rgb` and `rgb2bgr` cannot be set to True at the same time')
        assert (mean is None) == (std is None), (
            'mean and std should be both None or tuple')
        if mean is not None:
            assert len(mean) == 3 or len(mean) == 1, (
                '`mean` should have 1 or 3 values, to be compatible with '
                f'RGB or gray image, but got {len(mean)} values')
            assert len(std) == 3 or len(std) == 1, (  # type: ignore
                '`std` should have 1 or 3 values, to be compatible with RGB '  # type: ignore # noqa: E501
                f'or gray image, but got {len(std)} values')  # type: ignore
            self._enable_normalize = True
            self.register_buffer('mean',
                                 torch.tensor(mean).view(-1, 1, 1), False)
            self.register_buffer('std',
                                 torch.tensor(std).view(-1, 1, 1), False)
        else:
            self._enable_normalize = False
        self._channel_conversion = rgb_to_bgr or bgr_to_rgb
        self.pad_size_divisor = pad_size_divisor
        self.pad_value = pad_value

    def forward(self, data: dict, training: bool = False) -> Union[dict, list]:
        """Performs normalization, padding and bgr2rgb conversion based on
        ``BaseDataPreprocessor``.

        Args:
            data (dict): Data sampled from dataset. If the collate
                function of DataLoader is :obj:`pseudo_collate`, data will be a
                list of dict. If collate function is :obj:`default_collate`,
                data will be a tuple with batch input tensor and list of data
                samples.
            training (bool): Whether to enable training time augmentation. If
                subclasses override this method, they can perform different
                preprocessing strategies for training and testing based on the
                value of ``training``.

        Returns:
            dict or list: Data in the same format as the model input.
        """
        data = self.cast_data(data)  # type: ignore
        _batch_inputs = data['inputs']  # type: ignore
        if self._can_stack(_batch_inputs):
            # Images of one size: process them as one batch tensor instead
            # of one by one, with the same result.
            _batch_inputs = torch.stack(_batch_inputs)
        # Process data with `pseudo_collate`.
        if is_seq_of(_batch_inputs, torch.Tensor):
            batch_inputs = []
            for _batch_input in _batch_inputs:
                # channel transform
                if self._channel_conversion:
                    _batch_input = _batch_input[[2, 1, 0], ...]  # type: ignore
                # Convert to float after channel conversion to ensure
                # efficiency
                _batch_input = _batch_input.float()  # type: ignore
                # Normalization.
                if self._enable_normalize:
                    if self.mean.shape[0] == 3:
                        assert _batch_input.dim(
                        ) == 3 and _batch_input.shape[0] == 3, (
                            'If the mean has 3 values, the input tensor '
                            'should in shape of (3, H, W), but got the tensor '
                            f'with shape {_batch_input.shape}')
                    _batch_input = (_batch_input - self.mean) / self.std
                batch_inputs.append(_batch_input)
            # Pad and stack Tensor.
            batch_inputs = stack_batch(batch_inputs, self.pad_size_divisor,
                                       self.pad_value)
        # Process data with `default_collate`.
        elif isinstance(_batch_inputs, torch.Tensor):
            assert _batch_inputs.dim() == 4, (
                'The input of `ImgDataPreprocessor` should be a NCHW tensor '
                'or a list of tensor, but got a tensor with shape: '
                f'{_batch_inputs.shape}')
            if self._channel_conversion:
                _batch_inputs = _batch_inputs[:, [2, 1, 0], ...]
            # Convert to float after channel conversion to ensure
            # efficiency
            _batch_inputs = _batch_inputs.float()
            if self._enable_normalize:
                _batch_inputs = (_batch_inputs - self.mean) / self.std
            h, w = _batch_inputs.shape[2:]
            target_h = math.ceil(
                h / self.pad_size_divisor) * self.pad_size_divisor
            target_w = math.ceil(
                w / self.pad_size_divisor) * self.pad_size_divisor
            pad_h = target_h - h
            pad_w = target_w - w
            batch_inputs = F.pad(_batch_inputs, (0, pad_w, 0, pad_h),
                                 'constant', self.pad_value)
        else:
            raise TypeError('Output of `cast_data` should be a dict of '
                            'list/tuple with inputs and data_samples, '
                            f'but got {type(data)}: {data}')  # type: ignore
        data['inputs'] = batch_inputs  # type: ignore
        data.setdefault('data_samples', None)  # type: ignore
        return data  # type: ignore

    def _can_stack(self, inputs) -> bool:
        """Whether the list of images ``inputs`` gives the same result when
        processed as one batch: (C, H, W) tensors of one shape, dtype and
        device, contiguous, and passing the per-image channel check."""
        if not is_seq_of(inputs, torch.Tensor) or not inputs:
            return False
        first = inputs[0]
        if first.dim() != 3 or (self._enable_normalize
                                and self.mean.shape[0] == 3
                                and first.shape[0] != 3):
            return False
        return all(
            type(t) is torch.Tensor and t.shape == first.shape and t.dtype ==
            first.dtype and t.device == first.device and t.is_contiguous()
            for t in inputs)
