# Copyright (c) OpenMMLab. All rights reserved.
"""Send collated batches from data loader workers as a few large tensors.

When a data loader worker sends a batch to the main process, PyTorch moves
every tensor of the batch into its own shared-memory segment and passes one
file descriptor per tensor. :func:`~mmengine.dataset.pseudo_collate` keeps
one tensor per sample and field (the image, the target heatmaps, the keypoint
weights...), so a batch of 64 samples costs a few hundred segment
allocations, copies and ``mmap`` calls in the main process. With fast models
this, and not the data transforms, can limit the training speed.

:class:`PackedBatch` is a ``dict`` that, when pickled, copies its tensors into
one shared-memory buffer per dtype. Unpickling returns a plain ``dict`` with
the same structure, whose tensors have the same shapes, strides, dtypes and
values as before, as views of those buffers.

Tensors whose transfer cannot be reproduced exactly from a copy are sent the
usual way: tensors that are not plain CPU tensors (subclasses, sparse,
quantized, requiring grad), non-contiguous tensors, tensors already in shared
memory, and tensors sharing memory with another tensor of the batch. A tensor
object that appears twice in the batch is still one object after the
transfer.
"""
import collections
from typing import Any, Callable, Dict, List, Tuple

import torch

from mmengine.structures import BaseDataElement

__all__ = ['PackedBatch']


class _Slot:
    """Placeholder for a tensor of a packed batch.

    ``index >= 0`` points into the packed tensors, ``index < 0`` into the
    tensors sent the usual way.
    """

    __slots__ = ('index', )

    def __init__(self, index: int = 0):
        self.index = index

    def __reduce__(self):
        return (_Slot, (self.index, ))


_PLAIN_PICKLING: Dict[type, bool] = {}


def _has_plain_pickling(cls: type) -> bool:
    """Whether instances of ``cls`` pickle as their ``__dict__``."""
    plain = _PLAIN_PICKLING.get(cls)
    if plain is None:
        plain = (
            cls.__reduce_ex__ is object.__reduce_ex__
            and cls.__reduce__ is object.__reduce__
            and getattr(cls, '__getstate__', None) is getattr(
                object, '__getstate__', None)
            and not hasattr(cls, '__setstate__')
            and not hasattr(cls, '__slots__'))
        _PLAIN_PICKLING[cls] = plain
    return plain


def _map_tensors(obj: Any, fn: Callable, target: type, copy: bool,
                 memo: Dict[int, Any]) -> Any:
    """Replace each instance of ``target`` in ``obj`` by ``fn(instance)``.

    Walks plain lists, tuples and dicts and the data fields of data elements;
    other objects are returned unchanged. With ``copy=True`` the containers
    are copied and ``obj`` is left as it was, otherwise they are changed in
    place. ``memo`` maps the ids of visited containers to their results, so
    a container that appears twice is handled once and stays one object.
    """
    if isinstance(obj, target):
        return fn(obj)
    cls = type(obj)
    if not (cls is list or cls is dict or cls is PackedBatch or cls is tuple or
            (isinstance(obj, BaseDataElement) and _has_plain_pickling(cls))):
        return obj
    done = memo.get(id(obj))
    if done is not None:
        return done[1]
    new: Any
    if cls is tuple:
        new = tuple(_map_tensors(item, fn, target, copy, memo) for item in obj)
    elif cls is list:
        new = list(obj) if copy else obj
        memo[id(obj)] = (obj, new)
        for i, item in enumerate(new):
            new[i] = _map_tensors(item, fn, target, copy, memo)
    elif cls is dict or cls is PackedBatch:
        new = dict(obj) if copy else obj
        memo[id(obj)] = (obj, new)
        for key in new:
            new[key] = _map_tensors(new[key], fn, target, copy, memo)
    else:
        if copy:
            # a shallow copy: writing ``__dict__`` directly skips the checks
            # in ``__setattr__`` (e.g. InstanceData's length check), which a
            # placeholder would not pass
            new = object.__new__(cls)
            new.__dict__.update(obj.__dict__)
        else:
            new = obj
        memo[id(obj)] = (obj, new)
        values = new.__dict__
        # ``_data_fields`` also lists property names (``gt_instances``)
        # next to the attributes behind them (``_gt_instances``)
        for key in new._data_fields:
            if key in values:
                values[key] = _map_tensors(values[key], fn, target, copy, memo)
    # keep ``obj`` alive so that its id is not reused during the walk
    memo[id(obj)] = (obj, new)
    return new


def _packable(t: torch.Tensor) -> bool:
    return (type(t) is torch.Tensor and t.device.type == 'cpu'
            and t.layout == torch.strided and not t.requires_grad
            and not t.is_quantized and not t.is_conj() and not t.is_neg()
            and t.numel() > 0 and t.is_contiguous() and not t.is_shared())


def _empty_shared(numel: int, dtype: torch.dtype) -> torch.Tensor:
    """A 1-D tensor in shared memory, so that pickling it does not copy."""
    new_shared = getattr(torch.UntypedStorage, '_new_shared', None)
    if new_shared is not None:
        try:
            storage = new_shared(numel * dtype.itemsize)
            return torch.empty(0, dtype=dtype).set_(storage)
        except (RuntimeError, TypeError, AttributeError):
            pass
    return torch.empty(numel, dtype=dtype)


def _pack(
    batch: dict
) -> Tuple[Any, Dict[torch.dtype, torch.Tensor], List, List[torch.Tensor]]:
    """Copy the tensors of ``batch`` into one buffer per dtype.

    Returns a copy of the batch with :class:`_Slot` placeholders, the
    buffers, ``(dtype, offset, shape, stride)`` per packed tensor, and the
    tensors sent the usual way.
    """
    slots: Dict[int, _Slot] = {}
    found: List[Tuple[_Slot, torch.Tensor]] = []

    def take(t: torch.Tensor) -> _Slot:
        slot = slots.get(id(t))
        if slot is None:
            slot = slots[id(t)] = _Slot()
            found.append((slot, t))
        return slot

    skeleton = _map_tensors(batch, take, torch.Tensor, True, {})

    # tensors that share memory keep sharing it only if sent the usual way
    owners = collections.Counter(t.untyped_storage().data_ptr()
                                 for _, t in found if _packable(t))
    packed: List[torch.Tensor] = []
    passthrough: List[torch.Tensor] = []
    for slot, t in found:
        if _packable(t) and owners[t.untyped_storage().data_ptr()] == 1:
            slot.index = len(packed)
            packed.append(t)
        else:
            passthrough.append(t)
            slot.index = -len(passthrough)

    sizes: Dict[torch.dtype, int] = {}
    specs = []
    for t in packed:
        offset = sizes.get(t.dtype, 0)
        specs.append((t.dtype, offset, tuple(t.shape), t.stride()))
        sizes[t.dtype] = offset + t.numel()
    buffers = {dtype: _empty_shared(n, dtype) for dtype, n in sizes.items()}
    for t, (dtype, offset, shape, stride) in zip(packed, specs):
        torch.as_strided(buffers[dtype], shape, stride, offset).copy_(t)
    return skeleton, buffers, specs, passthrough


def _unpack(skeleton: Any, buffers: Dict[torch.dtype, torch.Tensor],
            specs: List, passthrough: List[torch.Tensor]) -> Any:
    """Inverse of :func:`_pack`, run in the receiving process."""
    made: Dict[int, torch.Tensor] = {}

    def give(slot: _Slot) -> torch.Tensor:
        if slot.index < 0:
            return passthrough[-slot.index - 1]
        t = made.get(slot.index)
        if t is None:
            dtype, offset, shape, stride = specs[slot.index]
            # not a view (``_base`` is None), like a tensor sent on its own
            t = torch.empty(
                0, dtype=dtype).set_(buffers[dtype].untyped_storage(), offset,
                                     shape, stride)
            made[slot.index] = t
        return t

    return _map_tensors(skeleton, give, _Slot, False, {})


class PackedBatch(dict):
    """A batch ``dict`` whose tensors are pickled as one buffer per dtype.

    :func:`~mmengine.dataset.pseudo_collate` returns its batches as
    ``PackedBatch`` inside data loader worker processes. It behaves like the
    ``dict`` it holds. Unpickling it (in the main process) returns a plain
    ``dict``, so the main process never sees this class.
    """

    __slots__ = ()

    def __reduce__(self):
        return (_unpack, _pack(self))
