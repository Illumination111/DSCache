"""Shared native Qwen2.5-VL stream runtime (Transformers 4.57.3).

Distributed in each fork so a standalone checkout is sufficient. Algorithms live
in qwen_policy.py; no global monkey patches or replacement language model.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

# Set BLAS/tokenizer limits before importing numerical libraries.
for _thread_variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_thread_variable] = '2'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.cache_utils import DynamicCache


@dataclass
class StreamConfig:
    model_path: str = '/publicdata/model/Qwen2.5-VL-7B-Instruct'
    device: str = 'cuda:0'
    max_pixels: int = 153664
    max_new_tokens: int = 256
    cpu_threads: int = 2
    total_budget_bytes: int | None = None
    # Algorithm-specific knobs are explicit; these are not equal-byte budgets.
    cache_tokens: int = 6000
    decoded_frame_reserve_bytes: int = 0
    budget_metadata_reserve_bytes: int = 65536
    recent_tokens: int = 392
    retain_tokens: int = 50
    retrieval_tokens: int = 12544
    quant_bits: int = 4
    group_size: int = 50
    short_pairs: int = 4
    long_pairs: int = 16
    granularities: tuple = (49, 196, 784)
    keep_ratios: tuple = (.7, .5, .3)
    granularity_topks: tuple = (12, 3, 1)
    scatter_ratio: float = .2
    retrieval_ratio: float = .5
    independent_recent: bool = False
    history_read_stride: int = 1
    history_read_window_pairs: int | None = None
    latest_frame_scale: float = 1.0
    continuous_mrope: bool = False

    def __post_init__(self):
        for name in ('max_pixels', 'max_new_tokens', 'cpu_threads', 'cache_tokens',
                     'retain_tokens', 'retrieval_tokens', 'group_size', 'long_pairs'):
            if getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')
        if self.decoded_frame_reserve_bytes < 0 or self.budget_metadata_reserve_bytes < 0:
            raise ValueError('budget reserves must be nonnegative')
        if self.quant_bits not in (2, 4):
            raise ValueError('quant_bits must be 2 or 4')
        if not 0 < self.retrieval_ratio <= 1 or not 0 <= self.scatter_ratio <= 1:
            raise ValueError('invalid retrieval/scatter ratio')
        if self.total_budget_bytes is not None and self.total_budget_bytes <= 0:
            raise ValueError('total_budget_bytes must be positive')
        if any(g <= 0 for g in self.granularities) or any(not 0 < r <= 1 for r in self.keep_ratios):
            raise ValueError('MuKV granularities and keep ratios must be positive')
        if any(k < 0 for k in self.granularity_topks):
            raise ValueError('MuKV retrieval counts must be nonnegative')
        if self.recent_tokens < 0 or self.short_pairs < 0:
            raise ValueError('recent_tokens and short_pairs must be nonnegative')
        if not (len(self.granularities) == len(self.keep_ratios) == len(self.granularity_topks)):
            raise ValueError('MuKV scale configuration lengths differ')
        if type(self.independent_recent) is not bool:
            raise ValueError('independent_recent must be a boolean')
        if type(self.history_read_stride) is not int or self.history_read_stride < 1:
            raise ValueError('history_read_stride must be a positive integer')
        window = self.history_read_window_pairs
        if window is not None and (type(window) is not int or window < 0):
            raise ValueError('history_read_window_pairs must be a nonnegative integer or None')
        scale = self.latest_frame_scale
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale < 1:
            raise ValueError('latest_frame_scale must be a finite number >= 1')
        if type(self.continuous_mrope) is not bool:
            raise ValueError('continuous_mrope must be a boolean')
        if (scale > 1 or self.continuous_mrope) and not self.independent_recent:
            raise ValueError('latest_frame_scale and continuous_mrope require independent_recent=True')


def limit_cpu(n=2):
    """Pin this process and spawned workers to the requested CPU count."""
    if type(n) is not int or n < 1:
        raise ValueError('CPU count must be a positive integer')
    if hasattr(os, 'sched_getaffinity'):
        allowed = sorted(os.sched_getaffinity(0))
        offset = int(os.environ.get('BASELINE_CPU_OFFSET', '0'))
        selected = allowed[offset:offset + n]
        if len(selected) < n:
            selected = allowed[:n] if len(allowed) >= n else allowed
        # sched_setaffinity(0) applies only to the calling Linux thread.
        # Restrict pre-existing BLAS/PyTorch threads as well.
        for task in Path('/proc/self/task').iterdir():
            try:
                os.sched_setaffinity(int(task.name), selected)
            except ProcessLookupError:
                pass
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = str(n)
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    torch.set_num_threads(n)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=n)
    except ImportError:
        pass


def pairs(cache):
    return [(layer.keys, layer.values) for layer in cache.layers] if cache is not None else []


def cache_from(items, state_from=None):
    cache = DynamicCache()
    for i, (k, v) in enumerate(items):
        cache.update(k, v, i)
    if hasattr(state_from, "linear_state"):
        cache.linear_state = state_from.linear_state
    return cache


def clone_cache(cache):
    return cache_from([(k.clone(), v.clone()) for k, v in pairs(cache)], state_from=cache)


def retrieval_cache(base, selector):
    """Select history inside each native attention layer, using that layer's Q."""
    cache = clone_cache(base)
    cache.stream_selector = selector
    cache.stream_selected = set()
    cache.stream_extra_tail = None
    return cache


def concat_cache(caches):
    caches = [c for c in caches if c is not None and len(c.layers)]
    if not caches:
        return DynamicCache()
    return cache_from([(torch.cat([pairs(c)[i][0] for c in caches], 2),
                        torch.cat([pairs(c)[i][1] for c in caches], 2))
                       for i in range(len(caches[0].layers))], state_from=caches[-1])


def slice_cache(cache, start, stop=None):
    # Clone slices: a view must not retain an unreported full history allocation.
    return cache_from([(k[:, :, start:stop].clone(), v[:, :, start:stop].clone()) for k, v in pairs(cache)], state_from=cache)


def mrope_factors(rotary, reference, positions, sections):
    """Pack Qwen's three axes into the head dimension, for unrepeated GQA K."""
    cos, sin = rotary(reference, positions)
    return tuple(torch.cat([part[i % 3] for i, part in enumerate(x.split(sections * 2, dim=-1))],
                           dim=-1).unsqueeze(1) for x in (cos, sin))


def rotate_raw_key(keys, factors):
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import rotate_half
    cos, sin = factors
    if keys.ndim != 4 or cos.shape != (keys.shape[0], 1, *keys.shape[2:]) or sin.shape != cos.shape:
        raise ValueError('raw K and MRoPE positions must agree in batch, length, and head dimension')
    return keys * cos + rotate_half(keys) * sin


class _RawPrefillCache(DynamicCache):
    """Store projection K/V but serve a rotated K view to native attention."""
    def __init__(self, past, factors):
        super().__init__()
        self.layers = [copy.copy(layer) for layer in past.layers]
        self.factors = factors
        self.projected = {}

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        # Native attention already rotated the *new* K. Retrieve its original
        # projection without recomputing it or inverting the BF16 rotation.
        raw = self.projected.pop(layer_idx).reshape(
            key_states.shape[0], key_states.shape[2], key_states.shape[1], key_states.shape[3]).transpose(1, 2)
        if self.factors is not None:
            past = rotate_raw_key(self.layers[layer_idx].keys, self.factors)
            key_states = torch.cat((past, key_states), dim=2)
        _, values = super().update(raw, value_states, layer_idx, cache_kwargs)
        return key_states, values


def storage_report(tree):
    """Deduplicate physical tensor storage, separately by device; count metadata."""
    seen_objects, seen_storage, result = set(), set(), {'cpu': 0, 'cuda': 0, 'metadata': 0}
    keepalive = []  # prevent temporary cache-pair container IDs from being reused
    def visit(obj):
        keepalive.append(obj)
        if id(obj) in seen_objects:
            return
        seen_objects.add(id(obj))
        if isinstance(obj, torch.Tensor):
            storage = obj.untyped_storage()
            key = (str(obj.device), storage.data_ptr(), storage.nbytes())
            if key not in seen_storage:
                seen_storage.add(key)
                result['cuda' if obj.is_cuda else 'cpu'] += storage.nbytes()
        elif type(obj).__module__ == 'numpy' and hasattr(obj, 'nbytes'):
            base = obj
            while getattr(base, 'base', None) is not None and hasattr(base.base, 'nbytes'):
                base = base.base
            key = ('numpy', base.__array_interface__['data'][0], base.nbytes)
            if key not in seen_storage:
                seen_storage.add(key)
                result['cpu'] += base.nbytes
        elif isinstance(obj, DynamicCache):
            for layer in obj.layers:
                visit(layer.keys)
                visit(layer.values)
            if hasattr(obj, "linear_state"):
                visit(obj.linear_state)
        elif isinstance(obj, dict):
            result['metadata'] += __import__('sys').getsizeof(obj)
            for k, v in obj.items():
                visit(k); visit(v)
        elif isinstance(obj, (list, tuple)):
            result['metadata'] += __import__('sys').getsizeof(obj)
            for value in obj:
                visit(value)
        else:
            result['metadata'] += __import__('sys').getsizeof(obj)
    try:
        visit(tree)
    finally:
        keepalive.clear()
        visit = None  # break the recursive closure cycle deterministically
    result['total'] = sum(result.values())
    return result


def parse_answer(text, options=None, multiple=False):
    """Strict option-set parser; invalid/ambiguous output remains invalid."""
    if not options:
        return {'text': text.strip(), 'valid': bool(text.strip())}
    cleaned = text.strip().upper()
    cleaned = re.sub(r'^(?:ANSWER|答案)\s*[:：]\s*', '', cleaned)
    cleaned = re.sub(r'[().\[\]\s]', '', cleaned)
    if not re.fullmatch(r'[A-Z](?:[,、;/]?[A-Z])*', cleaned):
        return {'text': text, 'valid': False, 'indices': []}
    letters = re.findall('[A-Z]', cleaned)
    indices = sorted(set(ord(x) - 65 for x in letters))
    valid = all(i < len(options) for i in indices) and (multiple or len(indices) == 1)
    return {'text': text, 'valid': valid, 'indices': indices if valid else []}


def _format_option(index, option):
    letter = chr(65 + index)
    label = re.escape(letter)
    # Strip only a matching, delimited label in fallback prompts. Option
    # contents and explicit benchmark prompts must not be reinterpreted.
    prefix = rf'^[ \t]*(?:{label}[.)、:：]|\({label}\))[ \t]+(?=\S)'
    return f'{letter}. {re.sub(prefix, "", str(option), count=1)}'


class QwenStreamAdapter:
    """Question-independent prefill, explicit MRoPE and rollback-only queries."""
    def __init__(self, model, processor, config=None, policy=None):
        self.config = config or StreamConfig()
        limit_cpu(self.config.cpu_threads)
        if model.config.model_type != 'qwen2_5_vl':
            raise ValueError('requires Qwen2.5-VL')
        if model.config.text_config.use_sliding_window:
            raise ValueError('sliding-window backbone is not part of this protocol')
        self.model = model.eval().requires_grad_(False)
        self.processor = processor
        self.text_model = model.model.language_model
        self.output_head = model.lm_head
        self.embedding = model.get_input_embeddings()
        from .qwen_policy import Policy
        if policy is None:
            policy = Policy(self.config)
        if (self.config.latest_frame_scale > 1 or self.config.continuous_mrope) and not isinstance(policy, Policy):
            raise ValueError('latest_frame_scale and continuous_mrope require the native DSCache policy')
        if self.config.latest_frame_scale > 1 and model.config.vision_config.temporal_patch_size != 2:
            raise ValueError('latest_frame_scale requires Qwen temporal patches of two RGB frames')
        if self.config.continuous_mrope and self.text_model.rotary_emb.rope_type != 'default':
            raise ValueError('continuous_mrope requires Qwen default (fixed-frequency) MRoPE')
        self.policy = policy
        self.stream_id = None
        self._capture = False
        self._queries = {}
        self._hooks = [layer.self_attn.register_forward_pre_hook(self._capture_query, with_kwargs=True)
                       for layer in self.text_model.layers]
        self.reset()

    @classmethod
    def load(cls, config=None):
        config = config or StreamConfig()
        limit_cpu(config.cpu_threads)
        kind = json.loads((Path(config.model_path) / 'config.json').read_text())['model_type']
        if kind != 'qwen2_5_vl':
            if (config.independent_recent or config.history_read_stride != 1
                    or config.history_read_window_pairs is not None
                    or config.latest_frame_scale > 1 or config.continuous_mrope):
                raise ValueError('DSCache query read options require Qwen2.5-VL')
            from .vlm_backbones import load_backbone
            return load_backbone(cls, config, kind)
        dtype = torch.float32 if config.device == 'cpu' else torch.bfloat16
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config.model_path, dtype=dtype, attn_implementation='sdpa', local_files_only=True)
        model.to(config.device)
        processor = AutoProcessor.from_pretrained(config.model_path, local_files_only=True,
                                                   min_pixels=28 * 28, max_pixels=config.max_pixels)
        return cls(model, processor, config)

    @property
    def device(self):
        return self.embedding.weight.device

    def _capture_query(self, module, args, kwargs):
        cache = kwargs.get('past_key_values')
        selecting = (hasattr(cache, 'stream_selector') and module.layer_idx not in cache.stream_selected)
        if not self._capture and not selecting:
            return
        hidden = kwargs.get('hidden_states', args[0] if args else None)
        query = module.q_proj(hidden).view(hidden.shape[0], hidden.shape[1], -1, module.head_dim).transpose(1, 2)
        cos, sin = kwargs['position_embeddings']
        dummy = query.new_zeros(query.shape[0], module.config.num_key_value_heads, query.shape[2], query.shape[3])
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb
        query, _ = apply_multimodal_rotary_pos_emb(query, dummy, cos, sin, module.rope_scaling['mrope_section'])
        self._queries[module.layer_idx] = query[:, :, -32:].detach()
        if selecting:
            k, v = cache.stream_selector(module.layer_idx, query)
            if cache.stream_extra_tail is not None:
                extra_k, extra_v = pairs(cache.stream_extra_tail)[module.layer_idx]
                k, v = torch.cat((k, extra_k), 2), torch.cat((v, extra_v), 2)
            cache.layers[module.layer_idx].keys = k
            cache.layers[module.layer_idx].values = v
            cache.stream_selected.add(module.layer_idx)
            # The native model prepared its mask before per-layer retrieval.
            # Rebuild it for the actual selected history, preserving causality
            # between question tokens even when the history became shorter.
            length, past = hidden.shape[1], k.shape[2]
            mask = hidden.new_zeros((1, 1, length, past + length))
            tail = torch.full((length, length), torch.finfo(hidden.dtype).min,
                              device=hidden.device, dtype=hidden.dtype).triu(1)
            mask[:, :, :, past:] = tail
            kwargs['attention_mask'] = mask
            return args, kwargs

    def reset(self):
        self._clear_state()
        if self.stream_id is not None:
            self._init_prompt()
            self._check_budget()

    def _clear_state(self):
        if hasattr(self.policy, 'release'):
            self.policy.release()
        self.pending = []
        self.dialogue_events = []
        self.last_timestamp = None
        self.frames_seen = 0
        self.next_position = 0
        self.video_origin = 0
        self.system_cache = None
        self._queries.clear()
        self.last_answer = None
        self.timings = {'vision': 0., 'prefill': 0., 'query': 0.}
        self.policy.reset()
        self.budget_violation = None
        self.budget_usage = {'checks': 0, 'last_bytes': 0, 'maximum_bytes': 0}
        self._active_query_cache = None
        self._workspace_peaks = {'prepared_vision_tensors': 0, 'query_kv': 0}
        self._initialized = False

    def open_stream(self, stream_id='stream', **metadata):
        if self.stream_id is not None:
            raise RuntimeError('close the previous stream first')
        self.reset()
        self.stream_id = str(stream_id)
        self._init_prompt()
        self._check_budget()
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
        return self.stream_id

    @torch.inference_mode()
    def _init_prompt(self):
        ids = self.processor.tokenizer(
            '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|>',
            return_tensors='pt', add_special_tokens=False)['input_ids'].to(self.device)
        pos = torch.arange(ids.shape[-1], device=self.device).view(1, 1, -1).expand(3, 1, -1)
        embeddings = self.embedding(ids)
        if self.config.continuous_mrope:
            self.system_cache = self.forward_raw(embeddings, DynamicCache(), pos)
        else:
            self.system_cache = self.forward(embeddings, DynamicCache(), pos).past_key_values
        self.next_position = self.video_origin = ids.shape[-1]
        self.policy.initialize(self)
        self._initialized = True

    @torch.inference_mode()
    def forward(self, embeddings, cache, positions, capture=False, attentions=False):
        self._capture = capture
        self._queries.clear()
        previous = self.model.config.text_config._attn_implementation
        if attentions:
            self.model.config.text_config._attn_implementation = 'eager'
        try:
            return self.text_model(inputs_embeds=embeddings, past_key_values=cache,
                                   position_ids=positions, use_cache=True, output_attentions=attentions,
                                   return_dict=True)
        finally:
            self._capture = False
            self.model.config.text_config._attn_implementation = previous

    def _mrope_factors(self, reference, positions):
        return mrope_factors(self.text_model.rotary_emb, reference, positions,
                             self.model.config.text_config.rope_scaling['mrope_section'])

    @torch.inference_mode()
    def forward_raw(self, embeddings, cache, positions):
        """Native causal prefill with a read-only input cache of unrotated K/V."""
        past = cache.get_seq_length()
        if positions.shape != (3, embeddings.shape[0], past + embeddings.shape[1]):
            raise ValueError('continuous MRoPE positions must cover past and new input')
        factors = self._mrope_factors(embeddings, positions[:, :, :past]) if past else None
        work = _RawPrefillCache(cache, factors)
        hooks = []
        try:
            for idx, layer in enumerate(self.text_model.layers):
                def capture(_module, _args, output, idx=idx):
                    work.projected[idx] = output
                hooks.append(layer.self_attn.k_proj.register_forward_hook(capture))
            self.forward(embeddings, work, positions[:, :, past:])
        finally:
            for hook in hooks:
                hook.remove()
        raw = DynamicCache()
        raw.layers = work.layers
        return raw

    @torch.inference_mode()
    def rotate_query_cache(self, raw, positions):
        """The text decoder consumes native post-RoPE K and the original V."""
        factors = self._mrope_factors(self.embedding.weight, positions)
        cache = DynamicCache()
        for layer in raw.layers:
            rotated = copy.copy(layer)
            rotated.keys = rotate_raw_key(layer.keys, factors)
            # DynamicLayer.update concatenates V, so its original storage is read-only.
            cache.layers.append(rotated)
        return cache

    def continuous_positions(self, ordinary_grids, latest_grid=None):
        """DSCache's contiguous video pad run, with a separate final grid."""
        merge = self.model.config.vision_config.spatial_merge_size
        step = self.model.config.vision_config.tokens_per_second
        grids = []
        for t, h, w in ordinary_grids:
            if grids and grids[-1][1:] == (h, w):
                grids[-1] = (grids[-1][0] + t, h, w)
            else:
                grids.append((t, h, w))
        if latest_grid is not None:
            # Even a source-clamped latest image has its own video grid in DSCache.
            grids.append(latest_grid)
        base = self.video_origin
        chunks = [torch.arange(base, device=self.device).view(1, 1, -1).expand(3, 1, -1)]
        for t, h, w in grids:
            if min(t, h, w) <= 0 or h % merge or w % merge:
                raise ValueError('invalid Qwen video grid for continuous MRoPE')
            h, w = h // merge, w // merge
            time = (torch.arange(t, device=self.device) * step).long().view(t, 1, 1).expand(t, h, w)
            height = torch.arange(h, device=self.device).view(1, h, 1).expand(t, h, w)
            width = torch.arange(w, device=self.device).view(1, 1, w).expand(t, h, w)
            chunks.append(torch.stack((time, height, width)).reshape(3, 1, -1) + base)
            base += max(int((t - 1) * step), h - 1, w - 1) + 1
        return torch.cat(chunks, 2), base

    @staticmethod
    def _unpack(item):
        if isinstance(item, dict):
            return float(item['timestamp']), item['frame']
        if hasattr(item, 'timestamp'):
            return float(item.timestamp), item.frame
        return float(item[0]), item[1]

    def push_frames(self, frames, visible_until=None):
        if self.stream_id is None:
            raise RuntimeError('open_stream first')
        if visible_until is not None and not math.isfinite(visible_until):
            raise ValueError('visible_until must be finite')
        for item in frames:
            stamp, frame = self._unpack(item)
            if not math.isfinite(stamp) or stamp < 0:
                raise ValueError('timestamps must be finite and nonnegative')
            if visible_until is not None and stamp > visible_until:
                raise ValueError('future frame')
            if self.last_timestamp is not None and stamp <= self.last_timestamp:
                raise ValueError('timestamps must be strictly increasing (no duplicate frames)')
            # Own a compact decoded frame buffer, whose bytes can be counted.
            import numpy as np
            from PIL import Image
            if isinstance(frame, Image.Image):
                frame = np.array(frame.convert('RGB'), copy=True)
            elif isinstance(frame, torch.Tensor):
                frame = frame.detach().cpu()
                if frame.ndim == 3 and frame.shape[0] == 3:
                    frame = frame.permute(1, 2, 0)
                frame = frame.numpy().copy()
            else:
                frame = np.array(frame, copy=True)
            if frame.ndim != 3 or frame.shape[-1] != 3:
                raise ValueError('frames must be RGB HWC arrays or CHW RGB tensors')
            if frame.dtype != np.uint8:
                if np.issubdtype(frame.dtype, np.floating) and np.isfinite(frame).all() and frame.min() >= 0 and frame.max() <= 1:
                    frame = np.rint(frame * 255).astype(np.uint8)
                else:
                    raise ValueError('frames require uint8 RGB or float RGB in [0, 1]')
            if self.config.latest_frame_scale > 1:
                # The raw window owns the frame; don't also queue/encode the
                # latest frame as an ordinary pair on the query path.
                self.policy.ingest_raw(self, (stamp, frame))
            else:
                self.pending.append((stamp, frame))
            self.last_timestamp = stamp
            self.frames_seen += 1
            if len(self.pending) == 2:
                self._prefill_pair(self.pending, self.policy.ingest)
                self.pending.clear()
            self._check_budget()
        return {'frames': self.frames_seen, 'pending': len(self.pending)}

    def _prefill_pair(self, frames, ingest):
        features, positions, grid = self._prepare_pair(frames)
        if self.device.type == 'cuda': torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        ingest(self, features, positions, grid)
        if self.device.type == 'cuda': torch.cuda.synchronize(self.device)
        self.timings['prefill'] += time.perf_counter() - start
        self.next_position = max(self.next_position, int(positions.max()) + 1)

    def prefill_until(self, timestamp, frames=()):
        self.push_frames(frames, visible_until=timestamp)
        if self.last_timestamp is not None and self.last_timestamp > timestamp:
            raise ValueError('history contains future frames')

    def inject_dialogue(self, timestamp, role, content):
        if self.stream_id is None:
            raise RuntimeError('open_stream first')
        if role not in ('user', 'assistant', 'tool') or not isinstance(content, str):
            raise ValueError('dialogue requires a valid role and text content')
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError('invalid dialogue timestamp')
        if self.dialogue_events and timestamp < self.dialogue_events[-1]['timestamp']:
            raise ValueError('dialogue events must be chronological')
        self.dialogue_events.append({'timestamp': float(timestamp), 'role': role, 'content': content})
        self._check_budget()

    @torch.inference_mode()
    def _prepare_pair(self, frames):
        features, grid = self._encode_video(frames)
        return features, self._source_positions(frames, grid, features.shape[1]), grid

    @torch.inference_mode()
    def _encode_video(self, frames, *, pixel_scale=1.):
        from PIL import Image
        import numpy as np
        converted = []
        pixel_target = self.config.max_pixels * pixel_scale * pixel_scale
        for _, frame in frames:
            if isinstance(frame, torch.Tensor):
                frame = frame.detach().cpu().numpy()
                if frame.ndim == 3 and frame.shape[0] == 3:
                    frame = frame.transpose(1, 2, 0)
            frame = frame if isinstance(frame, Image.Image) else Image.fromarray(np.asarray(frame, dtype=np.uint8))
            frame = frame.convert('RGB')
            w, h = frame.size
            scale = min(1., math.sqrt(pixel_target / (w * h)))
            target = (max(28, int(w * scale) // 28 * 28), max(28, int(h * scale) // 28 * 28))
            if target[0] * target[1] > pixel_target:
                raise ValueError('max_pixels too small for image aspect ratio')
            converted.append(frame.resize(target))
        if any(image.size != converted[0].size for image in converted[1:]):
            raise ValueError('a video must keep a constant decoded frame size')
        if self.device.type == 'cuda': torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        batch = self.processor.video_processor(videos=[converted], return_tensors='pt', do_resize=False,
                                                do_sample_frames=False)
        grid = batch['video_grid_thw'].to(self.device)
        pixels = batch['pixel_values_videos'].to(device=self.device, dtype=self.model.dtype)
        features = torch.cat(self.model.model.get_video_features(pixels, grid), 0).unsqueeze(0)
        if self.device.type == 'cuda': torch.cuda.synchronize(self.device)
        self.timings['vision'] += time.perf_counter() - start
        prepared = storage_report([pixels, features, grid])
        # A corresponding int64 three-axis tensor is built after encoding.
        self._workspace_peaks['prepared_vision_tensors'] = max(
            self._workspace_peaks['prepared_vision_tensors'],
            prepared['cpu'] + prepared['cuda'] + features.shape[1] * 3 * 8)
        return features, grid

    def _source_positions(self, frames, grid, num_tokens):
        # Native spatial MRoPE, with the temporal coordinate from real sampled PTS.
        cfg = self.model.config
        ids = torch.tensor([[cfg.vision_start_token_id] + [cfg.video_token_id] * num_tokens +
                            [cfg.vision_end_token_id]], device=self.device)
        positions, _ = self.model.model.get_rope_index(ids, video_grid_thw=grid)
        positions = positions[:, :, 1:-1] - 1 + self.video_origin
        tokens_per_second = getattr(cfg.vision_config, 'tokens_per_second', 2)
        patch = cfg.vision_config.temporal_patch_size
        starts = [self.video_origin + round(stamp * tokens_per_second) for stamp, _ in frames[::patch]]
        if len(starts) == 1:
            positions[0] = starts[0]
        else:
            positions[0, 0] = torch.tensor(starts, device=self.device).repeat_interleave(num_tokens // len(starts))
        return positions

    def _question_prompt(self, prompt):
        prefix = '<|vision_end|>\n'
        if self.dialogue_events:
            prefix += '<|im_end|>\n' + ''.join(
                '<|im_start|>' + event['role'] + '\n' + event['content'] + '<|im_end|>\n'
                for event in self.dialogue_events) + '<|im_start|>user\n'
        return prefix + prompt + '<|im_end|>\n<|im_start|>assistant\n'

    @torch.inference_mode()
    def answer(self, query, query_time=None, options=None, multiple=False):
        if self.stream_id is None:
            raise RuntimeError('open_stream first')
        supplied_prompt = None
        if not isinstance(query, str):
            getter = query.get if isinstance(query, dict) else lambda name, default=None: getattr(query, name, default)
            query_time = getter('query_time', query_time)
            options = getter('options', options)
            multiple = getter('multiple', multiple)
            supplied_prompt = getter('prompt')
            query = getter('question')
        if query_time is None:
            query_time = self.last_timestamp if self.last_timestamp is not None else 0.
        if not math.isfinite(query_time):
            raise ValueError('query_time must be finite')
        if self.last_timestamp is not None and self.last_timestamp > query_time:
            raise ValueError('history contains frames beyond query time')
        if not isinstance(query, str) or not query.strip():
            raise ValueError('question must be nonempty text')
        if self.dialogue_events and self.dialogue_events[-1]['timestamp'] > query_time:
            raise ValueError('dialogue contains future events')
        if supplied_prompt is not None and (not isinstance(supplied_prompt, str) or not supplied_prompt.strip()):
            raise ValueError('prompt must be nonempty text')
        prompt = query if supplied_prompt is None else supplied_prompt
        if options and supplied_prompt is None:
            prompt += '\n' + '\n'.join(_format_option(i, option) for i, option in enumerate(options))
            prompt += '\nReturn ' + ('all correct option letters, comma-separated.' if multiple else 'only the correct option letter.')
        ids = self.processor.tokenizer(self._question_prompt(prompt),
                                       return_tensors='pt', add_special_tokens=False)['input_ids'].to(self.device)
        embeddings = self.embedding(ids)
        if self.device.type == 'cuda': torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        diagnostics = {}
        try:
            generated = self._decode_query(embeddings, diagnostics)
        finally:
            self._active_query_cache = None
            if hasattr(self.policy, 'finish_query'):
                self.policy.finish_query()
            self._queries.clear()
        if self.device.type == 'cuda': torch.cuda.synchronize(self.device)
        self.timings['query'] += time.perf_counter() - start
        self._check_budget()
        text = self.processor.tokenizer.decode(generated, skip_special_tokens=True)
        self.last_answer = {'text': text, 'token_ids': generated, 'query_time': query_time,
                            'parsed': parse_answer(text, options, multiple), **diagnostics}
        return text

    def _decode_query(self, embeddings, diagnostics):
        position = self.next_position
        if self.config.latest_frame_scale > 1 or self.config.continuous_mrope:
            cache, position = self.policy.query_context(self, diagnostics=diagnostics)
        elif self.config.independent_recent and self.pending:
            # Include the private padded frame in the independent branch
            # before history is attached; it can attend to recent pairs only.
            features, pos, _ = self._prepare_pair([self.pending[0], self.pending[0]])
            cache = self.policy.query_cache(self, embeddings, tail=(features, pos))
            position = max(position, int(pos.max()) + 1)
        else:
            cache = self.policy.query_cache(self, embeddings)
        self._active_query_cache = cache
        if self.pending and not self.config.independent_recent:
            # Temporary repeat of the last *visible* frame, never committed to history.
            features, pos, _ = self._prepare_pair([self.pending[0], self.pending[0]])
            if hasattr(cache, 'stream_selector'):
                context = concat_cache([self.policy.tail_context(self), cache.stream_extra_tail])
                tail_output = self.forward(features, context, pos)
                tail = slice_cache(tail_output.past_key_values, -features.shape[1])
                cache.stream_extra_tail = concat_cache([cache.stream_extra_tail, tail])
            else:
                cache = self.forward(features, cache, pos).past_key_values
            position = max(position, int(pos.max()) + 1)
        positions = torch.arange(position, position + embeddings.shape[1], device=self.device).view(1, 1, -1).expand(3, 1, -1)
        if hasattr(getattr(cache, "stream_extra_tail", None), "linear_state"):
            cache.linear_state = cache.stream_extra_tail.linear_state
        out = self.forward(embeddings, cache, positions)
        self._active_query_cache = out.past_key_values
        generated = []
        eos = self.model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or [])
        for i in range(self.config.max_new_tokens):
            token = int(self.output_head(out.last_hidden_state[:, -1]).argmax(-1))
            if token in eos:
                break
            generated.append(token)
            if i + 1 < self.config.max_new_tokens:
                ids = torch.tensor([[token]], device=self.device)
                pos = torch.full((3, 1, 1), position + positions.shape[-1] + i, device=self.device, dtype=torch.long)
                out = self.forward(self.embedding(ids), out.past_key_values, pos)
        self._active_query_cache = out.past_key_values
        query_bytes = storage_report(self._active_query_cache)
        self._workspace_peaks['query_kv'] = max(self._workspace_peaks['query_kv'], query_bytes['cpu'] + query_bytes['cuda'])
        return generated

    query = answer

    def persistent_state(self):
        return {'system_cache': self.system_cache, 'policy': self.policy.state(),
                'pending_frames': self.pending, 'dialogue_events': self.dialogue_events, 'last_timestamp': self.last_timestamp,
                'next_position': self.next_position, 'frames_seen': self.frames_seen}

    def temporary_state(self):
        return {'active_query_kv': self._active_query_cache,
                'observed_workspace_tensor_bytes': dict(self._workspace_peaks),
                'current_layer_query_observations': self._queries}

    def _check_budget(self):
        if self.config.total_budget_bytes is None:
            return
        used = storage_report({'persistent': self.persistent_state(), 'static_extra': self.static_extra_state()})['total']
        self.budget_usage['checks'] += 1
        self.budget_usage['last_bytes'] = used
        self.budget_usage['maximum_bytes'] = max(self.budget_usage['maximum_bytes'], used)
        if used > self.config.total_budget_bytes:
            self.budget_violation = {'used': used, 'limit': self.config.total_budget_bytes}
            raise MemoryError(f'{self.policy.name}: persistent + extra static bytes {used} exceed total budget '
                              f'{self.config.total_budget_bytes}; do not score this run as budget-compliant')

    def static_extra_state(self):
        return {'adapter_config': asdict(self.config)}

    def report(self):
        process = {}
        try:
            import psutil
            mem = psutil.Process().memory_full_info()
            process = {name: getattr(mem, name, None) for name in ('rss', 'pss', 'swap')}
            import resource
            process['lifetime_peak_rss'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        except (ImportError, PermissionError):
            pass
        return {'method': self.policy.name, 'backbone': self.config.model_path,
                'persistent': storage_report(self.persistent_state()),
                'static_extra': storage_report(self.static_extra_state()),
                'temporary': storage_report(self.temporary_state()),
                'observed_workspace_tensor_bytes': dict(self._workspace_peaks),
                'backbone_weight_bytes': storage_report(list(self.model.parameters())),
                'process': process, 'cpu_affinity': sorted(os.sched_getaffinity(0)),
                'timing_seconds': dict(self.timings), 'frames_seen': self.frames_seen,
                'cuda_allocated': torch.cuda.memory_allocated(self.device) if self.device.type == 'cuda' else 0,
                'cuda_reserved': torch.cuda.memory_reserved(self.device) if self.device.type == 'cuda' else 0,
                'cuda_peak_allocated': torch.cuda.max_memory_allocated(self.device) if self.device.type == 'cuda' else 0,
                'cuda_peak_reserved': torch.cuda.max_memory_reserved(self.device) if self.device.type == 'cuda' else 0,
                'disk_history_bytes': 0, 'budget_violation': self.budget_violation,
                'budget_usage': dict(self.budget_usage),
                'budget_mode': 'tracked-growth' if self.config.total_budget_bytes is None else 'strict-total-bytes',
                'metadata_accounting': 'recursive sys.getsizeof estimate; tensor/array backing storage deduplicated',
                'config': asdict(self.config)}

    def close_stream(self):
        report = self.report()
        self.stream_id = None
        self.reset()
        import gc
        gc.collect()
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        return report

    def dispose(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self._queries.clear()
        if hasattr(self.policy, 'release'):
            self.policy.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', default=StreamConfig.model_path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--config', help='JSON object overriding StreamConfig fields')
    parser.add_argument('--frames-jsonl', required=True, help='ordered JSON lines: timestamp, frame_path')
    parser.add_argument('--queries-jsonl', required=True, help='ordered JSON lines: query_time, question, optional options/multiple')
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-new-tokens', type=int, default=256)
    parser.add_argument('--cache-tokens', type=int, default=6000)
    args = parser.parse_args()
    config = StreamConfig(model_path=args.model_path, device=args.device,
                          max_new_tokens=args.max_new_tokens, cache_tokens=args.cache_tokens)
    if args.config:
        settings = asdict(config)
        settings.update(json.loads(Path(args.config).read_text()))
        config = StreamConfig(**settings)
    from PIL import Image
    frame_file = Path(args.frames_jsonl)
    with frame_file.open() as source:
        frames = [json.loads(line) for line in source if line.strip()]
    with open(args.queries_jsonl) as source:
        queries = [json.loads(line) for line in source if line.strip()]
    if any(frames[i]['timestamp'] >= frames[i+1]['timestamp'] for i in range(len(frames)-1)):
        raise ValueError('frame manifest must be strictly chronological')
    if any(queries[i]['query_time'] > queries[i+1]['query_time'] for i in range(len(queries)-1)):
        raise ValueError('queries must be chronological')
    adapter = QwenStreamAdapter.load(config)
    index = 0
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    try:
        adapter.open_stream(frame_file.stem)
        with open(args.output, 'w') as output:
            for query in queries:
                while index < len(frames) and frames[index]['timestamp'] <= query['query_time']:
                    frame = frames[index]
                    path = Path(frame['frame_path'])
                    if not path.is_absolute():
                        path = frame_file.parent / path
                    with Image.open(path) as image:
                        adapter.push_frames([(frame['timestamp'], image.convert('RGB').copy())])
                    index += 1
                text = adapter.answer(query)
                output.write(json.dumps({'query_id': query.get('query_id'), 'answer': text,
                                         'parsed': adapter.last_answer['parsed'], 'report': adapter.report()}, ensure_ascii=False) + '\n')
                output.flush()
    except Exception as exc:
        failure = Path(args.output).with_suffix('.failure.json')
        failure.write_text(json.dumps({'status': 'failed', 'error_type': type(exc).__name__,
                                       'error': str(exc), 'report': adapter.report()},
                                      indent=2, ensure_ascii=False) + '\n')
        raise
    finally:
        if adapter.stream_id is not None:
            adapter.close_stream()
        adapter.dispose()


if __name__ == '__main__':
    main()
