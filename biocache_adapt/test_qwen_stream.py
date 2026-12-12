"""CPU integration tests using real, randomly initialized tiny Qwen2.5-VL.

Exercises the native vision encoder and decoder, GQA/MRoPE, compression,
retrieval/quantization, repeated query isolation, and streaming tail handling.
No 7B weights or benchmark data are required.
"""
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from .qwen_stream import (QwenStreamAdapter, StreamConfig, clone_cache, limit_cpu, pairs,
                          parse_answer, storage_report, retrieval_cache, rotate_raw_key)

MODEL = os.environ.get('DSCACHE_TEST_PROCESSOR', '/publicdata/model/Qwen2.5-VL-7B-Instruct')


def tensors(value):
    from transformers.cache_utils import DynamicCache
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, DynamicCache):
        yield from tensors(pairs(value))
    elif isinstance(value, dict):
        for child in value.values():
            yield from tensors(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from tensors(child)


class NativeQwenTests(unittest.TestCase):
    def setUp(self):
        limit_cpu()
        torch.manual_seed(11)
        cfg = Qwen2_5_VLConfig(
            text_config={'vocab_size': 152064, 'hidden_size': 56, 'intermediate_size': 64,
                         'num_hidden_layers': 2, 'num_attention_heads': 7, 'num_key_value_heads': 1,
                         'max_position_embeddings': 8192, 'use_sliding_window': False,
                         'rope_scaling': {'type': 'mrope', 'mrope_section': [2, 1, 1]}},
            vision_config={'depth': 2, 'hidden_size': 32, 'intermediate_size': 64, 'num_heads': 4,
                           'out_hidden_size': 56, 'tokens_per_second': 2, 'patch_size': 14, 'spatial_merge_size': 2,
                           'temporal_patch_size': 2, 'fullatt_block_indexes': [1], 'window_size': 112},
            image_token_id=151655, video_token_id=151656,
            vision_start_token_id=151652, vision_end_token_id=151653)
        model = Qwen2_5_VLForConditionalGeneration(cfg)
        model.config.text_config._attn_implementation = 'sdpa'
        model.config.vision_config._attn_implementation = 'sdpa'
        model.generation_config.eos_token_id = [151643, 151645]
        processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, min_pixels=784, max_pixels=12544)
        config = StreamConfig(device='cpu', max_pixels=12544, max_new_tokens=3, recent_tokens=16,
                              retain_tokens=4, group_size=4, retrieval_tokens=8,
                              short_pairs=1, long_pairs=2, granularities=(4, 8, 16),
                              keep_ratios=(.7, .5, .3), granularity_topks=(2, 1, 1))
        self.adapter = QwenStreamAdapter(model, processor, config)
        self.adapter.open_stream('native-integration')
        self.adapter.config.cache_tokens = self.adapter.system_cache.get_seq_length() + 48

    def tearDown(self):
        self.adapter.dispose()

    def test_stream_compress_retrieve_and_query_isolation(self):
        a = self.adapter
        for i in range(16):
            a.push_frames([(float(i), Image.new('RGB', (112, 112), (i*13 % 255, 40, 190)))])
        state = [t.clone() for t in tensors(a.persistent_state())]
        text1 = a.answer('What appears in the video?', query_time=15.)
        tokens1 = list(a.last_answer['token_ids'])
        text2 = a.answer('What appears in the video?', query_time=15.)
        self.assertEqual(tokens1, a.last_answer['token_ids'])
        self.assertEqual(text1, text2)
        after = list(tensors(a.persistent_state()))
        self.assertEqual(len(state), len(after))
        for before, now in zip(state, after):
            self.assertTrue(torch.equal(before, now), 'query mutated persistent tensor')
        self.assertTrue(all(not p.requires_grad for p in a.model.parameters()))
        self.assertLessEqual(len(__import__('os').sched_getaffinity(0)), 2)
        self.assertGreater(a.report()['persistent']['total'], 0)
        self.assertLess(a.report()['static_extra']['total'], 100000)
        if 'InfiniPot' in a.policy.name or 'LiveVLM' in a.policy.name:
            self.assertLessEqual(a.policy.cache.get_seq_length(), a.config.cache_tokens)
        if 'LiveVLM' in a.policy.name:
            self.assertTrue(any(t['available_chunks'] > t['selected_chunks'] > 0
                                for t in a.policy.selection_trace))
        if 'DSCache' in a.policy.name:
            self.assertGreater(a.policy.evictions, 0)
            self.assertEqual(len(a.policy.short), 1)
        if 'MuKV' in a.policy.name:
            self.assertTrue(all(len(x['keys']) > 0 for x in a.policy.store.kv_stores.values()))
        if 'StreamingTOM' in a.policy.name:
            self.assertTrue(a.policy.oqm.quantized_storage['stream'][0])
            self.assertTrue(a.policy.selection_trace)
        with self.assertRaises(ValueError):
            a.answer('Question before known history', query_time=3.)
        with self.assertRaises(ValueError):
            a.push_frames([(15., Image.new('RGB', (112, 112)))])
        a.push_frames([(16., Image.new('RGB', (112, 112)))])
        self.assertEqual(len(a.pending), 1)
        pending = a.pending[0]
        a.answer('Describe the last frame.', query_time=16.)
        self.assertIs(a.pending[0], pending)
        self.assertEqual(a.frames_seen, 17)
        report = a.close_stream()
        self.assertEqual(report['frames_seen'], 17)
        a.open_stream('second-video')
        self.assertEqual(a.frames_seen, 0)
        self.assertEqual(len(a.pending), 0)
        a.close_stream()
        print(json.dumps({'method': a.policy.name, 'validation': 'native tiny Qwen vision + decoder',
                          'persistent_bytes': report['persistent'], 'status': 'passed'}))

    def test_meminstream_supplied_prompt_reaches_tokenizer_unchanged(self):
        from .meminstream_prompts import build_request
        a=self.adapter
        request=build_request(dict(question='Which objects are visible?',query_time=0.,
                                   options=['A. Apple','B. Bowl']))
        with patch.object(a.processor,'tokenizer',wraps=a.processor.tokenizer) as tokenizer:
            a.answer(request)
        text=tokenizer.call_args_list[0].args[0]
        self.assertIn(request['prompt'],text)
        self.assertEqual(text.count('A. Apple'),1)
        self.assertEqual(text.count('Select all correct options.'),1)
        self.assertNotIn('Return only the correct option letter.',text)

    def test_fallback_prompt_normalizes_only_matching_labels(self):
        a = self.adapter
        with patch.object(a.processor, 'tokenizer', wraps=a.processor.tokenizer) as tokenizer:
            a.answer('Which objects?', options=['A. Apple', '(B) Bowl', 'C++', 'A. Dotted text'], multiple=True)
        prompt = tokenizer.call_args.args[0]
        self.assertIn('\nA. Apple\nB. Bowl\nC. C++\nD. A. Dotted text\n', prompt)
        self.assertIn('Return all correct option letters, comma-separated.', prompt)

    def test_native_retrieval_mask_is_causal(self):
        a = self.adapter
        selected = []
        masks = []
        def select(i, q):
            selected.append((i, q.clone()))
            k, v = pairs(a.system_cache)[i]
            return k[:, :, :2].clone(), v[:, :, :2].clone()
        cache = retrieval_cache(a.system_cache, select)
        def inspect_mask(module, args, kwargs):
            masks.append(kwargs['attention_mask'].clone())
        handle = a.text_model.layers[-1].self_attn.register_forward_pre_hook(inspect_mask, with_kwargs=True)
        try:
            ids = torch.tensor([[50, 51, 52]], device=a.device)
            pos = torch.arange(a.next_position, a.next_position+3).view(1, 1, -1).expand(3, 1, -1)
            output = a.forward(a.embedding(ids), cache, pos)
        finally:
            handle.remove()
        self.assertEqual(len(selected), 2)
        self.assertEqual(output.past_key_values.get_seq_length(), 5)
        self.assertEqual(masks[0].shape, (1, 1, 3, 5))
        self.assertEqual(float(masks[0][0, 0, 0, 2]), 0.)
        self.assertLess(float(masks[0][0, 0, 0, 3]), -1e10)
        self.assertLess(float(masks[0][0, 0, 1, 4]), -1e10)
        self.assertTrue(torch.isfinite(output.last_hidden_state).all())

    def test_dialogue_future_guard_and_total_budget(self):
        a = self.adapter
        a.inject_dialogue(2., 'user', 'Remember the red object.')
        with self.assertRaises(ValueError):
            a.answer('Which object?', query_time=1.)
        a.answer('Which object?', query_time=2.)
        self.assertIsNone(a.temporary_state()['active_query_kv'])
        self.assertEqual(len(a.dialogue_events), 1)
        a.reset()
        self.assertEqual(len(a.dialogue_events), 0)
        self.assertIsNotNone(a.system_cache)
        a.answer('New stream state?', query_time=0.)
        a.config.total_budget_bytes = 1
        with self.assertRaises(MemoryError):
            a.push_frames([(3., Image.new('RGB', (112, 112)))])
        self.assertIsNotNone(a.report()['budget_violation'])

    def test_video_positions_follow_real_pts(self):
        a = self.adapter
        image = Image.new('RGB', (112, 112))
        features, positions, grid = a._prepare_pair([(4., image), (5., image)])
        self.assertEqual(features.shape, (1, 16, 56))
        self.assertTrue((positions[0] == a.video_origin + 8).all())
        self.assertEqual(int(positions[1].min()), a.video_origin)
        self.assertEqual(int(positions[1].max()), a.video_origin + 3)
        self.assertEqual(grid.tolist(), [[1, 8, 8]])

    def test_byte_budget_capacity_eviction_and_pending_frame(self):
        a=self.adapter
        cfg=a.config
        cfg.short_pairs=1
        cfg.decoded_frame_reserve_bytes=112*112*3
        cfg.budget_metadata_reserve_bytes=32768
        token_bytes=a.policy.kv_bytes_per_token
        prefix=2*a.system_cache.get_seq_length()*token_bytes
        short=16*(56*4+3*8)
        cfg.total_budget_bytes=prefix+short+cfg.decoded_frame_reserve_bytes+cfg.budget_metadata_reserve_bytes+2*(16*token_bytes+192)
        for i in range(16):
            a.push_frames([(float(i),Image.new('RGB',(112,112),(i*10,20,30)))])
            used=storage_report({'persistent':a.persistent_state(),'static':a.static_extra_state()})['total']
            self.assertLessEqual(used,cfg.total_budget_bytes)
        self.assertEqual(a.policy.capacity,2)
        self.assertEqual(len(a.policy.long_times),2)
        self.assertEqual(len(a.policy.short),1)
        self.assertEqual(a.policy.evictions,5)
        stats=a.policy.stats(a)
        self.assertEqual(stats['oldest_retained_timestamp'],10.)
        self.assertEqual(stats['newest_retained_timestamp'],15.)
        a.close_stream();a.open_stream('smaller-grid')
        a.push_frames([(0.,Image.new('RGB',(56,56))),(1.,Image.new('RGB',(56,56)))])
        self.assertGreater(a.policy.capacity,2)

    def test_recent_prefill_matches_single_native_forward(self):
        a=self.adapter
        a.config.short_pairs=3
        for i in range(6):a.push_frames([(float(i),Image.new('RGB',(56,56),(i*30,20,40)))])
        self.assertEqual(a.policy.cache.get_seq_length(),a.system_cache.get_seq_length())
        feats=torch.cat([x[0] for x in a.policy.short],1)
        positions=torch.cat([x[1] for x in a.policy.short],2)
        full=a.forward(feats,clone_cache(a.system_cache),positions).past_key_values
        for independent in (False, True):
            with self.subTest(independent=independent):
                a.config.independent_recent = independent
                cached = a.policy.query_cache(a, None)
                for (k1, v1), (k2, v2) in zip(pairs(full), pairs(cached)):
                    torch.testing.assert_close(k1, k2, rtol=1e-5, atol=1e-6)
                    torch.testing.assert_close(v1, v2, rtol=1e-5, atol=1e-6)
        self.assertEqual(a.policy.cache.get_seq_length(),a.system_cache.get_seq_length())

    def test_independent_recent_and_padded_tail_ignore_different_histories(self):
        a = self.adapter
        a.config.independent_recent = True
        a.config.short_pairs = 2
        a.config.long_pairs = 3
        a.config.history_read_stride = 2
        recent_results, history_results = [], []

        for variant in (0, 1):
            a.reset()
            for i in range(13):
                red = (13 * i + (80 * variant if i < 8 else 0)) % 255
                a.push_frames([(float(i), Image.new('RGB', (112, 112), (red, 40, 190)))])
            self.assertEqual(a.policy.long_times, [(2., 3.), (4., 5.), (6., 7.)])
            self.assertEqual(a.policy.evictions, 1)
            self.assertEqual(a.policy.stats(a)['history_read_pair_timestamps'], [(4., 5.)])
            self.assertEqual([x[2] for x in a.policy.short], [(8., 9.), (10., 11.)])
            pending = a.pending[0]
            state = [t.clone() for t in tensors(a.persistent_state())]
            prefix = a.system_cache.get_seq_length()
            n = a.policy.tokens_per_pair

            expected_recent = clone_cache(a.system_cache)
            for features, positions, _ in a.policy.short:
                expected_recent = a.forward(features, expected_recent, positions).past_key_values
            features, positions, _ = a._prepare_pair([pending, pending])
            self.assertEqual(features.shape[1], n)
            self.assertTrue((positions[0] == a.video_origin + 24).all())
            expected_recent = a.forward(features, expected_recent, positions).past_key_values
            selected = []
            original_query_cache = a.policy.query_cache

            def capture_query_cache(*args, **kwargs):
                cache = original_query_cache(*args, **kwargs)
                self.assertEqual(cache.get_seq_length(), prefix + 4 * n)
                selected.append(clone_cache(cache))
                return cache

            with patch.object(a.policy, 'query_cache', side_effect=capture_query_cache):
                answers = [a.answer('What is in the latest frame?', query_time=12.) for _ in range(2)]
            self.assertEqual(*answers)
            self.assertIs(a.pending[0], pending)
            after = list(tensors(a.persistent_state()))
            self.assertEqual(len(state), len(after))
            for before, current in zip(state, after):
                torch.testing.assert_close(current, before, rtol=0, atol=0)

            history, recent = [], []
            for actual, replay, system, archived, local in zip(
                    tensors(selected[0]), tensors(selected[1]), tensors(a.system_cache),
                    tensors(a.policy.cache), tensors(expected_recent)):
                torch.testing.assert_close(actual, replay, rtol=0, atol=0)
                torch.testing.assert_close(actual[:, :, :prefix], system, rtol=0, atol=0)
                history.append(actual[:, :, prefix:prefix + n])
                recent.append(actual[:, :, prefix + n:])
                torch.testing.assert_close(history[-1], archived[:, :, prefix + n:prefix + 2 * n], rtol=0, atol=0)
                torch.testing.assert_close(recent[-1], local[:, :, prefix:], rtol=0, atol=0)
            history_results.append(history)
            recent_results.append(recent)

            a.push_frames([(13., Image.new('RGB', (112, 112)))])
            self.assertEqual(a.pending, [])
            self.assertEqual(a.policy.short[-1][2], (12., 13.))

        self.assertTrue(any(not torch.equal(x, y) for x, y in zip(*history_results)))
        for x, y in zip(*recent_results):
            torch.testing.assert_close(x, y, rtol=0, atol=0)

    def test_history_stride_and_read_window_do_not_change_archive(self):
        a = self.adapter
        a.config.long_pairs = 6
        a.config.history_read_stride = 2
        for i in range(12):
            a.push_frames([(float(i), Image.new('RGB', (56, 56)))])
            if i < 5:
                self.assertEqual(a.policy.stats(a)['history_read_pairs'], 0)
        self.assertEqual(a.policy.stats(a)['history_read_pair_timestamps'], [(2., 3.), (6., 7.)])
        prefix = a.system_cache.get_seq_length()
        n = a.policy.tokens_per_pair
        a.config.history_read_window_pairs = 4
        self.assertEqual(a.policy.stats(a)['history_read_pair_timestamps'], [(2., 3.), (6., 7.)])
        a.config.history_read_window_pairs = 3
        self.assertEqual(a.policy.stats(a)['history_read_pair_timestamps'], [(6., 7.)])
        self.assertEqual(a.policy.query_cache(a, None).get_seq_length(), prefix + 2 * n)
        a.config.history_read_window_pairs = 0
        self.assertEqual(a.policy.query_cache(a, None).get_seq_length(), prefix + n)
        self.assertEqual(a.policy.cache.get_seq_length(), prefix + 5 * n)
        self.assertEqual(a.policy.evictions, 0)

    def test_latest_frame_only_is_enhanced_at_either_parity(self):
        a = self.adapter
        a.config.independent_recent = True
        a.config.latest_frame_scale = 2.
        original_encode = a._encode_video
        image = lambda i: Image.new('RGB', (224, 168), (i, 40, 80))
        # With one short pair, keep three query-visible frames and an
        # optional archive lag. At startup exercise both singleton cases.
        expected = {
            0: [(0, 0)],
            1: [(0, 0), (1, 1)],
            2: [(0, 1), (2, 2)],
            3: [(1, 2), (3, 3)],
            4: [(2, 3), (4, 4)],
        }
        a.answer('Is any frame visible?', query_time=0.)
        for i, stamps in expected.items():
            with self.subTest(latest=i):
                a.push_frames([(float(i), image(i))], visible_until=float(i))
                before = [t.clone() for t in tensors(a.persistent_state())]
                calls = []

                def encode(frames, *, pixel_scale=1.):
                    self.assertEqual([int(f[0, 0, 0]) for _, f in frames], [t for t, _ in frames])
                    result = original_encode(frames, pixel_scale=pixel_scale)
                    calls.append((tuple(t for t, _ in frames), pixel_scale, result[1].tolist()))
                    return result

                with patch.object(a, '_encode_video', side_effect=encode):
                    first = a.answer('What just appeared?', query_time=float(i))
                    self.assertEqual(first, a.answer('What just appeared?', query_time=float(i)))
                    with self.assertRaisesRegex(ValueError, 'beyond query time'):
                        a.answer('What just appeared?', query_time=i - .5)
                ordinary = [(stamps[0], 1., [[1, 6, 8]])] if len(stamps) > 1 else []
                self.assertEqual(calls, (ordinary + [(stamps[-1], 2., [[1, 12, 16]])]) * 2)
                self.assertEqual(len(a.pending), 0)
                self.assertLessEqual(len(a.policy.raw_recent), 4)
                self.assertEqual(a.policy.stats(a)['newest_retained_timestamp'], float(i))
                self.assertEqual(a.policy.stats(a)['recent_raw_frame_bytes'],
                                 len(a.policy.raw_recent) * 224 * 168 * 3)
                self.assertEqual(storage_report(a.policy.state()['recent_raw_frames'])['cpu'],
                                 len(a.policy.raw_recent) * 224 * 168 * 3)
                self.assertEqual(len(before), len(list(tensors(a.persistent_state()))))
                for old, new in zip(before, tensors(a.persistent_state())):
                    torch.testing.assert_close(old, new, rtol=0, atol=0)

        self.assertEqual(a.policy.long_times, [(0., 1.)])
        with self.assertRaisesRegex(ValueError, 'future frame'):
            a.push_frames([(5., image(5))], visible_until=4.5)
        with self.assertRaisesRegex(ValueError, 'finite'):
            a.answer('When?', query_time=float('nan'))
        self.assertEqual(a.frames_seen, 5)
        a.reset()
        a.push_frames([(0., Image.new('RGB', (56, 84)))])
        blocks = a.policy._raw_query_blocks(a)
        self.assertEqual(blocks[0][-1].tolist(), [[1, 6, 4]])  # source clamp

    def test_latest_frame_budget_reserves_raw_window_and_lag(self):
        a = self.adapter
        a.config.independent_recent = True
        a.config.latest_frame_scale = 2.
        a.config.continuous_mrope = True
        a.reset()
        frame_bytes = 112 * 112 * 3
        prefix = 2 * a.video_origin * a.policy.kv_bytes_per_token
        metadata = a.config.budget_metadata_reserve_bytes
        per_pair = 16 * a.policy.kv_bytes_per_token + 192
        a.config.total_budget_bytes = prefix + 4 * frame_bytes + metadata + 2 * per_pair
        for i in range(10):
            a.push_frames([(float(i), Image.new('RGB', (112, 112)))])
        self.assertEqual(a.policy.capacity, 2)
        self.assertEqual(a.policy.budget_details['decoded_frame_reserve_bytes'], 4 * frame_bytes)
        self.assertEqual(a.policy.stats(a)['recent_raw_frame_bytes'], 4 * frame_bytes)
        self.assertIsNone(a.report()['budget_violation'])

    def test_history_read_config_validation(self):
        default = StreamConfig()
        self.assertFalse(default.independent_recent)
        self.assertEqual(default.history_read_stride, 1)
        self.assertIsNone(default.history_read_window_pairs)
        self.assertEqual(default.latest_frame_scale, 1.)
        self.assertFalse(default.continuous_mrope)
        for invalid in ({'independent_recent': 'false'}, {'history_read_stride': 0},
                        {'history_read_stride': 1.5}, {'history_read_window_pairs': -1},
                        {'latest_frame_scale': 2.}, {'continuous_mrope': True},
                        {'latest_frame_scale': .5}, {'latest_frame_scale': float('nan')},
                        {'latest_frame_scale': True}, {'continuous_mrope': 'true'}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                StreamConfig(**invalid)
        StreamConfig(independent_recent=True, latest_frame_scale=2., continuous_mrope=True)

    def test_continuous_positions_match_native_and_upstream_video_prompts(self):
        import ast
        from typing import Optional, Tuple

        # Load the upstream function verbatim without importing its patch set,
        # which targets an older Transformers API.
        path = Path(__file__).resolve().parents[1] / 'DSCache/llava_ov/generate_qwen_op.py'
        tree = ast.parse(path.read_text())
        definition = next(x for x in tree.body if isinstance(x, ast.FunctionDef)
                          and x.name == 'get_rope_index_multiple')
        namespace = {'torch': torch, 'Optional': Optional, 'Tuple': Tuple}
        exec(compile(ast.Module(body=[definition], type_ignores=[]), str(path), 'exec'), namespace)
        upstream = namespace[definition.name]
        a = self.adapter
        model = a.model.model
        cfg = model.config
        prefix = torch.tensor([[10] * (a.video_origin - 1) + [cfg.vision_start_token_id]])

        # A question suffix with the vision end and a generation token.
        suffix = torch.tensor([[cfg.vision_end_token_id, 11, 12, 13, 14]])
        for ordinary, latest, upstream_grids in (
            ([(1, 4, 6), (2, 4, 6)], None, [(3, 4, 6)]),
            ([(1, 4, 6), (2, 4, 6)], (1, 8, 12), [(3, 4, 6), (1, 8, 12)]),
            ([], (1, 8, 12), [(1, 8, 12)]),
            ([(1, 4, 6)], (1, 4, 6), [(1, 4, 6), (1, 4, 6)]),
        ):
            with self.subTest(ordinary=ordinary, latest=latest):
                positions, text_start = a.continuous_positions(ordinary, latest)
                pads = torch.full((1, positions.shape[-1] - a.video_origin), cfg.video_token_id)
                prompt = torch.cat((prefix, pads, suffix), dim=1)
                grid = torch.tensor(upstream_grids)
                expected, delta = upstream(model, prompt, video_grid_thw=grid)
                if len(upstream_grids) == 1:
                    native, native_delta = model.get_rope_index(prompt, video_grid_thw=grid)
                    torch.testing.assert_close(expected, native, rtol=0, atol=0)
                    torch.testing.assert_close(delta, native_delta, rtol=0, atol=0)
                text = torch.arange(text_start, text_start + suffix.shape[-1]).view(1, 1, -1).expand(3, 1, -1)
                torch.testing.assert_close(torch.cat((positions, text), 2), expected, rtol=0, atol=0)
                self.assertEqual(text_start + suffix.shape[-1], prompt.shape[-1] + int(delta.item()))
        positions, text_start = a.continuous_positions([])
        self.assertEqual(positions.shape[-1], a.video_origin)
        self.assertEqual(text_start, a.video_origin)

    def test_raw_key_rotation_matches_native_gqa_shapes_and_bf16(self):
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb
        a = self.adapter
        positions, _ = a.continuous_positions([(4, 4, 6)], (1, 8, 12))
        positions = torch.cat((positions, positions + 3), dim=1)
        sections = a.model.config.text_config.rope_scaling['mrope_section']
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                keys = torch.randn(2, 2, positions.shape[-1], 8, dtype=dtype)
                queries = torch.randn(2, 8, positions.shape[-1], 8, dtype=dtype)
                cos, sin = a.text_model.rotary_emb(keys, positions)
                _, expected = apply_multimodal_rotary_pos_emb(queries, keys, cos, sin, sections)
                actual = rotate_raw_key(keys, a._mrope_factors(keys, positions))
                self.assertEqual(actual.shape, keys.shape)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                with self.assertRaisesRegex(ValueError, 'length'):
                    rotate_raw_key(keys[:, :, :-1], a._mrope_factors(keys, positions))

    def test_raw_capture_preserves_projection_and_matches_native_prefill(self):
        a = self.adapter
        image = Image.new('RGB', (56, 84))
        features, _, grid = a._prepare_pair([(0., image), (1., image)])
        pos, _ = a.continuous_positions([tuple(grid[0].tolist())])
        prefix = a.system_cache.get_seq_length()
        rotated_baseline = a.forward(features, clone_cache(a.system_cache), pos[:, :, prefix:]).past_key_values
        a.config.independent_recent = True
        a.config.continuous_mrope = True
        a.reset()
        raw = a.forward_raw(features, a.system_cache, pos)
        rotated = a.rotate_query_cache(raw, pos)
        layer = a.text_model.layers[0]
        projection = layer.self_attn.k_proj(layer.input_layernorm(features)).unsqueeze(1)
        torch.testing.assert_close(pairs(raw)[0][0][:, :, prefix:], projection, rtol=0, atol=0)
        self.assertFalse(torch.equal(pairs(raw)[0][0], pairs(rotated)[0][0]))
        for (k, v), (ref_k, ref_v) in zip(pairs(rotated), pairs(rotated_baseline)):
            torch.testing.assert_close(k, ref_k, rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(v, ref_v, rtol=1e-5, atol=1e-6)

    def test_continuous_query_repositions_selected_history_and_latest_without_writes(self):
        a = self.adapter
        a.config.independent_recent = True
        a.config.continuous_mrope = True
        a.config.latest_frame_scale = 2.
        a.config.long_pairs = 3
        a.config.history_read_stride = 2
        a.model.generation_config.eos_token_id = []
        a.reset()
        for i in range(14):
            a.push_frames([(float(3 * i), Image.new('RGB', (224, 168), (17 * i, 40, 80)))])
        self.assertEqual(a.policy.evictions, 2)
        self.assertEqual(a.policy.long_times, [(12., 15.), (18., 21.), (24., 27.)])
        self.assertEqual(list(a.policy._history_read_indices()), [1])
        prefix = a.system_cache.get_seq_length()
        n = a.policy.tokens_per_pair
        raw_state = [t.clone() for t in tensors(a.persistent_state())]
        blocks = a.policy._raw_query_blocks(a)
        ordinary, latest = (tuple(block[2][0].tolist()) for block in blocks)
        feats = torch.cat([block[0] for block in blocks], dim=1)
        local, _ = a.continuous_positions([ordinary], latest)
        effective, expected_text_start = a.continuous_positions([ordinary, ordinary], latest)
        self.assertNotEqual(expected_text_start, a.next_position)
        recent_raw = a.forward_raw(feats, a.system_cache, local)
        cache, text_start = a.policy.query_context(a)
        self.assertEqual(cache.get_seq_length(), prefix + n + feats.shape[1])
        self.assertEqual(text_start, expected_text_start)
        for (actual_k, actual_v), (past_k, past_v), (recent_k, recent_v) in zip(
                pairs(cache), pairs(a.policy.cache), pairs(recent_raw)):
            expected_k = torch.cat((recent_k[:, :, :prefix], past_k[:, :, prefix + n:prefix + 2*n],
                                    recent_k[:, :, prefix:]), 2)
            expected_k = rotate_raw_key(expected_k, a._mrope_factors(expected_k, effective))
            expected_v = torch.cat((recent_v[:, :, :prefix], past_v[:, :, prefix + n:prefix + 2*n],
                                    recent_v[:, :, prefix:]), 2)
            torch.testing.assert_close(actual_k, expected_k, rtol=0, atol=0)
            torch.testing.assert_close(actual_v, expected_v, rtol=0, atol=0)
        with patch.object(a, 'forward', wraps=a.forward) as forward:
            answer = a.answer('Which object is visible?', query_time=39.)
        question, first, second = [call.args[2] for call in forward.call_args_list[-3:]]
        self.assertEqual(int(question[0, 0, 0]), text_start)
        self.assertEqual(a.last_answer['latest_frame'],
                         {'pts': 39., 'scale': 2., 'grid_thw': latest,
                          'visual_tokens': blocks[-1][0].shape[1]})
        self.assertEqual(a.last_answer['continuous_mrope'],
                         {'text_start': text_start, 'history_groups': 1,
                          'ordinary_recent_groups': ordinary[0], 'separate_tail_grid_thw': latest})
        self.assertTrue((first == text_start + question.shape[-1]).all())
        self.assertTrue((second == first + 1).all())
        with patch.object(a.output_head, 'forward', side_effect=RuntimeError('test decoder failure')):
            with self.assertRaisesRegex(RuntimeError, 'test decoder failure'):
                a.answer('Which object is visible?', query_time=39.)
        self.assertIsNone(a.temporary_state()['active_query_kv'])
        self.assertEqual(answer, a.answer('Which object is visible?', query_time=39.))
        self.assertEqual(len(raw_state), len(list(tensors(a.persistent_state()))))
        for before, after in zip(raw_state, tensors(a.persistent_state())):
            torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_continuous_can_be_used_without_latest_frame_bonus(self):
        a = self.adapter
        a.config.independent_recent = True
        a.config.continuous_mrope = True
        a.reset()
        for i in range(5):
            a.push_frames([(float(2 * i), Image.new('RGB', (56, 84)))])
        self.assertEqual(a.policy.long_grids, [(1, 6, 4)])
        self.assertEqual(len(a.pending), 1)
        cache, text_start = a.policy.query_context(a)
        _, expected_start = a.continuous_positions([(1, 6, 4), (1, 6, 4)], (1, 6, 4))
        self.assertEqual(text_start, expected_start)
        self.assertEqual(cache.get_seq_length(), a.video_origin + 18)
        a.answer('Which object is visible?', query_time=8.)
        self.assertEqual([x[0] for x in a.pending], [8.])

    def test_accounting_releases_references_without_gc(self):
        import weakref,gc
        gc.collect();enabled=gc.isenabled();gc.disable()
        try:
            tensor=torch.zeros(100);ref=weakref.ref(tensor)
            storage_report({'tensor':tensor});del tensor
            self.assertIsNone(ref())
        finally:
            if enabled:gc.enable()

    def test_multiple_cache_objects_counted(self):
        from .qwen_stream import cache_from
        a=cache_from([(torch.zeros(1,1,2,2),torch.zeros(1,1,2,2))])
        b=cache_from([(torch.zeros(1,1,3,2),torch.zeros(1,1,3,2))])
        self.assertEqual(storage_report({'system':a,'history':b})['cpu'],80)

    def test_strict_parser_and_storage_aliases(self):
        self.assertTrue(parse_answer('A,C', ['a', 'b', 'c'], True)['valid'])
        self.assertFalse(parse_answer('A,C', ['a', 'b', 'c'])['valid'])
        self.assertFalse(parse_answer('A or B', ['a', 'b'])['valid'])
        x = torch.zeros(100)
        self.assertEqual(storage_report([x, x[:2]])['cpu'], 400)
        self.assertEqual(storage_report([x.clone(), x.clone()])['cpu'], 800)


if __name__ == '__main__':
    unittest.main()
