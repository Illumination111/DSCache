"""CPU integration tests using real, randomly initialized tiny Qwen2.5-VL.

Exercises the native vision encoder and decoder, GQA/MRoPE, compression,
retrieval/quantization, repeated query isolation, and streaming tail handling.
No 7B weights or benchmark data are required.
"""
import json
import os
import unittest
from unittest.mock import patch

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from .qwen_stream import (QwenStreamAdapter, StreamConfig, clone_cache, limit_cpu, pairs,
                          parse_answer, storage_report, retrieval_cache)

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

    def test_history_read_config_validation(self):
        default = StreamConfig()
        self.assertFalse(default.independent_recent)
        self.assertEqual(default.history_read_stride, 1)
        self.assertIsNone(default.history_read_window_pairs)
        for invalid in ({'independent_recent': 'false'}, {'history_read_stride': 0},
                        {'history_read_stride': 1.5}, {'history_read_window_pairs': -1}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                StreamConfig(**invalid)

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
