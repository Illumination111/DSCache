"""DSCache Qwen port: on-demand recent prefill + byte-bounded FIFO past KV."""
import torch
from .qwen_stream import clone_cache, cache_from, pairs


class Policy:
    name = 'DSCache/Qwen2.5-VL'

    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.cache = None
        self.short = []
        self.long_times = []
        self.long_grids = []
        self.tokens_per_pair = None
        self.evictions = 0
        self.capacity = None
        self.kv_bytes_per_token = None
        self.budget_details = {}
        self.raw_recent = []

    def initialize(self, engine):
        self.cache = clone_cache(engine.system_cache)
        length = engine.system_cache.get_seq_length()
        self.kv_bytes_per_token = sum((k.numel()*k.element_size()+v.numel()*v.element_size())//length
                                     for k,v in pairs(engine.system_cache))

    def _set_capacity(self, engine, features, *, raw_frame_bytes=0):
        n = features.shape[1]
        if self.config.total_budget_bytes is None:
            self.capacity = self.config.long_pairs
            self.budget_details = {'mode':'legacy-pair-limit'}
            return
        prefix_bytes = 2*engine.system_cache.get_seq_length()*self.kv_bytes_per_token
        # The immutable prefix snapshot and the FIFO's current state may coexist.
        linear = getattr(engine.system_cache, 'linear_state', ())
        linear_bytes = 2 * sum(x.untyped_storage().nbytes() for family in linear for x in family if x is not None)
        # Charge both frozen visual features and all three int64 MRoPE axes.
        short_bytes = (0 if raw_frame_bytes else
                       self.config.short_pairs*n*(features.shape[-1]*features.element_size()+3*8))
        raw_reserve = max(self.config.decoded_frame_reserve_bytes, raw_frame_bytes * (self._raw_window_size + 1))
        fixed = (prefix_bytes+linear_bytes+short_bytes+raw_reserve+
                 self.config.budget_metadata_reserve_bytes)
        pair_bytes=n*self.kv_bytes_per_token
        pair_metadata=192  # tuple, two timestamps, list slot and safety margin
        self.capacity = (self.config.total_budget_bytes-fixed)//(pair_bytes+pair_metadata)
        if self.capacity < 1:
            raise MemoryError('DSCache budget cannot hold prefix, recent features, reserved frame, and one historical pair')
        self.budget_details = {'mode':'total-persistent-plus-extra-static-bytes',
                              'limit_bytes':self.config.total_budget_bytes,
                              'prefix_copies_bytes':prefix_bytes,'linear_state_reserve_bytes':linear_bytes,'maximum_recent_features_and_positions_bytes':short_bytes,
                              'decoded_frame_reserve_bytes':raw_reserve,
                              'metadata_and_static_reserve_bytes':self.config.budget_metadata_reserve_bytes,
                              'historical_pair_tensor_bytes':pair_bytes,
                              'historical_pair_metadata_reserve_bytes':pair_metadata}

    def _time_span(self, engine, positions):
        if engine.pending:
            return (float(engine.pending[0][0]),float(engine.pending[-1][0]))
        start=float(positions[0,0,0]-engine.video_origin)/getattr(engine.model.config.vision_config,'tokens_per_second',2)
        return (start,start)

    def ingest(self, engine, features, positions, grid):
        self._check_pair_size(features)
        self._set_capacity(engine, features)
        block = (features.detach(), positions.detach(), self._time_span(engine, positions))
        if self.config.continuous_mrope:
            block += (self._grid_shape(grid),)
        self.short.append(block)
        while len(self.short) > self.config.short_pairs:
            feats, pos, span, *shape = self.short[0]
            self._archive_pair(engine, feats, pos, span, grid=shape[0] if shape else None)
            self.short.pop(0)

    def _check_pair_size(self, features):
        if self.tokens_per_pair not in (None, features.shape[1]):
            raise ValueError('DSCache requires a constant spatial grid within a video')
        self.tokens_per_pair = features.shape[1]

    @staticmethod
    def _grid_shape(grid):
        return tuple(grid[0].tolist())

    def _archive_pair(self, engine, features, positions, span, *, grid=None):
        # One-pair transient overflow is a workspace, not a retained archive.
        if self.config.continuous_mrope:
            full_positions, _ = engine.continuous_positions([*self.long_grids, grid])
            self.cache = engine.forward_raw(features, self.cache, full_positions)
            self.long_grids.append(grid)
        else:
            self.cache = engine.forward(features, self.cache, positions).past_key_values
        self.long_times.append(span)
        excess = len(self.long_times) - self.capacity
        if excess > 0:
            self._evict(engine, excess)

    @property
    def _raw_window_size(self):
        return 2 * self.config.short_pairs + 1

    def ingest_raw(self, engine, item):
        _, frame = item
        if self.raw_recent and self.raw_recent[-1][1].shape != frame.shape:
            raise ValueError('a video must keep a constant decoded frame size')
        # Keep the latest frame plus the ordinary window. At most one extra
        # frame has left that window and is waiting for its archive partner.
        if len(self.raw_recent) == self._raw_window_size + 1:
            pair = self.raw_recent[:2]

            def archive(engine, features, positions, grid):
                self._check_pair_size(features)
                self._set_capacity(engine, features, raw_frame_bytes=frame.nbytes)
                shape = self._grid_shape(grid) if self.config.continuous_mrope else None
                self._archive_pair(engine, features, positions, (pair[0][0], pair[1][0]), grid=shape)

            engine._prefill_pair(pair, archive)
            del self.raw_recent[:2]
        self.raw_recent.append(item)

    def _evict(self, engine, count):
        prefix = engine.system_cache.get_seq_length()
        remove = count*self.tokens_per_pair
        self.cache = cache_from([(torch.cat((k[:,:,:prefix],k[:,:,prefix+remove:]),2),
                                 torch.cat((v[:,:,:prefix],v[:,:,prefix+remove:]),2))
                                for k,v in pairs(self.cache)], state_from=self.cache)
        del self.long_times[:count]
        del self.long_grids[:count]
        self.evictions += count

    def _history_read_indices(self):
        stop = len(self.long_times)
        stride = self.config.history_read_stride
        window = self.config.history_read_window_pairs
        start = 0 if window is None else max(0, stop - window)
        count = stop - start
        if count < stride:
            return range(stop, stop)
        # Match upstream ls_N: take the first pair from each complete group
        # of N, aligning groups to the recent edge of the history window.
        return range(start + count % stride, stop, stride)

    def _merge_history(self, engine, recent, selected):
        if not selected:
            return recent
        prefix = engine.system_cache.get_seq_length()
        n = self.tokens_per_pair
        if selected.step == 1:
            def read(tensor):
                return tensor[:, :, prefix + selected.start * n:prefix + selected.stop * n]
        else:
            blocks = torch.arange(selected.start, selected.stop, selected.step, device=engine.device)
            tokens = (prefix + blocks[:, None] * n + torch.arange(n, device=engine.device)).flatten()

            def read(tensor):
                return tensor.index_select(2, tokens)

        def merge(current, archived):
            # Reuse the sole system prefix from `recent`. Both inputs use
            # the same representation (raw in continuous mode, rotated otherwise).
            return torch.cat((current[:, :, :prefix], read(archived), current[:, :, prefix:]), dim=2)

        return cache_from([(merge(k, hk), merge(v, hv))
                           for (k, v), (hk, hv) in zip(pairs(recent), pairs(self.cache))],
                          state_from=recent)

    def query_cache(self, engine, embeddings, *, tail=None):
        if self.config.latest_frame_scale > 1 or self.config.continuous_mrope:
            if tail is not None:
                raise ValueError('query context prepares its own visible tail')
            return self.query_context(engine)[0]
        selected = self._history_read_indices()
        independent = self.config.independent_recent
        if not independent and len(selected) == len(self.long_times):
            cache = clone_cache(self.cache)
        else:
            cache = clone_cache(engine.system_cache)
            if not independent:
                cache = self._merge_history(engine, cache, selected)

        for features,positions,_ in self.short:
            cache = engine.forward(features,cache,positions).past_key_values
        if tail is not None:
            features, positions = tail
            cache = engine.forward(features, cache, positions).past_key_values
        if independent:
            cache = self._merge_history(engine, cache, selected)
        return cache

    def _raw_query_blocks(self, engine):
        visible = self.raw_recent[-self._raw_window_size:]
        if not visible:
            return []
        ordinary, latest = visible[:-1], visible[-1]
        blocks = []
        if ordinary:
            # Qwen pads an odd temporal patch by repeating its own final frame.
            if len(ordinary) % 2:
                ordinary = [*ordinary, ordinary[-1]]
            features, grid = engine._encode_video(ordinary)
            blocks.append((features, ordinary, grid))
        frames = [latest, latest]
        features, grid = engine._encode_video(frames, pixel_scale=self.config.latest_frame_scale)
        blocks.append((features, frames, grid))
        return blocks

    def _record_latest(self, block, diagnostics):
        if block is not None and diagnostics is not None:
            features, frames, grid = block
            diagnostics['latest_frame'] = {
                'pts': frames[-1][0], 'scale': self.config.latest_frame_scale,
                'grid_thw': self._grid_shape(grid), 'visual_tokens': features.shape[1],
            }

    def query_context(self, engine, *, diagnostics=None):
        selected = self._history_read_indices()
        if self.config.continuous_mrope:
            return self._continuous_query_context(engine, selected, diagnostics)
        cache = clone_cache(engine.system_cache)
        text_start = engine.next_position
        blocks = self._raw_query_blocks(engine)
        if blocks:
            self._record_latest(blocks[-1], diagnostics)
        for features, frames, grid in blocks:
            positions = engine._source_positions(frames, grid, features.shape[1])
            cache = engine.forward(features, cache, positions).past_key_values
            text_start = max(text_start, int(positions.max()) + 1)
        return self._merge_history(engine, cache, selected), text_start

    def _continuous_query_context(self, engine, selected, diagnostics):
        features, ordinary, latest = [], [], None
        if self.config.latest_frame_scale > 1:
            blocks = self._raw_query_blocks(engine)
            if blocks:
                features = [block[0] for block in blocks]
                ordinary = [self._grid_shape(block[2]) for block in blocks[:-1]]
                latest_block = blocks[-1]
                latest = self._grid_shape(latest_block[2])
                self._record_latest(latest_block, diagnostics)
        else:
            for block_features, _, _, shape in self.short:
                features.append(block_features)
                ordinary.append(shape)
            if engine.pending:
                frame = engine.pending[0]
                last, grid = engine._encode_video([frame, frame])
                features.append(last)
                latest = self._grid_shape(grid)

        recent = engine.system_cache
        if features:
            local_positions, _ = engine.continuous_positions(ordinary, latest)
            # No selected history during recent prefill. Both the ordinary
            # grids and the latest grid are causal, with the original raw K/V.
            recent = engine.forward_raw(torch.cat(features, dim=1), recent, local_positions)
        merged = self._merge_history(engine, recent, selected)
        effective = [self.long_grids[i] for i in selected] + ordinary
        positions, text_start = engine.continuous_positions(effective, latest)
        if diagnostics is not None:
            diagnostics['continuous_mrope'] = {
                'text_start': text_start, 'history_groups': len(selected),
                'ordinary_recent_groups': sum(grid[0] for grid in ordinary),
                'separate_tail_grid_thw': latest,
            }
        return engine.rotate_query_cache(merged, positions), text_start

    def stats(self, engine):
        spans = self.long_times + [x[2] for x in self.short]
        if self.raw_recent:
            spans.append((self.raw_recent[0][0], self.raw_recent[-1][0]))
        selected = self._history_read_indices()
        stats = {'long_capacity_pairs':self.capacity,'long_pairs':len(self.long_times),
                'short_pairs':len(self.short),'tokens_per_pair':self.tokens_per_pair,
                'long_visual_tokens':len(self.long_times)*(self.tokens_per_pair or 0),
                'short_feature_tokens':sum(x[0].shape[1] for x in self.short),
                'evicted_pairs':self.evictions,
                'oldest_retained_timestamp':spans[0][0] if spans else None,
                'newest_retained_timestamp':spans[-1][1] if spans else None,
                'retained_time_span_seconds':spans[-1][1]-spans[0][0] if spans else 0.,
                'kv_bytes_per_token':self.kv_bytes_per_token,'budget':dict(self.budget_details)}
        if (self.config.independent_recent or self.config.history_read_stride != 1
                or self.config.history_read_window_pairs is not None):
            stats.update(history_read_pairs=len(selected),
                         history_read_pair_timestamps=[self.long_times[i] for i in selected],
                         history_read_visual_tokens=len(selected)*(self.tokens_per_pair or 0))
        if self.config.latest_frame_scale > 1:
            stats.update(recent_raw_frames=len(self.raw_recent),
                         recent_query_frames=min(len(self.raw_recent), self._raw_window_size),
                         recent_raw_frame_bytes=sum(frame.nbytes for _, frame in self.raw_recent))
        return stats

    def state(self):
        state = {'long_cache':self.cache,'short_visual_features_and_positions':self.short,
                 'long_pair_timestamps':self.long_times,'evicted_pairs':self.evictions,
                 'tokens_per_pair':self.tokens_per_pair,'long_capacity_pairs':self.capacity,
                 'budget':self.budget_details}
        if self.config.latest_frame_scale > 1:
            state['recent_raw_frames'] = self.raw_recent
        if self.config.continuous_mrope:
            state['long_pair_grids'] = self.long_grids
        return state
