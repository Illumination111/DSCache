"""DSCache Qwen port: on-demand recent prefill + byte-bounded FIFO past KV.

Native MRoPE stays at source positions, including when recent KV is encoded
independently and the query reads a strided subset of archived KV.
"""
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
        self.tokens_per_pair = None
        self.evictions = 0
        self.capacity = None
        self.kv_bytes_per_token = None
        self.budget_details = {}

    def initialize(self, engine):
        self.cache = clone_cache(engine.system_cache)
        length = engine.system_cache.get_seq_length()
        self.kv_bytes_per_token = sum((k.numel()*k.element_size()+v.numel()*v.element_size())//length
                                     for k,v in pairs(engine.system_cache))

    def _set_capacity(self, engine, features):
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
        short_bytes = self.config.short_pairs*n*(features.shape[-1]*features.element_size()+3*8)
        fixed = (prefix_bytes+linear_bytes+short_bytes+self.config.decoded_frame_reserve_bytes+
                 self.config.budget_metadata_reserve_bytes)
        pair_bytes=n*self.kv_bytes_per_token
        pair_metadata=192  # tuple, two timestamps, list slot and safety margin
        self.capacity = (self.config.total_budget_bytes-fixed)//(pair_bytes+pair_metadata)
        if self.capacity < 1:
            raise MemoryError('DSCache budget cannot hold prefix, recent features, reserved frame, and one historical pair')
        self.budget_details = {'mode':'total-persistent-plus-extra-static-bytes',
                              'limit_bytes':self.config.total_budget_bytes,
                              'prefix_copies_bytes':prefix_bytes,'linear_state_reserve_bytes':linear_bytes,'maximum_recent_features_and_positions_bytes':short_bytes,
                              'decoded_frame_reserve_bytes':self.config.decoded_frame_reserve_bytes,
                              'metadata_and_static_reserve_bytes':self.config.budget_metadata_reserve_bytes,
                              'historical_pair_tensor_bytes':pair_bytes,
                              'historical_pair_metadata_reserve_bytes':pair_metadata}

    def _time_span(self, engine, positions):
        if engine.pending:
            return (float(engine.pending[0][0]),float(engine.pending[-1][0]))
        start=float(positions[0,0,0]-engine.video_origin)/getattr(engine.model.config.vision_config,'tokens_per_second',2)
        return (start,start)

    def ingest(self, engine, features, positions, grid):
        if self.tokens_per_pair not in (None, features.shape[1]):
            raise ValueError('DSCache requires a constant spatial grid within a video')
        self.tokens_per_pair = features.shape[1]
        self._set_capacity(engine, features)
        self.short.append((features.detach(),positions.detach(),self._time_span(engine,positions)))
        while len(self.short) > self.config.short_pairs:
            feats,pos,span = self.short.pop(0)
            # One-pair transient overflow is a workspace, not a retained archive.
            self.cache = engine.forward(feats,self.cache,pos).past_key_values
            self.long_times.append(span)
            excess = len(self.long_times)-self.capacity
            if excess > 0:
                self._evict(engine,excess)

    def _evict(self, engine, count):
        prefix = engine.system_cache.get_seq_length()
        remove = count*self.tokens_per_pair
        self.cache = cache_from([(torch.cat((k[:,:,:prefix],k[:,:,prefix+remove:]),2),
                                 torch.cat((v[:,:,:prefix],v[:,:,prefix+remove:]),2))
                                for k,v in pairs(self.cache)], state_from=self.cache)
        del self.long_times[:count]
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
            # Reuse the sole system prefix from `recent`. Keys are already
            # rotated at their source coordinates; concatenation changes no K/V.
            return torch.cat((current[:, :, :prefix], read(archived), current[:, :, prefix:]), dim=2)

        return cache_from([(merge(k, hk), merge(v, hv))
                           for (k, v), (hk, hv) in zip(pairs(recent), pairs(self.cache))],
                          state_from=recent)

    def query_cache(self, engine, embeddings, *, tail=None):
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

    def stats(self, engine):
        spans = self.long_times+[x[2] for x in self.short]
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
        return stats

    def state(self):
        return {'long_cache':self.cache,'short_visual_features_and_positions':self.short,
                'long_pair_timestamps':self.long_times,'evicted_pairs':self.evictions,
                'tokens_per_pair':self.tokens_per_pair,'long_capacity_pairs':self.capacity,
                'budget':self.budget_details}
