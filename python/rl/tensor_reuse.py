"""Cross-turn NN output reuse, with new visits and noise at every root."""

import torch


class InferenceBatches:
    """Independent graphs per bucket. Consume the output before replaying the same graph."""

    def __init__(self, search, minimum=32, *, capture=True):
        if search.inference is None or minimum < 1:
            raise ValueError("Expected policy_value and a positive minimum bucket")
        self.inference = search.inference
        self.minimum = minimum
        self.capture = capture
        self.graphs = {}
        self.stream = None

    def bucket(self, count, maximum):
        if not count:
            return 0
        # Four substeps per power of two, with a bound on small batches.
        step = max(self.minimum, (1 << (count - 1).bit_length()) // 8)
        return min(maximum, ((count + step - 1) // step) * step)

    @torch.no_grad()
    def warmup(self, search, games):
        """Capture all possible inference sizes before timing a rollout."""
        if not self.capture or search.game.device.type != "cuda":
            return
        f = search.game.features(search.game.new(1))
        sizes = set()
        for maximum in [games] + [games * w for w, _ in search.stages]:
            sizes.update(self.bucket(k, maximum) for k in range(1, maximum + 1))
        for size in sorted(sizes):
            self(f.planes.expand(size, -1, -1), f.globals.expand(size, -1))

    def _forward(self, planes, globals_):
        logits, value = self.inference(planes, globals_)
        return torch.cat((logits.float(), value.float()[:, None]), 1)

    def __call__(self, planes, globals_):
        if not self.capture or not planes.is_cuda:
            return self._forward(planes, globals_)
        size = len(planes)
        if size not in self.graphs:
            x, g = planes.contiguous().clone(), globals_.contiguous().clone()
            if self.stream is None:
                self.stream = torch.cuda.Stream(device=planes.device)
            current = torch.cuda.current_stream(planes.device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                for _ in range(2):
                    self._forward(x, g)
            current.wait_stream(self.stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self.stream):
                output = self._forward(x, g)
            self.graphs[size] = graph, x, g, output
        graph, x, g, output = self.graphs[size]
        x.copy_(planes)
        g.copy_(globals_)
        graph.replay()
        return output


class ReuseSearch:
    """One cache per batched rollout. No hashes and no inherited Q or visit counts.

    A complete root-state match establishes an identical history and side to move.
    Then following the same deterministic actions in the previous winner's links
    gives exact descendant matches. Zero in links is the absent-child sentinel.
    """

    def __init__(self, search, mode, batches=None):
        if mode not in ("split", "cache", "compact", "both"):
            raise ValueError(mode)
        if search.model.training:
            raise ValueError("Reuse is for evaluation mode only")
        self.search = search
        self.cache = mode in ("cache", "both")
        self.compact = mode in ("compact", "both")
        self.batches = batches if batches is not None else InferenceBatches(search)
        self.slots = sum(visits for _, visits in search.stages)
        self.reset()

    def reset(self):
        self.previous = None
        self.version = None
        self.clear_counts()

    def clear_counts(self):
        self.scheduled = self.executed = self.misses = self.calls = self.skipped = 0
        self.ended = torch.zeros((), dtype=torch.long, device=self.search.game.device)
        self.root_hits = torch.zeros_like(self.ended)

    def counts(self):
        terminal = int(self.ended)
        return dict(scheduled=self.scheduled, terminal=terminal, root_hits=int(self.root_hits),
                    hits=self.scheduled - self.misses - (terminal if self.compact else 0),
                    executed=self.executed, padding=self.executed - self.misses,
                    calls=self.calls, skipped_calls=self.skipped)

    @torch.no_grad()
    def __call__(self, state, noise):
        if self.cache:
            # load_state_dict and in-place optimizer updates advance parameter versions.
            game = self.search.game
            version = (len(state), game.komi, game.device_komi._version,
                       tuple(p._version for p in self.search.model.parameters()))
            if self.version != version:
                self.previous = None
            self.version = version
        return self.search.decide(state, noise, reuse=self)

    def _run(self, state, f, old):
        n = len(state)
        terminal = state[:, -3] >= 2
        self.ended += terminal.sum()
        self.calls += 1
        self.scheduled += n
        need = ~terminal if self.compact else None
        if old is not None:
            # Do not count terminal rows as hits in either cache mode.
            hit = (old >= 0) & ~terminal
            need = ~hit if need is None else need & ~hit
            if n == self.batch:
                self.root_hits += hit.sum()
        if need is None:
            raw = self.batches(f.planes, f.globals)
            count = size = n
        else:
            # The synchronization here is intentional and included in wall-clock timing.
            ids = need.nonzero(as_tuple=True)[0]
            count = len(ids)
            size = self.batches.bucket(count, n)
            if old is None:
                raw = f.planes.new_zeros((n, f.legal.size(1) + 1))
            else:
                raw = self.previous[2].flatten(0, 1).index_select(0, old.clamp_min(0))
                if self.compact:
                    raw.masked_fill_(terminal[:, None], 0.)
            if count:
                padded = torch.nn.functional.pad(ids, (0, size - count)) if size > count else ids
                values = self.batches(f.planes.index_select(0, padded), f.globals.index_select(0, padded))
                raw.index_copy_(0, ids, values[:count])
            else:
                self.skipped += 1
        self.misses += count
        self.executed += size
        return raw

    @staticmethod
    def _outputs(raw, f):
        logits = raw[:, :-1].masked_fill(~f.legal, -1e9)
        # A later leaf batch can replay the very same bucket as the root.
        return logits.log_softmax(1), raw[:, -1].clone()

    def root(self, state, f):
        self.batch = len(state)
        self.slot = 0
        self.base = torch.arange(self.batch, device=state.device)
        old = None
        if self.previous is not None:
            valid = (state == self.previous[0]).all(1)
            old = torch.where(valid, self.base * self.slots, -1)
            self.old_root = old.repeat_interleave(self.search.root_candidates)
        return self._outputs(self._run(state, f, old), f)

    def leaf(self, state, f, parent, chosen):
        old = None
        if self.cache and parent is None:
            self.keys = state.new_empty((len(state), self.slots))
            self.outputs = f.planes.new_empty((len(state), self.slots, f.legal.size(1) + 1))
        if self.previous is not None:
            prev = self.old_root if parent is None else self.keys.gather(1, parent[:, None]).flatten()
            child = self.previous[1].flatten(0, 1)[prev.clamp_min(0), chosen]
            old = torch.where((prev >= 0) & (child > 0), prev - prev % self.slots + child, -1)
            self.keys[:, self.slot] = old
        raw = self._run(state, f, old)
        if self.cache:
            self.outputs[:, self.slot] = raw
            self.slot += 1
        return self._outputs(raw, f)

    def advance(self, winners, states, links):
        if not self.cache:
            return
        keep = (winners + self.base[:, None] * (2 * winners.size(1))).flatten()
        if winners.size(1) == 1:
            self.previous = (states[:, 0].index_select(0, keep), links.index_select(0, keep),
                             self.outputs.index_select(0, keep))
            self.keys = self.outputs = None
        else:
            self.outputs = self.outputs.index_select(0, keep)
            if self.previous is not None:
                self.keys = self.keys.index_select(0, keep)
