"""Graph the UniLab 1.5.10 fixed-shape, full-history observation phase."""

from dataclasses import dataclass
from math import lcm
import time

import torch


@dataclass
class _Graph:
    graph: torch.cuda.CUDAGraph
    outputs: dict[str, torch.Tensor]
    rings: tuple
    noise_delta: dict
    tokenizer_valid: bool


class ObsGraph:
    """Cache by host-side history and noise-carrier phase.

    Partial reset stays on UniLab's reset-selection path. The next full step
    uses the same graph if the histories and noise carriers retained storage.
    """

    def __init__(self, manager, command, device, *, shadow=False):
        self.manager = manager
        self.command = command
        self.device = torch.device(device)
        self.shadow = shadow
        self.history = [b for group in manager._group_obs_term_history_buffer.values()
                        for b in group.values()]
        # Ring pointers advance together. Reset can shift the noise carrier phase.
        self.phase_limit = 2 * lcm(*(b.max_length for b in self.history))
        self.generator = manager._generator
        self.capture_stream = torch.cuda.Stream(device=self.device)
        self.graphs = {}
        self.replays = 0
        self.checked = 0
        self.warmup = 12
        if (not manager._defer_finite_validation or not all(manager._group_obs_concatenate.values())
                or any(manager._group_obs_term_delay_buffer.values())
                or self.generator is None or self.generator.device != self.device):
            raise ValueError("ObsGraph requires fixed-shape observations and deferred CUDA validation")

    def _ring_phase(self):
        return tuple((b._pointer, b._pending_first_push_rows) for b in self.history)

    def _restore_ring_phase(self, phases):
        for b, (pointer, pending) in zip(self.history, phases, strict=True):
            b._pointer = pointer
            b._pending_first_push_rows = pending

    def _key(self):
        manager = self.manager
        noise = manager._group_term_noise_generation
        return (
            self._ring_phase(),
            tuple((b._buffer.data_ptr(), b._num_pushes.data_ptr()) for b in self.history),
            tuple(
                (key, carriers[noise[key] % len(carriers)].data_ptr())
                for key, carriers in manager._group_term_noise_carriers.items()
            ),
        )

    def _capture(self, eager):
        manager = self.manager
        before_noise = manager._group_term_noise_generation.copy()
        before_rings = self._ring_phase()
        previous = manager._obs_buffer
        tokenizer_valid = self.command._tokenizer_valid
        graph = torch.cuda.CUDAGraph()
        graph.register_generator_state(self.generator)
        # Capture without the allocator trim in torch.cuda.graph.__enter__.
        # In the full-size environment that trim interferes with the already
        # captured UniLab/MJWarp autoreset graph.
        current = torch.cuda.current_stream(self.device)
        self.capture_stream.wait_stream(current)
        try:
            with torch.cuda.stream(self.capture_stream):
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    outputs = eager()
                finally:
                    graph.capture_end()
            current.wait_stream(self.capture_stream)
            return _Graph(
                graph, outputs, self._ring_phase(),
                {key: value - before_noise[key]
                 for key, value in manager._group_term_noise_generation.items()},
                self.command._tokenizer_valid,
            )
        finally:
            # Capture records kernels without executing the logical step.
            self._restore_ring_phase(before_rings)
            manager._group_term_noise_generation.update(before_noise)
            manager._obs_buffer = previous
            self.command._tokenizer_valid = tokenizer_valid

    def _replay(self, entry):
        manager = self.manager
        manager.last_step_timing_ms.clear()
        entry.graph.replay()
        self.command._tokenizer_valid = entry.tokenizer_valid
        self._restore_ring_phase(entry.rings)
        for key, delta in entry.noise_delta.items():
            manager._group_term_noise_generation[key] += delta
        # Keep UniLab's caller-owned observation result and cache lifetime.
        outputs = {
            key: (tensor if tensor is self.command.tokenizer_buffer else tensor.clone())
            for key, tensor in entry.outputs.items()
        }
        manager._obs_buffer = outputs
        return outputs

    def _snapshot(self):
        manager = self.manager
        tensors = [t for b in self.history for t in (b._buffer, b._num_pushes)]
        tensors.extend((manager._finite_verdict, *manager._group_finite_verdict.values(),
                        self.command.tokenizer_buffer))
        return (
            [(tensor, tensor.clone()) for tensor in tensors],
            self._ring_phase(), manager._group_term_noise_generation.copy(),
            self.command._tokenizer_valid,
            torch.cuda.get_rng_state(self.device), self.generator.get_state(),
        )

    def _shadow(self, entry, eager):
        tensors, rings, noise, tokenizer_valid, default_rng, obs_rng = self._snapshot()
        expected = {key: tensor.clone() for key, tensor in eager().items()}
        reference = self._snapshot()
        for tensor, previous in tensors:
            tensor.copy_(previous)
        self._restore_ring_phase(rings)
        self.manager._group_term_noise_generation.update(noise)
        self.command._tokenizer_valid = tokenizer_valid
        torch.cuda.set_rng_state(default_rng, self.device)
        self.generator.set_state(obs_rng)
        outputs = self._replay(entry)
        for key in expected:
            if not torch.equal(outputs[key], expected[key]):
                count = (outputs[key] != expected[key]).count_nonzero().item()
                raise AssertionError(f"ObsGraph mismatch at step {self.checked}: {key}, {count} values")
        for index, (live, snapshot) in enumerate(reference[0]):
            if not torch.equal(live, snapshot):
                raise AssertionError(f"ObsGraph mismatch at step {self.checked}: history/verdict {index}")
        observed = (self._ring_phase(), self.manager._group_term_noise_generation,
                    self.command._tokenizer_valid, torch.cuda.get_rng_state(self.device),
                    self.generator.get_state())
        for label, x, y in zip(("rings", "noise", "tokenizer", "default RNG", "obs RNG"),
                               reference[1:], observed, strict=True):
            if isinstance(x, torch.Tensor):
                if not torch.equal(x, y):
                    raise AssertionError(f"ObsGraph mismatch {label}: {x.tolist()} != {y.tolist()}")
            elif x != y:
                raise AssertionError(f"ObsGraph mismatch {label}: {x} != {y}")
        self.manager._obs_buffer = outputs
        self.checked += 1
        return outputs

    def compute(self, eager):
        if self.warmup:
            self.warmup -= 1
            return eager()
        if (self.command._tokenizer_valid or self.command._tokenizer_mask is not None
                or self.command._tokenizer_rows is not None):
            raise RuntimeError("ObsGraph expected the full-width, uncached tokenizer phase")
        key = self._key()
        entry = self.graphs.get(key)
        first_replay = entry is None
        if entry is None:
            if len(self.graphs) >= self.phase_limit:
                raise RuntimeError(f"ObsGraph exceeded {self.phase_limit} fixed history/noise phases")
            entry = self.graphs[key] = self._capture(eager)
            print(f"[ObsGraph] captured phase {len(self.graphs)} at replay {self.replays}", flush=True)
        started = time.perf_counter()
        if self.shadow or first_replay:
            result = self._shadow(entry, eager)
        else:
            result = self._replay(entry)
        self.manager.last_step_timing_ms["update_state_observation_graph_ms"] = (
            time.perf_counter() - started
        ) * 1000
        self.replays += 1
        return result
