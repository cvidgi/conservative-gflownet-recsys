"""Time complete optimizer updates, with stage boundaries on the CUDA stream."""

from collections import defaultdict
from statistics import median
from time import monotonic

import torch


class StepProfiler:
    def __init__(self, device):
        self.device = device
        self.stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        self.times = []
        self.examples = 0
        self.stages = defaultdict(float)

    def _stamp(self):
        if self.stream is None:
            return monotonic()
        event = torch.cuda.Event(enable_timing=True)
        event.record(self.stream)
        return event

    def start(self):
        if not self.times and self.stream is not None:
            self.stream.synchronize()  # Drain the final warmup step.
        self.started = monotonic()
        self.marks = [(None, self._stamp())]

    def mark(self, stage):
        self.marks.append((stage, self._stamp()))

    def finish(self, examples):
        self.mark("optimizer")
        if self.stream is not None:
            self.marks[-1][1].synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()
        self.times.append(monotonic() - self.started)
        self.examples += examples
        for (_, start), (key, end) in zip(self.marks, self.marks[1:]):
            self.stages[key] += start.elapsed_time(end) / 1000 if self.stream is not None else end - start

    def summary(self):
        n = len(self.times)
        total = sum(self.times)
        timed = sum(self.stages.values())
        return {
            "steps": n, "examples": self.examples, "examples_per_second": round(self.examples / total, 3),
            "mean_step_seconds": round(total / n, 5), "median_step_seconds": round(median(self.times), 5),
            "stage_ms_per_step": {key: round(value * 1000 / n, 3) for key, value in
                                  sorted(self.stages.items(), key=lambda entry: -entry[1])},
            "stage_percent": {key: round(100 * value / timed, 2) for key, value in self.stages.items()},
            "step_seconds": [round(t, 5) for t in self.times],
        }
