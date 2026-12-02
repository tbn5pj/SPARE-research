"""One device-local CUDA Graph per model stage for fixed-shape decode."""

import torch


class GraphDecoder:
    """Capture on an empty session, then prefill before replaying."""

    @torch.inference_mode()
    def __init__(self, session):
        if not session._active or session.seen or session.observer is not None or session.capacity < 4:
            raise ValueError("Capture requires an active empty session, capacity >= 4, and no observer")
        self.session = session
        self.graphs, self.inputs, self.outputs, self.streams, self.events = [], [], [], [], []
        try:
            for stage, position in enumerate(session.positions):
                device = position.device
                with torch.cuda.device(device):
                    if stage == 0:
                        x = torch.zeros((session.batch, 1), device=device, dtype=torch.long)
                    else:
                        x = torch.zeros((session.batch, 1, session.config.hidden_size),
                                        device=device, dtype=torch.bfloat16)
                    stream = torch.cuda.Stream(device=device)
                    stream.wait_stream(torch.cuda.current_stream(device))
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            session._stage(stage, x, True)
                    stream.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                        out = session._stage(stage, x, True)
                    torch.cuda.current_stream(device).wait_stream(stream)
                    self.graphs.append(graph)
                    self.inputs.append(x)
                    self.outputs.append(out)
                    self.streams.append(stream)
                    self.events.append(torch.cuda.Event())
        finally:
            session.reset()
            for p in session.positions:
                torch.cuda.synchronize(p.device)

    @torch.inference_mode()
    def decode(self, tokens):
        self.session._check_decode(tokens)
        self.inputs[0].copy_(tokens)
        for i, graph in enumerate(self.graphs):
            device = self.inputs[i].device
            with torch.cuda.device(device):
                stream = torch.cuda.current_stream(device)
                if i:
                    stream.wait_event(self.events[i - 1])
                    self.inputs[i].copy_(self.outputs[i - 1], non_blocking=True)
                graph.replay()
                self.events[i].record(stream)
        if len(self.graphs) > 1:
            torch.cuda.current_stream(self.inputs[0].device).wait_event(self.events[-1])
        self.session.seen += 1
        return self.outputs[-1]
