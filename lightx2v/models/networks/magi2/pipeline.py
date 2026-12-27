# SPDX-License-Identifier: Apache-2.0
"""A ring of MAGI-2 stages. Each lane connects the same SP rank across stages."""

import torch
import torch.distributed as dist

from .packing import gather_packed_rows


class Magi2Pipeline:
    def __init__(self, group, num_layers, layer_counts):
        self.group = group
        self.stage = dist.get_rank(group)
        self.size = dist.get_world_size(group)
        if layer_counts is None:
            n, extra = divmod(num_layers, self.size)
            layer_counts = [n + int(i < extra) for i in range(self.size)]
        if len(layer_counts) != self.size or any(type(n) is not int or n < 1 for n in layer_counts) or sum(layer_counts) != num_layers:
            raise ValueError(f"pp_layer_counts must split {num_layers} blocks across {self.size} stages")
        start = sum(layer_counts[: self.stage])
        self.layers = range(start, start + layer_counts[self.stage])
        self.first = self.stage == 0
        self.last = self.stage == self.size - 1
        self.prev_rank = dist.get_global_rank(group, (self.stage - 1) % self.size)
        self.next_rank = dist.get_global_rank(group, (self.stage + 1) % self.size)

    def _exchange(self, send, receive):
        ops = []
        if send is not None:
            ops.append(dist.P2POp(dist.isend, send, self.next_rank, self.group))
        if receive is not None:
            ops.append(dist.P2POp(dist.irecv, receive, self.prev_rank, self.group))
        if ops:
            for work in dist.batch_isend_irecv(ops):
                work.wait()

    def run(self, model, seq, schedulers, steps, batch):
        # Only independent seeds can overlap. A seed cannot advance until its previous Euler prediction arrives.
        stride = max(self.size, batch)
        ticks = (steps - 1) * stride + batch + self.size - 1
        width = model.arch_config.audio_in_channels if self.first else model.arch_config.residual_stream_dim
        dtype = torch.float32 if self.first else torch.bfloat16
        shape = (seq.plan.local_len, width)
        incoming = None
        # Materialize the PP communicator before the first partially occupied tick.
        dist.all_reduce(seq.x.new_zeros(1), group=self.group)
        for tick in range(ticks):
            step, sample = divmod(tick - self.stage, stride)
            send = None
            if 0 <= step < steps and sample < batch:
                if self.first:
                    scheduler = schedulers[sample]
                    seq.set_latents(scheduler.video, scheduler.audio)
                    time = scheduler.time_features(seq, step)
                    incoming = model.pre_adapter(seq.x[seq.rows], seq.local_text, time[seq.rows], seq.ctx)
                send = model._run_blocks(incoming, (seq.rope, seq.ctx))
                if self.last:
                    send = model.post_adapter(send, seq.ctx)
            # The last stage returns only the narrow prediction shard. Reassemble it locally on stage zero.
            recv_step, recv_sample = divmod(tick - (self.stage - 1) % self.size, stride)
            incoming = None
            if 0 <= recv_step < steps and recv_sample < batch:
                incoming = torch.empty(shape, device=model.device, dtype=dtype)
            self._exchange(send, incoming)
            if self.first and incoming is not None:
                prediction = gather_packed_rows(incoming, seq.plan, model.sp_group)
                schedulers[recv_sample].update(recv_step, *seq.split_prediction(prediction))
