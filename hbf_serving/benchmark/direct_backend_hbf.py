"""Copy completed KV into HBF when RANCHO accepts the write.

HBFScheduler identifies pages already present and protects their stored copies.
HBFConnector waits for GPU computation, asks RANCHO, then copies accepted pages.
update_from_output() publishes completed copies so later requests can reuse them.

Assumes one synchronous scheduler and immutable full KV pages. HBF uses GPU
memory and write completion follows the CUDA copy stream. Reuse observations
are committed after admission."""

from dataclasses import dataclass, field
import time
from async_writes import PendingPages, WriteChannel
from direct_backend import DirectConnector, DirectScheduler, Copied, log_event
from reuse import existing_hbf, commit_existing


@dataclass
class WriteProgress(Copied):
    completed_chunks: list = field(default_factory=list)


class HBFConnector(DirectConnector):
    """Copy accepted KV pages and report completed transfers to the scheduler."""

    # Initialize the inherited connector and a separate HBM-only history cache.
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.channel = None
        if self.config.get("updated_rancho"):
            from history import FilteredHistory

            self.history = FilteredHistory(self.config["idle_prefix_pages"])

    def register_kv_caches(self, kv_caches):
        import torch

        super().register_kv_caches(kv_caches)
        self.write_stream = torch.cuda.Stream(
            device=next(iter(kv_caches.values())).device
        )
        self.channel = WriteChannel(
            self.config["native_block_bytes"],
            self.config["write_buffer_bytes"],
            self.copy_chunk,
        )

    def copy_chunk(self, pairs):
        import torch

        with torch.inference_mode(), torch.cuda.stream(self.write_stream):
            device = self.write_stream.device
            src, dst = zip(*pairs)
            src = torch.tensor(src, device=device, dtype=torch.long)
            dst = torch.tensor(dst, device=device, dtype=torch.long)
            for view in self.pages.pages.values():
                view.index_copy_(0, dst, view.index_select(0, src))
        self.write_stream.synchronize()

    def build_connector_worker_meta(self):
        # vLLM also calls this hook on steps that could not schedule any tokens.
        result = super().build_connector_worker_meta()
        completed = self.channel.poll() if self.channel else []
        if completed:
            result = result or WriteProgress()
            result.completed_chunks = completed
        return result

    def shutdown(self):
        if self.channel is not None:
            self.channel.close()
        super().shutdown()

    # Score completed KV, copy accepted pages and defer reuse-history updates.
    def wait_for_save(self):
        """Score completed KV, copy accepted pages and defer reuse-history updates."""
        import torch

        metadata = self._get_connector_metadata()
        # Start a new worker completion record for this step.
        self.output = WriteProgress()
        if not metadata.candidates:
            return
        # Wait for queued GPU operations to finish before using their completion as evidence.
        torch.cuda.current_stream().synchronize()
        destinations = list(metadata.destinations)
        # Track copies made earlier in this same worker step so identical later offers need no
        # second write.
        copied_hashes = {}
        for candidate in metadata.candidates:
            history_start = time.perf_counter_ns()
            hist = self.history.prepare(
                candidate["request_id"],
                candidate["prompt_keys"],
                candidate["session"],
                candidate["suffix_begin"],
            )
            history_prepare_ns = time.perf_counter_ns() - history_start
            try:
                # These are full HBM pages produced for the newly computed prompt suffix.
                all_sources = list(candidate["sources"])
                # The scheduler already found immutable matching HBF copies for some source
                # pages.
                reuse = list(candidate["reuse"])
                reused_sources = {src for src, dst in reuse}
                for src in all_sources:
                    key = candidate["source_hashes"][src]
                    if src not in reused_sources and key in copied_hashes:
                        reuse.append((src, copied_hashes[key]))
                        reused_sources.add(src)
                sources = [src for src in all_sources if src not in reused_sources]
                # Benefit concerns all offered blocks, but write cost counts only pages
                # without an existing HBF copy.
                distinct, cost = len(all_sources), len(sources)
                assert distinct == len(
                    set(candidate["prompt_keys"][candidate["suffix_begin"] :])
                )
                event = dict(
                    request_id=candidate["request_id"],
                    source_pages=distinct,
                    write_cost_pages=cost,
                    existing_HBF_pages=len(reuse),
                    prefill_GPU_completed=True,
                    policy=self.config["policy"],
                    features=candidate["features"],
                    policy_us=candidate["policy_us"],
                    scheduler_feature_cpu_ns=candidate["feature_cpu_ns"],
                    history=dict(
                        shadow_cached_pages=hist["shadow_cached_pages"],
                        past_filtered_reuses=hist["past_filtered_reuses"],
                        suffix_begin=hist["suffix_begin"],
                    ),
                )
                if self.config["arm"] == "rancho" and (
                    not all_sources or cost > len(destinations)
                ):
                    self.policy.set_request_context(candidate["request_id"])
                    self.policy.set_past(hist["past_filtered_reuses"])
                    event["decision"] = self.policy.hbf_prefill_complete(
                        self.event_id,
                        candidate["policy_us"],
                        candidate["features"],
                        distinct,
                        cost,
                        max_writable=len(destinations),
                    )
                    self.event_id += 1
                if not all_sources:
                    event["action"] = "NO_NEW_FULL_SUFFIX"
                    self.output.events.append(event)
                    continue
                if cost > len(destinations):
                    event["action"] = "NO_PHYSICAL_DESTINATION_CAPACITY"
                    self.output.events.append(event)
                    continue
                self.now_us = max(self.now_us, candidate["policy_us"])
                if self.config.get("physical_write_accounting"):
                    self.policy.set_request_context(candidate["request_id"])
                self.policy.set_past(hist["past_filtered_reuses"])
                decision = self.policy.hbf_prefill_complete(
                    self.event_id,
                    self.now_us,
                    candidate["features"],
                    distinct,
                    cost,
                    computed_prompt_tokens=candidate["prompt_tokens"],
                    prompt_tokens=candidate["prompt_tokens"],
                    gpu_completed=True,
                )
                # Comparisons with the calibrated NumPy threshold can return a
                # NumPy boolean. Preserve its truth value at this JSON boundary.
                decision["admit"] = bool(decision["admit"])
                # Advance decision order independently of request submission order.
                self.event_id += 1
                event["decision"] = decision
                if not decision["admit"]:
                    event["action"] = "POLICY_REJECT"
                    self.output.events.append(event)
                    continue
                # Take enough unreferenced HBF destinations for this accepted paid copy.
                targets = destinations[:cost]
                # Remove those destinations from this step's available list so another offer
                # cannot overwrite them.
                del destinations[:cost]
                size = self.config["native_block_bytes"]
                pairs = list(zip(sources, targets))
                chunks = self.channel.submit(pairs)
                for src, dst in pairs:
                    copied_hashes[candidate["source_hashes"][src]] = dst
                event.update(
                    action="QUEUED" if cost else "REUSE_WITHOUT_WRITE",
                    queued_chunks=chunks,
                    reuse_pairs=reuse,
                    native_bytes=cost * size,
                )
                self.output.events.append(event)
            finally:
                history_start = time.perf_counter_ns()
                # Add the current request's observed reuse only after its own admission
                # decision.
                self.history.commit(hist)
                event["history_cpu_ns"] = (
                    history_prepare_ns + time.perf_counter_ns() - history_start
                )
        log_event(
            self.config,
            "worker.jsonl",
            dict(
                event="COMPLETED_PREFILL_OFFERS",
                offers=self.output.events,
                prefill_GPU_completed=True,
            ),
        )


class HBFScheduler(DirectScheduler):
    """Identify existing HBF copies and publish newly completed writes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pending_writes = PendingPages(self.tiers)

    def has_requests(self):
        # Drive connector polling even after the last request releases its pages.
        return super().has_requests() or bool(self.pending_writes.sources)

    # Protect existing copies and prepare the next worker transfer.
    def schedule(self, *args, **kwargs):
        """Protect existing copies and prepare the next worker transfer."""
        output = super().schedule(*args, **kwargs)
        meta = output.kv_connector_metadata
        protected = set()
        for candidate in meta.candidates:
            reuse = []
            candidate["source_hashes"] = {}
            for source in candidate["sources"]:
                key = self.tiers.pool.blocks[source].block_hash
                if key is None:
                    raise ValueError(
                        "An offered full native page lacks its content hash"
                    )
                candidate["source_hashes"][source] = repr(key)
                target = self.pending_writes.by_hash.get(key)
                if target is None:
                    target = existing_hbf(self.tiers, source)
                if target is not None:
                    reuse.append((source, target))
                    protected.add(target)
            candidate["reuse"] = reuse
        meta.destinations = [dst for dst in meta.destinations if dst not in protected]
        return output

    # Make completed copies visible to future cache lookups.
    def update_from_output(self, scheduler_output, model_runner_output):
        """Make completed copies visible to future cache lookups."""
        conn = model_runner_output.kv_connector_output
        meta = conn.kv_connector_worker_meta if conn else None
        if meta is not None:
            reuse = []
            # Scheduling and update are serialized. Install worker selections
            # before the next prefix lookup or native request teardown.
            for event in meta.events:
                for chunk in event.get("queued_chunks", []):
                    for src, dst in chunk["pairs"]:
                        self.pending_writes.reserve(src, dst)
                for src, dst in event.get("reuse_pairs", []):
                    if dst in self.pending_writes.sources:
                        self.pending_writes.reserve(src, dst)
                    else:
                        reuse.append((src, dst))
            if reuse:
                result = commit_existing(
                    self.tiers,
                    list(dict.fromkeys(reuse)),
                    gpu_completed=meta.gpu_completed,
                )
                log_event(
                    self.direct_plan,
                    "scheduler.jsonl",
                    dict(event="REUSED_NATIVE_HBF", **result),
                )
            for chunk in meta.completed_chunks:
                result = self.pending_writes.publish(chunk["pairs"])
                log_event(
                    self.direct_plan,
                    "scheduler.jsonl",
                    dict(event="PUBLISHED_NATIVE_HBF", **chunk, **result),
                )
        return super().update_from_output(scheduler_output, model_runner_output)
