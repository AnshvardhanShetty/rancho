"""Connect vLLM to the KV cache and record the prefix each request can read.

DirectScheduler finds the cached prefix and identifies newly computed pages.
DirectConnector records completed prefill for the HBM-only run. The flash
connector in direct_backend_hbf.py also decides which pages to copy.
"""

from dataclasses import dataclass, field
import hashlib
import json
import os
import re
from pathlib import Path
import time

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
    KVConnectorRole,
)
from vllm.v1.core.sched.scheduler import Scheduler
from tier_pool import TierPool


# Load the supplied run plan and reject incompatible native page geometry or diagnostic policy
# modes.
def plan():
    p = Path(os.environ["RANCHO_DIRECT_PLAN"])
    result = json.loads(p.read_text())
    geometry = (result.get("model_layers", 48), result["native_block_bytes"])
    if result["block_tokens"] != 16 or geometry not in {
        (48, 1572864),
        (48, 3145728),
        (24, 196608),
    }:
        raise ValueError("Unexpected native geometry")
    if result["mode"] == "benchmark" and result["policy"] in (
        "diagnostic_admit_all",
        "calibration_observe",
    ):
        raise ValueError("A diagnostic admission fixture is not the current algorithm")
    return result


# Append one JSON event to the selected run log.
def log_event(config, name, event):
    with (Path(config["output"]) / name).open("a") as handle:
        handle.write(
            json.dumps(dict(recorded_ns=time.monotonic_ns(), **event), allow_nan=False)
            + "\n"
        )


@dataclass
class Step(KVConnectorMetadata):
    candidates: list = field(default_factory=list)
    destinations: list = field(default_factory=list)


@dataclass
class Copied(KVConnectorWorkerMetadata):
    pairs: list = field(default_factory=list)
    events: list = field(default_factory=list)
    gpu_completed: bool = True

    # Reject multi-worker aggregation: this prototype only supports one worker.
    def aggregate(self, other):
        raise ValueError("This prototype is qualified only for one worker")


class DirectConnector(KVConnectorBase_V1):
    # Tell vLLM this connector does not require a separate KV-delivery handshake.
    @property
    def requires_kv_delivery(self):
        return False

    # Load the run plan and create the admission policy only for a worker that needs it.
    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.config = plan()
        self.pages = None
        self.output = None
        self.policy = None
        self.event_id = 0
        self.now_us = -1

    # Wrap registered layer tensors as pages and check the expected Qwen geometry.
    def register_kv_caches(self, kv_caches):
        from native_pages import NativeCachePages

        self.pages = NativeCachePages(self._kv_cache_config, kv_caches)
        if self.config.get("mode") == "synthetic_replay":
            for name, tensor in kv_caches.items():
                if tensor.shape[0] != self.pages.num_blocks or tensor.stride(
                    0
                ) * tensor.element_size() != self.pages.pages[name].stride(0):
                    raise ValueError(
                        f"Unsupported page order or stride in {name}: {tensor.shape}, {tensor.stride()}"
                    )

        if len(self.pages.groups) != 1 or len(self.pages.pages) != self.config.get(
            "model_layers", 48
        ):
            raise ValueError("Unexpected number of full-attention layers")
        if (
            sum(v.shape[1] for v in self.pages.pages.values())
            != self.config["native_block_bytes"]
        ):
            raise ValueError("Native page byte count changed")
        log_event(
            self.config,
            "worker.jsonl",
            dict(
                event="REGISTERED_NATIVE_PAGES",
                layout_sha256=self.pages.layout_sha256,
                layers=len(self.pages.pages),
            ),
        )

    # Report no additional externally loaded prefix; HBF pages are already directly readable.
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return 0, False

    # Leave allocation state unchanged in this direct-read connector.
    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        pass

    # Return empty transfer instructions; the custom scheduler supplies the actual step
    # metadata.
    def build_connector_meta(self, scheduler_output):
        return Step()

    # Do nothing here because HBF copies are already in GPU-addressable memory.
    def start_load_kv(self, forward_context, **kwargs):
        pass

    # No per-layer wait is needed in this synchronous whole-page transfer path.
    def wait_for_layer_load(self, layer_name):
        pass

    # Do not save individual layers; the whole-page path handles transfers.
    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        """Record completed prefill in the HBM-only run."""
        import torch

        metadata = self._get_connector_metadata()
        if not isinstance(metadata, Step) or metadata.destinations:
            raise ValueError("Expected an HBM-only step without flash destinations")
        self.output = Copied()
        if not metadata.candidates:
            return
        if self.pages is None:
            raise ValueError("Native pages not registered")
        torch.cuda.synchronize()
        for candidate in metadata.candidates:
            count = len(candidate["sources"])
            self.output.events.append(
                dict(
                    request_id=candidate["request_id"],
                    source_pages=count,
                    prefill_GPU_completed=True,
                    policy=self.config["policy"],
                    features=candidate["features"],
                    policy_us=candidate["policy_us"],
                    action="NO_PHYSICAL_DESTINATION_CAPACITY"
                    if count
                    else "NO_NEW_FULL_SUFFIX",
                )
            )
        log_event(
            self.config,
            "worker.jsonl",
            dict(
                event="COMPLETED_PREFILL_OFFERS",
                offers=self.output.events,
                gpu_copy_completed=True,
            ),
        )

    # Return the completed transfer record and clear the worker-side pending record.
    def build_connector_worker_meta(self):
        result = self.output
        self.output = None
        return result


class DirectScheduler(Scheduler):
    # Wrap vLLM's block pool with tier allocation and start empty per-request offer tracking.
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.direct_plan = plan()
        if self.scheduler_config.async_scheduling:
            raise ValueError("Direct migration requires synchronous scheduling")
        managers = self.kv_cache_manager.coordinator.single_type_managers
        self.tiers = TierPool(
            self.kv_cache_manager.block_pool,
            managers,
            self.direct_plan["HBM_pages"],
            self.direct_plan["HBF_pages"],
            self.direct_plan["idle_prefix_pages"],
        )
        self.first_computed = {}
        self.offered = set()

    # Schedule through vLLM, refresh remapped tables and attach completed-prefill candidates
    # for the worker.
    def schedule(self, *args, **kwargs):
        output = super().schedule(*args, **kwargs)
        self.tiers.refresh_worker_tables(output)
        beginnings = {
            r.req_id: r.num_computed_tokens for r in output.scheduled_new_reqs
        }
        cached = output.scheduled_cached_reqs
        beginnings.update(zip(cached.req_ids, cached.num_computed_tokens))
        meta = Step(destinations=self.tiers.available_hbf())
        tables = self.tiers.managers[0].req_to_blocks
        for rid, count in output.num_scheduled_tokens.items():
            request = self.requests[rid]
            before = beginnings[rid]
            first_seen = rid not in self.first_computed
            if rid in cached.resumed_req_ids and rid not in self.offered:
                self.first_computed[rid] = before
            self.first_computed.setdefault(rid, before)
            prompt = len(request.prompt_token_ids)
            if first_seen:
                prefix = tables[rid][: before // 16]
                log_event(
                    self.direct_plan,
                    "scheduler.jsonl",
                    dict(
                        event="INITIAL_PREFIX_LOOKUP",
                        request_id=rid,
                        prompt_tokens=prompt,
                        cached_tokens=before,
                        cached_HBF_full_pages=sum(
                            self.tiers.is_hbf(b.block_id) for b in prefix
                        ),
                        cached_HBM_full_pages=sum(
                            self.tiers.is_hbm(b.block_id) for b in prefix
                        ),
                    ),
                )
            if rid not in self.offered and before < prompt <= before + count:
                if before + count != prompt:
                    raise ValueError("Unqualified prefill/decode boundary")
                external = rid
                if external not in self.direct_plan["requests"]:
                    match = re.fullmatch(r"(.+)-[0-9a-f]{8}", rid)
                    if match is None or match[1] not in self.direct_plan["requests"]:
                        raise ValueError(
                            "Unbound native/external request identity: " + rid
                        )
                    external = match[1]
                info = self.direct_plan["requests"][external]
                sources = [
                    b.block_id
                    for b in tables[rid][self.first_computed[rid] // 16 : prompt // 16]
                    if self.tiers.is_hbm(b.block_id)
                ]
                if len(set(sources)) != len(sources):
                    raise ValueError("Duplicate native suffix page")
                feature_start = time.perf_counter_ns()
                prompt_keys = (
                    [
                        k.hex()
                        for k in __import__("controlled_workload").block_keys(
                            request.prompt_token_ids[: prompt // 16 * 16]
                        )
                    ]
                    if self.direct_plan.get("updated_rancho")
                    else None
                )
                feature_cpu_ns = time.perf_counter_ns() - feature_start
                meta.candidates.append(
                    dict(
                        request_id=rid,
                        prompt_tokens=prompt,
                        sources=sources,
                        features=info.get("features"),
                        policy_us=info.get("policy_us"),
                        prompt_keys=prompt_keys,
                        feature_cpu_ns=feature_cpu_ns,
                        session=info.get("session"),
                        suffix_begin=self.first_computed[rid] // 16,
                    )
                )
                self.offered.add(rid)
                log_event(
                    self.direct_plan,
                    "scheduler.jsonl",
                    dict(
                        event="PREFILL_SCHEDULED",
                        request_id=rid,
                        prompt_tokens=prompt,
                        initial_cached_tokens=self.first_computed[rid],
                        HBM_free_pages=self.tiers.hbm_free_count(),
                        HBF_available_pages=len(meta.destinations),
                    ),
                )
        output.kv_connector_metadata = meta
        return output

    # Publish completed worker copies before inherited request-completion handling.
    def update_from_output(self, scheduler_output, model_runner_output):
        conn = model_runner_output.kv_connector_output
        meta = conn.kv_connector_worker_meta if conn else None
        if meta is not None:
            if not isinstance(meta, Copied):
                raise ValueError("Unknown worker completion metadata")
            if meta.pairs:
                result = self.tiers.commit_completed_copies(
                    meta.pairs, gpu_completed=meta.gpu_completed
                )
                log_event(
                    self.direct_plan,
                    "scheduler.jsonl",
                    dict(event="PUBLISHED_NATIVE_HBF", **result),
                )
        return super().update_from_output(scheduler_output, model_runner_output)
