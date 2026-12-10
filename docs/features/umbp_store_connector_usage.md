# UMBPStoreConnector Usage Guide

`UMBPStoreConnector` offloads KV cache blocks to host DRAM managed by UMBP,
the unified memory buffer pool of [MORI](https://github.com/ROCm/mori). It
restores them when a later request shares a prefix that has left GPU memory.

## Requirements

- MORI built with UMBP (`BUILD_UMBP=ON`), importable as `mori`.
- Prefix caching enabled.

## Embedded mode

Embedded mode is the default. Each vLLM worker owns a private DRAM pool in its
own process. The engine that stored a prefix can restore it; independent
engines do not share these pools.

```bash
vllm serve <model> \
  --enable-prefix-caching \
  --kv-transfer-config '{
    "kv_connector": "UMBPStoreConnector",
    "kv_role": "kv_both",
    "kv_load_failure_policy": "recompute",
    "kv_connector_extra_config": {
      "mode": "embedded",
      "total_capacity_bytes": 68719476736
    }
  }'
```

### Embedded options

Set these options in `kv_connector_extra_config`:

| Option | Default | Meaning |
| --- | --- | --- |
| `capacity_bytes` | 64 GiB | Pool size per worker. |
| `total_capacity_bytes` | | Pool size per engine, split evenly across its workers. Exclusive with `capacity_bytes`. |
| `lookup_instance` | | Distinguishes independent engines serving the same model on one host. Data-parallel ranks are already distinguished. |
| `lookup_dir` | `/tmp` | Directory of the per-worker lookup sockets. |
| `dram_high_watermark`, `dram_low_watermark` | `0.99`, `0.97` | Pool occupancy at which eviction starts and stops. MORI v1.2.3's defaults (`0.9`, `0.7`) keep the pool about 80% full; setting either option keeps MORI's default for the other. |
| `dram_use_hugepages`, `dram_hugepage_size`, `dram_numa_node`, `dram_prefault` | MORI defaults | Allocation of each worker's pool. |

## Standalone mode

In standalone mode, a node-local `umbp_standalone_server` owns one DRAM pool.
Engines and workers on the host attach to it, so cached prefixes can be shared
across engines and survive engine restarts. Workers register GPU allocations
through HIP IPC; transfers run in the server, and no KV bytes cross the socket.

### Start the server

Launch the server from your MORI installation before the engines and keep it
running independently. Its environment controls the DRAM pool size:

```bash
export UMBP_STANDALONE_ADDRESS=unix:///run/umbp/node.grpc.sock
export UMBP_DRAM_CAPACITY=$((512 * 1024**3))
umbp_standalone_server
```

The server needs the same GPU access as the engines (`/dev/kfd`, `/dev/dri`)
and must share their host IPC namespace. In containers, run it in the engine
container or with `--ipc=host` and the same device mounts. The server must see
every GPU that its clients use, so do not narrow it with
`HIP_VISIBLE_DEVICES` or `ROCR_VISIBLE_DEVICES`: a client on a GPU the server
cannot see crashes the server with a GPU memory fault, which takes the pool
down for every attached engine. `UMBP_DRAM_*`
variables control huge pages, NUMA placement, prefaulting, and eviction
watermarks; see the MORI UMBP documentation. Set `UMBP_DRAM_HIGH_WM=0.99` and
`UMBP_DRAM_LOW_WM=0.97` to match the embedded pool's defaults.

### Configure the connector

```bash
vllm serve <model> \
  --enable-prefix-caching \
  --kv-transfer-config '{
    "kv_connector": "UMBPStoreConnector",
    "kv_role": "kv_both",
    "kv_load_failure_policy": "recompute",
    "kv_connector_extra_config": {
      "mode": "standalone",
      "endpoint": "/run/umbp/node.grpc.sock"
    }
  }'
```

| Option | Default | Meaning |
| --- | --- | --- |
| `endpoint` | required | Server socket path, or `unix://` address. TCP is rejected. |
| `startup_timeout_ms` | `30000` | How long a client waits for the server at startup. |
| `lookup_timeout_ms` | `1000` | Deadline for each lookup, enforced by vLLM. A lookup past it is a cache miss, and later lookups miss at once until the server answers it. Also passed to MORI bindings that expose this option. |
| `dedup_tp_replicated_kv` | `true` | Store KV that is identical on every TP rank once, written by TP rank 0 and loaded by every rank. It applies to cache groups whose layers all set `max_tp_shards=1`, such as MLA latents, when TP > 1 without context parallelism. |

The connector never launches the server. Since the server owns the pool, the
connector rejects `capacity_bytes`, `total_capacity_bytes`, and `dram_*`
options. Use the [shared options](#shared-options) for transfer settings.

### Sharing and failure behavior

Objects are keyed by the model, revision, effective model config (dtype,
quantization, and `hf_config` with `hf_overrides` applied), KV layout, cache
groups, TP/PCP/DCP topology, and block hash. Engines that combine UMBP with a
connector that may load KV vLLM did not write (in `MultiConnector`) use separate
keys, so that KV never reaches UMBP-only engines. In standalone mode, KV that is
identical on every TP rank is keyed without the TP rank, so the pool holds one
copy (see `dedup_tp_replicated_kv`). The data-parallel rank is
excluded, so DP ranks and engines serving the same model with the same layout
share objects. Different layouts use different keys. Use `key_namespace` to
separate weight versions that share a model path. There is no per-engine quota; engines can evict each
other's objects.

| Event | Behavior |
| --- | --- |
| Server not reachable at engine startup | Engine startup fails. |
| Server dies while engines run | Lookups report misses; loads and stores fail. With the `recompute` policy above, failed loads are recomputed. |
| Server stalls while engines run | Lookups past `lookup_timeout_ms` report misses. A load or store that outlives `timeout_ms` stays pending, with its blocks held, until the server answers; new loads and stores fail immediately meanwhile. A synchronous wait on a stalled transfer raises. Shutdown does not wait on a stalled server. |
| Server restarted at the same address | Engines attached before the restart lose their GPU registrations; restart them to resume offloading. |
| Engine restarts | Objects remain in the server and are restored by the new engine. |
| `POST /reset_prefix_cache?reset_external=true` | Clears the whole server pool, for every attached engine. |

## Shared options

Set these options in `kv_connector_extra_config`:

| Option | Default | Meaning |
| --- | --- | --- |
| `load_async` | `true` | Load in the background while the request waits. Models with Mamba-style or sparse-attention indexer layers always load asynchronously, since those layers read restored state before a synchronous load could have landed. |
| `lookup_async` | `false` | Look up the pool off the scheduler thread; the request waits until the lookup completes. |
| `kv_event_max_objects` | `65536` | Maximum objects tracked for KV events. When full, new stored-object notifications are suppressed until tracked objects leave the pool. Storage and lookup continue normally. |
| `enable_lookup` | `true` | Restore from the pool. With `false` the connector only stores. |
| `save_decode_cache` | `false` | Also store blocks produced by decoding. Does not apply with `lazy_offload`. |
| `lazy_offload` | `false` | Store reusable blocks selected from the GPU free queue instead of storing them eagerly after each forward step. The scan runs when that queue changes, and blocks already known to be in the pool are not looked up again until a later recheck. Lazy stores follow the GPU prefix cache, so they include blocks produced by decoding. A lookup that cannot reach the pool, or a failed lazy store, backs off instead of storing the window again. |
| `lazy_offload_max_blocks` | derived | Maximum number of free-queue blocks examined by each lazy scan. |
| `rebuild_sliding_window` | `false` | For models with SWA bounded replay (DeepSeek-V4 on ROCm), store only the compressed KV and rebuild the sliding-window state by recomputing the hit's last window. The rebuilt window state is approximate. With `false` every cache group is stored. |
| `enable_partial_hash_hits` | `false`; `true` for Mamba hybrid models whose prefix-match unit is finer than the scheduler block | Allow hits that end inside a block, at core's prefix-match unit (`cache_config.prefix_match_unit`). A hybrid model's state checkpoints sit on prompt-tail hash boundaries, which block-granular lookups almost never reach. |
| `num_workers`, `timeout_ms` | `4`, `30000` | Transfer threads per worker, and the transfer timeout. A synchronous wait that times out fails the step rather than reusing its blocks. |
| `key_namespace` | derived | Overrides the namespace derived from the model, revision, KV layout, cache groups, parallel topology and draft model. The pool can then hold KV from a different layout, so attention backends that require KV written by their own cache layout fall back as with other connectors. |

Use `kv_load_failure_policy: "recompute"` in `kv_transfer_config`, as in the
examples above. An object can be evicted between lookup and load; the default
`fail` policy fails the request instead of recomputing it.

With `kv_role: "kv_consumer"` the connector only restores and never stores.

## DeepSeek-V4 on ROCm

By default DeepSeek-V4 stores every cache group, including the sliding-window
cache and the compressor states, and restores them exactly.

With `"rebuild_sliding_window": true` it stores only the compressed KV (the C4
and C128 latents and the C4 indexer). The sliding-window cache and the
compressor states, which would otherwise be thousands of tiny objects per
request, stay out of prefix caching: after a hit the scheduler recomputes the
hit's last `sliding_window` tokens (SWA bounded replay), which rebuilds them.
This also applies to GPU prefix-cache hits while the connector is configured.
Replayed tokens attend to the sliding window only from the replay start, so
their rebuilt window KV is an approximation; the compressed and sparse top-k
context stays exact. An exact rebuild on DeepSeek-V4 would need about
`sliding_window * num_layers` replayed tokens. Startup logs
`DeepSeek-V4 SWA bounded replay: enabled`, or `disabled (...)` with the reason.

DSpark speculative decoding (`"method": "dspark"`) works with the replay: its
draft layers derive their window KV from the target's hidden states, so the
recomputed window rebuilds the draft's cache too.

## Branch soft retention

A trusted local orchestrator can bind one caller to one offline `LLM` with
`VLLM_ENABLE_V1_MULTIPROCESSING=1`. Configure its UMBP connector in standalone
mode as above. Set `UMBP_SOFT_RETENTION=1` on the owner serving the configured
Unix socket. The following workflow takes a configured `llm` and a sequence of
complete turn prompts from the application.

```python
from vllm import SamplingParams
from vllm.distributed.kv_transfer.kv_connector.v1.umbp.caller import UMBPRetentionCaller

caller = UMBPRetentionCaller(llm)
opened = caller.open()
if opened["status"] == "APPLIED":
    instance = opened["instance"]
    params = SamplingParams(temperature=0, max_tokens=16)
    revision = 0
    for prompt in prompts:
        revision += 1
        result = caller.generate(prompt, params, instance, revision, lease_ms=30_000)
        print(result.kv_transfer_params["umbp_retention"])
    # The orchestrator has now finished the branch.
    print(caller.end(instance, revision + 1))
```

A runnable two-turn caller is included. Start the standalone owner as described
above, then run this from the vLLM checkout with the same socket address.

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=1 python examples/features/automatic_prefix_caching/umbp_branch.py \
  --model /path/to/Qwen3-0.6B/snapshot --endpoint unix:///tmp/umbp.grpc.sock \
  --tensor-parallel-size 2 --prompt "First complete turn" --prompt "Second complete turn"
```

Open discovers capability v1 and issues an instance bound to the scheduler and
owner epochs. Each turn travels through the same LLM's normal generate path.
Its opt-in lives in `SamplingParams.extra_args["kv_transfer_params"]["umbp_retention"]`.
On successful completion the connector sends the complete canonical object keys
for all computed FULL blocks, including local hits, across the participating
groups and ranks. An empty complete snapshot clears the previous set.
`INCOMPLETE` preserves the previous snapshot and deadline. A higher complete
revision renews the lease. Submit one prompt with one sample for each revision.
After an uncertain Replace, call `caller.retry_replace(instance, revision)`
on the original EngineCore. It resends the captured keys and lease once.
`DUPLICATE` preserves the owner's deadline. `BUSY` means the control lane
is still occupied and the retry remains available. The scheduler keeps at
most the 32 most recent uncertain snapshots, for up to 30 seconds and within
the requested lease. `NO_PENDING_REPLACE` means the retry is unavailable.
Use a higher revision for a new generation or End.

The scheduler freezes the keys before freeing the request's blocks. The owner
operations run in arrival order on a bounded control queue. Only the originating
request's terminal output waits for its receipt; other requests in the same
batch can finish. At most 32 operations can be outstanding. An unadmitted
Replace returns `BUSY` with its key count and sends nothing to the owner.
The same applies while a previous timed-out native call still occupies the lane.
Retry the original generation when capacity is available. The explicit
`retry_replace` budget is reserved for possibly committed owner calls
and starts when the first RPC begins.

If a forced pause aborts a terminal output while it waits for Replace, the
client receives an empty token list and the auxiliary objects available before
that step. An earlier prefill or prefix hit can already have complete objects.
When the two possible outputs need different tail lengths, the object connector
writes a separate tail so reading its key returns exactly the listed rows.
The final sample release for the cache salt removes any unused tail.

An admitted End fences later Replace operations for that instance. After an
uncertain End, retry the same End revision. The adapter retains up to 32 such
fences for the owner's maximum lease from completion of the native calls
pending at that End. Later, unrelated activity does not extend the window.
Retrying an End inside this window preserves its deadline. At capacity an End
for a new instance returns `BUSY` before admission.

Open and independent End use the local SyncMPClient utility channel to that
single EngineCore. Keep the caller as the address of the instance. TP on one
host is supported. DP requires an addressed engine transport. Its load-balanced
utility broadcasts and returns the first result, so the local caller rejects
DP and each connector disables retention there. A restarted owner returns
`STALE_EPOCH` for the old instance. Capability v0 returns `UNSUPPORTED`.

The upstream proposal applies scoped priorities and durations in seconds to
token ranges in the GPU block pool. UMBP applies one lease in milliseconds to
a branch's complete L3 object snapshot. A future orchestrator consuming
`kv_hints` would need an explicit branch instance, an L3 policy, and an addressed
end event. The opt-in above works independently of the proposed GPU action.
[vLLM RFC #37003](https://github.com/vllm-project/vllm/issues/37003) ·
[Implementation PR #38514](https://github.com/vllm-project/vllm/pull/38514) ·
[MoRI owner contract](https://github.com/ROCm/mori/pull/1164)

## Limitations

- Pipeline parallelism is rejected.
- Stores are submitted once per step after the forward pass.

With KV events enabled, the scheduler verifies residency on every rank before
publishing a stored-object event. It periodically rechecks tracked objects
during engine steps to report removals. These checks do not delay the release
of GPU source blocks after a completed transfer. With events disabled, no
historical object identities are retained for event reporting.

## Monokernel compatibility

On ROCm, `UMBPStoreConnector` supports MiniMax M3 and M3.1-Flash
monokernels in both embedded and standalone modes because it restores
canonical KV blocks produced with the same cache layout.

Connectors that do not declare `only_restores_canonical_kv` remain
unsupported. A `MultiConnector` qualifies only when every child
declares this capability.

When using UMBP with monokernels, keep prefix caching and asynchronous
loading enabled. The hybrid KV cache manager requirements depend on
the monokernel execution path:

- **MiniMax M3:** Keep the hybrid KV cache manager enabled so attention
  and indexer state are restored together.
- **MiniMax M3.1-Flash:** Disable the hybrid KV cache manager
  (`--disable-hybrid-kv-cache-manager`) because whole-layer decode
  requires matching attention and indexer block IDs.

All other monokernel deployment requirements still apply.
See the monokernel documentation for supported checkpoints,
quantization, execution modes, and kernel selection.

## Model notes

### Qwen3.8-Flash-Next

`Qwen/Qwen3.8-Flash-Next-FP8` is validated with `UMBPStoreConnector` on ROCm
(4x MI350X, TP4) in embedded and standalone modes, with the default KV cache
dtype. Octave KV cache dtypes and MTP speculative decoding are not validated.

Like other hybrid models, its recurrent state is checkpointed on block
boundaries when prefix caching is enabled, so a prefix is reused in whole
blocks: 832 tokens in the validated configuration (see the
`Setting attention block size` startup log). With default options, a prompt
shorter than one block is not restored, and the tokens after a prompt's last
full block are recomputed.
