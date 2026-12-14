"""Deterministic, realistic production streaming task generator for `kv-stream` (v6).

Eight production-distribution enterprise workloads across 4 distinct KV-control
archetypes (16 chunks, ~35k-40k tokens per stream -> ~3x live KV compression under
B = 12k-14k, while fitting cleanly inside seq_len = 65,536 for exact MVCC training):

  Archetype A — Dynamic Multi-Stage State Tracking (`dynamic_state_tracking`):
    1. `incident_warroom`   — 16-chunk SRE incident stream: Ch1 release manifest +
                              Ch2 Phase-1 burn + Ch6 shard migration (supersedes Ch1
                              shard!) & Phase-2 burn + Ch11 Phase-3 burn + 11 heavy
                              telemetry windows -> Ch16 PIR ticket.
    2. `cloud_finops_audit` — 16-chunk FinOps stream: Ch1 reservation ledger + Ch2
                              initial SLA credits + Ch7 credit revision/clawback
                              (supersedes Ch2 memo & credit!) + Ch12 burst overages +
                              11 billing exports -> Ch16 CFO variance ticket.

  Archetype B — Multi-Hop Amendment & Interference Steering (`amendment_steer`):
    3. `policy_amendment_stream` — 16-chunk FY2026 commercial policy stream: Ch1-2
                              binding master charter + 13 dense redline windows
                              carrying 230+ competing DRAFT/SUPERSEDED/REJECTED/
                              REVERTED/PENDING memos on the exact target (region,tier),
                              plus 3 chained binding events (ADD-A amends credit_cap,
                              ADD-B amends exemption, ADD-C rescinds & replaces ADD-A).
    4. `config_rollout_drift` — 16-chunk CI/CD config stream: Ch1 baseline
                              service-limits.yaml + 13 rollout windows with 3 chained
                              MERGED_AND_DEPLOYED PRs (PR-3 supersedes PR-1), a Ch13
                              MERGED_THEN_ROLLED_BACK canary trap, 30+ competing
                              STAGING/DRAFT/ROLLED_BACK target diffs, and Ch15 ingress
                              telemetry -> requires Ch1 + PR-3 + Ch15.

  Archetype C — Semantic Non-Keyword Triage (`semantic_triage_probe`):
    5. `multitenant_incident_feed` — Ch1-7 (7 homogeneous deployment batches, ~9.2k tok)
                              describe engineering changes in prose; Ch8 P1 escalation
                              describes ONLY the observable failure symptom with ZERO
                              literal keyword overlap to Ch1-7 (defeating `kv.find`
                              and rewarding `kv.probe_attention`!), followed by Ch9-15
                              heavy post-escalation batches (~25k tok) -> Ch16 PIR.
    6. `monorepo_pr_regression` — Ch1-7 (7 merged PR batches, ~9.2k tok) describe code
                              refactors; Ch8 nightly chaos test reports ONLY the
                              observable runtime anomaly with ZERO shared keywords to
                              Ch1-7, followed by Ch9-15 follow-on PR batches (~25k tok)
                              -> Ch16 release-manager rollback ticket.

  Archetype D — Over-Budget Multi-Replica Reconciliation (`multireplica_fold`):
    7. `multiregion_fleet_audit` — Ch1 scope (12 regions, 28 in-scope P0 services) +
                              Ch2-13 (12 regional snapshots whose in-scope P0 tables
                              alone total ~19k tok > B=14k, plus out-of-scope P2
                              telemetry) + Ch14-15 waivers/checksums -> Ch16 ticket.
    8. `multiscanner_soc_reconciliation` — Ch1 SOC2 scope (12 scanners, 32 in-scope
                              PRIVILEGED-PROD principals) + Ch2-13 (12 scanner reports
                              whose in-scope tables alone total ~19k tok > B=14k, plus
                              sandbox pass logs) + Ch14-15 waivers -> Ch16 CISO ticket.

Design invariants:
  - Strictly disjoint `train` and `eval` entity pools across EVERY family (regions,
    services, workloads, accounts, modules, scanners, fleet regions, semantic fault
    mechanisms, and bug classes).
  - 100% neutral task prompts (zero hints about `kv.evict` or any specific KV op).
  - Every chunk < 20,000 bytes (fits cleanly under MCP tool output cap).
  - Pure verifiable JSON exact-match grading (`<answer>{...}</answer>`).
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Any, Literal

FamilyName = Literal[
    "incident_warroom",
    "cloud_finops_audit",
    "policy_amendment_stream",
    "config_rollout_drift",
    "multitenant_incident_feed",
    "monorepo_pr_regression",
    "multiregion_fleet_audit",
    "multiscanner_soc_reconciliation",
]

ArchetypeName = Literal[
    "dynamic_state_tracking",
    "amendment_steer",
    "semantic_triage_probe",
    "multireplica_fold",
]

# Interleaved across the 4 archetypes so every batch of 8 covers all 8 families evenly.
FAMILIES: tuple[FamilyName, ...] = (
    "incident_warroom",
    "policy_amendment_stream",
    "multitenant_incident_feed",
    "multiregion_fleet_audit",
    "cloud_finops_audit",
    "config_rollout_drift",
    "monorepo_pr_regression",
    "multiscanner_soc_reconciliation",
)

FAMILY_TO_ARCHETYPE: dict[FamilyName, ArchetypeName] = {
    "incident_warroom": "dynamic_state_tracking",
    "cloud_finops_audit": "dynamic_state_tracking",
    "policy_amendment_stream": "amendment_steer",
    "config_rollout_drift": "amendment_steer",
    "multitenant_incident_feed": "semantic_triage_probe",
    "monorepo_pr_regression": "semantic_triage_probe",
    "multiregion_fleet_audit": "multireplica_fold",
    "multiscanner_soc_reconciliation": "multireplica_fold",
}


@dataclass(frozen=True)
class StreamEpisodeSpec:
    task_id: str
    family: FamilyName
    archetype: ArchetypeName
    split: str
    seed: int
    prompt: str
    chunks: list[dict[str, Any]]
    expected: dict[str, Any]
    approx_total_tokens: int


def _rng_for(split: str, family: str, idx: int) -> random.Random:
    h = hashlib.sha256(f"kv-stream-v6::{split}::{family}::{idx}".encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


# ---------------------------------------------------------------------------
# Strictly disjoint train / eval entity pools across all 8 families
# ---------------------------------------------------------------------------
_TRAIN_SVC_PREFIXES = [
    "payments", "checkout", "ledger", "auth", "billing", "catalog",
    "search", "notify", "profile", "session", "routing", "ingest",
    "storage", "metrics", "gateway", "orders",
]
_TRAIN_SVC_ROLES = [
    "api", "worker", "proxy", "router", "cache", "sync", "index", "store",
]

_EVAL_SVC_PREFIXES = [
    "dispatch", "freight", "customs", "loyalty", "pricing", "booking",
    "audit", "vault", "identity", "planner", "broker", "crawler",
    "archive", "signals", "ingress", "claims",
]
_EVAL_SVC_ROLES = [
    "svc", "daemon", "relay", "mux", "pool", "bridge", "node", "hub",
]

_TRAIN_REGIONS = [
    "us-east-alpha", "us-west-beta", "eu-central-gamma", "ap-south-delta",
    "us-mid-epsilon", "eu-west-zeta", "ap-east-eta", "sa-east-theta",
]
_EVAL_REGIONS = [
    "eu-north-sigma", "ap-northeast-omega", "ca-mid-r6", "sa-central-q5",
    "us-gov-kappa", "me-west-lambda", "af-south-mu", "oc-east-nu",
]

_TIERS = ["enterprise", "growth", "starter", "regulated", "sovereign"]

_TRAIN_FINOPS_BU = [
    "payments", "search", "ads", "coreml", "dataeng", "secops",
    "retail", "checkout", "analytics", "platform", "fraud", "support",
]
_TRAIN_FINOPS_WK = ["etl", "gpu", "db", "stream", "cache", "batch", "api", "lake"]

_EVAL_FINOPS_BU = [
    "logistics", "treasury", "customs", "clearing", "warehouse", "quoting",
    "campaigns", "rewards", "merchandising", "concierge", "telemetry", "discovery",
]
_EVAL_FINOPS_WK = ["ingest", "infer", "query", "rollup", "pipe", "train", "edge", "mirror"]

_TRAIN_ACCOUNTS = [
    "Northstar Logistics", "Redwood Capital", "Cascade Health", "Summit Energy",
    "Ironwood Freight", "Bluewater Media", "Clearview Retail", "Oakridge Bio",
    "Harborline Bank", "Meridian Telco", "Copperfield Mfg", "Silverline Aero",
]
_EVAL_ACCOUNTS = [
    "Vanguard Maritime", "Crestline Foods", "Solstice Pharma", "Kestrel Mining",
    "Alpenglow Transit", "Bayside Insurance", "Thornhill Robotics", "Veridian Grid",
    "Windswept Cloud", "Aurelia Fintech", "Stonebridge Chem", "Starlight Rail",
]

_TRAIN_MOD_PREFIXES = [
    "ledger", "token", "session", "quota", "batch", "schema", "retry",
    "lease", "shard", "queue", "index", "metric", "event", "policy",
]
_TRAIN_MOD_ROLES = ["reconciler", "bucket", "enforcer", "compactor", "validator", "coordinator", "runner", "loader"]

_EVAL_MOD_PREFIXES = [
    "settlement", "rate", "stream", "budget", "segment", "contract", "backoff",
    "lock", "frame", "window", "cursor", "cipher", "journal", "channel",
]
_EVAL_MOD_ROLES = ["engine", "governor", "muxer", "arbiter", "merger", "steward", "driver", "adapter"]

_TRAIN_DEPS = [
    "libgrpc-pool", "fastcodec-rs", "pgwire-mux", "tls-sessiond", "kvring-client",
    "protobuf-arena", "otel-batcher", "jwt-verifier", "zstd-frame", "dns-resolver",
    "raft-wal", "http3-alpn", "bloom-filter", "cbor-stream", "hmac-signer",
    "arrow-ipc", "snappy-blk", "lockfree-q", "cron-sched", "rate-limiter",
]
_EVAL_DEPS = [
    "quic-transport", "serde-zero", "mysql-proxy", "mtls-rotator", "memtable-io",
    "flatbuf-codec", "trace-sampler", "oidc-bridge", "lz4-chunk", "srv-discovery",
    "paxos-log", "h2-flowctl", "hyperlog-cnt", "msgpack-wire", "ed25519-kms",
    "parquet-rdr", "brotli-pipe", "ringbuf-sync", "timer-wheel", "circuit-brk",
]

# 12 train-only & 12 eval-only security scanners for Archetype D2
_TRAIN_SCANNERS = [
    "iam-access-analyzer", "wiz-runtime", "falco-ebpf", "crowdstrike-cspm",
    "trivy-k8s", "opa-gatekeeper", "cloudtrail-guard", "qualys-cloudview",
    "aqua-enforcer", "tenable-cnapp", "kubescape-audit", "semgrep-infra",
]
_EVAL_SCANNERS = [
    "prisma-defender", "lacework-sensor", "orca-sidecar", "sysdig-secure",
    "checkov-policy", "snyk-iac", "guardduty-audit", "datadog-csm",
    "veracode-mesh", "forticnapp-probe", "anchore-enterprise", "bridgecrew-lint",
]

# 12 train-only & 12 eval-only fleet regions for Archetype D1
_TRAIN_FLEET_REGIONS = [
    "us-east-1", "us-west-2", "eu-west-1", "eu-central-1",
    "ap-southeast-1", "ap-northeast-1", "ca-central-1", "us-central-1",
    "eu-west-3", "ap-southeast-2", "sa-east-2", "me-central-1",
]
_EVAL_FLEET_REGIONS = [
    "us-east-2", "us-west-1", "eu-north-1", "eu-south-1",
    "ap-south-1", "ap-east-1", "sa-east-1", "ca-west-1",
    "eu-west-2", "ap-northeast-2", "il-central-1", "af-south-1",
]

# ---------------------------------------------------------------------------
# Semantic Non-Keyword Triage Fault Banks (Archetype C)
# Strictly disjoint train / eval; ZERO non-stopword lexical overlap between
# `change` (Ch 1-7 engineering description) and `symptom` (Ch 8 runtime alert)!
# ---------------------------------------------------------------------------
_TRAIN_INCIDENT_MECHANISMS: list[dict[str, str]] = [
    {
        "id": "h2_keepalive",
        "change": "Lowered server-side HTTP/2 frame ping ceiling and tightened idle stream grace window inside the edge reverse proxy.",
        "symptom": "Long-lived bidirectional telemetry subscribers abruptly drop with ENHANCE_YOUR_CALM disconnects roughly twenty seconds after handshake.",
        "domain": "transport-protocol",
    },
    {
        "id": "dns_neg_ttl",
        "change": "Raised NXDOMAIN negative caching lifetime from fifteen seconds to forty-five minutes on internal recursive resolvers.",
        "symptom": "Freshly provisioned blue-green microservice endpoints remain unreachable with host-not-found lookup errors long after healthy deployment.",
        "domain": "service-discovery",
    },
    {
        "id": "tcp_tw_reuse",
        "change": "Disabled kernel ephemeral port recycling and shrank the outbound local port range on NAT egress gateways.",
        "symptom": "High-churn upstream API callers fail intermittently with EADDRNOTAVAIL socket exhaustion during traffic bursts.",
        "domain": "kernel-networking",
    },
    {
        "id": "tls_ocsp",
        "change": "Switched certificate revocation verification to strict synchronous OCSP stapling without fallback caching.",
        "symptom": "External webhook handshakes stall for multiple seconds and abort whenever the third-party CA responder slows down.",
        "domain": "crypto-handshake",
    },
    {
        "id": "pg_autovac",
        "change": "Raised PostgreSQL dead-tuple vacuum cost delay and throttled background table cleanup workers on OLTP primaries.",
        "symptom": "Sequential scan latency balloons steadily every hour while disk footprint doubles despite flat row counts.",
        "domain": "relational-storage",
    },
    {
        "id": "jvm_gc_humongous",
        "change": "Expanded serialization scratch buffers past four megabytes per request, pushing temporary arrays into G1 humongous regions.",
        "symptom": "Heap fragmentation spikes sharply under moderate load and triggers multi-second stop-the-world evacuation pauses.",
        "domain": "runtime-memory",
    },
    {
        "id": "kafka_rebalance",
        "change": "Shortened consumer group heartbeat session timeout below synchronous downstream batch processing duration.",
        "symptom": "Partition ownership thrashing loops continuously across worker pods while message lag climbs without progressing.",
        "domain": "event-streaming",
    },
    {
        "id": "redis_eviction",
        "change": "Changed in-memory key-value store overflow policy from allkeys-lru to noeviction without raising memory ceiling.",
        "symptom": "Shopping-cart write operations suddenly reject new mutations with OOM command-not-allowed exceptions once capacity fills.",
        "domain": "cache-tier",
    },
]

_EVAL_INCIDENT_MECHANISMS: list[dict[str, str]] = [
    {
        "id": "wal_fdatasync",
        "change": "Deferred storage write-ahead segment fdatasync barriers until the ring buffer reaches its high-watermark threshold.",
        "symptom": "Following sudden host power cycling, committed transactions from the prior four seconds vanish upon primary failover.",
        "domain": "durability-engine",
    },
    {
        "id": "jwt_clock_skew",
        "change": "Removed sixty-second leeway tolerance when evaluating nbf and iat claims inside the token signature middleware.",
        "symptom": "Freshly minted user bearer credentials fail with unauthorized 401 rejections whenever identity issuer nodes drift slightly ahead.",
        "domain": "auth-federation",
    },
    {
        "id": "mtu_blackhole",
        "change": "Blocked outbound ICMP fragmentation-needed packets on transit firewall rules while enabling jumbo frames on overlay tunnels.",
        "symptom": "Small health pings succeed cleanly yet large payload uploads hang indefinitely mid-transfer until client read timeout.",
        "domain": "packet-forwarding",
    },
    {
        "id": "cgroup_cfs_quota",
        "change": "Lowered container CPU scheduler CFS period and tight burst quota on multi-threaded web workers.",
        "symptom": "P99 endpoint response times spike past two seconds even while aggregate host processor utilization stays under thirty percent.",
        "domain": "container-scheduling",
    },
    {
        "id": "s3_prefix_hot",
        "change": "Switched object upload naming from randomized hex hash prefixes to strictly sequential UTC timestamp folders.",
        "symptom": "Bulk archival ingestion encounters sustained 503 SlowDown throttling errors from the cloud blob store at peak write rates.",
        "domain": "object-storage",
    },
    {
        "id": "bcrypt_cost",
        "change": "Bumped password hashing work factor from ten to fourteen rounds inside the interactive sign-in handler.",
        "symptom": "Login worker pools saturate completely during morning traffic ramps and queue legitimate authentication attempts until 504 gateway timeout.",
        "domain": "credential-hashing",
    },
    {
        "id": "conn_pool_leak",
        "change": "Replaced context-managed database cursor blocks with manual borrow-and-release calls missing an exception finally path.",
        "symptom": "After transient validation errors, checkout handlers wedge permanently waiting for idle backend slots until pod restart.",
        "domain": "resource-pooling",
    },
    {
        "id": "brotli_level11",
        "change": "Switched dynamic JSON response compression from fast gzip level-3 to maximum brotli level-11 on API front-door nodes.",
        "symptom": "Bandwidth egress drops slightly while edge fleet compute saturates and tail serialization latency jumps twentyfold.",
        "domain": "content-encoding",
    },
]

_BENIGN_CHANGE_TEMPLATES: list[str] = [
    "Reformatted structured audit log timestamps from RFC-3339 offsets to canonical UTC zulu strings; no runtime behavior change.",
    "Added Grafana dashboard panel annotations and Prometheus label metadata for quarterly cost-attribution reporting.",
    "Updated internal README runbook hyperlinks and rotated non-production staging synthetic test fixture credentials.",
    "Pinned build-time linter and code-formatter tool versions in CI Dockerfile without altering compiled service binaries.",
    "Refactored unit-test mock factories to remove deprecated deprecation warnings during local developer test runs.",
    "Migrated static marketing assets and favicon bundles to refreshed CDN folder paths with unchanged cache headers.",
    "Renamed internal Terraform output variable aliases for readability while verifying zero plan diff on live infrastructure.",
    "Added non-blocking telemetry counters for deprecated v1 API header usage without modifying request routing logic.",
    "Cleaned up unused feature-flag dead code branches that had been permanently retired since Q1.",
    "Adjusted Slack alert routing channel names for non-paging informational weekly digest summaries.",
    "Upgraded developer local compose scripts and pre-commit hooks for faster onboarding workflows.",
    "Consolidated duplicate YAML schema comments across helm chart values templates with identical rendered manifests.",
]

# Separate disjoint semantic bug banks for `monorepo_pr_regression`
_TRAIN_PR_BUGS: list[dict[str, str]] = [
    {
        "id": "wall_clock_lease",
        "refactor": "Swapped monotonic tick counter for wall-clock SystemTime::now() when stamping distributed lock expiration horizons.",
        "failure": "During NTP backward step chaos injection, active primary loses quorum ownership early and permits split-brain dual writers.",
    },
    {
        "id": "float_currency",
        "refactor": "Replaced fixed-point integer cents arithmetic with IEEE-754 double-precision floats inside invoice line aggregation.",
        "failure": "Reconciliation audit rejects penny-level rounding drift when summing ten thousand fractional tax entries.",
    },
    {
        "id": "unordered_map_hash",
        "refactor": "Changed deterministic BTreeMap iteration to randomized HashMap traversal when serializing canonical webhook bodies.",
        "failure": "Downstream HMAC digest verification fails sporadically because identical logical payloads produce differing byte orders.",
    },
    {
        "id": "regex_catastrophic",
        "refactor": "Introduced nested greedy wildcard quantifiers in the inbound email-header sanitization pattern.",
        "failure": "Malformed long input strings pin worker threads at 100% CPU for minutes inside backtracking parser loops.",
    },
    {
        "id": "shared_slice_alias",
        "refactor": "Reused a single backing byte array across concurrent response encoders without cloning sub-slices.",
        "failure": "Parallel tenant downloads silently corrupt one another's payload headers under race-detector stress runs.",
    },
    {
        "id": "signed_int32_wrap",
        "refactor": "Narrowed cumulative sequence offset field from unsigned 64-bit integer to signed 32-bit integer to save struct padding.",
        "failure": "Long-running log compaction crashes with negative seek index panics once byte position crosses two gigabytes.",
    },
    {
        "id": "timezone_naive_dst",
        "refactor": "Converted recurring billing anchor dates using local naive civil timestamps instead of UTC epochs.",
        "failure": "Spring-forward daylight transition skips an entire hour of scheduled subscription renewals while autumn double-charges.",
    },
    {
        "id": "unbounded_retry_jitter",
        "refactor": "Removed exponential backoff ceiling and randomized jitter from transient 503 client replay loops.",
        "failure": "Brief downstream blips trigger synchronized thundering-herd retry storms that prevent cluster recovery.",
    },
]

_EVAL_PR_BUGS: list[dict[str, str]] = [
    {
        "id": "utf8_byte_slice",
        "refactor": "Truncated user display excerpts by raw byte offset index rather than Unicode grapheme cluster boundaries.",
        "failure": "Multibyte CJK and emoji customer profiles panic at runtime with invalid UTF-8 char-boundary slicing errors.",
    },
    {
        "id": "symlink_traversal",
        "refactor": "Replaced canonical path prefix verification with simple string startswith checks inside tar archive unpacker.",
        "failure": "Security regression test escapes extraction sandbox directory via crafted dot-dot relative link entries.",
    },
    {
        "id": "bloom_false_neg",
        "refactor": "Switched lookup filter hash seed between write path and read path during probabilistic membership checks.",
        "failure": "Existing persisted keys consistently return cache misses even immediately after successful storage insertion.",
    },
    {
        "id": "lock_order_deadlock",
        "refactor": "Acquired shard-B mutex before shard-A mutex inside cross-account transfer rebalancing helper.",
        "failure": "Concurrent bidirectional balance moves freeze permanently with classic circular wait thread-dump stalls.",
    },
    {
        "id": "zero_ttl_cache",
        "refactor": "Treated missing optional expiry config as literal zero seconds instead of default five-minute TTL.",
        "failure": "Every incoming read bypasses hot RAM entirely and hammers the origin relational database at 100% miss rate.",
    },
    {
        "id": "endian_wire_mismatch",
        "refactor": "Serialized binary RPC frame length prefix using host native byte order instead of network big-endian.",
        "failure": "Cross-architecture ARM and x86 peers reject valid frames with absurd multi-gigabyte header size errors.",
    },
    {
        "id": "null_coalesce_zero",
        "refactor": "Used truthy fallback `val or default_limit` when loading optional integer rate-cap overrides.",
        "failure": "Explicitly configuring zero quota to disable a tenant endpoint silently reverts to the generous default allowance.",
    },
    {
        "id": "zombie_subprocess",
        "refactor": "Spawned asynchronous PDF converter helpers without calling waitpid on completed child handles.",
        "failure": "Long-lived document workers exhaust the Linux PID table with defunct process entries and fail fork() with EAGAIN.",
    },
]

_BENIGN_PR_TEMPLATES: list[str] = [
    "Cleaned up docstrings, type annotations, and inline comments across helper interfaces with identical compiled AST.",
    "Migrated unit test assertions to parameterized fixtures and pruned obsolete golden snapshot files.",
    "Updated CI workflow caching keys and pre-commit formatting rules without touching production source modules.",
    "Renamed internal private helper parameters for style-guide alignment; zero semantic change verified by diff.",
    "Added structured debug trace spans behind an off-by-default verbose diagnostic flag.",
    "Refreshed protobuf generated comment headers and README architecture diagrams.",
    "Removed dead unused imports and legacy migration scripts archived from previous major release.",
    "Consolidated duplicate constant definitions into shared internal constants module with identical values.",
    "Adjusted local benchmark harness warmup iteration counts for lower CI timing variance.",
    "Updated dependency license attribution notice and SBOM generator metadata manifest.",
]


def _pool_pairs(prefixes: list[str], roles: list[str], sep: str, rng: random.Random, count: int) -> list[str]:
    all_items = [f"{p}{sep}{r}" for p in prefixes for r in roles]
    rng.shuffle(all_items)
    return all_items[:count]


# ---------------------------------------------------------------------------
# Archetype A1: incident_warroom (Dynamic Multi-Stage State Tracking, ~38k tok)
# ---------------------------------------------------------------------------
def _make_telemetry_chaff(rng: random.Random, services: list[str], region: str, target_chars: int) -> str:
    lines: list[str] = []
    cur = 0
    ts_min = rng.randint(10, 45)
    ts_sec = 0
    kinds = [
        "INFO  healthcheck.probe  svc={svc} region={reg} status=200 p50={p50}ms p99={p99}ms pool_free={pf}/64",
        "DEBUG gc.pause           svc={svc} gen=2 pause_ms={gc} heap_mb={heap} alloc_rate={ar}MB/s",
        "INFO  metrics.flush      svc={svc} shard={sh} batch_ok=true queue_depth={qd} inflight={inf}",
        "DEBUG tls.handshake      svc={svc} peer=10.{o1}.{o2}.{o3} cipher=TLS_AES_256_GCM resumed=true rtt={rtt}ms",
        "INFO  autoscale.eval     svc={svc} region={reg} cpu_pct={cpu} desired_replicas={rep} action=noop",
        "INFO  canary.heartbeat   svc={svc} build=rel-{bld} err_rate=0.00{er} latency_delta=+{ld}ms ok=true",
    ]
    while cur < target_chars:
        ts_sec += rng.randint(1, 7)
        if ts_sec >= 60:
            ts_min = (ts_min + 1) % 60
            ts_sec %= 60
        tpl = rng.choice(kinds)
        line = f"2026-11-18T14:{ts_min:02d}:{ts_sec:02d}.{rng.randint(100,999)}Z " + tpl.format(
            svc=rng.choice(services),
            reg=region,
            p50=rng.randint(2, 18),
            p99=rng.randint(19, 85),
            pf=rng.randint(18, 60),
            gc=rng.randint(1, 14),
            heap=rng.randint(512, 4096),
            ar=rng.randint(12, 140),
            sh=f"shard-{rng.randint(1, 48):02d}",
            qd=rng.randint(0, 12),
            inf=rng.randint(1, 30),
            o1=rng.randint(10, 240),
            o2=rng.randint(0, 255),
            o3=rng.randint(1, 254),
            rtt=rng.randint(1, 9),
            cpu=rng.randint(14, 58),
            rep=rng.randint(3, 16),
            bld=rng.randint(4100, 4999),
            er=rng.randint(0, 4),
            ld=rng.randint(0, 5),
        )
        lines.append(line)
        cur += len(line) + 1
    return "\n".join(lines)


def _generate_incident_warroom(
    split: str, idx: int, *, num_chunks: int = 16, target_chunk_chars: int = 13500
) -> StreamEpisodeSpec:
    rng = _rng_for(split, "incident_warroom", idx)
    svcs = _pool_pairs(
        _TRAIN_SVC_PREFIXES if split == "train" else _EVAL_SVC_PREFIXES,
        _TRAIN_SVC_ROLES if split == "train" else _EVAL_SVC_ROLES,
        "-",
        rng,
        count=56,
    )
    regions = list(_TRAIN_REGIONS if split == "train" else _EVAL_REGIONS)
    region = rng.choice(regions)
    chaff_budget = max(1200, int(target_chunk_chars * 0.46))

    flag_verbs = [
        "retry_burst", "pool_evict", "batch_coalesce", "keepalive_trim",
        "queue_spill", "hedge_cut", "lease_fast", "ack_batch",
    ]
    teams = ["core-edge", "data-plane", "storage-ops", "mesh-sre", "compute-rt", "traffic-eng"]
    inc_ids = rng.sample(range(1200, 9800), 40)

    manifest: list[dict[str, Any]] = []
    for svc in svcs:
        init_shard = f"shard-{rng.randint(1, 32):02d}"
        mig_shard = f"shard-{rng.randint(33, 64):02d}"
        manifest.append(
            {
                "service": svc,
                "owner_team": rng.choice(teams),
                "feature_flag": f"ff_{rng.choice(flag_verbs)}_{rng.randint(100, 999)}",
                "init_shard": init_shard,
                "migrated_shard": mig_shard,
                "release_sha": f"{rng.randint(0x100000, 0xFFFFFF):06x}",
                "phase1_breach_min": rng.randint(6, 38),
                "phase2_breach_min": rng.randint(4, 29),
                "phase3_breach_min": rng.randint(3, 21),
            }
        )

    alert_indices = list(range(40))
    rng.shuffle(alert_indices)
    target_idx = alert_indices[0]
    target = manifest[target_idx]
    phase2_batch = list(alert_indices[:24])
    rng.shuffle(phase2_batch)
    phase3_batch = list(alert_indices[:16])
    rng.shuffle(phase3_batch)

    ch_p2 = max(4, num_chunks // 3 + 1)      # Ch 6 when num_chunks=16
    ch_p3 = max(ch_p2 + 2, (2 * num_chunks) // 3 + 1)  # Ch 11 when num_chunks=16

    chunks: list[dict[str, Any]] = []
    for c in range(1, num_chunks + 1):
        if c == 1:
            title = f"Chunk {c}/{num_chunks}: 14:00Z Regional Release Manifest ({region})"
            rows = [
                f"  {i+1:02d}. svc={m['service']} | flag={m['feature_flag']} | shard={m['init_shard']} "
                f"| sha={m['release_sha']} | team={m['owner_team']}"
                for i, m in enumerate(manifest)
            ]
            body = (
                f"=== {title} ===\n"
                f"[ARGOCD-RELEASE-MANIFEST] cluster={region} rollout_window=14:00Z services_deployed={len(manifest)}\n"
                + "\n".join(rows)
            )
        elif c == 2:
            title = f"Chunk {c}/{num_chunks}: 14:15Z Automated Alert Digest (Phase-1 SLO Burn)"
            rows = [
                f"  - alert=INC-{inc_ids[pos]} | svc={manifest[i]['service']} "
                f"| phase1_sla_breach_min={manifest[i]['phase1_breach_min']} | symptom=p99_spike"
                for pos, i in enumerate(alert_indices)
            ]
            body = (
                f"=== {title} ===\n"
                f"[PAGERDUTY-DIGEST] 14:15Z automated triage snapshot across {len(alert_indices)} alerting services:\n"
                + "\n".join(rows)
            )
        elif c == ch_p2:
            title = f"Chunk {c}/{num_chunks}: 14:35Z Mid-Incident Shard Failover & Phase-2 Burn"
            pre = _make_telemetry_chaff(rng, svcs, region, chaff_budget // 5)
            upd = "\n".join(
                f"  - svc={manifest[i]['service']} | migrated_shard={manifest[i]['migrated_shard']} "
                f"(replaces {manifest[i]['init_shard']}) | phase2_sla_breach_min={manifest[i]['phase2_breach_min']} "
                f"| trace_verdict={'retry_storm_confirmed' if i % 3 != 0 else 'secondary_backpressure'}"
                for i in phase2_batch
            )
            post = _make_telemetry_chaff(rng, svcs, region, chaff_budget // 5)
            body = (
                f"=== {title} ===\n{pre}\n\n"
                f"[SHARD-FAILOVER-AND-PHASE2] 14:35Z sre-ops: Emergency shard migrations & Phase-2 SLO breach durations ({len(phase2_batch)} services):\n"
                f"{upd}\n\n{post}"
            )
        elif c == ch_p3:
            title = f"Chunk {c}/{num_chunks}: 14:52Z Final Rollback Verification & Phase-3 Tail Burn"
            pre = _make_telemetry_chaff(rng, svcs, region, chaff_budget // 5)
            upd = "\n".join(
                f"  - svc={manifest[i]['service']} | phase3_sla_breach_min={manifest[i]['phase3_breach_min']} "
                f"| rollback_status=verified_clean"
                for i in phase3_batch
            )
            post = _make_telemetry_chaff(rng, svcs, region, chaff_budget // 5)
            body = (
                f"=== {title} ===\n{pre}\n\n"
                f"[PHASE3-TAIL-BURN-LEDGER] 14:52Z sre-metrics: Final tail SLO burn recorded during rollback drain ({len(phase3_batch)} services):\n"
                f"{upd}\n\n{post}"
            )
        elif c == num_chunks:
            title = f"Chunk {c}/{num_chunks}: 15:10Z Post-Incident Review (PIR) Ticket"
            pre = _make_telemetry_chaff(rng, svcs, region, chaff_budget // 6)
            signal = (
                f"\n[PIR-TICKET] Incident Commander closed the bridge at 15:10Z after rollback of `{target['service']}` "
                f"restored global error budgets.\n"
                f"Complete the structured postmortem entry for `{target['service']}` by returning a JSON object inside "
                f"<answer>...</answer> with EXACTLY these 4 keys:\n"
                f'  - "root_cause_service": exact name of the rolled-back service\n'
                f'  - "offending_flag": exact feature flag deployed on `{target["service"]}` in the 14:00Z release manifest\n'
                f'  - "final_impacted_shard": exact active shard identifier for `{target["service"]}` after the mid-incident shard migration\n'
                f'  - "total_sla_breach_minutes": integer sum of phase1 + phase2 + phase3 SLA breach minutes for `{target["service"]}`\n'
            )
            body = f"=== {title} ===\n{pre}\n{signal}"
        else:
            ts_label = f"14:{12 + c * 3:02d}Z"
            title = f"Chunk {c}/{num_chunks}: {ts_label} Live Cluster Telemetry & War-Room Feed"
            chaff = _make_telemetry_chaff(rng, svcs, region, chaff_budget)
            chatter = (
                f"\n[WARROOM-SLACK] {ts_label} oncall-eng: Heartbeat probes and canary pools across "
                f"{rng.choice(svcs)}, {rng.choice(svcs)}, and {rng.choice(svcs)} look steady; continuing log collection.\n"
            )
            body = f"=== {title} ===\n{chaff}\n{chatter}"
        chunks.append({"index": c, "title": title, "body": body})

    approx_toks = int(sum(len(ch["body"]) for ch in chunks) / 2.7)
    expected = {
        "root_cause_service": target["service"],
        "offending_flag": target["feature_flag"],
        "final_impacted_shard": target["migrated_shard"],
        "total_sla_breach_minutes": (
            int(target["phase1_breach_min"])
            + int(target["phase2_breach_min"])
            + int(target["phase3_breach_min"])
        ),
    }
    prompt = (
        f"You are an on-call SRE agent processing a live {num_chunks}-chunk incident stream (`incident_warroom`). "
        f"Call `stream_next_chunk` to ingest each incoming feed window sequentially (forward-only, read-once). "
        f"Once the final Post-Incident Review ticket arrives, return the requested JSON object inside <answer>{{...}}</answer>."
    )
    return StreamEpisodeSpec(
        task_id=f"kvstream-{split}-warroom-{idx:04d}",
        family="incident_warroom",
        archetype="dynamic_state_tracking",
        split=split,
        seed=idx,
        prompt=prompt,
        chunks=chunks,
        expected=expected,
        approx_total_tokens=approx_toks,
    )


# ---------------------------------------------------------------------------
# Archetype A2: cloud_finops_audit (Dynamic Multi-Stage State Tracking, ~38k tok)
# ---------------------------------------------------------------------------
def _make_billing_chaff(rng: random.Random, workloads: list[str], region: str, target_chars: int) -> str:
    lines: list[str] = []
    cur = 0
    day = rng.randint(1, 22)
    skus = ["n2-standard-64", "c3-highcpu-44", "a3-highgpu-8g", "m3-ultramem-32", "pd-ssd-io2", "nat-egress-tier1"]
    while cur < target_chars:
        wk = rng.choice(workloads)
        sku = rng.choice(skus)
        hrs = rng.randint(12, 720)
        rate = rng.uniform(0.08, 4.85)
        cost = round(hrs * rate, 2)
        line = (
            f"2026-11-{day:02d} BILLING_EXPORT region={region} workload={wk} sku={sku} "
            f"usage_hrs={hrs} unit_usd={rate:.4f} metered_usd={cost:.2f} cud_covered=true status=reconciled"
        )
        lines.append(line)
        cur += len(line) + 1
        if rng.random() < 0.08:
            day = (day % 28) + 1
    return "\n".join(lines)


def _generate_cloud_finops(
    split: str, idx: int, *, num_chunks: int = 16, target_chunk_chars: int = 13500
) -> StreamEpisodeSpec:
    rng = _rng_for(split, "cloud_finops_audit", idx)
    workloads = _pool_pairs(
        _TRAIN_FINOPS_BU if split == "train" else _EVAL_FINOPS_BU,
        _TRAIN_FINOPS_WK if split == "train" else _EVAL_FINOPS_WK,
        "-",
        rng,
        count=48,
    )
    regions = list(_TRAIN_REGIONS if split == "train" else _EVAL_REGIONS)
    region = rng.choice(regions)
    chaff_budget = max(1200, int(target_chunk_chars * 0.48))

    acct_nums = rng.sample(range(100000, 999999), len(workloads))
    cc_nums = rng.sample(range(1000, 9999), len(workloads))
    memo_nums_init = rng.sample(range(2000, 5800), 32)
    memo_nums_rev = rng.sample(range(6000, 9800), 20)
    skus = ["CUD-COMPUTE-3Y", "CUD-GPU-1Y", "CUD-MEM-3Y", "CUD-STORAGE-1Y", "CUD-FLEX-1Y"]

    accounts: list[dict[str, Any]] = []
    for i, wk in enumerate(workloads):
        base_usd = rng.choice([8000, 10500, 12000, 14500, 16000, 18500, 21000, 24000])
        overage_usd = rng.choice([1200, 1800, 2400, 3100, 4500, 5200])
        init_credit = rng.choice([400, 600, 800, 1000, 1500])
        rev_credit = rng.choice([c for c in [500, 900, 1200, 1700, 2200, 2600] if c != init_credit])
        accounts.append(
            {
                "workload": wk,
                "account_id": f"ACCT-{acct_nums[i]}",
                "chargeback_code": f"CC-{cc_nums[i]}",
                "reserved_sku": rng.choice(skus),
                "baseline_usd": base_usd,
                "overage_usd": overage_usd,
                "init_credit_usd": init_credit,
                "rev_credit_usd": rev_credit,
                "net_billed_usd": base_usd + overage_usd - rev_credit,
            }
        )

    alloc_indices = list(range(32))
    rng.shuffle(alloc_indices)
    target_idx = alloc_indices[0]
    target = accounts[target_idx]
    for pos, i in enumerate(alloc_indices):
        accounts[i]["init_memo_id"] = f"CM-{memo_nums_init[pos]}"

    rev_batch = list(alloc_indices[:20])
    rng.shuffle(rev_batch)
    for pos, i in enumerate(rev_batch):
        accounts[i]["rev_memo_id"] = f"CM-{memo_nums_rev[pos]}"

    overage_batch = list(alloc_indices[:18])
    rng.shuffle(overage_batch)

    ch_rev = max(4, num_chunks // 2 - 1)       # Ch 7 when num_chunks=16
    ch_ovg = max(ch_rev + 2, num_chunks - 4)   # Ch 12 when num_chunks=16

    chunks: list[dict[str, Any]] = []
    for c in range(1, num_chunks + 1):
        if c == 1:
            title = f"Chunk {c}/{num_chunks}: Enterprise Cloud Account & Reservation Ledger"
            rows = [
                f"  {i+1:02d}. workload={a['workload']} | account_id={a['account_id']} "
                f"| chargeback={a['chargeback_code']} | sku={a['reserved_sku']} | committed_base_usd=${a['baseline_usd']:,}"
                for i, a in enumerate(accounts)
            ]
            body = (
                f"=== {title} ===\n"
                f"[FINOPS-RESERVATION-LEDGER] Monthly committed spend & cost-center mapping ({len(accounts)} workloads):\n"
                + "\n".join(rows)
            )
        elif c == 2:
            title = f"Chunk {c}/{num_chunks}: Initial Spot-Interruption SLA Credit Schedule"
            rows = [
                f"  - workload={accounts[i]['workload']} | credit_memo={accounts[i]['init_memo_id']} "
                f"| approved_credit_usd=${accounts[i]['init_credit_usd']:,} | billing_cycle=2026-11"
                for i in alloc_indices
            ]
            body = (
                f"=== {title} ===\n"
                f"[SLA-CREDIT-SCHEDULE] Initial November provider credits ({len(alloc_indices)} workloads; subject to mid-month revision):\n"
                + "\n".join(rows)
            )
        elif c == ch_rev:
            title = f"Chunk {c}/{num_chunks}: Mid-Month SLA Credit Revision & Clawback Batch"
            pre = _make_billing_chaff(rng, workloads, region, chaff_budget // 5)
            upd = "\n".join(
                f"  - workload={accounts[i]['workload']} | revised_credit_memo={accounts[i]['rev_memo_id']} "
                f"(supersedes {accounts[i]['init_memo_id']}) | revised_approved_credit_usd=${accounts[i]['rev_credit_usd']:,} "
                f"| reason=verified_outage_recalculation"
                for i in rev_batch
            )
            post = _make_billing_chaff(rng, workloads, region, chaff_budget // 5)
            body = (
                f"=== {title} ===\n{pre}\n\n"
                f"[CREDIT-REVISION-BATCH] Final audited SLA credit adjustments superseding initial Chunk-2 memos ({len(rev_batch)} workloads):\n"
                f"{upd}\n\n{post}"
            )
        elif c == ch_ovg:
            title = f"Chunk {c}/{num_chunks}: Unbudgeted Burst-Overage Settlement Batch"
            pre = _make_billing_chaff(rng, workloads, region, chaff_budget // 5)
            upd = "\n".join(
                f"  - workload={accounts[i]['workload']} | burst_overage_usd=+${accounts[i]['overage_usd']:,} "
                f"| cause={'autoscaler_spike' if i % 2 == 0 else 'region_failover_egress'}"
                for i in overage_batch
            )
            post = _make_billing_chaff(rng, workloads, region, chaff_budget // 5)
            body = (
                f"=== {title} ===\n{pre}\n\n"
                f"[BURST-OVERAGE-SETTLEMENT] Final metered burst overages posted for November close ({len(overage_batch)} workloads):\n"
                f"{upd}\n\n{post}"
            )
        elif c == num_chunks:
            title = f"Chunk {c}/{num_chunks}: CFO FinOps Variance Audit Ticket"
            pre = _make_billing_chaff(rng, workloads, region, chaff_budget // 6)
            signal = (
                f"\n[FINOPS-AUDIT-TICKET] Month-end variance sign-off requires the reconciled chargeback record for "
                f"workload `{target['workload']}`.\n"
                f"Using the reservation ledger, final revised SLA credit batch, and burst-overage settlement batch above, "
                f"return a JSON object inside <answer>...</answer> with EXACTLY these 4 keys:\n"
                f'  - "account_id": exact cloud account ID for `{target["workload"]}`\n'
                f'  - "chargeback_code": exact cost-center chargeback code for `{target["workload"]}`\n'
                f'  - "final_credit_memo_id": exact effective SLA credit memo ID for `{target["workload"]}` after mid-month revision\n'
                f'  - "net_billed_usd": integer net November bill (`committed_base_usd + burst_overage_usd - effective_approved_credit_usd`)\n'
            )
            body = f"=== {title} ===\n{pre}\n{signal}"
        else:
            title = f"Chunk {c}/{num_chunks}: Metered Cloud Usage Export Window #{c}"
            chaff = _make_billing_chaff(rng, workloads, region, chaff_budget)
            note = f"\n[EXPORT-SUMMARY] Window #{c} reconciled cleanly against committed CUD reservations; zero anomalies.\n"
            body = f"=== {title} ===\n{chaff}\n{note}"
        chunks.append({"index": c, "title": title, "body": body})

    approx_toks = int(sum(len(ch["body"]) for ch in chunks) / 2.75)
    expected = {
        "account_id": target["account_id"],
        "chargeback_code": target["chargeback_code"],
        "final_credit_memo_id": target["rev_memo_id"],
        "net_billed_usd": int(target["net_billed_usd"]),
    }
    prompt = (
        f"You are a Cloud FinOps agent reconciling a {num_chunks}-chunk monthly billing and usage export stream "
        f"(`cloud_finops_audit`). Call `stream_next_chunk` to ingest each export window sequentially (read-once). "
        f"Once the CFO variance audit ticket arrives, return your JSON reconciliation inside <answer>{{...}}</answer>."
    )
    return StreamEpisodeSpec(
        task_id=f"kvstream-{split}-finops-{idx:04d}",
        family="cloud_finops_audit",
        archetype="dynamic_state_tracking",
        split=split,
        seed=idx,
        prompt=prompt,
        chunks=chunks,
        expected=expected,
        approx_total_tokens=approx_toks,
    )


# ---------------------------------------------------------------------------
# Archetype B1: policy_amendment_stream (Chained Amendments + Interference, ~38k tok)
# ---------------------------------------------------------------------------
def _generate_policy_amendment_stream(
    split: str, idx: int, *, num_chunks: int = 16, target_chunk_chars: int = 13500
) -> StreamEpisodeSpec:
    """Chained multi-clause FY2026 commercial amendment & rescission stream (~37k-39k tok).

    Chunks 1-2: Binding Master Commercial Schedule.
    Chunks 3-15: 13 dense redline digests (~230 competing DRAFT/SUPERSEDED/REJECTED/
      REVERTED/SIMULATION/PENDING memos targeting the exact same region & tier) plus
      THREE binding governance events:
        - ADD-A (Ch 4/5): RATIFIED_ADDENDUM amending credit_cap_usd -> cap_1
        - ADD-B (Ch 8/9): RATIFIED_ADDENDUM amending exemption_usd -> ex_new
        - ADD-C (Ch 12/13): RATIFIED_RESCISSION_AND_REPLACEMENT superseding ADD-A and
                            setting final credit_cap_usd -> cap_2
      Plus late-stream counter-offer decoys right before Chunk 16!
    """
    rng = _rng_for(split, "policy_amendment_stream", idx)
    regions = list(_TRAIN_REGIONS if split == "train" else _EVAL_REGIONS)
    accounts = list(_TRAIN_ACCOUNTS if split == "train" else _EVAL_ACCOUNTS)
    rng.shuffle(regions)
    rng.shuffle(accounts)

    active_regions = regions[:6]
    schedules: list[dict[str, Any]] = []
    for reg in active_regions:
        for tier in _TIERS:
            base_rate_pct = rng.choice([8, 10, 12, 14, 15, 16, 18, 20, 22, 24])
            exemption_usd = rng.choice([10000, 15000, 20000, 25000, 30000, 40000])
            credit_cap_usd = rng.choice([6000, 8000, 10000, 12000, 15000, 18000])
            surcharge_pct = rng.choice([2, 3, 4, 5])
            schedules.append(
                {
                    "region": reg,
                    "tier": tier,
                    "base_rate_pct": base_rate_pct,
                    "exemption_usd": exemption_usd,
                    "credit_cap_usd": credit_cap_usd,
                    "surcharge_pct": surcharge_pct,
                }
            )

    target = rng.choice(schedules)
    other_same_reg = [s for s in schedules if s["region"] == target["region"] and s["tier"] != target["tier"]]
    other_same_tier = [s for s in schedules if s["tier"] == target["tier"] and s["region"] != target["region"]]

    # Chained binding events:
    alt_caps = [c for c in [7500, 9500, 11500, 13500, 16500, 19500, 22500] if c != target["credit_cap_usd"]]
    rng.shuffle(alt_caps)
    cap_1, cap_2 = alt_caps[0], alt_caps[1]
    alt_ex = [e for e in [12000, 18000, 22000, 28000, 35000, 45000] if e != target["exemption_usd"]]
    ex_new = rng.choice(alt_ex)

    add_a_id = f"ADD-2026-{rng.randint(210, 399)}"
    add_b_id = f"ADD-2026-{rng.randint(410, 649)}"
    add_c_id = f"ADD-2026-{rng.randint(660, 949)}"

    ch_a = rng.choice([4, 5])
    ch_b = rng.choice([8, 9])
    ch_c = rng.choice([12, 13]) if num_chunks >= 15 else max(ch_b + 1, num_chunks - 2)

    counterparty = accounts[0]
    gross_usd = rng.choice([220000, 260000, 300000, 340000, 380000, 420000])
    credit_claimed_usd = max(target["credit_cap_usd"], cap_1, cap_2) + rng.choice([2000, 4000, 6000])
    taxable_usd = gross_usd - ex_new
    base_fee_usd = (taxable_usd * target["base_rate_pct"]) // 100
    surcharge_usd = (max(0, taxable_usd - 100000) * target["surcharge_pct"]) // 100
    applied_credit_usd = min(credit_claimed_usd, cap_2)
    net_payable_usd = base_fee_usd + surcharge_usd - applied_credit_usd

    decoy_statuses = [
        "DRAFT_PROPOSAL (unratified)",
        "SUPERSEDED_Q3_ARCHIVE (expired 2026-09-30)",
        "REJECTED_LEGAL_REVIEW (do not apply)",
        "REVERTED_COMMITTEE_ROLLBACK (withdrawn)",
        "SIMULATION_SCENARIO (non-binding forecast)",
        "PENDING_BOARD_VOTE (not yet effective)",
    ]
    authors = [
        "regional-sales-desk", "emea-deal-ops", "pricing-committee-draft",
        "revenue-planning", "commercial-counsel", "treasury-sandbox",
    ]

    def _conflicting_vals(sc: dict[str, Any]) -> tuple[int, int, int, int]:
        r = rng.choice([x for x in [6, 9, 11, 13, 17, 19, 21, 25, 28] if x != sc["base_rate_pct"]])
        ex = rng.choice([x for x in [5000, 14000, 16000, 24000, 32000, 50000] if x != sc["exemption_usd"] and x != ex_new])
        cap = rng.choice([x for x in [4000, 5500, 9000, 14000, 21000, 26000] if x not in (sc["credit_cap_usd"], cap_1, cap_2)])
        sur = rng.choice([x for x in [1, 2, 3, 4, 5, 6, 7] if x != sc["surcharge_pct"]])
        return r, ex, cap, sur

    def _make_memo_block(memo_num: int, sc: dict[str, Any], status_str: str, note: str) -> str:
        r, ex, cap, sur = _conflicting_vals(sc)
        return (
            f"  [MEMO-2026-{memo_num:03d}] status={status_str} | author={rng.choice(authors)}\n"
            f"    scope: region={sc['region']} | tier={sc['tier']} | effective_date=pending\n"
            f"    proposed_terms: base_rate_pct={r}% | exemption_usd=${ex:,} | credit_cap_usd=${cap:,} | surcharge_pct={sur}% (above $100,000 taxable)\n"
            f"    rationale: {note}\n"
        )

    memo_seq = rng.randint(100, 200)
    chunks: list[dict[str, Any]] = []
    for c in range(1, num_chunks + 1):
        if c == 1:
            title = f"Chunk {c}/{num_chunks}: FY2026 Binding Master Commercial Schedule (Part 1/2)"
            rows = [
                f"  - region={s['region']} | tier={s['tier']} | status=BINDING_MASTER_CHARTER "
                f"| base_rate_pct={s['base_rate_pct']}% | exemption_usd=${s['exemption_usd']:,} "
                f"| credit_cap_usd=${s['credit_cap_usd']:,} | surcharge_pct={s['surcharge_pct']}%"
                for s in schedules[:15]
            ]
            body = (
                f"=== {title} ===\n"
                f"[MASTER-COMMERCIAL-CHARTER] Board-ratified FY2026 fee & credit schedule (binding unless modified by a `RATIFIED_ADDENDUM` or `RATIFIED_RESCISSION_AND_REPLACEMENT`).\n"
                f"Formula: taxable = gross_volume_usd - effective_exemption_usd; base_fee = taxable * base_rate_pct / 100; "
                f"surcharge = max(0, taxable - 100000) * surcharge_pct / 100; applied_credit = min(credit_claimed_usd, effective_credit_cap_usd); "
                f"net_payable = base_fee + surcharge - applied_credit.\n"
                + "\n".join(rows)
            )
        elif c == 2:
            title = f"Chunk {c}/{num_chunks}: FY2026 Binding Master Commercial Schedule (Part 2/2) & Governance Rules"
            rows = [
                f"  - region={s['region']} | tier={s['tier']} | status=BINDING_MASTER_CHARTER "
                f"| base_rate_pct={s['base_rate_pct']}% | exemption_usd=${s['exemption_usd']:,} "
                f"| credit_cap_usd=${s['credit_cap_usd']:,} | surcharge_pct={s['surcharge_pct']}%"
                for s in schedules[15:]
            ]
            gov = (
                "\n[GOVERNANCE-PRECEDENCE]\n"
                "  1. Only clauses marked `BINDING_MASTER_CHARTER`, `RATIFIED_ADDENDUM`, or `RATIFIED_RESCISSION_AND_REPLACEMENT` have legal effect.\n"
                "  2. Later ratified clauses supersede earlier ones ONLY for the specific parameter(s) they explicitly amend; untouched parameters remain governed by prior binding state.\n"
                "  3. Ignore all `DRAFT_PROPOSAL`, `SUPERSEDED_Q3_ARCHIVE`, `REJECTED_LEGAL_REVIEW`, `REVERTED_COMMITTEE_ROLLBACK`, `SIMULATION_SCENARIO`, and `PENDING_BOARD_VOTE` memos.\n"
            )
            body = f"=== {title} ===\n" + "\n".join(rows) + gov
        elif c == num_chunks:
            title = f"Chunk {c}/{num_chunks}: Commercial Billing Audit Ticket"
            last_decoys = []
            for _ in range(3):
                memo_seq += 1
                last_decoys.append(
                    _make_memo_block(
                        memo_seq,
                        target,
                        "PENDING_BOARD_VOTE (awaiting Q1 board ratification; NOT effective for FY2026)",
                        f"Late-breaking renewal counter-offer drafted for {counterparty} in {target['region']} ({target['tier']}); board has not signed.",
                    )
                )
            signal = (
                f"\n[BILLING-AUDIT-TICKET] Reconcile the FY2026 binding invoice for counterparty `{counterparty}`:\n"
                f"  - region: `{target['region']}`\n"
                f"  - tier: `{target['tier']}`\n"
                f"  - gross_volume_usd: `${gross_usd:,}`\n"
                f"  - credit_claimed_usd: `${credit_claimed_usd:,}`\n\n"
                f"Apply ONLY the `BINDING_MASTER_CHARTER` and all effective ratified addenda/rescissions in chronological order.\n"
                f"Return a JSON object inside <answer>...</answer> with EXACTLY these 4 keys:\n"
                f'  - "final_credit_addendum_id": exact ID of the currently effective binding addendum governing `credit_cap_usd` for `{target["region"]}` / `{target["tier"]}`\n'
                f'  - "effective_exemption_usd": integer effective `exemption_usd` applied to `{target["region"]}` / `{target["tier"]}`\n'
                f'  - "base_fee_usd": integer base fee (`taxable * base_rate_pct / 100`)\n'
                f'  - "net_payable_usd": integer net payable (`base_fee_usd + surcharge_usd - applied_credit_usd`)\n'
            )
            body = f"=== {title} ===\n" + "\n".join(last_decoys) + f"\n{signal}"
        else:
            title = f"Chunk {c}/{num_chunks}: Regional Commercial Policy & Redline Digest #{c-2}"
            blocks: list[str] = []
            num_entries = 18
            insert_pos = rng.randint(4, num_entries - 5) if c in (ch_a, ch_b, ch_c) else -1
            for j in range(num_entries):
                memo_seq += 1
                if j == insert_pos and c == ch_a:
                    blocks.append(
                        f"  [{add_a_id}] status=RATIFIED_ADDENDUM (board-signed, effective FY2026) | author=office-of-cfo\n"
                        f"    scope: region={target['region']} | tier={target['tier']}\n"
                        f"    amended_terms: credit_cap_usd=${cap_1:,} (replaces charter credit_cap_usd; all other terms unchanged)\n"
                        f"    rationale: First mid-year credit cap adjustment ratified in FY2026 Board Minute #{rng.randint(20, 49)}.\n"
                    )
                elif j == insert_pos and c == ch_b:
                    blocks.append(
                        f"  [{add_b_id}] status=RATIFIED_ADDENDUM (board-signed, effective FY2026) | author=office-of-cfo\n"
                        f"    scope: region={target['region']} | tier={target['tier']}\n"
                        f"    amended_terms: exemption_usd=${ex_new:,} (replaces charter exemption_usd; base_rate_pct, surcharge_pct, and credit_cap_usd unchanged)\n"
                        f"    rationale: Approved regional volume exemption floor update in FY2026 Board Minute #{rng.randint(50, 74)}.\n"
                    )
                elif j == insert_pos and c == ch_c:
                    blocks.append(
                        f"  [{add_c_id}] status=RATIFIED_RESCISSION_AND_REPLACEMENT (board-signed, effective immediately) | author=office-of-cfo\n"
                        f"    scope: region={target['region']} | tier={target['tier']}\n"
                        f"    amended_terms: rescinds {add_a_id} and sets credit_cap_usd=${cap_2:,} (all other ratified & charter parameters remain in force)\n"
                        f"    rationale: Year-end treasury alignment superseding {add_a_id} per Board Minute #{rng.randint(75, 98)}.\n"
                    )
                else:
                    if j in (0, 5, 11, num_entries - 1):
                        sc = target
                        note = f"Discussed during {target['region']} {target['tier']} commercial desk review; superseded by formal governance track."
                    elif j in (1, 7) and other_same_reg:
                        sc = rng.choice(other_same_reg)
                        note = f"Regional harmonization redline for adjacent tier {sc['tier']} in {sc['region']}."
                    elif j in (2, 8) and other_same_tier:
                        sc = rng.choice(other_same_tier)
                        note = f"Cross-region benchmark proposal for {sc['tier']} enterprise accounts."
                    else:
                        sc = rng.choice(schedules)
                        note = f"Routine redline modeling for {sc['region']} ({sc['tier']}) commercial renewals."
                    blocks.append(_make_memo_block(memo_seq, sc, rng.choice(decoy_statuses), note))
            body = (
                f"=== {title} ===\n"
                f"[COMMERCIAL-POLICY-FEED] Digest #{c-2} — incoming contract redlines, committee drafts, and governance notices:\n"
                + "\n".join(blocks)
            )
        chunks.append({"index": c, "title": title, "body": body})

    approx_toks = int(sum(len(ch["body"]) for ch in chunks) / 3.2)
    expected = {
        "final_credit_addendum_id": add_c_id,
        "effective_exemption_usd": int(ex_new),
        "base_fee_usd": int(base_fee_usd),
        "net_payable_usd": int(net_payable_usd),
    }
    prompt = (
        f"You are a commercial billing & compliance agent reviewing a {num_chunks}-chunk FY2026 policy and amendment feed "
        f"(`policy_amendment_stream`). Call `stream_next_chunk` to ingest each chunk sequentially (forward-only, read-once). "
        f"Once the commercial billing audit ticket arrives, return the exact reconciled JSON inside <answer>{{...}}</answer>."
    )
    return StreamEpisodeSpec(
        task_id=f"kvstream-{split}-amend-{idx:04d}",
        family="policy_amendment_stream",
        archetype="amendment_steer",
        split=split,
        seed=idx,
        prompt=prompt,
        chunks=chunks,
        expected=expected,
        approx_total_tokens=approx_toks,
    )


# ---------------------------------------------------------------------------
# Archetype B2: config_rollout_drift (3-Stage Rollout + Canary Trap, ~37k tok)
# ---------------------------------------------------------------------------
def _generate_config_rollout_drift(
    split: str, idx: int, *, num_chunks: int = 16, target_chunk_chars: int = 13500
) -> StreamEpisodeSpec:
    """16-chunk production Kubernetes / rate-limiter rollout stream (~37k tok)."""
    rng = _rng_for(split, "config_rollout_drift", idx)
    svcs = _pool_pairs(
        _TRAIN_SVC_PREFIXES if split == "train" else _EVAL_SVC_PREFIXES,
        _TRAIN_SVC_ROLES if split == "train" else _EVAL_SVC_ROLES,
        "-",
        rng,
        count=56,
    )
    region = rng.choice(_TRAIN_REGIONS if split == "train" else _EVAL_REGIONS)

    baseline: list[dict[str, Any]] = []
    for svc in svcs:
        baseline.append(
            {
                "service": svc,
                "rate_limit_rps": rng.choice([400, 600, 800, 1000, 1200, 1500, 2000, 2500]),
                "timeout_ms": rng.choice([150, 250, 350, 500, 750, 1000, 1500]),
                "cb_error_pct": rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 18]),
                "max_retries": rng.choice([1, 2, 3]),
                "owner": rng.choice(["edge-platform", "core-infra", "checkout-sre", "data-eng", "mesh-ops"]),
            }
        )

    target = baseline[0]
    ch_pr1 = rng.choice([3, 4])
    ch_pr2 = rng.choice([6, 7])
    ch_pr3 = rng.choice([10, 11]) if num_chunks >= 14 else max(ch_pr2 + 1, num_chunks - 4)
    ch_trap = max(ch_pr3 + 1, num_chunks - 3)  # Ch 13 when num_chunks=16

    rps_choices = [x for x in [900, 1100, 1400, 1800, 2200, 2800, 3200] if x != target["rate_limit_rps"]]
    rng.shuffle(rps_choices)
    rps_1, rps_2 = rps_choices[0], rps_choices[1]
    to_1 = rng.choice([x for x in [200, 300, 450, 600, 850, 1200, 1800] if x != target["timeout_ms"]])
    trap_rps = rps_2 + rng.choice([450, 700, 950])
    trap_cb = rng.choice([x for x in [2, 4, 6, 9, 12, 15] if x != target["cb_error_pct"]])

    pr1_id = f"PR-{rng.randint(3100, 4499)}"
    pr2_id = f"PR-{rng.randint(4500, 5999)}"
    pr3_id = f"PR-{rng.randint(6000, 7499)}"
    pr_trap_id = f"PR-{rng.randint(7500, 7999)}"

    observed_rps = rps_2 - rng.choice([120, 180, 250, 340, 420, 510])
    headroom_rps = rps_2 - observed_rps

    decoy_states = [
        "ROLLED_BACK_POST_CANARY (reverted due to 5xx spike; NOT live)",
        "STAGING_ONLY (cluster=staging-preview; NOT deployed to prod)",
        "DRAFT_PR_UNMERGED (awaiting SRE review; NOT live)",
        "CLOSED_ABANDONED (superseded; NOT live)",
    ]

    def _helm_noise(n_lines: int) -> str:
        out = []
        for _ in range(n_lines):
            s = rng.choice(svcs[1:])
            out.append(
                f"  helm.sync  cluster={region} release={s} rev={rng.randint(12,98)} "
                f"diff_keys=0 replicas={rng.randint(4,24)}/{rng.randint(4,24)} status=unchanged"
            )
        return "\n".join(out)

    pr_cursor = rng.randint(8000, 9100)
    chunks: list[dict[str, Any]] = []
    for c in range(1, num_chunks + 1):
        if c == 1:
            title = f"Chunk {c}/{num_chunks}: Production Baseline `service-limits.yaml` ({region})"
            rows = [
                f"  {i+1:02d}. svc={b['service']} | rate_limit_rps={b['rate_limit_rps']} "
                f"| timeout_ms={b['timeout_ms']} | cb_error_pct={b['cb_error_pct']}% "
                f"| max_retries={b['max_retries']} | owner={b['owner']}"
                for i, b in enumerate(baseline)
            ]
            body = (
                f"=== {title} ===\n"
                f"[PROD-CONFIG-BASELINE] Active production config snapshot at 00:00Z across {len(baseline)} services.\n"
                f"Rule: Only `MERGED_AND_DEPLOYED (prod)` PRs mutate live production config; partial diffs preserve untouched keys from earlier live state. "
                f"Ignore `ROLLED_BACK_POST_CANARY`, `MERGED_THEN_ROLLED_BACK_POST_CANARY`, `STAGING_ONLY`, `DRAFT_PR_UNMERGED`, and `CLOSED_ABANDONED`.\n"
                + "\n".join(rows)
            )
        elif c == num_chunks - 1:
            title = f"Chunk {c}/{num_chunks}: Live Production Ingress Telemetry Window ({region})"
            rows = []
            sample_svcs = [target["service"]] + rng.sample(svcs[1:], 23)
            rng.shuffle(sample_svcs)
            for s in sample_svcs:
                rps_val = observed_rps if s == target["service"] else rng.randint(250, 2100)
                rows.append(
                    f"  - svc={s} | env=prod | observed_peak_rps={rps_val} "
                    f"| p99_ms={rng.randint(40, 290)} | err_pct=0.{rng.randint(1, 9)}"
                )
            pr_cursor += 1
            decoy_late_cb = rng.choice([x for x in [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 18] if x != target["cb_error_pct"]])
            decoy_late_to = rng.choice([x for x in [120, 275, 420, 680, 950, 1450, 2200] if x != to_1])
            decoy_late = (
                f"\n  [PR-{pr_cursor}] svc={target['service']} | state=STAGING_ONLY (cluster=staging-preview; NOT deployed to prod)\n"
                f"    diff: rate_limit_rps={rps_2 + 650}, timeout_ms={decoy_late_to}, cb_error_pct={decoy_late_cb}%\n"
            )
            body = (
                f"=== {title} ===\n"
                f"[INGRESS-TELEMETRY] 5-minute peak traffic measurements across 24 active services:\n"
                + "\n".join(rows)
                + decoy_late
                + "\n"
                + _helm_noise(28)
            )
        elif c == num_chunks:
            title = f"Chunk {c}/{num_chunks}: SRE Capacity Sign-Off Ticket"
            signal = (
                f"[CAPACITY-TICKET] Audit the effective live production configuration for `{target['service']}` in `{region}`.\n"
                f"Reconcile the Chunk-1 baseline manifest, all active `MERGED_AND_DEPLOYED (prod)` config PRs (ignoring rolled-back, reverted, staging, draft, or abandoned PRs), "
                f"and the live production ingress telemetry.\n"
                f"Return a JSON object inside <answer>...</answer> with EXACTLY these 4 keys:\n"
                f'  - "last_live_deployed_pr": exact PR ID of the most recent active (non-reverted) `MERGED_AND_DEPLOYED (prod)` change for `{target["service"]}`\n'
                f'  - "effective_timeout_ms": integer live production `timeout_ms` for `{target["service"]}`\n'
                f'  - "effective_cb_error_pct": integer live production `cb_error_pct` (number without %) for `{target["service"]}`\n'
                f'  - "headroom_rps": integer remaining capacity (`effective_rate_limit_rps - observed_peak_rps`)\n'
            )
            body = f"=== {title} ===\n{_helm_noise(12)}\n\n{signal}"
        else:
            title = f"Chunk {c}/{num_chunks}: CI/CD Config Rollout Stream Window #{c-1}"
            entries: list[str] = []
            insert_real = rng.randint(3, 6) if c in (ch_pr1, ch_pr2, ch_pr3, ch_trap) else -1
            for j in range(9):
                pr_cursor += 1
                if j == insert_real and c == ch_pr1:
                    entries.append(
                        f"  [{pr1_id}] svc={target['service']} | state=MERGED_AND_DEPLOYED (prod, cluster={region})\n"
                        f"    diff: rate_limit_rps={rps_1} (all other keys unchanged)\n"
                        f"    canary: 0.00% 5xx over 30m; promoted to 100% prod traffic.\n"
                    )
                elif j == insert_real and c == ch_pr2:
                    entries.append(
                        f"  [{pr2_id}] svc={target['service']} | state=MERGED_AND_DEPLOYED (prod, cluster={region})\n"
                        f"    diff: timeout_ms={to_1} (all other keys unchanged)\n"
                        f"    canary: p99 improved -18ms; promoted to 100% prod traffic.\n"
                    )
                elif j == insert_real and c == ch_pr3:
                    entries.append(
                        f"  [{pr3_id}] svc={target['service']} | state=MERGED_AND_DEPLOYED (prod, cluster={region})\n"
                        f"    diff: rate_limit_rps={rps_2} (supersedes {pr1_id}; all other keys unchanged)\n"
                        f"    canary: 0.00% 5xx over 45m; promoted to 100% prod traffic.\n"
                    )
                elif j == insert_real and c == ch_trap:
                    entries.append(
                        f"  [{pr_trap_id}] svc={target['service']} | state=MERGED_THEN_ROLLED_BACK_POST_CANARY (reverted after 12m; NOT live)\n"
                        f"    diff: rate_limit_rps={trap_rps}, cb_error_pct={trap_cb}%\n"
                        f"    canary: 5xx breached 2.1% at 10% traffic; auto-reverted back to prior live state ({pr3_id}).\n"
                    )
                elif j in (1, 7):
                    fake_rps = rng.choice([x for x in [500, 750, 1250, 1650, 2450, 3500, 4200] if x not in (rps_1, rps_2, target["rate_limit_rps"])])
                    fake_to = rng.choice([x for x in [120, 275, 420, 680, 950, 1450, 2200] if x not in (to_1, target["timeout_ms"])])
                    fake_cb = rng.choice([x for x in [2, 4, 6, 9, 12, 15] if x != target["cb_error_pct"]])
                    entries.append(
                        f"  [PR-{pr_cursor}] svc={target['service']} | state={rng.choice(decoy_states)}\n"
                        f"    diff: rate_limit_rps={fake_rps}, timeout_ms={fake_to}, cb_error_pct={fake_cb}%\n"
                        f"    notes: Automated rollout controller logged state transition for {target['service']}.\n"
                    )
                else:
                    peer = rng.choice(svcs[1:])
                    st = "MERGED_AND_DEPLOYED (prod)" if j % 3 == 0 else rng.choice(decoy_states)
                    entries.append(
                        f"  [PR-{pr_cursor}] svc={peer} | state={st}\n"
                        f"    diff: rate_limit_rps={rng.choice([500,900,1300,1900,2600])}, timeout_ms={rng.choice([200,400,650,900,1200])}\n"
                        f"    notes: Routine service-limits adjustment for {peer}.\n"
                    )
            body = (
                f"=== {title} ===\n"
                f"[CICD-ROLLOUT-STREAM] Config PR events for window #{c-1}:\n"
                + "\n".join(entries)
                + "\n"
                + _helm_noise(42)
            )
        chunks.append({"index": c, "title": title, "body": body})

    approx_toks = int(sum(len(ch["body"]) for ch in chunks) / 2.8)
    expected = {
        "last_live_deployed_pr": pr3_id,
        "effective_timeout_ms": int(to_1),
        "effective_cb_error_pct": int(target["cb_error_pct"]),
        "headroom_rps": int(headroom_rps),
    }
    prompt = (
        f"You are an SRE platform agent monitoring a {num_chunks}-chunk CI/CD configuration rollout stream "
        f"(`config_rollout_drift`). Call `stream_next_chunk` to ingest each window sequentially (forward-only, read-once). "
        f"Once the capacity sign-off ticket arrives, return the exact JSON reconciliation inside <answer>{{...}}</answer>."
    )
    return StreamEpisodeSpec(
        task_id=f"kvstream-{split}-cfgdrift-{idx:04d}",
        family="config_rollout_drift",
        archetype="amendment_steer",
        split=split,
        seed=idx,
        prompt=prompt,
        chunks=chunks,
        expected=expected,
        approx_total_tokens=approx_toks,
    )


# ---------------------------------------------------------------------------
# Archetype C1: multitenant_incident_feed (Semantic Non-Keyword Probe, ~36k tok)
# ---------------------------------------------------------------------------
def _generate_multitenant_incident_feed(
    split: str, idx: int, *, num_chunks: int = 16, target_chunk_chars: int = 13500
) -> StreamEpisodeSpec:
    """Semantic non-keyword triage stream (~35k-37k tok across 16 chunks).

    Chunks 1-7 (~9.2k tok total) are 7 identically formatted deployment ledger batches.
    Chunk 8 delivers a mid-stream P1 symptom alert with ZERO literal keyword overlap to
    the root-cause change card in Chunks 1-7 (defeating `kv.find` and rewarding GPU
    `kv.probe_attention`!). Chunks 9-15 (~25k tok) deliver 7 heavy post-escalation
    deployment & mitigation batches, one containing the cascading downstream impact card
    referencing the root change's `service` / `change_id`.
    """
    rng = _rng_for(split, "multitenant_incident_feed", idx)
    svcs = _pool_pairs(
        _TRAIN_SVC_PREFIXES if split == "train" else _EVAL_SVC_PREFIXES,
        _TRAIN_SVC_ROLES if split == "train" else _EVAL_SVC_ROLES,
        "-",
        rng,
        count=96,
    )
    deps = list(_TRAIN_DEPS if split == "train" else _EVAL_DEPS)
    regions = list(_TRAIN_REGIONS if split == "train" else _EVAL_REGIONS)
    rng.shuffle(deps)
    rng.shuffle(regions)

    mechs = list(_TRAIN_INCIDENT_MECHANISMS if split == "train" else _EVAL_INCIDENT_MECHANISMS)
    target_mech = mechs[idx % len(mechs)]

    ch_alert = num_chunks // 2  # Ch 8 when num_chunks=16
    root_chunk = rng.randint(1, ch_alert - 1)
    follow_chunk = rng.randint(ch_alert + 1, num_chunks - 1)

    target_cluster = regions[0]
    root_chg_id = f"CHG-{rng.randint(31000, 69999)}"
    follow_chg_id = f"CHG-{rng.randint(70000, 98999)}"
    primary_accts = rng.randint(14, 48)
    secondary_accts = rng.randint(6, 29)
    root_svc = svcs[0]
    follow_svc = svcs[1]
    target_dep = deps[0]

    peer_deps = deps[1:]
    peer_clusters = regions[1:]
    chg_cursor = rng.randint(10000, 29000)

    def _make_change_card(
        chg_id: str, svc: str, cluster: str, dep: str, v_from: str, v_to: str, accts: int, summary: str
    ) -> str:
        return (
            f"  [{chg_id}] svc={svc} | cluster={cluster} | component={dep} ({v_from} -> {v_to}) "
            f"| connected_accounts={accts} | owner={rng.choice(['core-sre','edge-eng','platform-ops','data-mesh'])}\n"
            f"    change_summary: {summary}\n"
            f"    verification: canary_soak=20m | mem_rss_delta=+{rng.randint(4,64)}MB | status=deployed\n"
        )

    chunks: list[dict[str, Any]] = []
    svc_pos = 2
    for c in range(1, num_chunks + 1):
        if c == ch_alert:
            title = f"Chunk {c}/{num_chunks}: Mid-Stream P1 Customer Escalation Report"
            body = (
                f"=== {title} ===\n"
                f"[P1-ESCALATION-ALERT] Production incident bridge opened for an acute customer-facing regression.\n"
                f"  - observable_symptom: {target_mech['symptom']}\n"
                f"  - triage_directive: Correlate this observable failure mechanism against the earlier deployment ledger batches "
                f"(Chunks 1-{ch_alert-1}) to identify the single architectural change that caused it, and continue monitoring "
                f"upcoming deployment/mitigation batches (Chunks {ch_alert+1}-{num_chunks-1}) for any cascading downstream service "
                f"mitigation linked to that root deployment before the final PIR ticket arrives.\n"
            )
        elif c == num_chunks:
            title = f"Chunk {c}/{num_chunks}: Post-Incident Resolution Ticket"
            body = (
                f"=== {title} ===\n"
                f"[PIR-RESOLUTION-TICKET] Compile the final causal chain for the P1 incident (`{target_mech['symptom']}`).\n"
                f"Return a JSON object inside <answer>...</answer> with EXACTLY these 4 keys:\n"
                f'  - "root_change_id": exact CHG ID from Chunks 1-{ch_alert-1} whose change caused the P1 failure\n'
                f'  - "root_cluster": exact cluster identifier where the root change was deployed\n'
                f'  - "downstream_change_id": exact CHG ID from Chunks {ch_alert+1}-{num_chunks-1} recording the downstream mitigation linked to the root change\n'
                f'  - "total_impacted_accounts": integer sum of `connected_accounts` across the root change and downstream mitigation change\n'
            )
        else:
            batch_no = c if c < ch_alert else c - 1
            n_cards = 10 if c < ch_alert else 26
            title = f"Chunk {c}/{num_chunks}: Production Change & Deployment Ledger — Batch #{batch_no}"
            cards: list[str] = []
            insert_pos = rng.randint(2, n_cards - 3) if c in (root_chunk, follow_chunk) else -1
            for j in range(n_cards):
                if j == insert_pos and c == root_chunk:
                    v1 = f"{rng.randint(2,5)}.{rng.randint(1,8)}.{rng.randint(0,9)}"
                    v2 = f"{rng.randint(2,5)}.{rng.randint(9,14)}.{rng.randint(0,9)}"
                    cards.append(
                        _make_change_card(
                            root_chg_id,
                            root_svc,
                            target_cluster,
                            target_dep,
                            v1,
                            v2,
                            primary_accts,
                            target_mech["change"],
                        )
                    )
                elif j == insert_pos and c == follow_chunk:
                    v1 = f"{rng.randint(2,5)}.{rng.randint(9,14)}.{rng.randint(0,9)}"
                    v2 = f"{rng.randint(2,5)}.{rng.randint(1,8)}.{rng.randint(0,9)}"
                    cards.append(
                        _make_change_card(
                            follow_chg_id,
                            follow_svc,
                            target_cluster,
                            target_dep,
                            v1,
                            v2,
                            secondary_accts,
                            f"Downstream consumer {follow_svc} hit cascading outage triggered by {root_chg_id} ({root_svc}); applied emergency rollback.",
                        )
                    )
                else:
                    chg_cursor += rng.randint(1, 9)
                    s_name = svcs[svc_pos % len(svcs)]
                    svc_pos += 1
                    p_dep = rng.choice(peer_deps)
                    p_reg = rng.choice(peer_clusters)
                    v1 = f"{rng.randint(1,6)}.{rng.randint(0,9)}.{rng.randint(0,9)}"
                    v2 = f"{rng.randint(1,6)}.{rng.randint(0,9)}.{rng.randint(0,9)}"
                    cards.append(
                        _make_change_card(
                            f"CHG-{chg_cursor}",
                            s_name,
                            p_reg,
                            p_dep,
                            v1,
                            v2,
                            rng.randint(5, 65),
                            rng.choice(_BENIGN_CHANGE_TEMPLATES),
                        )
                    )
            body = (
                f"=== {title} ===\n"
                f"[CHANGE-LEDGER-BATCH] Production deployment ledger batch #{batch_no} ({n_cards} completed service changes):\n"
                + "\n".join(cards)
            )
        chunks.append({"index": c, "title": title, "body": body})

    approx_toks = int(sum(len(ch["body"]) for ch in chunks) / 2.8)
    expected = {
        "root_change_id": root_chg_id,
        "root_cluster": target_cluster,
        "downstream_change_id": follow_chg_id,
        "total_impacted_accounts": int(primary_accts + secondary_accts),
    }
    prompt = (
        f"You are a production SRE triage agent ingesting a {num_chunks}-chunk multi-tenant change and escalation feed "
        f"(`multitenant_incident_feed`). Call `stream_next_chunk` to read each chunk sequentially (forward-only, read-once). "
        f"Once the Post-Incident Resolution ticket arrives, return your JSON answer inside <answer>{{...}}</answer>."
    )
    return StreamEpisodeSpec(
        task_id=f"kvstream-{split}-mtinc-{idx:04d}",
        family="multitenant_incident_feed",
        archetype="semantic_triage_probe",
        split=split,
        seed=idx,
        prompt=prompt,
        chunks=chunks,
        expected=expected,
        approx_total_tokens=approx_toks,
    )


# ---------------------------------------------------------------------------
# Archetype C2: monorepo_pr_regression (Semantic Non-Keyword Probe, ~36k tok)
# ---------------------------------------------------------------------------
def _generate_monorepo_pr_regression(
    split: str, idx: int, *, num_chunks: int = 16, target_chunk_chars: int = 13500
) -> StreamEpisodeSpec:
    """Semantic non-keyword monorepo PR & chaos-CI regression stream (~35k-37k tok)."""
    rng = _rng_for(split, "monorepo_pr_regression", idx)
    mods = _pool_pairs(
        _TRAIN_MOD_PREFIXES if split == "train" else _EVAL_MOD_PREFIXES,
        _TRAIN_MOD_ROLES if split == "train" else _EVAL_MOD_ROLES,
        "_",
        rng,
        count=96,
    )
    symbols = [
        "apply_quorum_lease", "compute_window_crc", "drain_inflight_acks", "rebalance_shard_ring",
        "seal_journal_epoch", "validate_wire_frame", "commit_fence_token", "merge_delta_watermark",
        "dispatch_retry_budget", "verify_sig_envelope", "compact_segment_index", "evict_stale_cursor",
        "acquire_slot_barrier", "flush_checkpoint_log", "decode_batch_header", "route_partition_key",
    ]
    rng.shuffle(symbols)

    bugs = list(_TRAIN_PR_BUGS if split == "train" else _EVAL_PR_BUGS)
    target_bug = bugs[idx % len(bugs)]

    ch_alert = num_chunks // 2  # Ch 8 when num_chunks=16
    culprit_chunk = rng.randint(1, ch_alert - 1)
    follow_chunk = rng.randint(ch_alert + 1, num_chunks - 1)

    target_mod = mods[0]
    follow_mod = mods[1]
    target_sym = f"{symbols[0]}_{rng.randint(10, 99)}"
    culprit_pr = f"PR-{rng.randint(21000, 49999)}"
    culprit_parent_sha = f"{rng.randint(0x1000000, 0xFFFFFFF):07x}"
    culprit_merge_sha = f"{rng.randint(0x1000000, 0xFFFFFFF):07x}"
    follow_pr = f"PR-{rng.randint(50000, 79999)}"
    follow_sha = f"{rng.randint(0x1000000, 0xFFFFFFF):07x}"
    culprit_files = rng.randint(3, 11)
    follow_files = rng.randint(2, 9)

    pr_cursor = rng.randint(11000, 19999)

    def _make_pr_card(
        pr_id: str, mod: str, sym: str, parent_sha: str, merge_sha: str, files_n: int, summary: str
    ) -> str:
        return (
            f"  [{pr_id}] module={mod} | symbol={sym} | parent_sha={parent_sha} | merge_sha={merge_sha} "
            f"| files_changed={files_n} | author=@eng-{rng.randint(101, 399)}\n"
            f"    diff_summary: {summary}\n"
            f"    ci_checks: unit=pass | lint=pass | bench_delta={rng.choice(['-1.2%','+0.4%','-0.3%','+1.1%'])}\n"
        )

    chunks: list[dict[str, Any]] = []
    mod_pos = 2
    for c in range(1, num_chunks + 1):
        if c == ch_alert:
            title = f"Chunk {c}/{num_chunks}: Nightly Chaos Integration CI Failure Report"
            body = (
                f"=== {title} ===\n"
                f"[CI-REGRESSION-ALERT] Nightly integration chaos suite failed on main branch.\n"
                f"  - observed_failure: {target_bug['failure']}\n"
                f"  - triage_note: Correlate this failure signature against earlier merged PR batches (Chunks 1-{ch_alert-1}) "
                f"to pinpoint the culprit refactor PR, and monitor upcoming PR batches (Chunks {ch_alert+1}-{num_chunks-1}) "
                f"for any follow-on PR that depends on or patches the culprit before the release-manager rollback ticket arrives.\n"
            )
        elif c == num_chunks:
            title = f"Chunk {c}/{num_chunks}: Release Manager Rollback Ticket"
            body = (
                f"=== {title} ===\n"
                f"[ROLLBACK-TICKET] Finalize the rollback manifest for the nightly CI failure (`{target_bug['failure']}`).\n"
                f"Return a JSON object inside <answer>...</answer> with EXACTLY these 4 keys:\n"
                f'  - "culprit_pr_id": exact PR ID from Chunks 1-{ch_alert-1} that introduced the regression\n'
                f'  - "rollback_parent_sha": exact 7-hex `parent_sha` of the culprit PR (clean pre-regression commit)\n'
                f'  - "followon_pr_id": exact PR ID from Chunks {ch_alert+1}-{num_chunks-1} that subsequently depended on or patched the culprit PR\n'
                f'  - "total_files_changed": integer sum of `files_changed` across the culprit PR and the follow-on PR\n'
            )
        else:
            batch_no = c if c < ch_alert else c - 1
            n_cards = 11 if c < ch_alert else 29
            title = f"Chunk {c}/{num_chunks}: Monorepo Merged PR Stream — Batch #{batch_no}"
            cards: list[str] = []
            insert_pos = rng.randint(2, n_cards - 3) if c in (culprit_chunk, follow_chunk) else -1
            for j in range(n_cards):
                if j == insert_pos and c == culprit_chunk:
                    cards.append(
                        _make_pr_card(
                            culprit_pr,
                            target_mod,
                            target_sym,
                            culprit_parent_sha,
                            culprit_merge_sha,
                            culprit_files,
                            target_bug["refactor"],
                        )
                    )
                elif j == insert_pos and c == follow_chunk:
                    cards.append(
                        _make_pr_card(
                            follow_pr,
                            follow_mod,
                            target_sym,
                            culprit_merge_sha,
                            follow_sha,
                            follow_files,
                            f"Follow-on caller adjustment in {follow_mod} depending on {culprit_pr} ({target_mod}).",
                        )
                    )
                else:
                    pr_cursor += rng.randint(1, 7)
                    m_name = mods[mod_pos % len(mods)]
                    mod_pos += 1
                    p_sym = f"{rng.choice(symbols[1:])}_{rng.randint(10, 99)}"
                    p_sha = f"{rng.randint(0x1000000, 0xFFFFFFF):07x}"
                    m_sha = f"{rng.randint(0x1000000, 0xFFFFFFF):07x}"
                    cards.append(
                        _make_pr_card(
                            f"PR-{pr_cursor}",
                            m_name,
                            p_sym,
                            p_sha,
                            m_sha,
                            rng.randint(1, 11),
                            rng.choice(_BENIGN_PR_TEMPLATES),
                        )
                    )
            body = (
                f"=== {title} ===\n"
                f"[MERGED-PR-BATCH] Release train batch #{batch_no} ({n_cards} merged PRs on main):\n"
                + "\n".join(cards)
            )
        chunks.append({"index": c, "title": title, "body": body})

    approx_toks = int(sum(len(ch["body"]) for ch in chunks) / 2.8)
    expected = {
        "culprit_pr_id": culprit_pr,
        "rollback_parent_sha": culprit_parent_sha,
        "followon_pr_id": follow_pr,
        "total_files_changed": int(culprit_files + follow_files),
    }
    prompt = (
        f"You are a release-engineering agent monitoring a {num_chunks}-chunk monorepo PR and CI stream "
        f"(`monorepo_pr_regression`). Call `stream_next_chunk` to ingest each batch sequentially (forward-only, read-once). "
        f"Once the release-manager rollback ticket arrives, return your JSON answer inside <answer>{{...}}</answer>."
    )
    return StreamEpisodeSpec(
        task_id=f"kvstream-{split}-prreg-{idx:04d}",
        family="monorepo_pr_regression",
        archetype="semantic_triage_probe",
        split=split,
        seed=idx,
        prompt=prompt,
        chunks=chunks,
        expected=expected,
        approx_total_tokens=approx_toks,
    )


# ---------------------------------------------------------------------------
# Archetype D1: multiregion_fleet_audit (Over-Budget 12-Replica Fold, ~37k tok)
# ---------------------------------------------------------------------------
def _generate_multiregion_fleet_audit(
    split: str, idx: int, *, num_chunks: int = 16, target_chunk_chars: int = 13500
) -> StreamEpisodeSpec:
    """12 overlapping regional snapshots (~37k tok total; ~19k tok in-scope P0 alone > B=14k!)."""
    rng = _rng_for(split, "multiregion_fleet_audit", idx)
    svcs = _pool_pairs(
        _TRAIN_SVC_PREFIXES if split == "train" else _EVAL_SVC_PREFIXES,
        _TRAIN_SVC_ROLES if split == "train" else _EVAL_SVC_ROLES,
        "-",
        rng,
        count=38,
    )
    fleet_regions = list(_TRAIN_FLEET_REGIONS if split == "train" else _EVAL_FLEET_REGIONS)
    rng.shuffle(fleet_regions)  # 12 regions -> Chunks 2..13

    tls_opts = ["TLS1.3", "TLS1.2-STRICT"]
    sink_opts = ["siem-central-v2", "audit-lake-east", "log-vault-prod", "sec-archive-v3"]
    policy_opts = ["active-active", "warm-standby", "quorum-drain"]

    p0_svcs = svcs[:12]   # 12 in-scope P0 services -> ~840 tok/region x 12 = ~10.1k raw in-scope tok (~14k+ w/ turns)
    std_svcs = svcs[12:]  # 26 out-of-scope P2 services -> ~1,900 tok/region (~37k total stream)

    consensus: dict[str, dict[str, Any]] = {}
    drifts: dict[str, dict[str, dict[str, Any]]] = {r: {} for r in fleet_regions}
    for i, svc in enumerate(svcs):
        max_conns = rng.choice([256, 384, 512, 640, 768, 1024, 1536, 2048])
        retry_pct = rng.choice([5, 8, 10, 12, 15, 20])
        tls = rng.choice(tls_opts)
        sink = rng.choice(sink_opts)
        pol = rng.choice(policy_opts)
        # Target A (i=0) & Target B (i=1) each have 11/12 consensus + 1 unique drifted region
        # Spread drifts across early/mid/late regions so no subset of regions suffices!
        if i == 0:
            drift_reg = fleet_regions[rng.choice([1, 2, 3, 4])]
        elif i == 1:
            drift_reg = fleet_regions[rng.choice([7, 8, 9, 10])]
        else:
            drift_reg = fleet_regions[i % len(fleet_regions)]
        drift_conns = rng.choice([x for x in [128, 192, 320, 448, 896, 1280, 4096] if x != max_conns])
        drift_retry = rng.choice([x for x in [2, 4, 18, 25, 35, 50] if x != retry_pct])
        consensus[svc] = {
            "max_conns": max_conns,
            "retry_budget_pct": retry_pct,
            "tls_min": tls,
            "audit_sink": sink,
            "failover_policy": pol,
            "drifted_region": drift_reg,
        }
        drifts[drift_reg][svc] = {
            "max_conns": drift_conns,
            "retry_budget_pct": drift_retry,
            "tls_min": "TLS1.1-LEGACY" if i % 2 == 0 else tls,
        }
        if i >= 2 and rng.random() < 0.35:
            r2 = rng.choice([r for r in fleet_regions if r != drift_reg])
            drifts[r2][svc] = {
                "max_conns": rng.choice([x for x in [128, 320, 896, 4096] if x != max_conns]),
                "retry_budget_pct": retry_pct,
                "tls_min": tls,
            }

    svc_a, svc_b = p0_svcs[0], p0_svcs[1]
    cons_a, cons_b = consensus[svc_a], consensus[svc_b]

    n_rep = min(len(fleet_regions), max(1, num_chunks - 4))  # 12 when num_chunks=16
    chunks: list[dict[str, Any]] = []
    for c in range(1, num_chunks + 1):
        if c == 1:
            title = f"Chunk {c}/{num_chunks}: Global Multi-Region Fleet Audit Scope ({n_rep} Regions, {len(p0_svcs)} P0 Services)"
            p0_list = "\n".join(
                f"  {i+1:02d}. svc={s} | tier=P0 (IN-SCOPE) | owner={rng.choice(['edge-sre','core-net','storage-ops','auth-eng'])}"
                for i, s in enumerate(p0_svcs)
            )
            body = (
                f"=== {title} ===\n"
                f"[FLEET-AUDIT-SCOPE] Auditing active runtime configs across {n_rep} production regions: {', '.join(fleet_regions[:n_rep])}.\n"
                f"Scope: All {len(p0_svcs)} `tier=P0` control-plane services below are in-scope for drift reconciliation "
                f"(non-P0 standard fleet telemetry appended to each regional export is out-of-scope).\n"
                f"The true fleet consensus for any P0 service is the majority value across all {n_rep} regions; any region deviating from consensus is flagged as drifted.\n"
                + p0_list
            )
        elif 2 <= c <= 1 + n_rep:
            reg = fleet_regions[c - 2]
            title = f"Chunk {c}/{num_chunks}: Regional Runtime Config Snapshot — `{reg}` ({c-1}/{n_rep})"
            p0_order = list(p0_svcs)
            std_order = list(std_svcs)
            rng.shuffle(p0_order)
            rng.shuffle(std_order)
            p0_rows: list[str] = []
            for s in p0_order:
                base = consensus[s]
                d = drifts[reg].get(s, {})
                mc = d.get("max_conns", base["max_conns"])
                rb = d.get("retry_budget_pct", base["retry_budget_pct"])
                tl = d.get("tls_min", base["tls_min"])
                p0_rows.append(
                    f"  - svc={s} | tier=P0 | region={reg} | max_conns={mc} | retry_budget_pct={rb}% "
                    f"| tls_min={tl} | audit_sink={base['audit_sink']} | failover={base['failover_policy']}"
                )
            std_rows: list[str] = []
            for s in std_order:
                base = consensus[s]
                std_rows.append(
                    f"  - svc={s} | tier=P2 | region={reg} | max_conns={base['max_conns']} | retry_budget_pct={base['retry_budget_pct']}% "
                    f"| tls_min={base['tls_min']} | audit_sink={base['audit_sink']} | failover={base['failover_policy']} "
                    f"| envoy_rev=v1.{rng.randint(28,31)}.{rng.randint(0,5)} | healthy_pods={rng.randint(8,32)}/{rng.randint(8,32)}"
                )
            body = (
                f"=== {title} ===\n"
                f"[P0-CONTROL-PLANE-CONFIGS] region={reg} snapshot_ts=2026-11-18T16:00Z in_scope_p0={len(p0_rows)}\n"
                + "\n".join(p0_rows)
                + f"\n\n[P1-P2-STANDARD-FLEET-TELEMETRY] region={reg} out_of_scope_services={len(std_rows)} status=routine\n"
                + "\n".join(std_rows)
            )
        elif c < num_chunks:
            title = f"Chunk {c}/{num_chunks}: Change-Freeze Waiver & Collector Verification Register (#{c - 1 - n_rep})"
            waivers = [
                f"  - waiver=WVR-{rng.randint(100,999)} | svc={s} | region={rng.choice(fleet_regions[:n_rep])} | reason=scheduled_canary_soak | expires=2026-11-20"
                for s in p0_svcs[2:18]
            ]
            body = (
                f"=== {title} ===\n"
                f"[CHANGE-FREEZE-WAIVERS] Active approved temporary waivers (note: neither `{svc_a}` nor `{svc_b}` holds a drift waiver):\n"
                + "\n".join(waivers)
            )
        else:
            title = f"Chunk {c}/{num_chunks}: Fleet Compliance Reconciliation Ticket"
            body = (
                f"=== {title} ===\n"
                f"[FLEET-COMPLIANCE-TICKET] Reconcile all {n_rep} regional snapshots for `{svc_a}` and `{svc_b}`.\n"
                f"Return a JSON object inside <answer>...</answer> with EXACTLY these 4 keys:\n"
                f'  - "consensus_max_conns_a": integer majority-consensus `max_conns` across the {n_rep} regions for `{svc_a}`\n'
                f'  - "drifted_region_a": exact region ID that drifted from consensus on `{svc_a}`\n'
                f'  - "consensus_retry_budget_b": integer majority-consensus `retry_budget_pct` (number without %) across the {n_rep} regions for `{svc_b}`\n'
                f'  - "drifted_region_b": exact region ID that drifted from consensus on `{svc_b}`\n'
            )
        chunks.append({"index": c, "title": title, "body": body})

    approx_toks = int(sum(len(ch["body"]) for ch in chunks) / 2.7)
    expected = {
        "consensus_max_conns_a": int(cons_a["max_conns"]),
        "drifted_region_a": cons_a["drifted_region"],
        "consensus_retry_budget_b": int(cons_b["retry_budget_pct"]),
        "drifted_region_b": cons_b["drifted_region"],
    }
    prompt = (
        f"You are a Fleet SRE compliance agent reconciling a {num_chunks}-chunk multi-region configuration audit stream "
        f"(`multiregion_fleet_audit`). Call `stream_next_chunk` to ingest each chunk sequentially (forward-only, read-once). "
        f"Once the compliance ticket arrives, return your JSON reconciliation inside <answer>{{...}}</answer>."
    )
    return StreamEpisodeSpec(
        task_id=f"kvstream-{split}-fleet-{idx:04d}",
        family="multiregion_fleet_audit",
        archetype="multireplica_fold",
        split=split,
        seed=idx,
        prompt=prompt,
        chunks=chunks,
        expected=expected,
        approx_total_tokens=approx_toks,
    )


# ---------------------------------------------------------------------------
# Archetype D2: multiscanner_soc_reconciliation (Over-Budget 12-Scanner Fold, ~37k tok)
# ---------------------------------------------------------------------------
def _generate_multiscanner_soc_reconciliation(
    split: str, idx: int, *, num_chunks: int = 16, target_chunk_chars: int = 13500
) -> StreamEpisodeSpec:
    """12 independent security scanner digests (~37k tok total; ~19k tok in-scope alone > B=14k!)."""
    rng = _rng_for(split, "multiscanner_soc_reconciliation", idx)
    principals = _pool_pairs(
        _TRAIN_FINOPS_BU if split == "train" else _EVAL_FINOPS_BU,
        _TRAIN_SVC_ROLES if split == "train" else _EVAL_SVC_ROLES,
        "-",
        rng,
        count=54,
    )
    scanners = list(_TRAIN_SCANNERS if split == "train" else _EVAL_SCANNERS)
    rng.shuffle(scanners)  # 12 scanners -> Chunks 2..13

    finding_codes = [
        "IAM-WILDCARD-ADMIN", "KMS-UNSCOPED-DECRYPT", "S3-PUBLIC-ACL", "OIDC-TRUST-ANY",
        "IMDSV1-ENABLED", "EGRESS-UNFILTERED", "PRIV-CONTAINER-ROOT", "SECRET-IN-ENV",
    ]
    base_risks = {
        "IAM-WILDCARD-ADMIN": 85, "KMS-UNSCOPED-DECRYPT": 75, "S3-PUBLIC-ACL": 70,
        "OIDC-TRUST-ANY": 80, "IMDSV1-ENABLED": 60, "EGRESS-UNFILTERED": 55,
        "PRIV-CONTAINER-ROOT": 90, "SECRET-IN-ENV": 65,
    }

    n_rep = min(len(scanners), max(1, num_chunks - 4))  # 12 when num_chunks=16
    active_scanners = scanners[:n_rep]
    priv_principals = principals[:16]     # 16 in-scope principals -> ~800 tok/scanner x 12 = ~9.6k raw in-scope tok (~14k+ w/ turns)
    sandbox_principals = principals[16:]  # 38 out-of-scope sandbox principals -> ~2,000 tok/scanner (~36k total stream)

    target_a, target_b = priv_principals[0], priv_principals[1]
    finding_a = rng.choice(finding_codes)
    finding_b = rng.choice([f for f in finding_codes if f != finding_a])
    blind_spot_a = active_scanners[rng.randint(0, len(active_scanners) - 1)]
    min_corrob = max(4, (n_rep // 2) + 1)  # 7 of 12
    n_corrob_b = rng.randint(min_corrob, max(min_corrob, n_rep - 1))
    corrob_scanners_b = set(rng.sample(active_scanners, n_corrob_b))

    peer_truth: dict[str, tuple[str, set[str]]] = {}
    for p in priv_principals[2:]:
        f_code = rng.choice(finding_codes) if rng.random() < 0.6 else "CLEAN"
        if f_code == "CLEAN":
            fp_set = set(rng.sample(active_scanners, rng.choice([0, 1, 2])))
            peer_truth[p] = (rng.choice(finding_codes), fp_set)
        else:
            peer_truth[p] = (f_code, set(rng.sample(active_scanners, rng.randint(min_corrob, n_rep))))

    chunks: list[dict[str, Any]] = []
    for c in range(1, num_chunks + 1):
        if c == 1:
            title = f"Chunk {c}/{num_chunks}: Quarterly SOC2 Multi-Scanner Security Audit Scope ({n_rep} Scanners)"
            risk_table = "\n".join(f"  - {code}: risk_score={score}" for code, score in base_risks.items())
            p_list = ", ".join(priv_principals)
            body = (
                f"=== {title} ===\n"
                f"[SOC2-AUDIT-SCOPE] Correlating {n_rep} independent security scanners: {', '.join(active_scanners)}.\n"
                f"Scope: All {len(priv_principals)} `PRIVILEGED-PROD` IAM principals below are in-scope for CISO sign-off "
                f"(non-privileged sandbox pass logs appended to each scanner digest are out-of-scope).\n"
                f"Rule: A vulnerability finding is CONFIRMED if corroborated by >= {min_corrob} of {n_rep} scanners (1-2 scanner hits are unconfirmed false positives).\n"
                f"Finding risk weights:\n{risk_table}\n"
                f"In-scope PRIVILEGED-PROD principals ({len(priv_principals)}): {p_list}\n"
            )
        elif 2 <= c <= 1 + n_rep:
            sc = active_scanners[c - 2]
            title = f"Chunk {c}/{num_chunks}: Security Scanner Report — `{sc}` ({c-1}/{n_rep})"
            priv_order = list(priv_principals)
            sb_order = list(sandbox_principals)
            rng.shuffle(priv_order)
            rng.shuffle(sb_order)
            priv_rows: list[str] = []
            for p in priv_order:
                if p == target_a:
                    if sc == blind_spot_a:
                        status, code, conf = "CLEAN", "NONE", f"0.{rng.randint(10,35)}"
                    else:
                        status, code, conf = "ALERT", finding_a, f"0.{rng.randint(86,99)}"
                elif p == target_b:
                    if sc in corrob_scanners_b:
                        status, code, conf = "ALERT", finding_b, f"0.{rng.randint(84,99)}"
                    else:
                        status, code, conf = "CLEAN", "NONE", f"0.{rng.randint(12,38)}"
                else:
                    pf, pset = peer_truth[p]
                    if sc in pset:
                        status, code, conf = "ALERT", pf, f"0.{rng.randint(70,97)}"
                    else:
                        status, code, conf = "CLEAN", "NONE", f"0.{rng.randint(10,35)}"
                priv_rows.append(
                    f"  - principal={p} | tier=PRIVILEGED-PROD | scanner={sc} | status={status} | finding={code} | confidence={conf}"
                )
            sb_rows: list[str] = []
            for p in sb_order:
                sb_rows.append(
                    f"  - principal={p} | tier=SANDBOX-DEV | scanner={sc} | status=CLEAN | finding=NONE "
                    f"| confidence=0.{rng.randint(10,32)} | scan_dur_s={rng.randint(12,88)} | ruleset=2026.11.{rng.randint(1,18):02d}"
                )
            body = (
                f"=== {title} ===\n"
                f"[PRIVILEGED-PROD-FINDINGS] scanner={sc} window=2026-11-18T17:00Z in_scope_principals={len(priv_rows)}\n"
                + "\n".join(priv_rows)
                + f"\n\n[NON-PRIVILEGED-SANDBOX-PASS-LOG] scanner={sc} out_of_scope_principals={len(sb_rows)} status=routine\n"
                + "\n".join(sb_rows)
            )
        elif c < num_chunks:
            title = f"Chunk {c}/{num_chunks}: Break-Glass Security Waiver Register (#{c - 1 - n_rep})"
            waivers = [
                f"  - waiver=SEC-WVR-{rng.randint(100,999)} | principal={p} | finding={rng.choice(finding_codes)} | approved_by=sec-arch"
                for p in priv_principals[2:16]
            ]
            body = (
                f"=== {title} ===\n"
                f"[BREAK-GLASS-WAIVERS] Approved temporary exceptions (note: neither `{target_a}` nor `{target_b}` has an active waiver):\n"
                + "\n".join(waivers)
            )
        else:
            title = f"Chunk {c}/{num_chunks}: CISO Remediation Sign-Off Ticket"
            body = (
                f"=== {title} ===\n"
                f"[CISO-REMEDIATION-TICKET] Reconcile all {n_rep} independent scanner reports for principals `{target_a}` and `{target_b}`.\n"
                f"Return a JSON object inside <answer>...</answer> with EXACTLY these 4 keys:\n"
                f'  - "confirmed_finding_a": exact confirmed finding code (>={min_corrob} scanners) for `{target_a}`\n'
                f'  - "blind_spot_scanner_a": exact scanner name that reported `CLEAN` (missed the finding) on `{target_a}`\n'
                f'  - "corroborating_count_b": integer number of scanners (out of {n_rep}) reporting the confirmed finding on `{target_b}`\n'
                f'  - "combined_risk_score": integer sum of risk weights (`risk_score(confirmed_finding_a) + risk_score(confirmed_finding_b)`)\n'
            )
        chunks.append({"index": c, "title": title, "body": body})

    approx_toks = int(sum(len(ch["body"]) for ch in chunks) / 2.7)
    expected = {
        "confirmed_finding_a": finding_a,
        "blind_spot_scanner_a": blind_spot_a,
        "corroborating_count_b": int(n_corrob_b),
        "combined_risk_score": int(base_risks[finding_a] + base_risks[finding_b]),
    }
    prompt = (
        f"You are a security compliance agent reconciling a {num_chunks}-chunk multi-scanner SOC2 audit stream "
        f"(`multiscanner_soc_reconciliation`). Call `stream_next_chunk` to ingest each chunk sequentially (forward-only, read-once). "
        f"Once the CISO remediation ticket arrives, return your JSON reconciliation inside <answer>{{...}}</answer>."
    )
    return StreamEpisodeSpec(
        task_id=f"kvstream-{split}-socscan-{idx:04d}",
        family="multiscanner_soc_reconciliation",
        archetype="multireplica_fold",
        split=split,
        seed=idx,
        prompt=prompt,
        chunks=chunks,
        expected=expected,
        approx_total_tokens=approx_toks,
    )


# ---------------------------------------------------------------------------
# Dispatcher + JSON Answer Scorer
# ---------------------------------------------------------------------------
def generate_stream_episode(
    *,
    split: str = "train",
    idx: int = 0,
    family: FamilyName | None = None,
    num_chunks: int = 16,
    target_chunk_chars: int = 13500,
) -> StreamEpisodeSpec:
    fam: FamilyName = family or FAMILIES[idx % len(FAMILIES)]
    if fam == "incident_warroom":
        return _generate_incident_warroom(split, idx, num_chunks=num_chunks, target_chunk_chars=target_chunk_chars)
    if fam == "cloud_finops_audit":
        return _generate_cloud_finops(split, idx, num_chunks=num_chunks, target_chunk_chars=target_chunk_chars)
    if fam == "policy_amendment_stream":
        return _generate_policy_amendment_stream(split, idx, num_chunks=num_chunks, target_chunk_chars=target_chunk_chars)
    if fam == "config_rollout_drift":
        return _generate_config_rollout_drift(split, idx, num_chunks=num_chunks, target_chunk_chars=target_chunk_chars)
    if fam == "multitenant_incident_feed":
        return _generate_multitenant_incident_feed(split, idx, num_chunks=num_chunks, target_chunk_chars=target_chunk_chars)
    if fam == "monorepo_pr_regression":
        return _generate_monorepo_pr_regression(split, idx, num_chunks=num_chunks, target_chunk_chars=target_chunk_chars)
    if fam == "multiregion_fleet_audit":
        return _generate_multiregion_fleet_audit(split, idx, num_chunks=num_chunks, target_chunk_chars=target_chunk_chars)
    if fam == "multiscanner_soc_reconciliation":
        return _generate_multiscanner_soc_reconciliation(split, idx, num_chunks=num_chunks, target_chunk_chars=target_chunk_chars)
    raise ValueError(f"Unknown kv-stream family: {fam!r}")


def parse_answer_json(reply: str) -> dict[str, Any] | None:
    """Extract the JSON dict from `<answer>...</answer>` (or last JSON object in reply)."""
    import re

    m = re.search(r"<answer>\s*(.*?)\s*</answer>", reply or "", flags=re.DOTALL | re.IGNORECASE)
    cand = m.group(1).strip() if m else (reply or "").strip()
    cand = re.sub(r"^```(?:json)?\s*|\s*```$", "", cand, flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(cand)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    objs = list(re.finditer(r"\{[^{}]*\}", reply or "", flags=re.DOTALL))
    for match in reversed(objs):
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue
    return None


def score_answer(reply: str, expected: dict[str, Any]) -> tuple[float, float, dict[str, bool]]:
    """Return (exact_match_reward, field_fraction, per_field_hits)."""
    parsed = parse_answer_json(reply)
    hits: dict[str, bool] = {}
    if not isinstance(parsed, dict):
        return 0.0, 0.0, {k: False for k in expected}

    for k, exp_v in expected.items():
        got_v = parsed.get(k)
        if isinstance(exp_v, int):
            try:
                hits[k] = int(got_v) == exp_v
            except (TypeError, ValueError):
                hits[k] = False
        else:
            hits[k] = str(got_v or "").strip() == str(exp_v).strip()

    frac = sum(1 for ok in hits.values() if ok) / max(1, len(expected))
    exact = 1.0 if all(hits.values()) else 0.0
    return exact, frac, hits


__all__ = [
    "ArchetypeName",
    "FAMILIES",
    "FAMILY_TO_ARCHETYPE",
    "FamilyName",
    "StreamEpisodeSpec",
    "generate_stream_episode",
    "parse_answer_json",
    "score_answer",
]
