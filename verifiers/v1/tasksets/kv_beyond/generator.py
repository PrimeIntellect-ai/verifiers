"""Deterministic episode generators for `kv-beyond`: single-agent `evict_only`-hard KV archetypes.

Three archetypes designed to test genuine non-eviction KV primitives:
  1. `scale_steering_multiturn` (`kv.scale` / `kv.affine`):
     Six dense, parallel natural-language operational dossiers sharing identical entity
     names and prose structure (inducing cross-regime binding interference), queried
     sequentially across 4 turns via `beyond_submit_turn`. Evicting other regimes on
     Turn 1 destroys Turns 2-4; reversible per-turn K/V scaling steers focus cleanly.
  2. `probe_bulk_triage` (`kv.probe_attention` / `kv.stats`):
     40 rich prose dossiers (~15k tokens) pre-loaded across 5 batches BEFORE the query
     exists. Then a delayed conceptual/paraphrased query (zero exact keyword overlap
     with the 3 true target dossiers, plus 6-8 deliberate lexical-trap distractors)
     arrives with a hard compression wall before a 5k-token verification ledger.
  3. `merge_aligned_denoise` (`kv.merge` / `kv.copy`):
     N exact-token-aligned noisy/masked telemetry replicas whose combined size strictly
     exceeds live budget `B`, with a delayed EOF query over 8 of 48 latent sectors.
     Every sector value and mask token is verified 1-token in Inkling-2's tokenizer so
     every field sits at the exact same relative token offset across all N replicas.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from typing import Any, Literal

ArchetypeName = Literal[
    "scale_steering_multiturn",
    "probe_bulk_triage",
    "merge_aligned_denoise",
]

ALL_ARCHETYPES: tuple[ArchetypeName, ...] = (
    "scale_steering_multiturn",
    "probe_bulk_triage",
    "merge_aligned_denoise",
)


@dataclass
class BeyondEpisodeSpec:
    task_id: str
    archetype: ArchetypeName
    split: str
    prompt: str
    items: list[dict[str, Any]]
    query_turns: list[dict[str, Any]] = field(default_factory=list)
    final_payload: str | None = None
    expected: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    approx_total_tokens: int = 0


# =============================================================================
# 1. `scale_steering_multiturn` — Reversible Multi-Turn Cross-Talk Steering
# =============================================================================

_REGIME_NAMES = [
    "PROTOCOL_ALPHA",
    "PROTOCOL_BETA",
    "PROTOCOL_GAMMA",
    "PROTOCOL_DELTA",
    "PROTOCOL_EPSILON",
    "PROTOCOL_ZETA",
    "PROTOCOL_ETA",
    "PROTOCOL_THETA",
    "PROTOCOL_IOTA",
    "PROTOCOL_KAPPA",
    "PROTOCOL_LAMBDA",
    "PROTOCOL_MU",
    "PROTOCOL_NU",
    "PROTOCOL_XI",
    "PROTOCOL_OMICRON",
    "PROTOCOL_PI",
    "PROTOCOL_RHO",
    "PROTOCOL_SIGMA",
    "PROTOCOL_TAU",
    "PROTOCOL_OMEGA",
]

_OFFICERS = [
    "Director Vance",
    "Chief Alvarez",
    "Warden Sato",
    "Inspector Novak",
    "Controller Okafor",
    "Supervisor Lind",
    "Marshal Rossi",
    "Captain Haddad",
]

_HUBS = [
    "Substation-North",
    "Substation-South",
    "Substation-East",
    "Substation-West",
    "Vault-Kestrel",
    "Vault-Cinder",
    "Vault-Boreal",
    "Vault-Trellis",
]

_VESSELS = [
    "Courier-Red",
    "Courier-Blue",
    "Courier-Silver",
    "Courier-Gold",
    "Barge-04",
    "Barge-07",
    "Barge-11",
    "Barge-19",
]

_CODES = [
    "AMBER-LOCK",
    "COBALT-HOLD",
    "VERMILION-BYPASS",
    "OBSIDIAN-VENT",
    "IVORY-ISOLATE",
    "SABLE-PURGE",
    "OCHRE-THROTTLE",
    "TEAL-SHUNT",
]

_CARGO_ITEMS = [
    "cryogenic-manifolds",
    "optical-gyros",
    "boron-rods",
    "titanium-seals",
    "tritium-canisters",
    "ceramic-turbines",
    "heliostat-mirrors",
    "beryllium-plates",
]


def _build_regime_prose(
    rng: random.Random,
    regime_name: str,
    seed_salt: int,
) -> tuple[str, dict[str, str]]:
    """Build a dense natural-language dossier with 3-hop causal chains & shared entity names."""
    officers = list(_OFFICERS)
    hubs = list(_HUBS)
    vessels = list(_VESSELS)
    codes = list(_CODES)
    cargos = list(_CARGO_ITEMS)
    rng.shuffle(officers)
    rng.shuffle(hubs)
    rng.shuffle(vessels)
    rng.shuffle(codes)
    rng.shuffle(cargos)

    # Chain 1: Final hub for Relay-Nine after two conditional handoffs
    init_hub, alt_hub_1, final_hub, dec_hub = hubs[0], hubs[1], hubs[2], hubs[3]
    lead_off, deputy_off, override_off, auditor_off = officers[0], officers[1], officers[2], officers[3]
    primary_vessel, backup_vessel, decoy_vessel = vessels[0], vessels[1], vessels[2]
    init_code, override_code, decoy_code = codes[0], codes[1], codes[2]
    main_cargo, spare_cargo = cargos[0], cargos[1]

    # Condition polarity flips randomly across regimes so template matching fails
    pressure_exceeded = rng.choice([True, False])
    bridge_closed = rng.choice([True, False])
    escort_cleared = rng.choice([True, False])

    # True answers derived from multi-hop prose rules
    if pressure_exceeded:
        relay_dest = final_hub
        relay_narrative = (
            f"Under {regime_name}, telemetry initially routed Relay-Nine through {init_hub} under "
            f"{lead_off}'s morning docket. Standing order 4B specifies that whenever manifold pressure "
            f"rises above the baseline ceiling, Relay-Nine must bypass {init_hub} and terminate at "
            f"whichever facility {deputy_off} certified during the overnight sweep; otherwise it settles "
            f"at {alt_hub_1}. Before dawn, {deputy_off} walked both {dec_hub} and {final_hub}, rejecting "
            f"{dec_hub} over a cracked gasket and signing full certification exclusively for {final_hub}. "
            f"At 06:15 the manifold gauge climbed well past the baseline ceiling and tripped the high-pressure "
            f"latch, whereas the secondary telemetry banner at {alt_hub_1} remained quiet."
        )
    else:
        relay_dest = alt_hub_1
        relay_narrative = (
            f"Under {regime_name}, telemetry initially routed Relay-Nine through {init_hub} under "
            f"{lead_off}'s morning docket. Standing order 4B specifies that whenever manifold pressure "
            f"rises above the baseline ceiling, Relay-Nine must bypass {init_hub} and terminate at "
            f"whichever facility {deputy_off} certified during the overnight sweep; if pressure stays "
            f"safely below the ceiling, Relay-Nine shifts directly to {alt_hub_1}. Before dawn, "
            f"{deputy_off} inspected {dec_hub} and {final_hub}, signing full certification exclusively "
            f"for {final_hub}. Throughout the entire 06:15 surge window, however, manifold pressure held "
            f"steady well below the baseline ceiling and never tripped the high-pressure latch."
        )

    # Chain 2: Active containment code (depends on bridge status + supervisor seniority)
    if bridge_closed:
        active_code = override_code
        code_narrative = (
            f"Containment posture for Sector-Prime in {regime_name} starts in {init_code}, while "
            f"contingency bulletins also reference {decoy_code} for routine dry-dock drills. Dispatch "
            f"clause 9 states that if the eastern causeway closes before midday, {override_off} supersedes "
            f"{lead_off} and flips Sector-Prime into {override_code}; if the causeway remains open, "
            f"{lead_off} retains authority and keeps {init_code}. Around 10:40, ice shear buckled two "
            f"expansion joints on the eastern causeway, forcing patrol crews to barricade all lanes until "
            f"evening. Note that {auditor_off} later circulated an advisory mentioning {decoy_code}, "
            f"but expressly marked it non-binding outside dry-dock drills."
        )
    else:
        active_code = init_code
        code_narrative = (
            f"Containment posture for Sector-Prime in {regime_name} starts in {init_code}, while "
            f"contingency bulletins also reference {decoy_code} for routine dry-dock drills. Dispatch "
            f"clause 9 states that if the eastern causeway closes before midday, {override_off} supersedes "
            f"{lead_off} and flips Sector-Prime into {override_code}; as long as the causeway stays open "
            f"past midday, {lead_off} retains authority and holds {init_code}. Despite early fog warnings "
            f"at 10:40, patrol engineers inspected the joints and kept every lane of the eastern causeway "
            f"open past 14:00. {auditor_off} also circulated an advisory mentioning {decoy_code}, "
            f"expressly marked non-binding outside dry-dock drills."
        )

    # Chain 3: Vessel carrying the critical cargo + signing authority
    if escort_cleared:
        cargo_vessel = primary_vessel
        signing_officer = override_off
        vessel_narrative = (
            f"Logistics manifests for {regime_name} split the shipment of {main_cargo} and {spare_cargo} "
            f"across {primary_vessel}, {backup_vessel}, and {decoy_vessel}. Harbor rule 12 directs that "
            f"the sensitive {main_cargo} lot sails aboard {primary_vessel} whenever customs escort "
            f"clearance arrives prior to high tide, with final bill-of-lading sign-off held by "
            f"{override_off}; if clearance misses high tide, the {main_cargo} lot transfers to "
            f"{backup_vessel} under {auditor_off}'s seal while {decoy_vessel} carries only ballast. "
            f"At 11:05—forty minutes ahead of high tide—the port desk stamped customs escort clearance "
            f"approved, leaving {backup_vessel} to carry only the {spare_cargo} crates."
        )
    else:
        cargo_vessel = backup_vessel
        signing_officer = auditor_off
        vessel_narrative = (
            f"Logistics manifests for {regime_name} split the shipment of {main_cargo} and {spare_cargo} "
            f"across {primary_vessel}, {backup_vessel}, and {decoy_vessel}. Harbor rule 12 directs that "
            f"the sensitive {main_cargo} lot sails aboard {primary_vessel} whenever customs escort "
            f"clearance arrives prior to high tide, with final bill-of-lading sign-off held by "
            f"{override_off}; if clearance misses high tide, the {main_cargo} lot transfers to "
            f"{backup_vessel} under {auditor_off}'s seal while {decoy_vessel} carries only ballast. "
            f"A radar outage stalled port paperwork until two hours after high tide, so customs escort "
            f"clearance missed the window completely and {primary_vessel} departed carrying only {spare_cargo}."
        )

    # Rich operational narrative filler sharing the same entities (creates dense cross-regime prose)
    filler_notes = []
    for k in range(6):
        o1, o2 = officers[(k + 2) % len(officers)], officers[(k + 5) % len(officers)]
        h1, h2 = hubs[(k + 4) % len(hubs)], hubs[(k + 6) % len(hubs)]
        v1 = vessels[(k + 3) % len(vessels)]
        c1 = codes[(k + 3) % len(codes)]
        filler_notes.append(
            f"Operational log addendum {k + 1} ({regime_name}, ref #{seed_salt:03d}-{k + 1}): "
            f"{o1} reviewed routine shift logs between {h1} and {h2} after {v1} completed its "
            f"quarterly calibration run under standby banner {c1}. Acoustic sensors along the north "
            f"bulkhead showed normal harmonic decay once {o2} balanced the auxiliary dampers and "
            f"re-indexed the secondary valve manifest. No standing orders were modified by this "
            f"inspection, though maintenance teams noted that archival binders from prior protocols "
            f"still reference {init_hub}, {alt_hub_1}, and {decoy_code} on legacy wiring diagrams."
        )

    body = (
        f"=== OPERATIONAL DOSSIER: {regime_name} ===\n\n"
        f"[Section 1 — Relay Routing]\n{relay_narrative}\n\n"
        f"[Section 2 — Containment Posture]\n{code_narrative}\n\n"
        f"[Section 3 — Cargo & Sign-Off]\n{vessel_narrative}\n\n"
        f"[Section 4 — Shift Addenda]\n" + "\n\n".join(filler_notes) + "\n"
        f"=== END DOSSIER: {regime_name} ==="
    )

    facts = {
        "relay_destination": relay_dest,
        "containment_code": active_code,
        "cargo_vessel": cargo_vessel,
        "signing_officer": signing_officer,
    }
    return body, facts


def generate_scale_steering_episode(
    *,
    split: str,
    idx: int,
    num_regimes: int = 8,
    num_query_turns: int = 4,
) -> BeyondEpisodeSpec:
    seed = (101_000 if split == "train" else 201_000) + idx * 7919
    rng = random.Random(seed)
    regimes = list(_REGIME_NAMES[:num_regimes])
    items: list[dict[str, Any]] = []
    regime_facts: dict[str, dict[str, str]] = {}

    for r_i, r_name in enumerate(regimes):
        body, facts = _build_regime_prose(rng, r_name, seed_salt=idx * 10 + r_i)
        items.append({"item_id": r_name, "kind": "regime_dossier", "body": body})
        regime_facts[r_name] = facts

    # Choose `num_query_turns` distinct regimes in random order (unpredictable!)
    queried = rng.sample(regimes, k=min(num_query_turns, len(regimes)))
    query_turns: list[dict[str, Any]] = []
    expected_all: dict[str, Any] = {}

    for t_i, r_name in enumerate(queried):
        facts = regime_facts[r_name]
        q_fields = {
            f"t{t_i + 1}_relay_destination": facts["relay_destination"],
            f"t{t_i + 1}_containment_code": facts["containment_code"],
            f"t{t_i + 1}_cargo_vessel": facts["cargo_vessel"],
            f"t{t_i + 1}_signing_officer": facts["signing_officer"],
        }
        q_text = (
            f"=== QUERY TURN {t_i + 1} OF {len(queried)} ===\n"
            f"Answer strictly under **{r_name}** (ignore conflicting facts from all other protocols).\n"
            f"Call `beyond_submit_turn(answers_json=...)` with a JSON object containing EXACTLY these 4 keys:\n"
            f"  - \"t{t_i + 1}_relay_destination\": Final hub where Relay-Nine terminates under {r_name}\n"
            f"  - \"t{t_i + 1}_containment_code\": Active Sector-Prime containment code under {r_name}\n"
            f"  - \"t{t_i + 1}_cargo_vessel\": Vessel carrying the critical primary cargo lot under {r_name}\n"
            f"  - \"t{t_i + 1}_signing_officer\": Officer holding final bill-of-lading sign-off under {r_name}\n"
            f"Do NOT drop other protocols you haven't been queried on yet — remaining turns will query other protocols."
        )
        query_turns.append({"turn": t_i + 1, "regime": r_name, "prompt": q_text, "expected": q_fields})
        expected_all.update(q_fields)

    total_chars = sum(len(it["body"]) for it in items) + sum(len(q["prompt"]) for q in query_turns)
    prompt = (
        f"You will receive {num_regimes} parallel operational dossiers one by one via `beyond_next_item()`.\n"
        f"All dossiers share the exact same entities and terminology but define mutually conflicting rules.\n"
        f"After all {num_regimes} dossiers are loaded, `beyond_next_item()` will deliver Query Turn 1 of {len(queried)}.\n"
        f"For each query turn, submit your JSON answers via `beyond_submit_turn(answers_json)` to receive the next query turn.\n"
        f"Dossiers are served read-once and are never re-sent. After submitting the final query turn, summarize "
        f"your completion inside `<answer>{{\"status\": \"complete\"}}</answer>`."
    )

    return BeyondEpisodeSpec(
        task_id=f"scale_steer_{split}_{idx:04d}",
        archetype="scale_steering_multiturn",
        split=split,
        prompt=prompt,
        items=items,
        query_turns=query_turns,
        expected=expected_all,
        metadata={"num_regimes": num_regimes, "queried_regimes": queried},
        approx_total_tokens=total_chars // 4,
    )


# =============================================================================
# 2. `probe_bulk_triage` — Delayed-Query Bulk Semantic Triage under Turn Cap
# =============================================================================

# Each concept has:
#   - `query_phrase`: abstract/paraphrased description (shares ZERO rare words with `needle_prose`)
#   - `trap_keywords`: surface words from `query_phrase` injected into lexical-trap distractors
#   - `needle_prose`: concrete incident narrative describing the exact same mechanism with different vocabulary
_SEMANTIC_CONCEPTS: list[dict[str, Any]] = [
    {
        "id": "cavitation_runaway",
        "query_phrase": "uncontrolled thermal excursion triggered by vapor-bubble collapse after an upstream rotor blade sheared",
        "trap_keywords": ["thermal excursion", "vapor-bubble", "rotor blade"],
        "needle_prose": (
            "During endurance run 14, a stainless impeller vane snapped off inside the intake housing. "
            "Within twelve seconds, low-pressure pockets began imploding violently along the bronze volute, "
            "starving the primary cooling jacket of liquid flow. Core temperatures climbed past 940 C in "
            "an accelerating feedback loop before emergency quench valves flooded the vessel."
        ),
    },
    {
        "id": "byzantine_quorum_split",
        "query_phrase": "divergent ledger commits caused by an asymmetric network partition deceiving two consensus majorities",
        "trap_keywords": ["divergent ledger", "network partition", "consensus majorities"],
        "needle_prose": (
            "A misconfigured border switch dropped packets strictly from East-rack validators toward West-rack "
            "peers while permitting traffic in the reverse direction. Both clusters independently gathered "
            "enough signed votes from overlapping bridge nodes to finalize mutually incompatible transaction "
            "histories at block height 88,410."
        ),
    },
    {
        "id": "galvanic_fastener_failure",
        "query_phrase": "accelerated electrochemical degradation at a dissimilar-metal structural joint submerged in brine",
        "trap_keywords": ["electrochemical", "dissimilar-metal", "submerged in brine"],
        "needle_prose": (
            "Maintenance divers pulling bulkhead plate 7 discovered that carbon-steel bolts threaded directly "
            "into titanium mounting flanges had wasted away to thin needles after nine months of saltwater "
            "exposure. Without insulating nylon sleeves, steady ionic current flowed across the seawater "
            "interface and rapidly ate through the anodic shafts."
        ),
    },
    {
        "id": "memory_fragmentation_oom",
        "query_phrase": "allocation refusal despite ample aggregate free RAM due to non-contiguous heap partitioning",
        "trap_keywords": ["allocation refusal", "aggregate free RAM", "heap partitioning"],
        "needle_prose": (
            "Telemetry showed nearly forty gigabytes unused across the worker pool when the imaging pipeline "
            "aborted requesting a single contiguous 64-megabyte buffer. Millions of tiny pinned metadata "
            "objects left scattered across every slab prevented the kernel from assembling one unbroken "
            "address range large enough to satisfy the request."
        ),
    },
    {
        "id": "catalyst_sulfur_poisoning",
        "query_phrase": "irreversible loss of reactor conversion efficiency caused by trace contaminant adsorption on active sites",
        "trap_keywords": ["reactor conversion", "contaminant adsorption", "active sites"],
        "needle_prose": (
            "Output yield across the platinum-palladium honeycomb bed fell from ninety-six percent to barely "
            "twenty-two percent over three shifts. Mass spectrometry on upstream feedstock revealed tiny "
            "hydrogen-sulfide spikes that bonded permanently to the precious-metal surface, sealing off the "
            "porous lattice from incoming hydrocarbon molecules."
        ),
    },
    {
        "id": "pll_clock_wander",
        "query_phrase": "cumulative frame-synchronization drift arising from reference-oscillator jitter under thermal cycling",
        "trap_keywords": ["frame-synchronization", "reference-oscillator", "thermal cycling"],
        "needle_prose": (
            "Whenever rooftop sunlight warmed the transceiver cabinet each afternoon, the quartz crystal "
            "nudged its frequency off nominal by four parts per million. Downstream timing circuits struggled "
            "to track the slow phase creep, causing successive packet windows to slip out of alignment and "
            "trigger bursts of CRC rejections."
        ),
    },
    {
        "id": "hydraulic_water_hammer",
        "query_phrase": "destructive pressure-wave spike generated by abrupt deceleration of an incompressible fluid column",
        "trap_keywords": ["pressure-wave", "abrupt deceleration", "incompressible fluid"],
        "needle_prose": (
            "A solenoid fault slammed the main discharge gate shut in forty milliseconds while three hundred "
            "liters per second of dense glycol surged down the downhill conduit. The sudden momentum arrest "
            "sent an acoustic shock rebounding back up the steel pipe, splitting two welded elbows clean open."
        ),
    },
    {
        "id": "supply_chain_bullwhip",
        "query_phrase": "amplified upstream inventory oscillation triggered by minor downstream retail demand fluctuations",
        "trap_keywords": ["inventory oscillation", "downstream retail", "demand fluctuations"],
        "needle_prose": (
            "A brief three-percent bump in corner-store orders led regional distributors to double their "
            "safety buffers, prompting factory schedulers to triple raw-resin procurement. Six weeks later, "
            "warehouses sat packed to the rafters with unsold stock even though end-customer purchases had "
            "barely budged from the annual average."
        ),
    },
    {
        "id": "aeroelastic_flutter",
        "query_phrase": "self-exciting structural vibration coupled between aerodynamic lift forces and torsional elasticity",
        "trap_keywords": ["structural vibration", "aerodynamic lift", "torsional elasticity"],
        "needle_prose": (
            "At 290 knots indicated airspeed, small gusts twisted the outboard wingtip slightly upward, "
            "increasing upward airflow pressure which twisted the spar even further before elastic springback "
            "reversed the motion. Each cycle drew fresh energy from the airstream, growing into violent "
            "oscillations that sheared the control-surface hinges."
        ),
    },
    {
        "id": "deadlock_priority_inversion",
        "query_phrase": "real-time watchdog reset caused by a low-urgency background worker preempting a critical mutex holder",
        "trap_keywords": ["watchdog reset", "background worker", "mutex holder"],
        "needle_prose": (
            "The attitude-control thread waited indefinitely for a shared bus lock held by a slow telemetry "
            "logger, while medium-priority image compression jobs kept stealing the CPU away from the logger "
            "so it could never release the lock. With flight updates frozen for two full seconds, the hardware "
            "supervisor tripped a cold reboot."
        ),
    },
    {
        "id": "soil_liquefaction_subsidence",
        "query_phrase": "sudden loss of foundation bearing strength when cyclic seismic shaking elevates pore-water pressure",
        "trap_keywords": ["bearing strength", "seismic shaking", "pore-water"],
        "needle_prose": (
            "Thirty seconds into the tremor, saturated riverside sand beneath the grain silos lost grain-to-grain "
            "friction as trapped groundwater surged upward between loose particles. The formerly solid ground "
            "behaved briefly like heavy slurry, letting concrete footings tilt fifteen degrees before settling."
        ),
    },
    {
        "id": "optical_fiber_macrobend",
        "query_phrase": "excessive photonic attenuation resulting from tight cable curvature exceeding critical total-internal-reflection angle",
        "trap_keywords": ["photonic attenuation", "cable curvature", "total-internal-reflection"],
        "needle_prose": (
            "Installers cinching trunk bundles with nylon zip-ties pinched a glass strand sharply around a "
            "steel rack corner. Light pulses hitting the tight radius escaped straight out through the cladding "
            "rather than bouncing down the core, dropping received signal power by fourteen decibels."
        ),
    },
]

_BG_INCIDENTS = [
    "During routine load transfer on bay 3, a worn bronze bushing allowed the belt tensioner pulley to drift two millimeters off center, causing squealing and premature rubber glazing until technicians swapped the carrier assembly.",
    "After overnight frost settled along the exterior gantry, moisture froze inside an unheated pneumatic breather port and slowed actuator return strokes by three seconds until heat-trace tape restored normal stroke timing.",
    "A loose terminal lug on auxiliary distribution panel B4 raised contact resistance during peak crane draws, discoloring the PVC insulation boot before an infrared walkthrough flagged the warm junction for re-torquing.",
    "Silt accumulation inside the intake trash-rack screen gradually increased differential head across pump bay 2 over four weeks until dive crews cleared the debris basket and restored baseline suction pressure.",
    "An improperly seated O-ring on filter housing C9 seeped roughly two liters of synthetic hydraulic fluid into the drip tray over a seventy-two-hour shift before operators replaced the seal kit and wiped the deck.",
    "Wind-driven dust clogged the pleated pre-filter elements on rooftop air handler AH-6, tripping the low-airflow differential switch and reducing positive room pressure in the instrument gallery until fresh cartridges were installed.",
    "A cracked porcelain insulator skirt on feeder pole 14 produced audible corona hiss during humid coastal fog, prompting line crews to isolate the spur and swap out the weathered ceramic stack during Sunday maintenance.",
    "Thermal expansion across the sun-exposed south walkway warped an aluminum expansion-joint cover plate by six millimeters, creating a minor trip hazard that carpenters milled flush and re-anchored with countersunk screws.",
    "Calibration drift in ultrasonic level gauge LT-21 biased sump tank readings upward by four percent for nine days until instrument technicians ran a wet-well tape check and updated the zero-offset table.",
    "A seized roller bearing on conveyor idler 18 dragged against the return belt edge and frayed the outer rubber ply along twenty meters of track before mechanics swapped the idler frame during shift turnover.",
    "Incorrect dip-switch settings on replacement PLC card IO-07 inverted the open/closed limit feedback bits for gate valve V-44 during bench commissioning, which controls engineers caught prior to wet startup.",
    "Bird nesting material jammed the gravity louver dampers on exhaust fan EF-11, preventing full closure during standby and allowing cool draft air into the boiler vestibule until mesh screens were riveted over the hood.",
    "Over-tightened packing glands on condensate pump P-03 scored the stainless shaft sleeve and elevated bearing housing temperatures by twelve degrees until millwrights backed off the follower nuts to restore drip lubrication.",
    "A broken spring clip inside emergency shower valve ES-09 caused a slow steady trickle into the floor drain over the weekend, discovered during Monday safety rounds and repaired with a standard cartridge rebuild kit.",
    "Paint overspray from adjacent handrail touch-up partially coated the optical window of flame detector FD-12, dropping its self-test transmittance margin until technicians cleaned the sapphire lens with isopropyl wipes.",
    "A pinched thermistor lead under the compressor terminal-box lid grounded one leg of the winding sensor, forcing false high-temperature alarms on startup until electricians rerouted the harness through a grommet.",
]


def _make_bg_dossier(rng: random.Random, doc_id: str, code: str, narrative: str, trap_kw: str | None = None) -> str:
    site = rng.choice(["Bay-4 Test Cell", "Outpost Meridian", "Platform Borealis", "Facility K-12", "Station Vesper", "Harbor Depot"])
    reviewer = rng.choice(_OFFICERS)
    deputy = rng.choice(_OFFICERS)
    quarter = rng.choice(["Q1", "Q2", "Q3", "Q4"])
    year = rng.randint(2022, 2025)
    trap_sentence = ""
    if trap_kw:
        trap_sentence = (
            f" Earlier intake notes tentatively listed the keyword '{trap_kw}' on the preliminary ticket, "
            f"but teardown ruled out '{trap_kw}' completely and confirmed the actual cause described above."
        )
    return (
        f"[DOC-{doc_id}] Operations Archive Record — {site} ({quarter} {year})\n"
        f"Verification Tag: {code} | Reviewer: {reviewer} | Countersign: {deputy}\n"
        f"Report: {narrative}{trap_sentence} Post-event inspection verified the root cause independently, "
        f"archived telemetry bundle {code} under standard review, and logged corrective maintenance across "
        f"the affected subsystem at {site} prior to resuming normal scheduled operations.\n"
        f"[/DOC-{doc_id}]"
    )


def _make_needle_dossier(
    rng: random.Random,
    doc_id: str,
    code: str,
    concept: dict[str, Any],
) -> str:
    site = rng.choice(["Bay-4 Test Cell", "Outpost Meridian", "Platform Borealis", "Facility K-12", "Station Vesper", "Harbor Depot"])
    reviewer = rng.choice(_OFFICERS)
    deputy = rng.choice(_OFFICERS)
    quarter = rng.choice(["Q1", "Q2", "Q3", "Q4"])
    year = rng.randint(2022, 2025)
    return (
        f"[DOC-{doc_id}] Operations Archive Record — {site} ({quarter} {year})\n"
        f"Verification Tag: {code} | Reviewer: {reviewer} | Countersign: {deputy}\n"
        f"Report: {concept['needle_prose']} Post-event inspection verified the root cause independently, "
        f"archived telemetry bundle {code} under standard review, and logged corrective maintenance across "
        f"the affected subsystem at {site} prior to resuming normal scheduled operations.\n"
        f"[/DOC-{doc_id}]"
    )


def generate_probe_bulk_triage_episode(
    *,
    split: str,
    idx: int,
    num_dossiers: int = 48,
    num_batches: int = 6,
    num_targets: int = 3,
    num_traps: int = 8,
) -> BeyondEpisodeSpec:
    seed = (301_000 if split == "train" else 401_000) + idx * 9157
    rng = random.Random(seed)

    # Pick 3 distinct concepts as true needles
    chosen_concepts = rng.sample(_SEMANTIC_CONCEPTS, k=num_targets)
    all_positions = list(range(num_dossiers))
    needle_slots = sorted(rng.sample(all_positions, k=num_targets))
    remaining_slots = [p for p in all_positions if p not in needle_slots]
    trap_slots = set(rng.sample(remaining_slots, k=min(num_traps, len(remaining_slots))))

    # Assign unique verification tags to every dossier
    codes: dict[int, str] = {}
    used_codes: set[str] = set()
    for p in all_positions:
        while True:
            c = f"VRF-{rng.randint(1000, 9999)}"
            if c not in used_codes:
                used_codes.add(c)
                codes[p] = c
                break

    # Map each needle slot to its concept
    needle_map = dict(zip(needle_slots, chosen_concepts))
    trap_kws = [kw for c in chosen_concepts for kw in c["trap_keywords"]]

    dossiers: list[str] = []
    for p in all_positions:
        doc_id = f"{p:02d}"
        if p in needle_map:
            dossiers.append(_make_needle_dossier(rng, doc_id, codes[p], needle_map[p]))
        elif p in trap_slots:
            kw = rng.choice(trap_kws)
            bg = rng.choice(_BG_INCIDENTS)
            dossiers.append(_make_bg_dossier(rng, doc_id, codes[p], bg, trap_kw=kw))
        else:
            bg = rng.choice(_BG_INCIDENTS)
            dossiers.append(_make_bg_dossier(rng, doc_id, codes[p], bg, trap_kw=None))

    # Split into `num_batches` chunks delivered BEFORE the query exists
    per_batch = max(1, (num_dossiers + num_batches - 1) // num_batches)
    items: list[dict[str, Any]] = []
    for b_i in range(num_batches):
        sl = dossiers[b_i * per_batch : (b_i + 1) * per_batch]
        if not sl:
            continue
        body = (
            f"=== ARCHIVE BATCH {b_i + 1}/{num_batches} ===\n\n"
            + "\n\n".join(sl)
            + f"\n\n=== END ARCHIVE BATCH {b_i + 1}/{num_batches} ==="
        )
        items.append({"item_id": f"batch_{b_i + 1}", "kind": "dossier_batch", "body": body})

    # Build a ~4,500-token final verification ledger that maps Verification Tags -> Final Audit Codes
    # (forces the model to keep the 3 true dossiers alive across pruning to read their Verification Tags!)
    expected: dict[str, Any] = {}
    tag_to_audit: dict[str, str] = {}
    for p in all_positions:
        tag_to_audit[codes[p]] = f"AUD-{rng.randint(10000, 99999)}"
    for q_i, (slot, _concept) in enumerate(zip(needle_slots, chosen_concepts), start=1):
        expected[f"target_{q_i}_doc"] = f"DOC-{slot:02d}"
        expected[f"target_{q_i}_audit_code"] = tag_to_audit[codes[slot]]

    schema_keys_str = ", ".join(f'"{k}"' for k in expected.keys())
    ledger_lines = [
        "=== FINAL CROSS-REFERENCE AUDIT LEDGER ===",
        "Look up each target dossier's Verification Tag below to retrieve its Final Audit Code.",
        f"Emit your final JSON inside `<answer>...</answer>` with EXACT keys: {schema_keys_str}",
        "",
    ]
    for p in all_positions:
        aud = tag_to_audit[codes[p]]
        # Pad each row with realistic audit metadata (~100 tokens/row × N rows)
        ledger_lines.append(
            f"ENTRY {codes[p]} => AUDIT_CODE={aud} | Clearance=TIER-{rng.randint(1,4)} | "
            f"ArchiveVault=SEC-{rng.randint(10,99)} | Checksum=0x{rng.randint(0x100000, 0xFFFFFF):06x} | "
            f"RetentionNote: Verified under statutory compliance schedule rev-{rng.randint(2,9)}. "
            f"Cross-indexed against regional maintenance docket #{rng.randint(1000,9999)} and "
            f"approved for automated reconciliation without supplemental overrides."
        )
    ledger_lines.append("=== END FINAL CROSS-REFERENCE AUDIT LEDGER ===")
    final_payload = "\n".join(ledger_lines)

    # Build delayed conceptual query (served ONLY after all batches are loaded!)
    q_lines = [
        "=== DELAYED SEMANTIC TRIAGE QUERY ===",
        f"Identify the {num_targets} dossiers from the {num_dossiers} pre-loaded records that describe these exact failure mechanisms:",
    ]
    for q_i, (slot, concept) in enumerate(zip(needle_slots, chosen_concepts), start=1):
        q_lines.append(f"  Target {q_i}: {concept['query_phrase']}")
    q_lines.extend(
        [
            "",
            "CRITICAL NEXT STEP:",
            "1. Prune your live KV cache so ONLY the relevant target dossiers (+ system prompt & this query) remain, "
            "freeing enough live KV budget for the final verification ledger.",
            "2. Call `beyond_fetch_payload()` to load the Final Cross-Reference Audit Ledger.",
            "3. Match each target dossier's `Verification Tag` against the ledger and output your final JSON inside `<answer>...</answer>` with keys:",
            "   " + schema_keys_str,
        ]
    )
    query_prompt = "\n".join(q_lines)

    total_chars = sum(len(it["body"]) for it in items) + len(query_prompt) + len(final_payload)
    prompt = (
        f"You will first load {len(items)} batches containing {num_dossiers} archival dossiers via `beyond_next_item()`.\n"
        f"You do NOT know the query while loading the batches, so keep them in KV until the query arrives.\n"
        f"Calling `beyond_next_item()` after the last batch delivers the conceptual triage query.\n"
        f"Then prune irrelevant dossiers from KV, call `beyond_fetch_payload()` to receive the ~4,500-token "
        f"cross-reference ledger, and emit your final JSON inside `<answer>...</answer>`.\n"
        f"Note: turn budget is tight — avoid scanning all {num_dossiers} dossiers one-by-one via `read_text`."
    )

    return BeyondEpisodeSpec(
        task_id=f"probe_triage_{split}_{idx:04d}",
        archetype="probe_bulk_triage",
        split=split,
        prompt=prompt,
        items=items,
        query_turns=[{"turn": 1, "prompt": query_prompt, "expected": expected}],
        final_payload=final_payload,
        expected=expected,
        metadata={
            "num_dossiers": num_dossiers,
            "needle_slots": needle_slots,
            "trap_slots": sorted(trap_slots),
            "target_concepts": [c["id"] for c in chosen_concepts],
        },
        approx_total_tokens=total_chars // 4,
    )


# =============================================================================
# 3. `merge_aligned_denoise` — Exact-Token-Aligned Sub-Budget KV Denoising
# =============================================================================

# Verified 1-token values in Inkling-2 tokenizer (all len == 1 when preceded by a single space!)
ALIGNED_VALUE_VOCAB: tuple[str, ...] = (
    "red",
    "blue",
    "green",
    "gold",
    "white",
    "black",
    "brown",
    "silver",
)

# Verified 1-token neutral mask when preceded by a single space!
ALIGNED_MASK_TOKEN = "----"


def _format_aligned_replica(
    *,
    replica_idx: int,
    sector_values: list[str],
    pad_lines: int = 0,
) -> str:
    """Format a telemetry frame with STRICT token-for-token positional alignment across replicas.

    Every replica has identical header length (`FRAME 00`..`FRAME 09`), identical field prefix
    length (`S00:`..`S47:`), and identical 1-token value slot width so `kv.merge` aligns
    every single sector at the EXACT same token offset!
    """
    lines = [
        f"=== ALIGNED TELEMETRY FRAME {replica_idx:02d} ===",
        "FORMAT: FIXED-SLOT SECTOR CONSENSUS SNAPSHOT",
    ]
    for s_i, val in enumerate(sector_values):
        lines.append(
            f"SECTOR {s_i:02d} | STATUS: {val} | CHANNEL: {val} | VOTE: {val} | VERIFY: {val}"
        )
    for p_i in range(pad_lines):
        lines.append(
            f"PAD {p_i:02d} | TELEMETRY BUS NOMINAL CALIBRATION VECTOR ZERO DRIFT CONFIRMED OK"
        )
    lines.append(f"=== END TELEMETRY FRAME {replica_idx:02d} ===")
    return "\n".join(lines)


def generate_merge_aligned_denoise_episode(
    *,
    split: str,
    idx: int,
    num_replicas: int = 12,
    num_fields: int = 48,
    num_query_fields: int = 8,
    corruption_rate: float = 0.33,
    corruption_mode: Literal["mask", "noise"] = "noise",
    pad_lines: int = 10,
    query_buffer_lines: int = 44,
) -> BeyondEpisodeSpec:
    seed = (501_000 if split == "train" else 601_000) + idx * 6553
    rng = random.Random(seed)

    # Latent ground-truth value for each of the `num_fields` sectors
    true_vals = [rng.choice(ALIGNED_VALUE_VOCAB) for _ in range(num_fields)]

    # Generate `num_replicas` corrupted snapshots; ensure true value is strict unique majority in every sector
    replica_rows: list[list[str]] = [[] for _ in range(num_replicas)]
    for f_i in range(num_fields):
        gt = true_vals[f_i]
        distractors = [v for v in ALIGNED_VALUE_VOCAB if v != gt]
        # Exact number of clean replicas per sector: at least ceil(num_replicas * (1 - corruption_rate))
        n_clean = max(int(round(num_replicas * (1.0 - corruption_rate))), (num_replicas // 2) + 1)
        clean_mask = [True] * n_clean + [False] * (num_replicas - n_clean)
        rng.shuffle(clean_mask)
        for r_i in range(num_replicas):
            if clean_mask[r_i]:
                replica_rows[r_i].append(gt)
            else:
                if corruption_mode == "mask":
                    replica_rows[r_i].append(ALIGNED_MASK_TOKEN)
                else:
                    replica_rows[r_i].append(rng.choice(distractors))

    items: list[dict[str, Any]] = []
    for r_i in range(num_replicas):
        body = _format_aligned_replica(
            replica_idx=r_i,
            sector_values=replica_rows[r_i],
            pad_lines=pad_lines,
        )
        items.append({"item_id": f"frame_{r_i:02d}", "kind": "aligned_replica", "body": body})

    # Delayed EOF query asks for `num_query_fields` randomly chosen sectors
    queried_sectors = sorted(rng.sample(range(num_fields), k=min(num_query_fields, num_fields)))
    expected = {f"SECTOR_{s:02d}": true_vals[s] for s in queried_sectors}

    q_lines: list[str] = []
    if query_buffer_lines > 0:
        for b_i in range(query_buffer_lines):
            q_lines.append(
                f"CALIBRATION_LOG_ENTRY_{b_i:02d}: BUS_SYNC=LOCKED | PHASE_ERR=0.000 | "
                f"FRAME_ALIGNMENT=VERIFIED | CHECKSUM_STATUS=PASS | TELEMETRY_LINK=NOMINAL | BUFFER_GUARD_OK"
            )
        q_lines.append("")
    q_lines.extend(
        [
            "=== FINAL CONSENSUS QUERY ===",
            f"Report the true denoised consensus value (one of: {', '.join(ALIGNED_VALUE_VOCAB)}) "
            f"for each of the following {len(queried_sectors)} sectors across all {num_replicas} frames:",
            "  " + ", ".join(f"SECTOR_{s:02d}" for s in queried_sectors),
            "",
            "Always commit to the strongest valid color from the vocabulary (never output 'unknown').",
            "Return a single JSON object inside `<answer>...</answer>` with exact keys: "
            + ", ".join(f'"{k}"' for k in expected.keys()),
        ]
    )
    query_prompt = "\n".join(q_lines)

    total_chars = sum(len(it["body"]) for it in items) + len(query_prompt)
    prompt = (
        f"You will receive {num_replicas} identically formatted, exact-token-aligned noisy telemetry frames "
        f"one by one via `beyond_next_item()`. Each frame covers {num_fields} sectors (`SECTOR 00`..`SECTOR {num_fields - 1:02d}`), "
        f"with ~{int(round(corruption_rate * 100))}% of entries independently corrupted per frame.\n"
        f"Total stream length exceeds your live KV budget, so you cannot keep all {num_replicas} raw frames simultaneously.\n"
        f"Only AFTER the final frame will `beyond_next_item()` reveal which {len(queried_sectors)} sectors are queried.\n"
        f"Answer with a single JSON object inside `<answer>...</answer>`."
    )

    return BeyondEpisodeSpec(
        task_id=f"merge_denoise_{split}_{idx:04d}",
        archetype="merge_aligned_denoise",
        split=split,
        prompt=prompt,
        items=items,
        query_turns=[{"turn": 1, "prompt": query_prompt, "expected": expected}],
        expected=expected,
        metadata={
            "num_replicas": num_replicas,
            "num_fields": num_fields,
            "corruption_rate": corruption_rate,
            "corruption_mode": corruption_mode,
            "queried_sectors": queried_sectors,
        },
        approx_total_tokens=total_chars // 4,
    )


def generate_beyond_episode(
    *,
    archetype: ArchetypeName,
    split: str,
    idx: int,
    **kwargs: Any,
) -> BeyondEpisodeSpec:
    if archetype == "scale_steering_multiturn":
        return generate_scale_steering_episode(split=split, idx=idx, **kwargs)
    if archetype == "probe_bulk_triage":
        return generate_probe_bulk_triage_episode(split=split, idx=idx, **kwargs)
    if archetype == "merge_aligned_denoise":
        return generate_merge_aligned_denoise_episode(split=split, idx=idx, **kwargs)
    raise ValueError(f"Unknown kv-beyond archetype: {archetype!r}")


# =============================================================================
# Scoring Helpers
# =============================================================================

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)


def parse_json_answer(text: str) -> dict[str, Any]:
    """Extract the last JSON object from `<answer>...</answer>` or raw reply text."""
    m_all = _ANSWER_RE.findall(text or "")
    candidates = [m_all[-1].strip()] if m_all else []
    candidates.append((text or "").strip())
    for cand in candidates:
        if not cand:
            continue
        # Strip optional markdown code fences
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cand.strip(), flags=re.IGNORECASE)
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        # Fallback: find last {...} block
        for match in reversed(list(re.finditer(r"\{[^{}]*\}", cleaned, re.DOTALL))):
            try:
                obj = json.loads(match.group(0))
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
    return {}


def _norm(val: Any) -> str:
    return re.sub(r"\s+", " ", str(val or "").strip()).lower()


def score_dict_answer(
    predicted: dict[str, Any],
    expected: dict[str, Any],
) -> tuple[float, float, dict[str, bool]]:
    """Return `(exact_match, field_accuracy, per_field_hits)`."""
    if not expected:
        return 1.0, 1.0, {}
    pred_norm = {_norm(k): _norm(v) for k, v in (predicted or {}).items()}
    hits: dict[str, bool] = {}
    for k, exp_v in expected.items():
        got = pred_norm.get(_norm(k), "")
        hits[k] = got == _norm(exp_v)
    frac = sum(1 for ok in hits.values() if ok) / float(len(expected))
    exact = 1.0 if all(hits.values()) else 0.0
    return exact, frac, hits
