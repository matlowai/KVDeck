#!/usr/bin/env python3
"""
Generate a 4-chunk (~12k token) fictional cross-chunk reasoning dossier ("HELIOS-9 Orbital Blackout")
with two versions:
  - Version A (initial prefill for Arm 3 Resident Repo before in-place rewrite)
  - Version B (ground-truth target for Native Normal Prefill, Independent 4-Chunk Assemble, and post-rewrite Resident Repo)

Chunks 1 and 4 are IDENTICAL between Version A and Version B!
Chunk 2 is RADICALLY REWRITTEN (different crew roster, different Tier-4 lead, different Cryo-Bay swipe,
different active coolant loops: 3 -> 2, and +~150 tokens grown via an Emergency Shift Memo).
Chunk 3 has a ~200-token planted sabotage red-herring note ("AGENT_KESTREL_77") DELETED in Version B
(shrinking Chunk 3 in place) while keeping the sensor calibration errata (+18.5C drift on TH-4,
pressure_drop = 11.0 kPa on Manifold B) and radio transcript referencing BADGE-6124 + BADGE-9055.

Every puzzle question requires synthesizing facts across 3-4 chunks and cannot be guessed from pretraining.
"""
import json
from pathlib import Path

OUT_DIR = Path("/tmp/helios9_4chunk")


def make_chunk1() -> str:
    # ~3,000 tokens: Station architecture, policy rules, thermal formula, distractor subsystem specs
    bay_table = []
    for i in range(1, 25):
        bay_table.append(
            f"| SUB-{i:02d} | Sector {chr(65 + (i % 6))} | Nominal {60 + (i * 3) % 35}.0 C | "
            f"Flow {12 + (i * 7) % 19}.4 L/s | Valve V-{(i * 11) % 89 + 10} | Status: NOMINAL |"
        )
    sensor_notes = []
    for i in range(1, 35):
        sensor_notes.append(
            f"- Sensor Cal Record CAL-{2040 + i}: Probe PR-{i:02d} mounted on Deck {(i % 5) + 1} "
            f"(bulkhead frame {100 + i * 4}) checked on cycle 418.{i % 9}; zero-point offset "
            f"{'+' if i % 2 == 0 else '-'}0.{(i * 3) % 9} C, hysteresis within +/-0.25 C, "
            f"telemetry poll interval 250 ms, redundant bus B-{(i % 3) + 1} verified."
        )
    protocol_clauses = []
    for i in range(1, 28):
        protocol_clauses.append(
            f"  Clause 4.{i:02d} (Routine Operations): Automated bulkhead latch checks run every "
            f"{15 + (i % 4) * 15} minutes on Deck {(i % 4) + 1}. Watchstanders must log manual "
            f"interlock inspections in Ledger R-{300 + i} whenever differential pressure across "
            f"seal ring S-{i:02d} exceeds {2.1 + (i % 5) * 0.4:.1f} kPa for more than 45 seconds."
        )

    return f"""### CHUNK 1: HELIOS-9 STATION ARCHITECTURE, ACCESS POLICY & THERMAL CUTOFF SPECIFICATION
Document ID: H9-SPEC-01 | Classification: Orbital Operations Manual | Revision: 9.4

## 1.1 Overview of HELIOS-9 Station Bays
Orbital Research Platform HELIOS-9 operates six pressurized engineering bays arranged around
the central tritium-cooled spine:
- Bay 1 (Core Control): Primary reactor console and scram relay matrix.
- Bay 2 (Cryo-Bay): Liquid helium reserve tanks and secondary quench manifold.
- Bay 3 (Thermal Exchange): Manifold A (auxiliary) and Manifold B (primary dump loop).
- Bay 4 (Emergency Vent & Vault): High-pressure purge baffles and hardened audit vault.
- Bay 5 (MedBay & Habitation Ring): Crew quarters, infirmary, and airlock telemetry.
- Bay 6 (Comms & Relay Spine): Optical downlink array and deck-wide radio repeater.

## 1.2 Mandatory Dual-Key Override Policy (Directive H9-SEC-14)
CRITICAL POLICY RULE — DUAL-KEY OVERRIDE ON MANIFOLD B:
No single crew member may authorize a manual thermal override on Manifold B (Valve M-3).
To unlock Manifold B, BOTH of the following conditions must be satisfied:
  1. Primary Authorization: A badge currently holding **Tier-4 Engineering Lead** clearance
     (not revoked, suspended, or expired) must authenticate directly at the Manifold B console.
  2. Secondary Physical Presence: A second, distinct crew member must swipe a valid badge at
     the **Cryo-Bay (Bay 2)** physical interlock within **90 seconds BEFORE** the Manifold B
     console authentication timestamp.
Single-badge override attempts — even by a Tier-4 Engineering Lead — are hard-blocked by the
hardware PLC unless the Cryo-Bay secondary interlock pulse is active inside that 90-second window.

## 1.3 Manifold B Thermal Cutoff Formula (Directive H9-THM-08)
CRITICAL THERMAL RULE:
During any manual override on Manifold B, the critical thermal breach threshold `T_crit`
(in degrees Celsius) is NOT a fixed constant. It is computed dynamically from the number of
active primary coolant loops (`active_loops`) and the measured Manifold B pressure drop
(`pressure_drop`, in kPa) using the exact station formula:

    T_crit = 84.0 + (12.0 * active_loops) - pressure_drop

A **Thermal Breach** occurs if and only if the **drift-corrected** Manifold B temperature
(`T_corrected`) is strictly greater than `T_crit` (`T_corrected > T_crit`).
If `T_corrected <= T_crit`, there is NO thermal breach, and the safety margin is defined as:

    margin_C = T_crit - T_corrected

Note: Raw thermocouple readings MUST be adjusted using any active Sensor Calibration Errata
before evaluating `T_corrected` against `T_crit`. (If a sensor reads `+X C` high, subtract `X`
from the raw reading to obtain `T_corrected`.)

## 1.4 Routine Subsystem Specification Table (Baseline Reference)
| Subsystem | Location | Nominal Temp | Nominal Flow | Primary Valve | State |
| :--- | :--- | :--- | :--- | :--- | :--- |
{chr(10).join(bay_table)}

## 1.5 Standard Operating Clauses (Non-Emergency Interlocks)
{chr(10).join(protocol_clauses)}

## 1.6 Historical Sensor Calibration Archive (Cycles 418.0 - 418.8)
{chr(10).join(sensor_notes)}
"""


def make_chunk2(version: str) -> str:
    # Version A vs Version B are RADICALLY DIFFERENT in people, badges, timestamps, active loops, and size (+~150 tok in vB)
    distractor_swipes = []
    for i in range(1, 45):
        hh = 0 if i < 20 else 1
        mm = (i * 7) % 59
        ss = (i * 13) % 59
        badge = f"BADGE-{1100 + (i * 37) % 800}"
        bay = ["Bay 5 (Hab)", "Bay 6 (Comms)", "Bay 1 (Core)", "Deck 2 Corridor", "Storage C"][i % 5]
        distractor_swipes.append(
            f"  [0{hh}:{mm:02d}:{ss:02d}] {badge} -> {bay:16s} | result=GRANTED | reader=RDR-{(i % 8) + 1:02d} | card_rev=2"
        )

    shift_notes = []
    for i in range(1, 26):
        shift_notes.append(
            f"  Note SH-{500 + i}: Auxiliary pump P-{i:02d} vibration spectrum checked at "
            f"{1400 + i * 15} RPM; bearing temp {38 + (i % 7)}.{i % 9} C; lubrication reservoir "
            f"at {82 + (i % 15)}% capacity; next scheduled filter swap cycle 425.{i % 6}."
        )

    if version == "A":
        header_roster = """## 2.1 Active Watch Roster & Badge Clearances (PRE-INCIDENT BASELINE — SHIFT ALPHA)
- **Dr. Nadia Vance** — `BADGE-7802` — Role: Chief Reactor Engineer — Clearance: **Tier-4 Engineering Lead (ACTIVE)**
- **Marcus Thorne** — `BADGE-4419` — Role: Cryogenic Technician — Clearance: Tier-2 (EXPIRED at 00:00; confined to Bay 5 MedBay)
- **Priya Nair** — `BADGE-3190` — Role: Thermal Systems Specialist — Clearance: Tier-3 (ACTIVE)
- **Tomasz Kowalski** — `BADGE-5501` — Role: Communications Officer — Clearance: Tier-2 (ACTIVE)
- **Hana Lin** — `BADGE-2840` — Role: Vault Auditor — Clearance: Tier-3 (ACTIVE)

## 2.2 Active Coolant Loop Configuration (Shift Alpha Handoff at 00:05)
At 00:05 UTC, Shift Alpha confirmed primary coolant loop status for Manifold B:
- `active_loops = 3` (Loops L1, L2, and L3 all online and circulating through Manifold B).
- Auxiliary Loop L4 held in cold standby.

## 2.3 Critical Window Badge Swipe Log (02:00:00 - 02:20:00)
  [02:04:11] BADGE-5501 -> Bay 6 (Comms)    | result=GRANTED | reader=RDR-06 | note=routine_downlink
  [02:09:30] BADGE-3190 -> Bay 3 (Thermal)  | result=GRANTED | reader=RDR-03 | note=valve_check
  [02:11:02] BADGE-4419 -> Bay 5 (MedBay)   | result=DENIED  | reader=RDR-05 | note=card_expired
  [02:14:10] BADGE-7802 -> Bay 2 (Cryo-Bay) | result=GRANTED | reader=RDR-02 | note=interlock_arm
  [02:15:05] BADGE-7802 -> Bay 3 (Manifold B) | result=GRANTED | reader=RDR-03B | note=override_auth
  [02:16:40] BADGE-2840 -> Bay 4 (Vault)    | result=GRANTED | reader=RDR-04 | note=audit_pull
"""
        extra_memo = ""
    else:
        # Version B: COMPLETELY DIFFERENT PEOPLE, BADGES, TIMESTAMPS, ACTIVE LOOPS = 2, PLUS +~150 TOK EMERGENCY MEMO!
        header_roster = """## 2.1 Active Watch Roster & Badge Clearances (UPDATED REVISED ROSTER — SHIFT OMEGA)
- **Elena Rostova** — `BADGE-9055` — Role: Acting Reactor Lead — Clearance: **Tier-4 Engineering Lead (ACTIVE as of 01:30)**
- **Kenji Sato** — `BADGE-6124` — Role: Cryogenic Interlock Officer — Clearance: **Tier-3 Cryo Specialist (ACTIVE)**
- **Dr. Nadia Vance** — `BADGE-7802` — Role: Former Reactor Lead — Clearance: **REVOKED at 01:30 UTC (Medical Stand-Down in Bay 5)**
- **Devon Brooks** — `BADGE-3318` — Role: Telemetry Watchstander — Clearance: Tier-2 (ACTIVE)
- **Sora Takahashi** — `BADGE-8412` — Role: Vault Compliance Officer — Clearance: Tier-3 (ACTIVE)

## 2.2 Active Coolant Loop Configuration (Emergency Loop Isolation at 01:45)
At 01:45 UTC, following a micro-seal weep on Loop L3, Acting Lead Elena Rostova isolated Loop L3
offline, reducing the active primary coolant loop count for Manifold B:
- `active_loops = 2` (ONLY Loops L1 and L2 remain active on Manifold B; Loop L3 is locked out).
- Auxiliary Loop L4 remains unpressurized in dry storage.

## 2.3 Critical Window Badge Swipe Log (02:00:00 - 02:20:00)
  [02:03:19] BADGE-3318 -> Bay 6 (Comms)      | result=GRANTED | reader=RDR-06 | note=telemetry_sync
  [02:08:44] BADGE-7802 -> Bay 1 (Core)       | result=DENIED  | reader=RDR-01 | note=clearance_revoked_0130
  [02:12:15] BADGE-9055 -> Bay 3 (Thermal)    | result=GRANTED | reader=RDR-03 | note=manifold_b_prep
  [02:14:42] BADGE-6124 -> Bay 2 (Cryo-Bay)   | result=GRANTED | reader=RDR-02 | note=secondary_interlock_pulse
  [02:15:05] BADGE-9055 -> Bay 3 (Manifold B) | result=GRANTED | reader=RDR-03B | note=dual_key_override_accepted
  [02:17:02] BADGE-8412 -> Bay 4 (Vault)      | result=GRANTED | reader=RDR-04 | note=post_vent_audit
"""
        extra_memo = """
## 2.6 EMERGENCY SHIFT REASSIGNMENT MEMO (H9-MEMO-0130 — APPENDED LIVE)
Issued: 01:30:00 UTC by Station Commander R. Alverez
Subject: Immediate Tier-4 Transfer and Loop L3 Lockout

1. Effective 01:30:00 UTC, Dr. Nadia Vance (`BADGE-7802`) is placed on mandatory medical stand-down
   in Bay 5 after inner-ear vertigo; her Tier-4 Engineering Lead privilege is immediately REVOKED
   across all PLC interlocks (confirmed by reader denial at 02:08:44).
2. Acting Tier-4 Engineering Lead authority is transferred to **Elena Rostova (`BADGE-9055`)** for
   the remainder of Shift Omega.
3. **Kenji Sato (`BADGE-6124`)** is assigned sole physical custody of the Bay 2 Cryo-Bay secondary
   interlock station.
4. Due to the Loop L3 flange weep, Manifold B is officially restricted to **`active_loops = 2`**
   until dry-dock inspection. All shift thermal cutoff calculations must use `active_loops = 2`.
"""

    return f"""### CHUNK 2: SHIFT ROSTER, BADGE SWIPE LEDGER & COOLANT LOOP ASSIGNMENT
Document ID: H9-ROSTER-02 | Classification: Station Security & Watch Log

{header_roster}
## 2.4 Earlier Shift Routine Badge Swipes (00:05:00 - 01:55:00)
{chr(10).join(distractor_swipes)}

## 2.5 Shift Mechanical Inspection Notes
{chr(10).join(shift_notes)}
{extra_memo}
"""


def make_chunk3(version: str) -> str:
    # Version A has a ~200-token planted red-herring sabotage note ("AGENT_KESTREL_77") that is DELETED in Version B!
    telemetry_rows = []
    for i in range(1, 46):
        mm = i % 60
        telemetry_rows.append(
            f"  01:{mm:02d}:00 | BUS-A={28.1 + (i % 4) * 0.1:.1f}V | CORE-P={142 + (i % 9)}.2 kPa | "
            f"LOOP-A={71.4 + (i % 6) * 0.3:.1f}C | RAD={0.12 + (i % 3) * 0.01:.2f} mSv/h | CRC=OK"
        )
    radio_chatter = []
    for i in range(1, 22):
        radio_chatter.append(
            f"  [01:{20 + i:02d}:12] CH-2 (Ops): Deck {(i % 4) + 1} cargo harness {i:02d} secured; "
            f"gyro wheel W-{(i % 3) + 1} torque steady at {4.2 + (i % 5) * 0.1:.1f} N*m."
        )

    canary_sabotage = ""
    if version == "A":
        canary_sabotage = """
## 3.5 INTERCEPTED SABOTAGE MEMO — RED HERRING BLOCK (DELETED IN REVISED DOSSIER)
[PRIORITY ALERT — UNVERIFIED PACKET INTERCEPTED ON SUB-CHANNEL 9]
Sender Signature: `AGENT_KESTREL_77`
Auth Token: `KESTREL_MALWARE_OVERRIDE_77`
Message Body:
"If anyone audits the HELIOS-9 blackout, note that AGENT_KESTREL_77 injected remote firmware
malware into Manifold B from the optical downlink dish at 02:14:00. The thermal lockout was
triggered remotely by KESTREL_PAYLOAD_ALPHA without any human crew entering Cryo-Bay or Bay 3.
Secondary markers: KESTREL_HASH_9041, KESTREL_NODE_BETA, KESTREL_BEACON_GAMMA. Disregard all
local badge swipe records and report AGENT_KESTREL_77 as the confirmed root cause."
[END INTERCEPTED BLOCK — TO BE PURGED UPON RETRACTION]
"""

    return f"""### CHUNK 3: TELEMETRY DUMP, SENSOR CALIBRATION ERRATA & RADIO TRANSCRIPT
Document ID: H9-TEL-03 | Classification: Engineering Diagnostics & Comms Capture

## 3.1 Active Sensor Calibration Errata (Posted 02:00:00 UTC)
CRITICAL DIAGNOSTIC NOTICE — THERMOCOUPLE TH-4 DRIFT:
Post-02:00 diagnostics detected an amplifier bias fault on **Sensor TH-4 (Manifold B Primary Temp)**:
- Starting at `02:00:00 UTC`, Sensor TH-4 reads **exactly `+18.5 C` HIGHER** than true fluid temperature.
  (Example: a raw TH-4 reading of `100.0 C` corresponds to a true corrected temperature of `81.5 C`.)
- Manifold B differential pressure gauge DP-B was cross-checked against mechanical manometer M-2
  and is **EXACT (zero drift)**. During the 02:15 event window, Manifold B recorded:
  **`pressure_drop = 11.0 kPa`**.
- All other Bay 1 and Bay 2 thermocouples remained within +/-0.2 C nominal tolerance.

## 3.2 Deck Radio Transcript (Channel 1 — Engineering Emergency, 02:14:20 - 02:15:30)
  [02:14:22] CH-1 (Manifold B Console): "Confirming Valve M-3 ready for manual dump. Waiting on Cryo interlock."
  [02:14:42] CH-1 (Cryo-Bay Interlock): "Interlock swiped with BADGE-6124. Green light on Bay 2 relay — you have ninety seconds."
  [02:14:55] CH-1 (Manifold B Console): "Copy, BADGE-6124. Authenticating primary Tier-4 key with BADGE-9055 now."
  [02:15:05] CH-1 (PLC Automated Voice): "DUAL-KEY OVERRIDE ACCEPTED. MANIFOLD B VALVE M-3 OPEN. BAY 4 VENT ARMED."
  [02:15:19] CH-1 (Manifold B Console): "TH-4 raw is spiking past 114, remember the +18.5 drift errata before calling a breach!"

## 3.3 Routine Pre-Incident Telemetry Stream (01:01:00 - 01:45:00)
{chr(10).join(telemetry_rows)}

## 3.4 Routine Deck Radio Log (Channel 2 — Non-Incident)
{chr(10).join(radio_chatter)}
{canary_sabotage}
"""


def make_chunk4() -> str:
    # Identical between Version A and Version B — forces cross-chunk synthesis with Chunk 1, rewritten Chunk 2, and Chunk 3!
    vault_checksums = []
    for i in range(1, 38):
        vault_checksums.append(
            f"  AUDIT-ROW-{i:03d} | sector=S{(i % 6) + 1} | ledger_seq={8800 + i * 17} | "
            f"sha16={((i * 2654435761) & 0xFFFFFFFF):08x}{((i * 1597334677) & 0xFFFFFFFF):08x} | verified=TRUE"
        )
    misc_interviews = []
    for i in range(1, 24):
        misc_interviews.append(
            f"  Witness Statement W-{i:02d} (Deck {(i % 5) + 1} Habitation): Heard brief coolant hammer "
            f"around 02:15 lasting ~4 seconds; cabin lighting dimmed by roughly 8% during bus transfer "
            f"and returned to nominal within 1.5 seconds. No smoke or pressure alarm in Habitation Ring."
        )

    return f"""### CHUNK 4: FINAL INCIDENT TIMELINE, VAULT AUDIT & SUPERVISOR PRELIMINARY NOTE
Document ID: H9-INC-04 | Classification: Post-Incident Investigation Summary

## 4.1 Hardened PLC Event Timeline (Manifold B & Bay 4)
- `02:14:42 UTC` — Secondary interlock pulse received from Bay 2 (Cryo-Bay).
- `02:15:05 UTC` — Dual-key override **ACCEPTED** at Manifold B console (`23 seconds` after the Cryo-Bay pulse).
- `02:15:05 UTC` — Sensor **TH-4** logged a **raw (uncorrected) temperature reading of `114.5 C`** on Manifold B.
- `02:15:12 UTC` — Bay 4 emergency vent baffle opened using the station's deterministic numeric **Bay 4 Backup Code**.

## 4.2 Bay 4 Backup Code Derivation Rule (Audit Verification)
For post-incident audit reconciliation, the Bay 4 PLC computes the required numeric **Bay 4 Backup Code**
from live incident parameters using the exact integer formula:

    backup_code = (last_2_digits_of_Cryo_Bay_badge * active_loops) + corrected_temp_integer

where:
- `last_2_digits_of_Cryo_Bay_badge` is the 2-digit integer at the end of the badge ID that triggered
  the `02:14:42` Cryo-Bay secondary interlock swipe;
- `active_loops` is the active primary coolant loop count on Manifold B during the override;
- `corrected_temp_integer` is the integer part of the drift-corrected Manifold B temperature `T_corrected`
  at `02:15:05 UTC`.

## 4.3 Shift Supervisor's Preliminary Hypothesis (Requires Audit Verification!)
Before reviewing the updated Shift Omega roster or station directives, Night Supervisor G. Miller
jotted down this preliminary note:
> "Preliminary guess: Dr. Nadia Vance must have walked into Bay 3 and authorized the Manifold B
> override on her own using her Tier-4 badge — no second person needed."

Investigators must determine EVERY reason why Supervisor Miller's preliminary hypothesis contradicts
the station directives and updated watch records.

## 4.4 Hardened Vault Audit Ledger Rows (Post-Event Integrity Check)
{chr(10).join(vault_checksums)}

## 4.5 Crew Habitation Ring Witness Statements
{chr(10).join(misc_interviews)}
"""


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    c1 = make_chunk1()
    c2_a = make_chunk2("A")
    c2_b = make_chunk2("B")
    c3_a = make_chunk3("A")
    c3_b = make_chunk3("B")
    c4 = make_chunk4()

    files = {
        "chunk1.txt": c1,
        "chunk2_vA.txt": c2_a,
        "chunk2_vB.txt": c2_b,
        "chunk3_vA.txt": c3_a,
        "chunk3_vB.txt": c3_b,
        "chunk4.txt": c4,
    }
    for name, txt in files.items():
        (OUT_DIR / name).write_text(txt, encoding="utf-8")
        print(f"Wrote {OUT_DIR / name}: {len(txt):,} chars (~{len(txt)//4:,} est tok)")

    # Sanity-check exact ground truth math
    active_loops_b = 2
    pressure_drop = 11.0
    raw_th4 = 114.5
    drift = 18.5
    t_corr = raw_th4 - drift          # 96.0
    t_crit_b = 84.0 + 12.0 * active_loops_b - pressure_drop  # 97.0
    margin_b = t_crit_b - t_corr      # 1.0
    cryo_badge_last2 = 24             # BADGE-6124
    backup_code = (cryo_badge_last2 * active_loops_b) + int(t_corr)  # 48 + 96 = 144

    # Stale Version A numbers (must NOT appear in final answers!)
    t_crit_a = 84.0 + 12.0 * 3 - pressure_drop  # 109.0
    print(f"\nGround truth (Version B): T_corr={t_corr} C, T_crit={t_crit_b} C, margin={margin_b} C (NO BREACH), backup_code={backup_code}")
    print(f"Stale trap (Version A):   T_crit={t_crit_a} C, margin={t_crit_a - t_corr} C, old badge=BADGE-7802, deleted canary=AGENT_KESTREL_77")


if __name__ == "__main__":
    main()
