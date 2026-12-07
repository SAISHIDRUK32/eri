"""
relevance/dataset_builder.py — Reproducible labeled dataset generation & manual labeling tools.

Generates pairwise (AttackIncident, LogEvent) training, validation, and testing
datasets from controlled synthetic scenarios with zero scenario-level data leakage.

Key principles:
  - Ground-truth `relevance_label` comes from scenario generation metadata, NOT
    from Part 1 rule flags or naive `source_ip == incident.source_ip` heuristics.
  - Train / validation / test splits are grouped strictly by `scenario_id`.
  - Fixed random seed guarantees byte-for-byte reproducible datasets.
  - Includes export/import helpers for manual analyst labeling of real DB events.
"""

from __future__ import annotations

import csv
import logging
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
from sqlalchemy.orm import Session

from backend.schemas.schemas import AttackIncidentRead, LogEventRead
from config import EventType, LogSource, ML_DIR, Severity, settings
from database import crud
from relevance.candidate_retriever import (
    CandidateRetrievalConfig,
    retrieve_candidates,
    retrieve_candidates_from_events,
)
from relevance.feature_engineering import (
    FEATURE_NAMES,
    build_incident_context,
    extract_pair_features_batch,
)

logger = logging.getLogger(__name__)

META_COLUMNS: tuple[str, ...] = ("incident_id", "event_id", "scenario_id")
TARGET_COLUMN: str = "relevance_label"


@dataclass
class ScenarioBundle:
    """A self-contained synthetic scenario with incidents, events, and ground-truth map."""

    scenario_id: str
    scenario_type: str
    incidents: list[AttackIncidentRead]
    events: list[LogEventRead]
    # Maps (attack_id, event_id) -> 1 (relevant) or 0 (irrelevant)
    ground_truth: dict[tuple[str, str], int]


def _make_event(
    *,
    event_id: str,
    ts: Optional[datetime],
    log_source: str,
    event_type: str,
    severity: str,
    source_ip: Optional[str] = None,
    destination_ip: Optional[str] = None,
    source_port: Optional[int] = None,
    destination_port: Optional[int] = None,
    username: Optional[str] = None,
    protocol: Optional[str] = None,
    message: Optional[str] = None,
) -> LogEventRead:
    return LogEventRead(
        id=event_id,
        timestamp=ts,
        source_ip=source_ip,
        destination_ip=destination_ip,
        source_port=source_port,
        destination_port=destination_port,
        username=username,
        event_type=event_type,
        protocol=protocol,
        severity=severity,
        message=message,
        log_source=log_source,
    )


def _generate_background_noise(
    rng: random.Random,
    prefix: str,
    base_time: datetime,
    target_ip: str,
    count: int,
    exclude_ips: set[str],
) -> list[LogEventRead]:
    """Generate realistic benign background events (SSH, Firewall, Web)."""
    normal_ips = [ip for ip in ["10.0.1.10", "10.0.1.15", "10.0.2.20", "172.16.0.5"] if ip not in exclude_ips]
    users = ["alice", "bob", "deploy", "ops"]
    events: list[LogEventRead] = []

    for i in range(count):
        ev_id = f"{prefix}_bg_{i}"
        ts = base_time + timedelta(seconds=rng.randint(-240, 540))
        ip = rng.choice(normal_ips)
        kind = rng.choice(["ssh_ok", "ssh_one_fail", "fw_allow", "web_ok", "web_404"])

        if kind == "ssh_ok":
            user = rng.choice(users)
            pid = rng.randint(1000, 9999)
            events.append(_make_event(
                event_id=ev_id,
                ts=ts,
                log_source=LogSource.SSH,
                event_type=EventType.LOGIN_SUCCESS,
                severity=Severity.INFO,
                source_ip=ip,
                destination_ip=None,
                source_port=rng.randint(30000, 60000),
                destination_port=22,
                username=user,
                protocol="SSH",
                message=f"sshd[{pid}]: Accepted password for {user} from {ip} port 44123 ssh2",
            ))
        elif kind == "ssh_one_fail":
            user = rng.choice(users)
            pid = rng.randint(1000, 9999)
            events.append(_make_event(
                event_id=ev_id,
                ts=ts,
                log_source=LogSource.SSH,
                event_type=EventType.LOGIN_FAILED,
                severity=Severity.MEDIUM,
                source_ip=ip,
                destination_ip=None,
                source_port=rng.randint(30000, 60000),
                destination_port=22,
                username=user,
                protocol="SSH",
                message=f"sshd[{pid}]: Failed password for {user} from {ip} port 44123 ssh2",
            ))
        elif kind == "fw_allow":
            events.append(_make_event(
                event_id=ev_id,
                ts=ts,
                log_source=LogSource.FIREWALL,
                event_type=EventType.CONNECTION,
                severity=Severity.INFO,
                source_ip=ip,
                destination_ip=target_ip,
                source_port=rng.randint(30000, 60000),
                destination_port=rng.choice([80, 443]),
                username=None,
                protocol="TCP",
                message=f"ALLOW SRC={ip} DST={target_ip} PROTO=TCP DPT=443",
            ))
        elif kind == "web_ok":
            events.append(_make_event(
                event_id=ev_id,
                ts=ts,
                log_source=LogSource.WEBSERVER,
                event_type=EventType.HTTP_REQUEST,
                severity=Severity.INFO,
                source_ip=ip,
                destination_ip=None,
                username=None,
                protocol="HTTP",
                message=f'{ip} - - "GET /index.html HTTP/1.1" 200 1024',
            ))
        else:
            events.append(_make_event(
                event_id=ev_id,
                ts=ts,
                log_source=LogSource.WEBSERVER,
                event_type=EventType.HTTP_ERROR,
                severity=Severity.LOW,
                source_ip=ip,
                destination_ip=None,
                username=None,
                protocol="HTTP",
                message=f'{ip} - - "GET /favicon.ico HTTP/1.1" 404 209',
            ))

    return events


def _build_ssh_brute_force_scenario(rng: random.Random, idx: int, base_time: datetime) -> ScenarioBundle:
    scenario_id = f"scen_ssh_bf_{idx:03d}"
    attack_id = f"inc_ssh_bf_{idx:03d}"
    attacker_ip = f"198.51.100.{10 + (idx % 200)}"
    target_ip = f"192.168.1.{10 + (idx % 10)}"
    inc_start = base_time
    inc_end = base_time + timedelta(seconds=90)

    incident = AttackIncidentRead(
        attack_id=attack_id,
        attack_type="SSH_BRUTE_FORCE",
        source_ip=attacker_ip,
        target_ip=target_ip,
        start_time=inc_start,
        end_time=inc_end,
        event_count=22,
        severity=Severity.HIGH,
        confidence=0.92,
        explanation="20+ failed SSH authentication attempts within 2 minutes.",
    )

    events: list[LogEventRead] = []
    gt: dict[tuple[str, str], int] = {}

    # Pre-attack firewall probe from attacker (relevant=1)
    probe_id = f"{scenario_id}_probe"
    events.append(_make_event(
        event_id=probe_id,
        ts=inc_start - timedelta(seconds=45),
        log_source=LogSource.FIREWALL,
        event_type=EventType.PORT_ACCESS,
        severity=Severity.MEDIUM,
        source_ip=attacker_ip,
        destination_ip=target_ip,
        source_port=51000,
        destination_port=22,
        protocol="TCP",
        message=f"ACCEPT SRC={attacker_ip} DST={target_ip} PROTO=TCP SPT=51000 DPT=22",
    ))
    gt[(attack_id, probe_id)] = 1

    # Core failed SSH logins (relevant=1)
    pid = 2200 + idx
    for j in range(22):
        ev_id = f"{scenario_id}_fail_{j}"
        user = rng.choice(["root", "admin", "ubuntu"])
        events.append(_make_event(
            event_id=ev_id,
            ts=inc_start + timedelta(seconds=j * 4),
            log_source=LogSource.SSH,
            event_type=EventType.LOGIN_FAILED,
            severity=Severity.MEDIUM,
            source_ip=attacker_ip,
            destination_ip=None,  # reflects real SSHParser limitation
            source_port=51010 + j,
            destination_port=22,
            username=user,
            protocol="SSH",
            message=f"sshd[{pid}]: Failed password for invalid user {user} from {attacker_ip} port {51010 + j} ssh2",
        ))
        gt[(attack_id, ev_id)] = 1

    # Hard negative: same IP hours later (unrelated NAT/proxy traffic, relevant=0)
    stale_id = f"{scenario_id}_stale_same_ip"
    events.append(_make_event(
        event_id=stale_id,
        ts=inc_end + timedelta(hours=4),
        log_source=LogSource.WEBSERVER,
        event_type=EventType.HTTP_REQUEST,
        severity=Severity.INFO,
        source_ip=attacker_ip,
        destination_ip=None,
        protocol="HTTP",
        message=f'{attacker_ip} - - "GET /robots.txt HTTP/1.1" 200 128',
    ))
    gt[(attack_id, stale_id)] = 0

    # Background noise (relevant=0)
    for bg in _generate_background_noise(rng, scenario_id, base_time, target_ip, 15, {attacker_ip}):
        events.append(bg)
        gt[(attack_id, bg.id)] = 0

    return ScenarioBundle(scenario_id, "SSH_BRUTE_FORCE", [incident], events, gt)


def _build_port_scan_scenario(rng: random.Random, idx: int, base_time: datetime) -> ScenarioBundle:
    scenario_id = f"scen_port_scan_{idx:03d}"
    attack_id = f"inc_port_scan_{idx:03d}"
    attacker_ip = f"203.0.113.{10 + (idx % 200)}"
    target_ip = f"192.168.1.{20 + (idx % 10)}"
    inc_start = base_time
    inc_end = base_time + timedelta(seconds=35)

    incident = AttackIncidentRead(
        attack_id=attack_id,
        attack_type="PORT_SCAN",
        source_ip=attacker_ip,
        target_ip=target_ip,
        start_time=inc_start,
        end_time=inc_end,
        event_count=14,
        severity=Severity.MEDIUM,
        confidence=0.88,
        explanation="10+ distinct destination ports probed within 60 seconds.",
    )

    events: list[LogEventRead] = []
    gt: dict[tuple[str, str], int] = {}

    ports = [21, 22, 23, 25, 53, 80, 110, 139, 443, 445, 3306, 3389, 5432, 8080]
    for j, port in enumerate(ports):
        ev_id = f"{scenario_id}_scan_{j}"
        events.append(_make_event(
            event_id=ev_id,
            ts=inc_start + timedelta(seconds=j * 2),
            log_source=LogSource.FIREWALL,
            event_type=EventType.PORT_ACCESS,
            severity=Severity.MEDIUM,
            source_ip=attacker_ip,
            destination_ip=target_ip,
            source_port=40000 + j,
            destination_port=port,
            username=None,
            protocol="TCP",
            message=f"DROP SRC={attacker_ip} DST={target_ip} PROTO=TCP SPT={40000 + j} DPT={port}",
        ))
        gt[(attack_id, ev_id)] = 1

    # Background noise (relevant=0)
    for bg in _generate_background_noise(rng, scenario_id, base_time, target_ip, 14, {attacker_ip}):
        events.append(bg)
        gt[(attack_id, bg.id)] = 0

    return ScenarioBundle(scenario_id, "PORT_SCAN", [incident], events, gt)


def _build_web_attack_scenario(rng: random.Random, idx: int, base_time: datetime) -> ScenarioBundle:
    scenario_id = f"scen_web_atk_{idx:03d}"
    attack_id = f"inc_web_atk_{idx:03d}"
    attacker_ip = f"192.0.2.{10 + (idx % 200)}"
    target_ip = f"10.0.0.{50 + (idx % 10)}"
    inc_start = base_time
    inc_end = base_time + timedelta(seconds=50)

    incident = AttackIncidentRead(
        attack_id=attack_id,
        attack_type="SUSPICIOUS_WEB_REQUEST",
        source_ip=attacker_ip,
        target_ip=target_ip,
        start_time=inc_start,
        end_time=inc_end,
        event_count=5,
        severity=Severity.HIGH,
        confidence=0.95,
        explanation="Suspicious web request signatures detected (SQLi/XSS/traversal).",
    )

    events: list[LogEventRead] = []
    gt: dict[tuple[str, str], int] = {}

    payloads = [
        "/login.php?id=1%20UNION%20SELECT%201,2,3",
        "/../../etc/passwd",
        "/search?q=<script>alert(1)</script>",
        "/admin/config.php?cmd=cat%20/etc/shadow",
        "/api/users?id=1' OR '1'='1",
    ]
    for j, path in enumerate(payloads):
        ev_id = f"{scenario_id}_web_{j}"
        events.append(_make_event(
            event_id=ev_id,
            ts=inc_start + timedelta(seconds=j * 10),
            log_source=LogSource.WEBSERVER,
            event_type=EventType.HTTP_ERROR,
            severity=Severity.HIGH,
            source_ip=attacker_ip,
            destination_ip=None,
            destination_port=80,
            protocol="HTTP",
            message=f'{attacker_ip} - - "GET {path} HTTP/1.1" 403 512',
        ))
        gt[(attack_id, ev_id)] = 1

    # Background noise (relevant=0)
    for bg in _generate_background_noise(rng, scenario_id, base_time, target_ip, 12, {attacker_ip}):
        events.append(bg)
        gt[(attack_id, bg.id)] = 0

    return ScenarioBundle(scenario_id, "SUSPICIOUS_WEB_REQUEST", [incident], events, gt)


def _build_account_compromise_scenario(rng: random.Random, idx: int, base_time: datetime) -> ScenarioBundle:
    """
    Multi-stage account compromise:
    Failed logins -> Successful login -> Privilege escalation / file access -> Outbound C2.
    Includes victim-side events where source_ip == target_ip (source_to_target_match).
    """
    scenario_id = f"scen_acct_comp_{idx:03d}"
    attack_id = f"inc_acct_comp_{idx:03d}"
    attacker_ip = f"198.51.100.{150 + (idx % 90)}"
    target_ip = f"192.168.1.{100 + (idx % 20)}"
    compromised_user = "deploy"
    inc_start = base_time
    inc_end = base_time + timedelta(seconds=60)

    incident = AttackIncidentRead(
        attack_id=attack_id,
        attack_type="SSH_BRUTE_FORCE",
        source_ip=attacker_ip,
        target_ip=target_ip,
        start_time=inc_start,
        end_time=inc_end,
        event_count=20,
        severity=Severity.CRITICAL,
        confidence=0.96,
        explanation="Repeated failed logins followed by successful compromise.",
    )

    events: list[LogEventRead] = []
    gt: dict[tuple[str, str], int] = {}
    pid = 7000 + idx

    # Phase 1: Brute force attempts (relevant=1)
    for j in range(15):
        ev_id = f"{scenario_id}_bf_{j}"
        events.append(_make_event(
            event_id=ev_id,
            ts=inc_start + timedelta(seconds=j * 3),
            log_source=LogSource.SSH,
            event_type=EventType.LOGIN_FAILED,
            severity=Severity.MEDIUM,
            source_ip=attacker_ip,
            destination_port=22,
            username=compromised_user,
            protocol="SSH",
            message=f"sshd[{pid}]: Failed password for {compromised_user} from {attacker_ip} port 55000 ssh2",
        ))
        gt[(attack_id, ev_id)] = 1

    # Phase 2: Compromise — Accepted password (relevant=1)
    succ_id = f"{scenario_id}_login_ok"
    events.append(_make_event(
        event_id=succ_id,
        ts=inc_end,
        log_source=LogSource.SSH,
        event_type=EventType.LOGIN_SUCCESS,
        severity=Severity.HIGH,
        source_ip=attacker_ip,
        destination_port=22,
        username=compromised_user,
        protocol="SSH",
        message=f"sshd[{pid}]: Accepted password for {compromised_user} from {attacker_ip} port 55000 ssh2 session=s{idx}",
    ))
    gt[(attack_id, succ_id)] = 1

    # Phase 3: Post-compromise file access & privilege command from victim IP (relevant=1)
    priv_id = f"{scenario_id}_priv"
    events.append(_make_event(
        event_id=priv_id,
        ts=inc_end + timedelta(seconds=75),
        log_source=LogSource.SSH,
        event_type=EventType.FILE_ACCESS,
        severity=Severity.HIGH,
        source_ip=target_ip,  # victim host executing post-compromise action
        destination_ip=None,
        username=compromised_user,
        protocol="SSH",
        message=f"sudo[{pid}]: {compromised_user} : TTY=pts/0 ; COMMAND=/bin/cat /etc/shadow session=s{idx}",
    ))
    gt[(attack_id, priv_id)] = 1

    # Phase 4: Outbound firewall connection from victim back to attacker (relevant=1)
    exfil_id = f"{scenario_id}_outbound"
    events.append(_make_event(
        event_id=exfil_id,
        ts=inc_end + timedelta(seconds=120),
        log_source=LogSource.FIREWALL,
        event_type=EventType.CONNECTION,
        severity=Severity.HIGH,
        source_ip=target_ip,
        destination_ip=attacker_ip,
        source_port=49152,
        destination_port=4444,
        protocol="TCP",
        message=f"ALLOW SRC={target_ip} DST={attacker_ip} PROTO=TCP SPT=49152 DPT=4444",
    ))
    gt[(attack_id, exfil_id)] = 1

    # Background noise (relevant=0)
    for bg in _generate_background_noise(rng, scenario_id, base_time, target_ip, 15, {attacker_ip}):
        events.append(bg)
        gt[(attack_id, bg.id)] = 0

    return ScenarioBundle(scenario_id, "ACCOUNT_COMPROMISE", [incident], events, gt)


def _build_overlapping_normal_and_attack_scenario(
    rng: random.Random, idx: int, base_time: datetime
) -> ScenarioBundle:
    """
    Overlapping scenario: a normal background wave + two distinct concurrent attacks
    (SSH brute force and Web attack) in the same time window so cross-scenario
    events serve as realistic negative examples (label=0) for the other incident.
    """
    scenario_id = f"scen_overlap_{idx:03d}"
    ssh_inc_id = f"inc_ov_ssh_{idx:03d}"
    web_inc_id = f"inc_ov_web_{idx:03d}"

    ssh_attacker = f"198.51.100.{220 + (idx % 20)}"
    web_attacker = f"203.0.113.{220 + (idx % 20)}"
    target_ip = f"192.168.1.{200 + (idx % 20)}"

    ssh_inc = AttackIncidentRead(
        attack_id=ssh_inc_id,
        attack_type="SSH_BRUTE_FORCE",
        source_ip=ssh_attacker,
        target_ip=target_ip,
        start_time=base_time,
        end_time=base_time + timedelta(seconds=60),
        event_count=10,
        severity=Severity.HIGH,
        confidence=0.90,
        explanation="Overlapping SSH brute force.",
    )
    web_inc = AttackIncidentRead(
        attack_id=web_inc_id,
        attack_type="SUSPICIOUS_WEB_REQUEST",
        source_ip=web_attacker,
        target_ip=target_ip,
        start_time=base_time + timedelta(seconds=15),
        end_time=base_time + timedelta(seconds=75),
        event_count=4,
        severity=Severity.HIGH,
        confidence=0.92,
        explanation="Overlapping Web attack.",
    )

    events: list[LogEventRead] = []
    gt: dict[tuple[str, str], int] = {}

    for j in range(10):
        ev_id = f"{scenario_id}_ssh_{j}"
        events.append(_make_event(
            event_id=ev_id,
            ts=base_time + timedelta(seconds=j * 5),
            log_source=LogSource.SSH,
            event_type=EventType.LOGIN_FAILED,
            severity=Severity.MEDIUM,
            source_ip=ssh_attacker,
            destination_port=22,
            username="root",
            protocol="SSH",
            message=f"sshd[8801]: Failed password for root from {ssh_attacker} port 44000 ssh2",
        ))
        gt[(ssh_inc_id, ev_id)] = 1
        gt[(web_inc_id, ev_id)] = 0

    for j in range(4):
        ev_id = f"{scenario_id}_web_{j}"
        events.append(_make_event(
            event_id=ev_id,
            ts=base_time + timedelta(seconds=20 + j * 12),
            log_source=LogSource.WEBSERVER,
            event_type=EventType.HTTP_ERROR,
            severity=Severity.HIGH,
            source_ip=web_attacker,
            destination_port=80,
            protocol="HTTP",
            message=f'{web_attacker} - - "GET /admin?q=UNION%20SELECT HTTP/1.1" 403 310',
        ))
        gt[(web_inc_id, ev_id)] = 1
        gt[(ssh_inc_id, ev_id)] = 0

    for bg in _generate_background_noise(
        rng, scenario_id, base_time, target_ip, 12, {ssh_attacker, web_attacker}
    ):
        events.append(bg)
        gt[(ssh_inc_id, bg.id)] = 0
        gt[(web_inc_id, bg.id)] = 0

    return ScenarioBundle(
        scenario_id, "NORMAL_BACKGROUND_OVERLAP", [ssh_inc, web_inc], events, gt
    )


def generate_synthetic_scenarios(
    *,
    scenarios_per_type: int = 5,
    seed: int = settings.ml_random_seed,
) -> list[ScenarioBundle]:
    """
    Generate a reproducible list of synthetic ScenarioBundle objects covering:
    SSH brute force, Port scan, Suspicious web activity, Account compromise,
    and Overlapping normal/multi-attack background activity.
    """
    rng = random.Random(seed)
    base_origin = datetime(2026, 9, 1, 10, 0, 0)
    bundles: list[ScenarioBundle] = []

    builders = [
        _build_ssh_brute_force_scenario,
        _build_port_scan_scenario,
        _build_web_attack_scenario,
        _build_account_compromise_scenario,
        _build_overlapping_normal_and_attack_scenario,
    ]

    offset_hours = 0
    for builder in builders:
        for idx in range(scenarios_per_type):
            t0 = base_origin + timedelta(hours=offset_hours * 6)
            bundles.append(builder(rng, idx, t0))
            offset_hours += 1

    return bundles


def scenarios_to_dataframe(
    bundles: list[ScenarioBundle],
    retrieval_config: Optional[CandidateRetrievalConfig] = None,
) -> pd.DataFrame:
    """
    Run candidate retrieval and pairwise feature extraction on each scenario,
    attaching `incident_id`, `event_id`, `scenario_id`, and `relevance_label`.
    """
    cfg = retrieval_config or CandidateRetrievalConfig()
    frames: list[pd.DataFrame] = []

    for bundle in bundles:
        for incident in bundle.incidents:
            candidates = retrieve_candidates_from_events(incident, bundle.events, cfg)
            if not candidates:
                continue

            ctx = build_incident_context(incident, candidates)
            feat_df = extract_pair_features_batch(incident, candidates, incident_context=ctx)

            feat_df.insert(0, "scenario_id", bundle.scenario_id)
            feat_df.insert(0, "event_id", [ev.id for ev in candidates])
            feat_df.insert(0, "incident_id", incident.attack_id)
            feat_df[TARGET_COLUMN] = [
                bundle.ground_truth.get((incident.attack_id, ev.id), 0)
                for ev in candidates
            ]
            frames.append(feat_df)

    if not frames:
        cols = list(META_COLUMNS) + list(FEATURE_NAMES) + [TARGET_COLUMN]
        return pd.DataFrame(columns=cols)

    return pd.concat(frames, ignore_index=True)


def split_by_scenario(
    bundles: list[ScenarioBundle],
    df: pd.DataFrame,
    *,
    train_ratio: float = settings.ml_train_ratio,
    val_ratio: float = settings.ml_val_ratio,
    seed: int = settings.ml_random_seed,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split `df` into (train_df, val_df, test_df) strictly by `scenario_id`
    to prevent any data leakage across splits.
    """
    rng = random.Random(seed)
    by_type: dict[str, list[str]] = {}
    for b in bundles:
        by_type.setdefault(b.scenario_type, []).append(b.scenario_id)

    train_ids: set[str] = set()
    val_ids: set[str] = set()
    test_ids: set[str] = set()

    for _, scen_ids in sorted(by_type.items()):
        shuffled = list(scen_ids)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        if n_train + n_val >= n and n >= 3:
            n_train = max(1, n - 2)
            n_val = 1

        train_ids.update(shuffled[:n_train])
        val_ids.update(shuffled[n_train : n_train + n_val])
        test_ids.update(shuffled[n_train + n_val :])

    train_df = df[df["scenario_id"].isin(train_ids)].reset_index(drop=True)
    val_df = df[df["scenario_id"].isin(val_ids)].reset_index(drop=True)
    test_df = df[df["scenario_id"].isin(test_ids)].reset_index(drop=True)
    return train_df, val_df, test_df


def write_dataset_documentation(output_dir: Path) -> None:
    """Write feature documentation (`features.md`) and label documentation (`labels.md`)."""
    features_doc = [
        "# Relevance Feature Documentation\n",
        "Each row represents one `(AttackIncident, LogEvent)` candidate pair.\n\n",
        "## Metadata Columns\n",
        "- `incident_id`: AttackIncident UUID or scenario incident ID\n",
        "- `event_id`: LogEvent UUID or scenario event ID\n",
        "- `scenario_id`: Scenario group ID (used for leakage-free train/val/test splits)\n\n",
        f"## Engineered Features ({len(FEATURE_NAMES)} total)\n",
    ]
    for name in FEATURE_NAMES:
        features_doc.append(f"- `{name}`\n")

    labels_doc = (
        "# Relevance Label Documentation\n\n"
        "## Target Column: `relevance_label`\n"
        "- `1` (**Relevant**): The `LogEvent` provides direct evidence or supporting "
        "pre-attack / in-attack / post-attack context for that specific `AttackIncident`.\n"
        "- `0` (**Irrelevant**): Background noise, unrelated normal activity, events from a "
        "different concurrent attack, or stale events from the same IP outside the incident context.\n\n"
        "## Ground-Truth Construction\n"
        "Labels are derived from controlled synthetic scenario metadata or manual analyst review, "
        "never from Part 1 detector rule flags or raw IP matching alone.\n\n"
        "## Manual Analyst Labeling Workflow\n"
        "Use `export_candidates_for_labeling()` to export real DB candidates to CSV, fill the "
        "`manual_label` column with `0` or `1`, and load with `import_labeled_events()`.\n"
    )

    (output_dir / "features.md").write_text("".join(features_doc), encoding="utf-8")
    (output_dir / "labels.md").write_text(labels_doc, encoding="utf-8")


def build_and_save_dataset(
    output_dir: Path = ML_DIR,
    *,
    scenarios_per_type: int = 5,
    seed: int = settings.ml_random_seed,
) -> dict[str, Path]:
    """Generate, split by scenario_id, and save train/val/test CSVs + docs in `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bundles = generate_synthetic_scenarios(scenarios_per_type=scenarios_per_type, seed=seed)
    full_df = scenarios_to_dataframe(bundles)
    train_df, val_df, test_df = split_by_scenario(bundles, full_df, seed=seed)

    train_path = output_dir / "train.csv"
    val_path = output_dir / "val.csv"
    test_path = output_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    write_dataset_documentation(output_dir)

    logger.info(
        "[DatasetBuilder] Saved splits to %s (train=%d, val=%d, test=%d)",
        output_dir,
        len(train_df),
        len(val_df),
        len(test_df),
    )
    return {
        "train": train_path,
        "val": val_path,
        "test": test_path,
        "features_doc": output_dir / "features.md",
        "labels_doc": output_dir / "labels.md",
    }


# ---------------------------------------------------------------------------
# Manual review & labeling helpers for real imported DB events
# ---------------------------------------------------------------------------

def export_candidates_for_labeling(
    db: Session,
    attack_id: str,
    output_csv_path: Path,
    *,
    config: Optional[CandidateRetrievalConfig] = None,
    scenario_id: Optional[str] = None,
) -> int:
    """
    Export candidate events for a real AttackIncident to CSV with extracted
    features and blank `manual_label` / `analyst_notes` columns for human review.
    """
    incident = crud.get_attack_incident(db, attack_id)
    if incident is None:
        raise ValueError(f"AttackIncident '{attack_id}' not found.")

    candidates = retrieve_candidates(db, incident, config)
    ctx = build_incident_context(incident, candidates)
    feat_df = extract_pair_features_batch(incident, candidates, incident_context=ctx)

    feat_df.insert(0, "scenario_id", scenario_id or f"manual_{attack_id[:8]}")
    feat_df.insert(0, "event_id", [ev.id for ev in candidates])
    feat_df.insert(0, "incident_id", incident.attack_id)
    feat_df["raw_timestamp"] = [ev.timestamp.isoformat() if ev.timestamp else "" for ev in candidates]
    feat_df["raw_source_ip"] = [ev.source_ip or "" for ev in candidates]
    feat_df["raw_destination_ip"] = [ev.destination_ip or "" for ev in candidates]
    feat_df["raw_username"] = [ev.username or "" for ev in candidates]
    feat_df["raw_message"] = [ev.message or "" for ev in candidates]
    feat_df["manual_label"] = ""
    feat_df["analyst_notes"] = ""

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(output_csv_path, index=False, quoting=csv.QUOTE_MINIMAL)
    return len(feat_df)


def import_labeled_events(csv_path: Path) -> pd.DataFrame:
    """
    Load manually labeled candidate CSV, keep only rows with valid `manual_label`
    in {0, 1}, and normalize to the exact ML dataset column schema.
    """
    df = pd.read_csv(csv_path)
    if "manual_label" not in df.columns:
        raise ValueError("CSV must contain a 'manual_label' column.")

    df = df.dropna(subset=["manual_label"]).copy()
    df["manual_label"] = pd.to_numeric(df["manual_label"], errors="coerce")
    df = df[df["manual_label"].isin([0, 1])].copy()
    df[TARGET_COLUMN] = df["manual_label"].astype(int)

    expected_cols = list(META_COLUMNS) + list(FEATURE_NAMES) + [TARGET_COLUMN]
    return df[expected_cols].reset_index(drop=True)
