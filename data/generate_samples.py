"""
data/generate_samples.py — Synthetic log data generator.

Generates realistic but entirely FICTIONAL log files for testing and demonstration.
All IP addresses, usernames, and events are synthesized — they do NOT represent
real systems, real attacks, or real incident data.

Usage:
    python data/generate_samples.py

Output files (written to data/sample/):
    ssh_normal.log          — Normal SSH activity only
    ssh_brute_force.log     — SSH brute-force attack scenario
    port_scan.log           — Port scan scenario (firewall logs)
    web_suspicious.log      — Web server logs with attack patterns
    mixed_demo.log          — ~10,000 mixed normal + malicious events
"""

import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

# Ensure project root is importable when run directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import SAMPLE_DIR

# ---------------------------------------------------------------------------
# Constants — synthetic data pool
# ---------------------------------------------------------------------------

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# Normal user IPs (RFC 5737 TEST-NET — safe to use in documentation)
NORMAL_IPS = [
    "192.0.2.10", "192.0.2.11", "192.0.2.12", "192.0.2.13",
    "198.51.100.5", "198.51.100.6", "198.51.100.7",
    "10.0.0.101", "10.0.0.102", "10.0.0.103", "10.0.0.104",
    "172.16.0.50", "172.16.0.51",
]

# Attacker IPs
ATTACKER_IPS = [
    "203.0.113.10",   # SSH brute-force attacker
    "203.0.113.20",   # Port scanner
    "203.0.113.30",   # Web attacker
    "203.0.113.99",   # Generic malicious IP
]

SERVER_IP   = "10.0.0.1"
SERVER_NAME = "prod-server-01"

VALID_USERS = ["alice", "bob", "charlie", "david", "eve", "sysadmin", "deploy"]
INVALID_USERS = [
    "root", "admin", "administrator", "test", "guest", "oracle", "postgres",
    "ubuntu", "pi", "jenkins", "git", "nagios", "hadoop",
]

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

WEB_PATHS_NORMAL = [
    "/", "/index.html", "/about", "/contact", "/login", "/logout",
    "/api/v1/status", "/api/v1/users", "/static/css/main.css",
    "/static/js/app.js", "/favicon.ico", "/robots.txt", "/sitemap.xml",
    "/products", "/products/1", "/products/2", "/search?q=laptop",
    "/dashboard", "/profile", "/settings",
]

WEB_PATHS_MALICIOUS = [
    "/../../../etc/passwd",
    "/admin/config.php?file=../../../../etc/shadow",
    "/search?q=1' UNION SELECT username,password FROM users--",
    "/login?user=admin'--&pass=anything",
    "/api/v1/users?id=1 OR 1=1",
    "/<script>alert('XSS')</script>",
    "/wp-admin/admin-ajax.php",
    "/phpmyadmin/index.php",
    "/cgi-bin/test.cgi?cmd=cat+/etc/passwd",
    "/xmlrpc.php",
    "/shell.php?cmd=whoami",
    "/.env",
    "/.git/config",
    "/api/eval?code=__import__('os').system('id')",
    "/download?file=../../../etc/passwd",
]

USER_AGENTS_NORMAL = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Mozilla/5.0 (X11; Linux x86_64; rv:109.0) Gecko/20100101 Firefox/115.0",
    "curl/8.4.0",
    "python-requests/2.31.0",
]

USER_AGENTS_MALICIOUS = [
    "sqlmap/1.7.8#stable (https://sqlmap.org)",
    "Nikto/2.1.6",
    "masscan/1.0 (https://github.com/robertdavidgraham/masscan)",
    "python-requests/2.28.0",
    "Go-http-client/1.1",
]

FIREWALL_PORTS_COMMON = [80, 443, 22, 21, 25, 53, 110, 143, 3306, 5432, 8080, 8443]
FIREWALL_PORTS_ALL = list(range(1, 1025))  # for port scan


# ---------------------------------------------------------------------------
# Timestamp helpers
# ---------------------------------------------------------------------------

BASE_TIME = datetime(2024, 9, 23, 8, 0, 0)


def fmt_syslog(dt: datetime) -> str:
    """Format a datetime as syslog timestamp: 'Sep 23 10:15:03'"""
    return dt.strftime("%b %d %H:%M:%S")


def fmt_apache(dt: datetime) -> str:
    """Format a datetime as Apache access log timestamp."""
    return dt.strftime("%d/%b/%Y:%H:%M:%S +0000")


def fmt_csv(dt: datetime) -> str:
    """Format a datetime as ISO CSV timestamp."""
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


def jitter(seconds: float = 2.0) -> timedelta:
    """Return a small random timedelta for realistic log spacing."""
    return timedelta(seconds=random.uniform(0, seconds))


# ---------------------------------------------------------------------------
# SSH log generators
# ---------------------------------------------------------------------------

def gen_ssh_normal_event(dt: datetime, user: str, src_ip: str) -> str:
    """Generate a successful SSH login or logout syslog line."""
    pid = random.randint(10000, 99999)
    src_port = random.randint(30000, 65000)
    ts = fmt_syslog(dt)
    choice = random.random()
    if choice < 0.6:
        return (
            f"{ts} {SERVER_NAME} sshd[{pid}]: Accepted password for {user} "
            f"from {src_ip} port {src_port} ssh2"
        )
    elif choice < 0.85:
        return (
            f"{ts} {SERVER_NAME} sshd[{pid}]: Disconnected from {src_ip} "
            f"port {src_port} [preauth]"
        )
    else:
        return (
            f"{ts} {SERVER_NAME} sshd[{pid}]: Connection closed by {src_ip} "
            f"port {src_port}"
        )


def gen_ssh_failed_event(dt: datetime, user: str, src_ip: str) -> str:
    """Generate a failed SSH login syslog line."""
    pid = random.randint(10000, 99999)
    src_port = random.randint(30000, 65000)
    ts = fmt_syslog(dt)
    method = random.choice(["password", "publickey"])
    if random.random() < 0.3:
        return (
            f"{ts} {SERVER_NAME} sshd[{pid}]: Invalid user {user} "
            f"from {src_ip} port {src_port}"
        )
    return (
        f"{ts} {SERVER_NAME} sshd[{pid}]: Failed {method} for {user} "
        f"from {src_ip} port {src_port} ssh2"
    )


def generate_ssh_normal(n: int = 500) -> list[str]:
    """Generate n normal SSH log lines."""
    lines = []
    dt = BASE_TIME
    for _ in range(n):
        dt += jitter(30)
        user = random.choice(VALID_USERS)
        ip   = random.choice(NORMAL_IPS)
        lines.append(gen_ssh_normal_event(dt, user, ip))
    return lines


def generate_ssh_brute_force(
    attacker_ip: str = "203.0.113.10",
    n_attacks: int = 3,
    attempts_each: int = 30,
) -> list[str]:
    """
    Generate SSH brute-force attack log lines.

    Each attack burst: attempts_each failed logins in a tight window,
    interleaved with sparse normal traffic.
    """
    lines = []
    dt = BASE_TIME + timedelta(minutes=30)

    for _ in range(n_attacks):
        # Normal traffic before attack
        for _ in range(random.randint(5, 15)):
            dt += jitter(60)
            user = random.choice(VALID_USERS)
            ip   = random.choice(NORMAL_IPS)
            lines.append(gen_ssh_normal_event(dt, user, ip))

        # Brute-force burst
        attack_start = dt
        for _ in range(attempts_each):
            dt += timedelta(seconds=random.uniform(0.5, 4.0))
            user = random.choice(INVALID_USERS + VALID_USERS[:3])
            lines.append(gen_ssh_failed_event(dt, user, attacker_ip))

        # Occasional successful login after brute-force (attacker got in)
        if random.random() < 0.4:
            dt += timedelta(seconds=random.uniform(1, 5))
            user = random.choice(INVALID_USERS[:3])
            pid  = random.randint(10000, 99999)
            src_port = random.randint(30000, 65000)
            lines.append(
                f"{fmt_syslog(dt)} {SERVER_NAME} sshd[{pid}]: Accepted password for "
                f"{user} from {attacker_ip} port {src_port} ssh2"
            )

    return lines


# ---------------------------------------------------------------------------
# Firewall / port-scan log generators
# ---------------------------------------------------------------------------

def gen_firewall_csv_line(
    dt: datetime,
    action: str,
    src_ip: str,
    dst_ip: str,
    src_port: int,
    dst_port: int,
    proto: str = "TCP",
) -> str:
    """Generate a CSV-style firewall log line."""
    bytes_val   = random.randint(64, 65535)
    packets_val = random.randint(1, 100)
    return (
        f"{fmt_csv(dt)},{action},{src_ip},{dst_ip},"
        f"{src_port},{dst_port},{proto},{bytes_val},{packets_val}"
    )


def generate_firewall_normal(n: int = 1000) -> list[str]:
    """Generate n normal firewall log lines (CSV format)."""
    header = "timestamp,action,src_ip,dst_ip,src_port,dst_port,protocol,bytes,packets"
    lines  = [header]
    dt = BASE_TIME
    for _ in range(n):
        dt += jitter(10)
        src_ip   = random.choice(NORMAL_IPS)
        dst_port = random.choice(FIREWALL_PORTS_COMMON)
        src_port = random.randint(30000, 65000)
        action   = random.choices(["ALLOW", "DROP"], weights=[90, 10])[0]
        proto    = random.choice(["TCP", "UDP"])
        lines.append(gen_firewall_csv_line(dt, action, src_ip, SERVER_IP, src_port, dst_port, proto))
    return lines


def generate_port_scan(
    attacker_ip: str = "203.0.113.20",
    n_scans: int = 3,
    ports_per_scan: int = 150,
) -> list[str]:
    """
    Generate port-scan firewall log lines.

    Each scan: one source IP sweeps many destination ports rapidly.
    """
    header = "timestamp,action,src_ip,dst_ip,src_port,dst_port,protocol,bytes,packets"
    lines  = [header]
    dt = BASE_TIME + timedelta(hours=1)

    for _ in range(n_scans):
        # Normal traffic before scan
        for _ in range(random.randint(20, 50)):
            dt += jitter(15)
            src_ip   = random.choice(NORMAL_IPS)
            dst_port = random.choice(FIREWALL_PORTS_COMMON)
            src_port = random.randint(30000, 65000)
            lines.append(gen_firewall_csv_line(dt, "ALLOW", src_ip, SERVER_IP, src_port, dst_port))

        # Port scan burst — rapid sequential port hits
        scan_ports = random.sample(FIREWALL_PORTS_ALL, min(ports_per_scan, len(FIREWALL_PORTS_ALL)))
        for port in scan_ports:
            dt += timedelta(seconds=random.uniform(0.05, 0.5))
            src_port = random.randint(30000, 65000)
            lines.append(
                gen_firewall_csv_line(dt, "DROP", attacker_ip, SERVER_IP, src_port, port)
            )

    return lines


# ---------------------------------------------------------------------------
# Web server log generators
# ---------------------------------------------------------------------------

def gen_web_access_line(
    dt: datetime,
    src_ip: str,
    path: str,
    status: int,
    method: str = "GET",
    user_agent: str | None = None,
) -> str:
    """Generate an Apache/Nginx combined log format line."""
    ts     = fmt_apache(dt)
    ua     = user_agent or random.choice(USER_AGENTS_NORMAL)
    bytes_ = random.randint(200, 50000) if status < 400 else random.randint(100, 500)
    return (
        f'{src_ip} - - [{ts}] "{method} {path} HTTP/1.1" '
        f'{status} {bytes_} "-" "{ua}"'
    )


def generate_web_normal(n: int = 2000) -> list[str]:
    """Generate n normal web server access log lines."""
    lines = []
    dt = BASE_TIME
    for _ in range(n):
        dt += jitter(5)
        src_ip = random.choice(NORMAL_IPS)
        path   = random.choice(WEB_PATHS_NORMAL)
        status = random.choices([200, 301, 302, 304, 404], weights=[70, 5, 5, 10, 10])[0]
        method = random.choices(["GET", "POST", "PUT"], weights=[80, 15, 5])[0]
        lines.append(gen_web_access_line(dt, src_ip, path, status, method))
    return lines


def generate_web_suspicious(
    attacker_ip: str = "203.0.113.30",
    n_attacks: int = 4,
    attacks_per_burst: int = 20,
) -> list[str]:
    """
    Generate web server logs containing suspicious/malicious requests.

    Patterns include: path traversal, SQL injection, XSS, shell injection.
    All payloads are inert strings — they are NOT executed.
    """
    lines = []
    dt = BASE_TIME + timedelta(hours=2)

    for _ in range(n_attacks):
        # Normal traffic
        for _ in range(random.randint(30, 80)):
            dt += jitter(3)
            src_ip = random.choice(NORMAL_IPS)
            path   = random.choice(WEB_PATHS_NORMAL)
            status = random.choices([200, 404, 301], weights=[80, 15, 5])[0]
            lines.append(gen_web_access_line(dt, src_ip, path, status))

        # Malicious burst
        ua = random.choice(USER_AGENTS_MALICIOUS)
        for _ in range(attacks_per_burst):
            dt += timedelta(seconds=random.uniform(0.1, 2.0))
            path   = random.choice(WEB_PATHS_MALICIOUS)
            status = random.choices([200, 400, 403, 404, 500], weights=[10, 10, 50, 20, 10])[0]
            lines.append(gen_web_access_line(dt, attacker_ip, path, status, user_agent=ua))

    return lines


# ---------------------------------------------------------------------------
# Mixed demo dataset
# ---------------------------------------------------------------------------

def generate_mixed_demo(target_lines: int = 10_000) -> list[str]:
    """
    Generate a mixed normal + malicious log dataset.

    Composition (approximate):
        ~40% SSH logs (normal auth activity)
        ~30% Firewall logs (normal + port scans)
        ~30% Web server logs (normal + suspicious requests)
        Malicious events distributed throughout (~20% of total)

    All data is SYNTHETIC. Does not represent real attack frequencies.
    """
    ssh_normal_count  = int(target_lines * 0.30)
    ssh_attack_count  = int(target_lines * 0.08)
    fw_normal_count   = int(target_lines * 0.22)
    fw_attack_count   = int(target_lines * 0.08)
    web_normal_count  = int(target_lines * 0.20)
    web_attack_count  = int(target_lines * 0.12)

    all_lines: list[str] = []

    # SSH
    all_lines.extend(generate_ssh_normal(ssh_normal_count))
    all_lines.extend(generate_ssh_brute_force(
        attacker_ip="203.0.113.10",
        n_attacks=5,
        attempts_each=max(1, ssh_attack_count // 5),
    ))

    # Firewall (no header in mixed to avoid parser confusion)
    fw_normal  = generate_firewall_normal(fw_normal_count)
    fw_attack  = generate_port_scan(
        attacker_ip="203.0.113.20",
        n_scans=4,
        ports_per_scan=max(1, fw_attack_count // 4),
    )
    # Strip repeated CSV headers (keep only from first)
    all_lines.extend(fw_normal)
    all_lines.extend([l for l in fw_attack if not l.startswith("timestamp,")])

    # Web
    all_lines.extend(generate_web_normal(web_normal_count))
    all_lines.extend(generate_web_suspicious(
        attacker_ip="203.0.113.30",
        n_attacks=6,
        attacks_per_burst=max(1, web_attack_count // 6),
    ))

    # Shuffle so attacks are spread throughout
    random.shuffle(all_lines)
    return all_lines


# ---------------------------------------------------------------------------
# Write files
# ---------------------------------------------------------------------------

def write_file(filename: str, lines: list[str]) -> Path:
    """Write lines to a file in SAMPLE_DIR and return the path."""
    path = SAMPLE_DIR / filename
    with path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  [OK] {path.name:30s}  ({len(lines):>6,} lines)")
    return path


def main() -> None:
    print(f"\nGenerating synthetic log samples -> {SAMPLE_DIR}\n")

    write_file("ssh_normal.log",      generate_ssh_normal(500))
    write_file("ssh_brute_force.log", generate_ssh_brute_force(n_attacks=3, attempts_each=30))
    write_file("port_scan.log",       generate_port_scan(n_scans=2, ports_per_scan=150))
    write_file("web_normal.log",      generate_web_normal(500))
    write_file("web_suspicious.log",  generate_web_suspicious(n_attacks=4, attacks_per_burst=25))
    write_file("mixed_demo.log",      generate_mixed_demo(target_lines=10_000))

    print("\nAll sample files generated successfully.")
    print("WARNING: All data is SYNTHETIC -- not real incident data.\n")


if __name__ == "__main__":
    main()
