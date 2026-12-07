import pytest
import requests
import time
import os
from pathlib import Path
from streamlit.testing.v1 import AppTest
from config import settings

BASE_URL = f"http://{settings.backend_host}:{settings.backend_port}"
DASHBOARD_APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"

@pytest.fixture(scope="session", autouse=True)
def wait_for_server():
    """Wait for the FastAPI server to be healthy."""
    max_retries = 30
    for _ in range(max_retries):
        try:
            resp = requests.get(f"{BASE_URL}/health")
            if resp.status_code == 200:
                return
        except requests.exceptions.ConnectionError:
            pass
        time.sleep(0.5)
    pytest.fail("FastAPI server did not start in time.")

@pytest.fixture
def sample_files(tmp_path):
    """Create test log files."""
    ssh_file = tmp_path / "ssh.log"
    ssh_file.write_text(
        "Sep 23 10:00:00 server sshd[123]: Accepted password for root from 192.168.1.10 port 1234 ssh2\n" +
        "".join([f"Sep 23 10:00:{i:02d} server sshd[123]: Failed password for root from 10.0.0.5 port {1000+i} ssh2\n" for i in range(25)])
    )
    
    fw_file = tmp_path / "fw.log"
    fw_file.write_text(
        "".join([f"2024-09-23T10:01:{i:02d},DROP,10.0.0.6,192.168.1.1,50000,{80+i},TCP\n" for i in range(15)])
    )
    
    web_file = tmp_path / "web.log"
    web_file.write_text(
        '10.0.0.7 - - [23/Sep/2024:10:02:00 +0000] "GET /etc/passwd HTTP/1.1" 403 123\n'
    )
    
    empty_file = tmp_path / "empty.log"
    empty_file.write_text("")
    
    invalid_file = tmp_path / "invalid.log"
    invalid_file.write_text("This is completely random garbage text.\n" * 10)
    
    return {
        "ssh": ssh_file,
        "fw": fw_file,
        "web": web_file,
        "empty": empty_file,
        "invalid": invalid_file
    }

def test_api_empty_file(sample_files):
    with open(sample_files["empty"], "rb") as f:
        resp = requests.post(f"{BASE_URL}/logs/upload", files={"file": ("empty.log", f, "text/plain")})
    assert resp.status_code == 400
    assert "empty" in resp.json()["detail"].lower()

def test_api_invalid_file(sample_files):
    with open(sample_files["invalid"], "rb") as f:
        resp = requests.post(f"{BASE_URL}/logs/upload", files={"file": ("invalid.log", f, "text/plain")})
    assert resp.status_code == 400
    assert "auto-detect" in resp.json()["detail"].lower()

def test_api_mixed_flow(sample_files):
    # Upload SSH
    with open(sample_files["ssh"], "rb") as f:
        resp = requests.post(f"{BASE_URL}/logs/upload", files={"file": ("ssh.log", f, "text/plain")})
    assert resp.status_code == 201, resp.text
    
    # Upload FW
    with open(sample_files["fw"], "rb") as f:
        resp = requests.post(f"{BASE_URL}/logs/upload", files={"file": ("fw.log", f, "text/plain")})
    assert resp.status_code == 201, resp.text
    
    # Upload Web
    with open(sample_files["web"], "rb") as f:
        resp = requests.post(f"{BASE_URL}/logs/upload", files={"file": ("web.log", f, "text/plain")})
    assert resp.status_code == 201, resp.text
    
    # Analyze logs
    resp = requests.post(f"{BASE_URL}/logs/analyze")
    assert resp.status_code == 200, resp.text
    data = resp.json()
    
    print("\nDETECTED ATTACKS:", data)
    assert data["attacks_detected"] == 3, f"Expected 3, got {data['attacks_detected']}. Data: {data}"
    incidents = data["new_incidents"]
    attack_types = [i["attack_type"] for i in incidents]
    assert "SSH_BRUTE_FORCE" in attack_types
    assert "PORT_SCAN" in attack_types
    assert "SUSPICIOUS_WEB_REQUEST" in attack_types
    
    # Check stats endpoint
    resp = requests.get(f"{BASE_URL}/logs/stats")
    assert resp.status_code == 200
    stats = resp.json()
    assert stats["total_events"] == 42

    # Part 2 E2E check against live server (canonical Prompt 7 endpoints)
    model_resp = requests.get(f"{BASE_URL}/models/relevance/status")
    assert model_resp.status_code == 200
    assert "available" in model_resp.json()
    assert "feature_schema_version" in model_resp.json()

    ssh_incident = next(i for i in incidents if i["attack_type"] == "SSH_BRUTE_FORCE")
    aid = ssh_incident["attack_id"]

    inv_resp = requests.post(f"{BASE_URL}/attacks/{aid}/investigate", json={"include_shap": True})
    assert inv_resp.status_code == 200, inv_resp.text
    inv_data = inv_resp.json()
    assert inv_data["relevant_count"] >= 1
    assert len(inv_data["timeline"]) >= 1
    assert "SSH_BRUTE_FORCE" in inv_data["summary"]["summary_text"]

    assert requests.get(f"{BASE_URL}/attacks/{aid}/correlation-graph").status_code == 200
    assert requests.get(f"{BASE_URL}/attacks/{aid}/timeline").status_code == 200
    assert requests.get(f"{BASE_URL}/attacks/{aid}/summary").status_code == 200
    rel_resp = requests.get(f"{BASE_URL}/attacks/{aid}/relevant-events")
    assert rel_resp.status_code == 200
    first_eid = rel_resp.json()["items"][0]["event_id"]
    assert requests.get(f"{BASE_URL}/attacks/{aid}/explanation/{first_eid}").status_code == 200

def test_dashboard_ui_renders():
    at = AppTest.from_file(str(DASHBOARD_APP))
    at.run(timeout=15)
    assert not at.exception
    titles = [t.value for t in at.title]
    assert any("System Overview" in t for t in titles)
    assert len(at.metric) >= 3

def test_dashboard_attacks_view():
    at = AppTest.from_file(str(DASHBOARD_APP))
    at.run(timeout=15)
    assert not at.exception

    at_inv = AppTest.from_string(
        "from dashboard.views import investigation\n"
        "investigation.render_investigation()\n"
    )
    at_inv.run(timeout=15)
    assert not at_inv.exception

