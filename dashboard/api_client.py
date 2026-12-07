import requests
from typing import Dict, Any, Optional

from config import settings

BASE_URL = f"http://{settings.backend_host}:{settings.backend_port}"

class APIError(Exception):
    pass

def _handle_response(response: requests.Response) -> Dict[str, Any]:
    if response.status_code >= 400:
        try:
            error_detail = response.json().get("detail", "Unknown error")
        except Exception:
            error_detail = response.text
        raise APIError(f"HTTP {response.status_code}: {error_detail}")
    return response.json()

def upload_logs(file_obj, filename: str) -> Dict[str, Any]:
    url = f"{BASE_URL}/logs/upload"
    files = {"file": (filename, file_obj, "text/plain")}
    response = requests.post(url, files=files)
    return _handle_response(response)

def analyze_logs() -> Dict[str, Any]:
    url = f"{BASE_URL}/logs/analyze"
    response = requests.post(url)
    return _handle_response(response)

def get_log_stats() -> Dict[str, Any]:
    url = f"{BASE_URL}/logs/stats"
    response = requests.get(url)
    return _handle_response(response)

def get_logs(
    skip: int = 0,
    limit: int = 100,
    source_ip: Optional[str] = None,
    destination_ip: Optional[str] = None,
    event_type: Optional[str] = None,
    severity: Optional[str] = None,
    log_source: Optional[str] = None,
    timestamp_from: Optional[str] = None,
    timestamp_to: Optional[str] = None
) -> Dict[str, Any]:
    url = f"{BASE_URL}/logs"
    params = {"skip": skip, "limit": limit}
    if source_ip: params["source_ip"] = source_ip
    if destination_ip: params["destination_ip"] = destination_ip
    if event_type: params["event_type"] = event_type
    if severity: params["severity"] = severity
    if log_source: params["log_source"] = log_source
    if timestamp_from: params["timestamp_from"] = timestamp_from
    if timestamp_to: params["timestamp_to"] = timestamp_to
    
    response = requests.get(url, params=params)
    return _handle_response(response)

def get_attacks(skip: int = 0, limit: int = 100, attack_type: Optional[str] = None, source_ip: Optional[str] = None) -> Dict[str, Any]:
    url = f"{BASE_URL}/attacks"
    params = {"skip": skip, "limit": limit}
    if attack_type: params["attack_type"] = attack_type
    if source_ip: params["source_ip"] = source_ip
    
    response = requests.get(url, params=params)
    return _handle_response(response)


# ===========================================================================
# Part 2: Investigation & ML Model API Client Functions
# ===========================================================================

def get_model_status() -> Dict[str, Any]:
    response = requests.get(f"{BASE_URL}/models/relevance/status")
    return _handle_response(response)


def train_relevance_model(primary_model: str = "RandomForestClassifier") -> Dict[str, Any]:
    response = requests.post(
        f"{BASE_URL}/model/train",
        json={"primary_model": primary_model},
        timeout=120,
    )
    return _handle_response(response)


def run_investigation(
    attack_id: str,
    *,
    lookback_seconds: Optional[int] = None,
    lookahead_seconds: Optional[int] = None,
    relevance_threshold: Optional[float] = None,
    min_edge_score: Optional[float] = None,
    include_shap: bool = True,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"include_shap": include_shap}
    if lookback_seconds is not None:
        payload["lookback_seconds"] = lookback_seconds
    if lookahead_seconds is not None:
        payload["lookahead_seconds"] = lookahead_seconds
    if relevance_threshold is not None:
        payload["relevance_threshold"] = relevance_threshold
    if min_edge_score is not None:
        payload["min_edge_score"] = min_edge_score

    response = requests.post(
        f"{BASE_URL}/attacks/{attack_id}/investigate",
        json=payload,
        timeout=120,
    )
    return _handle_response(response)


def get_investigation_graph(attack_id: str) -> Dict[str, Any]:
    response = requests.get(f"{BASE_URL}/attacks/{attack_id}/correlation-graph")
    return _handle_response(response)


def get_investigation_timeline(attack_id: str) -> Dict[str, Any]:
    response = requests.get(f"{BASE_URL}/attacks/{attack_id}/timeline")
    return _handle_response(response)


def get_investigation_summary(attack_id: str) -> Dict[str, Any]:
    response = requests.get(f"{BASE_URL}/attacks/{attack_id}/summary")
    return _handle_response(response)


def get_investigation_relevant_events(
    attack_id: str,
    *,
    tier: Optional[str] = None,
    event_type: Optional[str] = None,
    source_ip: Optional[str] = None,
    min_score: Optional[float] = None,
    search: Optional[str] = None,
    skip: int = 0,
    limit: int = 500,
) -> Dict[str, Any]:
    params: Dict[str, Any] = {"skip": skip, "limit": limit}
    if tier:
        params["tier"] = tier
    if event_type:
        params["event_type"] = event_type
    if source_ip:
        params["source_ip"] = source_ip
    if min_score is not None:
        params["min_score"] = min_score
    if search:
        params["search"] = search
    response = requests.get(
        f"{BASE_URL}/attacks/{attack_id}/relevant-events", params=params
    )
    return _handle_response(response)


def get_event_explanation(attack_id: str, event_id: str) -> Dict[str, Any]:
    response = requests.get(
        f"{BASE_URL}/attacks/{attack_id}/explanation/{event_id}"
    )
    return _handle_response(response)
