# Relevance Feature Documentation
Each row represents one `(AttackIncident, LogEvent)` candidate pair.

## Metadata Columns
- `incident_id`: AttackIncident UUID or scenario incident ID
- `event_id`: LogEvent UUID or scenario event ID
- `scenario_id`: Scenario group ID (used for leakage-free train/val/test splits)

## Engineered Features (43 total)
- `time_difference_seconds`
- `absolute_time_difference`
- `within_attack_window`
- `temporal_proximity_score`
- `event_before_incident`
- `event_after_incident`
- `has_valid_timestamps`
- `source_ip_match`
- `destination_ip_match`
- `source_to_target_match`
- `destination_to_target_match`
- `source_port_match`
- `destination_port_match`
- `protocol_match`
- `username_match`
- `session_id_match`
- `process_id_match`
- `event_severity_numeric`
- `event_frequency`
- `repeated_event_indicator`
- `event_type_LOGIN_FAILED`
- `event_type_LOGIN_SUCCESS`
- `event_type_CONNECTION`
- `event_type_PORT_ACCESS`
- `event_type_HTTP_REQUEST`
- `event_type_HTTP_ERROR`
- `event_type_FILE_ACCESS`
- `event_type_UNKNOWN`
- `severity_INFO`
- `severity_LOW`
- `severity_MEDIUM`
- `severity_HIGH`
- `severity_CRITICAL`
- `log_source_SSH`
- `log_source_FIREWALL`
- `log_source_WEBSERVER`
- `log_source_UNKNOWN`
- `failed_login_indicator`
- `successful_login_indicator`
- `suspicious_request_indicator`
- `privilege_command_indicator`
- `file_access_indicator`
- `connection_indicator`
