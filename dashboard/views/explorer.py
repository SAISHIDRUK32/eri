import streamlit as st
import pandas as pd

from dashboard import api_client

def render_explorer():
    st.title("Log Explorer")
    st.markdown("Search, filter, and inspect normalized log events.")

    with st.expander("Search Filters", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            source_ip = st.text_input("Source IP", value="")
            log_source = st.selectbox("Log Source", ["ALL", "SSH", "WEBSERVER", "FIREWALL"])
        with col2:
            destination_ip = st.text_input("Destination IP", value="")
            severity = st.selectbox("Severity", ["ALL", "INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"])
        with col3:
            event_type = st.text_input("Event Type (e.g., LOGIN_FAILED)")
            limit = st.number_input("Limit", min_value=10, max_value=1000, value=100, step=50)

    # Fetch data
    try:
        resp = api_client.get_logs(
            limit=limit,
            source_ip=source_ip if source_ip else None,
            destination_ip=destination_ip if destination_ip else None,
            event_type=event_type if event_type else None,
            severity=None if severity == "ALL" else severity,
            log_source=None if log_source == "ALL" else log_source
        )
    except Exception as e:
        st.error(f"Failed to fetch logs: {e}")
        return

    items = resp.get("items", [])
    total = resp.get("total", 0)

    st.markdown(f"**Showing {len(items)} of {total} matching events.**")

    if not items:
        st.info("No logs match the current filters.")
        return

    df = pd.DataFrame(items)
    
    # Format and select columns
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        
    display_cols = ["timestamp", "log_source", "event_type", "severity", "source_ip", "destination_ip", "message"]
    # only include columns that exist
    display_cols = [c for c in display_cols if c in df.columns]

    st.dataframe(
        df[display_cols],
        use_container_width=True,
        hide_index=True
    )
    
    st.caption("Raw Normalized Event JSON Explorer:")
    selected_idx = st.selectbox("Select event for raw JSON view:", range(len(items)), format_func=lambda i: f"{items[i].get('timestamp', '')} | {items[i].get('event_type', '')} from {items[i].get('source_ip', '')}")
    if items:
        st.json(items[selected_idx])
