import streamlit as st
import pandas as pd

from dashboard import api_client
from config import EventType

def render_attacks():
    st.title("Detected Attacks")
    st.markdown("Review all historically detected security incidents.")

    # Filters
    with st.expander("Filter Attacks", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            attack_type = st.selectbox("Attack Type", ["ALL", "SSH_BRUTE_FORCE", "PORT_SCAN", "WEB_ATTACK"])
            if attack_type == "ALL":
                attack_type = None
        with col2:
            source_ip = st.text_input("Source IP", value="")
            
    # Fetch data
    try:
        resp = api_client.get_attacks(
            limit=500, # fetch up to 500 for the dashboard view
            attack_type=attack_type,
            source_ip=source_ip if source_ip else None
        )
    except Exception as e:
        st.error(f"Failed to fetch attacks: {e}")
        return

    items = resp.get("items", [])
    total = resp.get("total", 0)
    
    st.markdown(f"**Showing {len(items)} of {total} detected attacks.**")

    if not items:
        st.info("No attacks match the current filters.")
        return

    # Render as a nice dataframe
    df = pd.DataFrame(items)
    # Reorder and select columns for the table
    display_cols = ["attack_type", "severity", "source_ip", "target_ip", "event_count", "start_time", "end_time"]
    
    # Format strings
    df["start_time"] = pd.to_datetime(df["start_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    df["end_time"] = pd.to_datetime(df["end_time"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    
    # Show table
    st.dataframe(
        df[display_cols],
        use_container_width=True,
        hide_index=True
    )
    
    # Detailed view
    st.markdown("### Incident Details")
    selected_idx = st.selectbox("Select incident to view details:", range(len(items)), format_func=lambda i: f"{items[i]['attack_type']} from {items[i]['source_ip']} at {items[i]['start_time']}")
    
    if items:
        incident = items[selected_idx]
        st.write("---")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Attack Type", incident["attack_type"])
            st.metric("Source IP", incident["source_ip"])
            st.metric("Target IP", incident.get("target_ip") or "N/A")
            st.metric("Severity", incident["severity"])
        with col2:
            st.metric("Start Time", incident["start_time"])
            st.metric("End Time", incident["end_time"])
            st.metric("Events Correlated", incident["event_count"])
            st.metric("Confidence", f"{incident['confidence'] * 100:.1f}%")
            
        st.write("**Explanation:**")
        st.info(incident["explanation"])
