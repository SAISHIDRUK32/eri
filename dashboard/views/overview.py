import streamlit as st
import pandas as pd
import plotly.express as px

from dashboard import api_client

def render_overview():
    st.title("System Overview")
    st.markdown("High-level metrics and statistics of ingested logs.")

    try:
        stats = api_client.get_log_stats()
    except api_client.APIError as e:
        st.error(f"Failed to fetch statistics from backend: {e}")
        st.info("Ensure the FastAPI backend is running on port 8000.")
        return
    except Exception as e:
        st.error(f"Connection error: {e}")
        return

    # Metric Cards
    col1, col2, col3 = st.columns(3)
    total_events = stats.get("total_events", 0)
    col1.metric("Total Logs Processed", f"{total_events:,}")
    
    # Calculate Suspicious events (Medium/High severity)
    severity_counts = {item["severity"]: item["count"] for item in stats.get("by_severity", [])}
    suspicious_count = severity_counts.get("HIGH", 0) + severity_counts.get("CRITICAL", 0) + severity_counts.get("MEDIUM", 0)
    col2.metric("Suspicious/Error Events", f"{suspicious_count:,}")
    
    # Try fetching total detected attacks
    try:
        attacks_data = api_client.get_attacks(limit=1)
        total_attacks = attacks_data.get("total", 0)
    except Exception:
        total_attacks = "N/A"
    
    col3.metric("Detected Attacks", str(total_attacks))

    st.markdown("---")

    if total_events == 0:
        st.info("No logs processed yet. Go to the Upload Logs section to ingest data.")
        return

    # Charts
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Event Severity Distribution")
        df_severity = pd.DataFrame(stats.get("by_severity", []))
        if not df_severity.empty:
            fig = px.pie(
                df_severity, 
                names='severity', 
                values='count', 
                hole=0.4,
                color='severity',
                color_discrete_map={
                    "INFO": "#2ca02c", 
                    "LOW": "#1f77b4", 
                    "MEDIUM": "#ff7f0e", 
                    "HIGH": "#d62728", 
                    "CRITICAL": "#9467bd"
                }
            )
            fig.update_layout(margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.write("No severity data available.")

    with col2:
        st.subheader("Log Source Distribution")
        df_source = pd.DataFrame(stats.get("by_log_source", []))
        if not df_source.empty:
            fig = px.bar(
                df_source, 
                x='log_source', 
                y='count',
                color='log_source',
                text_auto='.2s'
            )
            fig.update_layout(margin=dict(t=20, b=20, l=20, r=20), showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.write("No log source data available.")

    st.markdown("---")
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.subheader("Top Event Types")
        df_event = pd.DataFrame(stats.get("by_event_type", []))
        if not df_event.empty:
            fig = px.bar(
                df_event.head(10), 
                y='event_type', 
                x='count',
                orientation='h',
            )
            fig.update_layout(yaxis={'categoryorder':'total ascending'}, margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.subheader("Top Source IPs")
        df_src = pd.DataFrame(stats.get("top_source_ips", []))
        if not df_src.empty:
            fig = px.bar(
                df_src, 
                y='ip', 
                x='count',
                orientation='h',
                color_discrete_sequence=['#ff7f0e']
            )
            fig.update_layout(yaxis={'categoryorder':'total ascending'}, margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True)
