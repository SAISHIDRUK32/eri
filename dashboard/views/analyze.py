import streamlit as st

from dashboard import api_client

def render_analyze():
    st.title("Analyze Logs")
    st.markdown("""
    Run the rule-based detection engine over all unanalyzed log events to detect:
    * SSH Brute Force
    * Port Scans
    * Suspicious Web Requests
    """)

    st.info("The detection engine uses a sliding window approach configured via `config.py`. It operates independently on normalized events.")

    if st.button("Run Attack Detection", type="primary", use_container_width=True):
        with st.spinner("Analyzing log events..."):
            try:
                resp = api_client.analyze_logs()
                
                st.success("Analysis complete!")
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Events Analyzed", f"{resp.get('events_analyzed', 0):,}")
                col2.metric("New Attacks Detected", f"{resp.get('attacks_detected', 0):,}")
                col3.metric("Status", resp.get("status", "Unknown"))
                
                incidents = resp.get("new_incidents", [])
                if incidents:
                    st.subheader(f"Newly Detected Attacks ({len(incidents)})")
                    for incident in incidents:
                        with st.expander(f"{incident['attack_type']} from {incident['source_ip']} (Severity: {incident['severity']})"):
                            st.write(f"**Target:** {incident.get('target_ip', 'N/A')}")
                            st.write(f"**Event Count:** {incident['event_count']}")
                            st.write(f"**Confidence:** {incident['confidence'] * 100:.1f}%")
                            st.write(f"**Time Range:** {incident['start_time']} to {incident['end_time']}")
                            st.write(f"**Explanation:** {incident['explanation']}")
                else:
                    if resp.get('events_analyzed', 0) > 0:
                        st.balloons()
                        st.info("No new attacks detected in the analyzed events.")
                    else:
                        st.warning("No new events to analyze.")
                        
            except api_client.APIError as e:
                st.error(f"Analysis failed: {e}")
            except Exception as e:
                st.error(f"Connection error: {e}")
