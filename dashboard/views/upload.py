import streamlit as st
import time

from dashboard import api_client

def render_upload():
    st.title("Upload Logs")
    st.markdown("Upload raw log files (SSH, Web, Firewall) for parsing, normalization, and ingestion.")

    uploaded_files = st.file_uploader(
        "Choose log files", 
        accept_multiple_files=True,
        type=["log", "txt", "csv"]
    )

    if uploaded_files:
        if st.button("Process & Ingest Files", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            results = []
            
            for i, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"Uploading {uploaded_file.name}...")
                try:
                    # Reset pointer just in case
                    uploaded_file.seek(0)
                    resp = api_client.upload_logs(uploaded_file, uploaded_file.name)
                    results.append({
                        "Filename": uploaded_file.name,
                        "Status": "Success",
                        "Lines Parsed": resp.get("parsed_count", 0),
                        "Events Stored": resp.get("stored_count", 0)
                    })
                except Exception as e:
                    results.append({
                        "Filename": uploaded_file.name,
                        "Status": f"Error: {str(e)}",
                        "Lines Parsed": 0,
                        "Events Stored": 0
                    })
                
                # Update progress
                progress = (i + 1) / len(uploaded_files)
                progress_bar.progress(progress)
                time.sleep(0.1)  # tiny delay for UI
            
            status_text.text("Upload complete.")
            
            st.subheader("Ingestion Results")
            st.table(results)
            
            # Show overall success msg if any were stored
            total_stored = sum(r["Events Stored"] for r in results)
            if total_stored > 0:
                st.success(f"Successfully stored {total_stored:,} events across {len(uploaded_files)} files.")
