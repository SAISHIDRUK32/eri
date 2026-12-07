import sys
from pathlib import Path

# Make project root importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
from streamlit_option_menu import option_menu

from config import settings
from dashboard.views import overview, upload, analyze, attacks, explorer, investigation

# Configure Streamlit page
st.set_page_config(
    page_title=settings.app_name,
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Sidebar Navigation
with st.sidebar:
    st.title("🛡️ ERI System")
    st.caption("Intelligent Post-Attack Information Filtering System")
    st.markdown("---")
    
    selected = option_menu(
        menu_title=None,
        options=["Overview", "Upload Logs", "Analyze Logs", "Detected Attacks", "Investigation", "Log Explorer"],
        icons=["house", "cloud-upload", "cpu", "shield-exclamation", "diagram-3", "search"],
        menu_icon="cast",
        default_index=0,
        styles={
            "nav-link-selected": {"background-color": "#4361ee"},
        }
    )
    
    st.markdown("---")
    st.caption(f"v{settings.app_version}")
    st.caption(f"Backend: {settings.backend_host}:{settings.backend_port}")

# Route to the appropriate view
if selected == "Overview":
    overview.render_overview()
elif selected == "Upload Logs":
    upload.render_upload()
elif selected == "Analyze Logs":
    analyze.render_analyze()
elif selected == "Detected Attacks":
    attacks.render_attacks()
elif selected == "Investigation":
    investigation.render_investigation()
elif selected == "Log Explorer":
    explorer.render_explorer()
