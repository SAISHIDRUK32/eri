"""
dashboard/views/investigation.py — Post-Attack Investigation Dashboard (Part 2).

Communicates exclusively with the FastAPI backend via `dashboard.api_client`.
Sections:
  1. Investigation Overview (metrics, severity badge, relevance distribution, log reduction rate)
  2. Relevant Event Explorer (searchable, filterable, sortable table + event inspector)
  3. Attack Graph (NetworkX + Plotly visualization + node detail inspector)
  4. Attack Timeline (chronological Plotly chart + stage/evidence/confidence table)
  5. Explainable AI (global SHAP importance + per-event positive/negative contributions)
  6. Incident Report (structured SOC report + CSV / Markdown export)
"""

from __future__ import annotations

import io
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import settings
from dashboard import api_client


_TIER_COLORS = {
    "HIGH_RELEVANCE": "#ef4444",
    "REVIEW": "#f59e0b",
    "LOW_RELEVANCE": "#64748b",
    "UNAVAILABLE": "#94a3b8",
}

_SEVERITY_BADGE = {
    "CRITICAL": "🔴 CRITICAL",
    "HIGH": "🟠 HIGH",
    "MEDIUM": "🟡 MEDIUM",
    "LOW": "🔵 LOW",
    "INFO": "⚪ INFO",
}


def _style_tier(val: str) -> str:
    return {
        "HIGH_RELEVANCE": "background-color: rgba(239, 68, 68, 0.22); font-weight: 600;",
        "REVIEW": "background-color: rgba(245, 158, 11, 0.22);",
        "LOW_RELEVANCE": "background-color: rgba(100, 116, 139, 0.15);",
        "UNAVAILABLE": "background-color: rgba(148, 163, 184, 0.15);",
    }.get(str(val), "")


def _render_shap_chart(contributions: list[dict], title: str, value_key: str = "shap_value") -> None:
    if not contributions:
        st.info("SHAP explanation data is unavailable for this selection.")
        return
    df = pd.DataFrame(contributions).copy().iloc[::-1]
    colors = ["#ef4444" if float(v) >= 0 else "#3b82f6" for v in df[value_key]]
    fig = go.Figure(
        go.Bar(
            x=df[value_key],
            y=df["label"] if "label" in df.columns else df["feature"],
            orientation="h",
            marker_color=colors,
            hovertext=[
                f"{r.get('feature')}: {r.get(value_key):+.4f} ({r.get('direction', '')})"
                for _, r in df.iterrows()
            ],
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=value_key.replace("_", " ").title(),
        yaxis_title="",
        height=max(260, len(df) * 34 + 90),
        margin=dict(l=20, r=20, t=40, b=25),
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_investigation_overview(
    incident: dict,
    rel_resp: dict,
    investigated: bool,
) -> None:
    st.subheader("Investigation Overview")
    sev = incident.get("severity", "HIGH")
    sev_badge = _SEVERITY_BADGE.get(sev, sev)

    o1, o2, o3, o4, o5 = st.columns(5)
    o1.metric("Attack Type", incident.get("attack_type", "UNKNOWN"))
    o2.metric("Source IP", incident.get("source_ip") or "N/A")
    o3.metric("Target IP", incident.get("target_ip") or "N/A")
    o4.metric("Severity", sev_badge)
    o5.metric("Status", "INVESTIGATED" if investigated else "PENDING")

    total_cands = rel_resp.get("total_candidates", 0)
    tier_counts = rel_resp.get("tier_counts", {})
    relevant_cnt = tier_counts.get("HIGH_RELEVANCE", 0) + tier_counts.get("REVIEW", 0)
    irrelevant_cnt = tier_counts.get("LOW_RELEVANCE", 0)
    reduction_rate = (
        round((1.0 - (relevant_cnt / total_cands)) * 100.0, 1)
        if total_cands > 0
        else 0.0
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Candidate Logs Analyzed", total_cands)
    m2.metric("Relevant Logs (High + Review)", relevant_cnt)
    m3.metric("Irrelevant / Filtered Logs", irrelevant_cnt)
    m4.metric("Log Reduction Rate", f"{reduction_rate:.1f}%")

    if total_cands > 0:
        dist_df = pd.DataFrame([
            {"Tier": k, "Count": v}
            for k, v in tier_counts.items()
            if v > 0
        ])
        if not dist_df.empty:
            fig = px.pie(
                dist_df,
                names="Tier",
                values="Count",
                color="Tier",
                color_discrete_map=_TIER_COLORS,
                title="Relevance Classification Distribution",
                hole=0.42,
            )
            fig.update_layout(height=320, margin=dict(t=40, b=20, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True)


def _render_relevant_events_explorer(attack_id: str, rel_resp: dict) -> None:
    st.subheader("Relevant Event Explorer")
    f1, f2, f3, f4 = st.columns([2, 1, 1, 1])
    search_q = f1.text_input("Search (IP, user, message, explanation)", value="")
    tier_filter = f2.selectbox(
        "Classification",
        ["ALL", "HIGH_RELEVANCE", "REVIEW", "LOW_RELEVANCE", "UNAVAILABLE"],
    )
    min_score = f3.slider("Min Score", 0.0, 1.0, 0.0, 0.05)
    sort_desc = f4.selectbox("Sort Score", ["Descending", "Ascending"]) == "Descending"

    try:
        filtered_resp = api_client.get_investigation_relevant_events(
            attack_id,
            tier=None if tier_filter == "ALL" else tier_filter,
            min_score=min_score if min_score > 0.0 else None,
            search=search_q.strip() or None,
            limit=500,
        )
    except Exception as exc:
        st.error(f"Failed to query relevant events: {exc}")
        return

    items = filtered_resp.get("items", [])
    if not items:
        st.info("No events match the selected filters.")
        return

    df_rel = pd.DataFrame(items)
    if "relevance_score" in df_rel.columns:
        df_rel = df_rel.sort_values(
            by="relevance_score",
            ascending=not sort_desc,
            na_position="last",
        )

    display_cols = [
        c
        for c in [
            "timestamp",
            "event_type",
            "source_ip",
            "destination_ip",
            "username",
            "relevance_score",
            "classification",
            "explanation",
        ]
        if c in df_rel.columns
    ]
    styled = df_rel[display_cols].style.map(_style_tier, subset=["classification"])
    st.dataframe(styled, use_container_width=True, hide_index=True)

    st.markdown("#### Inspect Individual Event")
    ordered_items = df_rel.to_dict(orient="records")
    ev_idx = st.selectbox(
        "Select event to inspect",
        range(len(ordered_items)),
        format_func=lambda i: (
            f"[{ordered_items[i].get('classification')}] score={ordered_items[i].get('relevance_score')} | "
            f"{ordered_items[i].get('event_type')} | {ordered_items[i].get('timestamp') or 'N/A'}"
        ),
    )
    chosen = ordered_items[ev_idx]
    try:
        exp_resp = api_client.get_event_explanation(attack_id, chosen["event_id"])
        shap_exp = exp_resp.get("explanation", {})
        if shap_exp.get("summary_text"):
            st.caption(shap_exp["summary_text"])
        if shap_exp.get("disclaimer"):
            st.info(shap_exp["disclaimer"])
        _render_shap_chart(
            shap_exp.get("explanations", []),
            title="SHAP Feature Contributions for Selected Event",
            value_key="shap_value",
        )
    except Exception as exc:
        st.warning(f"Could not load event explanation: {exc}")


def _render_attack_graph(graph_data: dict) -> None:
    st.subheader("Attack Correlation Graph")
    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Event Nodes", graph_data.get("total_nodes", 0))
    m2.metric("Correlation Edges", graph_data.get("total_edges", 0))
    m3.metric("Connected Components", graph_data.get("connected_components", 0))
    m4.metric("Isolated High-Relevance Nodes", graph_data.get("isolated_node_count", 0))

    if not nodes:
        st.info("No relevant events available to plot in the attack graph.")
        return

    import networkx as nx

    G = nx.DiGraph()
    for n in nodes:
        G.add_node(n["id"], **n)
    for e in edges:
        if e["source"] in G.nodes and e["target"] in G.nodes:
            G.add_edge(e["source"], e["target"], **e)

    pos = nx.spring_layout(G, seed=42, k=0.9 / max(1, len(nodes) ** 0.5))

    edge_traces = []
    if edges:
        edge_x, edge_y = [], []
        for e in edges:
            src, tgt = e["source"], e["target"]
            if src in pos and tgt in pos:
                x0, y0 = pos[src]
                x1, y1 = pos[tgt]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])
        edge_traces.append(
            go.Scatter(
                x=edge_x,
                y=edge_y,
                line=dict(width=1.5, color="#94a3b8"),
                hoverinfo="none",
                mode="lines",
                name="Correlation Link",
            )
        )

    node_x, node_y, node_text, node_color, node_labels = [], [], [], [], []
    for n in nodes:
        nid = n["id"]
        x, y = pos[nid]
        node_x.append(x)
        node_y.append(y)
        tier = n.get("relevance_tier", "UNAVAILABLE")
        score = n.get("relevance_score")
        score_str = f"{score:.3f}" if score is not None else "N/A"
        node_color.append(_TIER_COLORS.get(tier, "#64748b"))
        node_labels.append(n.get("event_type", "EVENT"))
        node_text.append(
            f"<b>{n.get('event_type')}</b> ({tier})<br>"
            f"Event ID: {nid[:8]}...<br>"
            f"Time: {n.get('timestamp') or 'N/A'}<br>"
            f"Src: {n.get('source_ip') or 'N/A'} -> Dst: {n.get('destination_ip') or 'N/A'}<br>"
            f"User: {n.get('username') or 'N/A'}<br>"
            f"Relevance Score: {score_str}"
        )

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=node_labels,
        textposition="top center",
        hovertext=node_text,
        hoverinfo="text",
        marker=dict(size=16, color=node_color, line=dict(width=1.5, color="#ffffff")),
        name="Relevant Events",
    )

    fig = go.Figure(data=[*edge_traces, node_trace])
    fig.update_layout(
        title="Incident Event Correlation Graph",
        showlegend=False,
        hovermode="closest",
        margin=dict(b=20, l=20, r=20, t=45),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=480,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Interactive node details inspector
    st.markdown("#### Inspect Graph Node Details")
    n_idx = st.selectbox(
        "Select graph event node",
        range(len(nodes)),
        format_func=lambda i: (
            f"{nodes[i].get('event_type')} | {nodes[i].get('source_ip') or 'N/A'} -> "
            f"{nodes[i].get('destination_ip') or 'N/A'} (score={nodes[i].get('relevance_score')})"
        ),
    )
    sel_node = nodes[n_idx]
    st.json(sel_node)

    if edges:
        st.markdown("#### Correlation Edge Evidence")
        edge_df = pd.DataFrame(edges)
        cols = [
            c
            for c in ["source", "target", "correlation_score", "correlation_type", "explanation"]
            if c in edge_df.columns
        ]
        st.dataframe(edge_df[cols], use_container_width=True, hide_index=True)


def _render_timeline(tl_resp: dict) -> None:
    st.subheader("Reconstructed Attack Timeline")
    tl_items = tl_resp.get("timeline", [])
    tl_stats = tl_resp.get("timeline_stats", {})
    if not tl_items:
        st.info("No reconstructed timeline entries yet. Click **Run Investigation** above.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Timeline Steps", tl_stats.get("total_events", len(tl_items)))
    c2.metric("Duration (s)", f"{tl_stats.get('duration_seconds', 0.0):.1f}")
    c3.metric("Timeline Confidence", f"{tl_resp.get('timeline_confidence', 0.0):.2f}")
    c4.metric("Uncertain Timing Events", tl_stats.get("uncertain_ordering_count", 0))

    seq = " -> ".join(tl_resp.get("detected_stages", tl_stats.get("stage_sequence", []))) or "N/A"
    st.caption(f"**Detected stage progression:** {seq}")

    df = pd.DataFrame(tl_items)
    dated_df = df[df["timestamp"].notna()].copy()
    if not dated_df.empty:
        dated_df["timestamp_dt"] = pd.to_datetime(dated_df["timestamp"])
        fig = px.scatter(
            dated_df,
            x="timestamp_dt",
            y="attack_stage" if "attack_stage" in dated_df.columns else "stage",
            color="attack_stage" if "attack_stage" in dated_df.columns else "stage",
            size=[max(8, int((s or 0.5) * 18)) for s in dated_df["relevance_score"]],
            hover_data=["sequence_number", "event_type", "source_ip", "username", "relevance_score", "timing_status"],
            title="Chronological Attack Timeline",
        )
        fig.update_layout(height=380, xaxis_title="Timestamp", yaxis_title="Attack Stage")
        st.plotly_chart(fig, use_container_width=True)

    display_cols = [
        c
        for c in [
            "sequence_number",
            "timestamp",
            "attack_stage",
            "stage_confidence",
            "relevance_score",
            "timing_status",
            "ordering_uncertain",
            "branch_id",
            "event_description",
            "evidence_explanation",
        ]
        if c in df.columns
    ]
    st.dataframe(df[display_cols], use_container_width=True, hide_index=True)


def _render_incident_report(summary_resp: dict, tl_resp: dict) -> None:
    st.subheader("Incident Report")
    if not summary_resp.get("investigated"):
        st.info("Incident report has not been generated yet. Click **Run Investigation** above.")
        return

    st.info(summary_resp.get("summary_text") or "No summary text recorded.")

    ki = summary_resp.get("key_indicators", {})
    assets = summary_resp.get("affected_assets", {})
    tl_stats = tl_resp.get("timeline_stats", {})

    r1, r2 = st.columns(2)
    with r1:
        st.markdown("#### Source, Target & Scope")
        st.write(f"**Attack Type:** {summary_resp.get('attack_type') or ki.get('attack_type')}")
        st.write(f"**Source IP:** {summary_resp.get('source_ip')}")
        st.write(f"**Target System:** {summary_resp.get('target_ip')}")
        st.write(f"**Affected Account(s):** {summary_resp.get('affected_user')}")
        st.write(f"**Duration (s):** {tl_stats.get('duration_seconds', 0.0):.1f}s")
        st.write(f"**Generation Method:** `{summary_resp.get('generation_method', 'DETERMINISTIC_TEMPLATE')}`")
    with r2:
        st.markdown("#### Observed Impact & Sequence")
        st.write(f"**Observed Impact:** {summary_resp.get('observed_impact')}")
        st.write(f"**Attack Sequence:** {' -> '.join(ki.get('stage_sequence', [])) or 'Not established'}")
        st.write(f"**Relevant Events:** {ki.get('relevant_event_count', 0)}")
        st.write(f"**Log Sources:** {', '.join(assets.get('log_sources', [])) or 'N/A'}")

    uncertainties = summary_resp.get("uncertain_or_missing_information", [])
    if uncertainties:
        st.markdown("#### Unknown or Unconfirmed Information")
        for item in uncertainties:
            st.warning(item)

    st.markdown("#### Recommended Investigation Actions")
    actions = summary_resp.get("recommended_actions", [])
    for idx, action in enumerate(actions, start=1):
        st.markdown(f"{idx}. {action}")

    # Export CSV / Markdown report
    st.markdown("#### Export Incident Report")
    export_rows = [{
        "attack_id": summary_resp.get("attack_id"),
        "attack_type": summary_resp.get("attack_type"),
        "source_ip": summary_resp.get("source_ip"),
        "target_ip": summary_resp.get("target_ip"),
        "affected_user": summary_resp.get("affected_user"),
        "observed_impact": summary_resp.get("observed_impact"),
        "generation_method": summary_resp.get("generation_method"),
        "summary_text": summary_resp.get("summary_text"),
        "recommended_actions": " | ".join(actions),
        "uncertainties": " | ".join(uncertainties),
    }]
    csv_buf = io.StringIO()
    pd.DataFrame(export_rows).to_csv(csv_buf, index=False)

    e1, e2 = st.columns(2)
    e1.download_button(
        label="⬇️ Export Report (CSV)",
        data=csv_buf.getvalue(),
        file_name=f"incident_report_{str(summary_resp.get('attack_id', 'unknown'))[:8]}.csv",
        mime="text/csv",
    )
    e2.download_button(
        label="⬇️ Export Report (Markdown)",
        data=summary_resp.get("summary_text") or "",
        file_name=f"incident_report_{str(summary_resp.get('attack_id', 'unknown'))[:8]}.md",
        mime="text/markdown",
    )


def render_investigation() -> None:
    st.title("🔍 Post-Attack Investigation (Part 2)")
    st.markdown(
        "ML-based relevant event filtering, correlation graph analysis, chronological timeline "
        "reconstruction, SHAP explainability, and evidence-grounded incident reporting."
    )

    # 1. ML Model Status Bar
    with st.expander("ML Relevance Model Status & Controls", expanded=False):
        try:
            model_info = api_client.get_model_status()
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Model Status", model_info.get("status", "UNKNOWN"))
            mc2.metric("Algorithm", model_info.get("model_name") or "N/A")
            mc3.metric("Schema Version", model_info.get("feature_schema_version", "N/A"))
            mc4.metric("Thresholds (Low/High)", f"{model_info.get('low_threshold', 0.35):.2f} / {model_info.get('high_threshold', 0.70):.2f}")
            if model_info.get("model_version"):
                st.caption(f"Active version: `{model_info['model_version']}`")
            if model_info.get("error"):
                st.warning(model_info["error"])

            tcol1, tcol2 = st.columns([2, 1])
            with tcol1:
                algo_choice = st.selectbox(
                    "Model Algorithm for Training",
                    ["RandomForestClassifier", "XGBClassifier", "LogisticRegression"],
                )
            with tcol2:
                st.write("")
                st.write("")
                if st.button("Train / Retrain Model"):
                    with st.spinner("Training relevance classifier..."):
                        train_res = api_client.train_relevance_model(primary_model=algo_choice)
                    if train_res.get("status") == "TRAINED":
                        st.success(f"Model trained: {train_res.get('model_version')}")
                    else:
                        st.warning(f"Training status: {train_res.get('status')} — {train_res.get('message', '')}")
        except Exception as exc:
            st.error(f"Could not fetch ML model status: {exc}")

    # 2. Incident selector
    try:
        attacks_resp = api_client.get_attacks(limit=200)
        incidents = attacks_resp.get("items", [])
    except Exception as exc:
        st.error(f"Failed to load detected incidents from backend: {exc}")
        return

    if not incidents:
        st.info("No detected attack incidents found. Upload and analyze logs first.")
        return

    selected_idx = st.selectbox(
        "Select Attack Incident to Investigate",
        range(len(incidents)),
        format_func=lambda i: (
            f"{_SEVERITY_BADGE.get(incidents[i]['severity'], incidents[i]['severity'])} | "
            f"{incidents[i]['attack_type']} | src={incidents[i].get('source_ip') or 'N/A'} -> "
            f"tgt={incidents[i].get('target_ip') or 'N/A'} ({incidents[i]['attack_id'][:8]}...)"
        ),
    )
    incident = incidents[selected_idx]
    attack_id = incident["attack_id"]

    # 3. Investigation configuration + Run button
    with st.expander("Investigation Parameters", expanded=False):
        p1, p2, p3, p4 = st.columns(4)
        lookback = p1.number_input("Lookback (s)", min_value=0, max_value=86400, value=settings.candidate_lookback_seconds, step=60)
        lookahead = p2.number_input("Lookahead (s)", min_value=0, max_value=86400, value=settings.candidate_lookahead_seconds, step=60)
        rel_thresh = p3.slider("Correlation Relevance Threshold", 0.0, 1.0, float(settings.correlation_relevance_threshold), 0.05)
        edge_thresh = p4.slider("Min Correlation Edge Score", 0.0, 1.0, float(settings.correlation_min_edge_score), 0.05)

    if st.button("🚀 Run Investigation", type="primary", use_container_width=True):
        with st.spinner("Running candidate retrieval, ML relevance, SHAP, correlation, timeline & summary..."):
            try:
                api_client.run_investigation(
                    attack_id,
                    lookback_seconds=int(lookback),
                    lookahead_seconds=int(lookahead),
                    relevance_threshold=float(rel_thresh),
                    min_edge_score=float(edge_thresh),
                    include_shap=True,
                )
                st.success("Investigation completed and persisted.")
            except Exception as exc:
                st.error(f"Investigation failed: {exc}")

    # 4. Load persisted investigation results
    try:
        summary_resp = api_client.get_investigation_summary(attack_id)
        rel_resp = api_client.get_investigation_relevant_events(attack_id, limit=500)
        graph_resp = api_client.get_investigation_graph(attack_id)
        tl_resp = api_client.get_investigation_timeline(attack_id)
    except Exception as exc:
        st.error(f"Failed to retrieve investigation results: {exc}")
        return

    investigated = bool(summary_resp.get("investigated") or rel_resp.get("total_candidates", 0) > 0)
    if not investigated:
        _render_investigation_overview(incident, rel_resp, investigated=False)
        st.warning("This incident has not been investigated yet. Click **Run Investigation** above.")
        return

    # 5. All 6 Investigation Sections as Tabs
    tab_ov, tab_rel, tab_graph, tab_tl, tab_shap, tab_rep = st.tabs([
        "📊 Overview",
        "🎯 Relevant Events",
        "🕸️ Attack Graph",
        "🕒 Timeline",
        "🧠 Explainable AI",
        "📋 Incident Report",
    ])

    with tab_ov:
        _render_investigation_overview(incident, rel_resp, investigated=True)

    with tab_rel:
        _render_relevant_events_explorer(attack_id, rel_resp)

    with tab_graph:
        _render_attack_graph(graph_resp.get("graph", {}))

    with tab_tl:
        _render_timeline(tl_resp)

    with tab_shap:
        st.subheader("Explainable AI (SHAP Feature Importance)")
        st.caption(
            "SHAP explains how observable features influenced the ML relevance score; "
            "it does not independently prove malicious intent."
        )
        global_shap = rel_resp.get("shap_global_importance", [])
        if global_shap:
            _render_shap_chart(
                global_shap,
                title="Global Mean |SHAP| Feature Importance Across Candidate Events",
                value_key="mean_abs_shap",
            )
            st.dataframe(pd.DataFrame(global_shap), use_container_width=True, hide_index=True)
        else:
            st.info("Run an investigation with SHAP enabled to view global feature importance.")

    with tab_rep:
        _render_incident_report(summary_resp, tl_resp)
