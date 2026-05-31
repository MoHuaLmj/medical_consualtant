# frontend/components/result.py
import streamlit as st


def render_result(analysis: dict):
    st.markdown("### 分析结果")

    entities = analysis.get("entities", [])
    if entities:
        entity_names = [e["name"] for e in entities]
        st.markdown(f"**识别症状**: {'、'.join(entity_names)}")

    intent = analysis.get("intent", "")
    if intent:
        st.caption(f"分析意图: {intent}")

    st.markdown("---")
    st.markdown(analysis.get("health_advice", "暂无分析结果"))
