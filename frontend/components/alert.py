# frontend/components/alert.py
import streamlit as st


def render_alert(severity: dict):
    level = severity.get("level", "low")
    emergency = severity.get("emergency_alert", False)

    if level == "critical" or emergency:
        st.markdown("""
        <div style="background:#d32f2f;color:white;padding:16px;border-radius:8px;margin:12px 0;">
            <h3 style="margin:0;color:white;">🚨 紧急提醒：请立即就医！</h3>
            <p style="margin:8px 0 0 0;font-size:14px;">您的症状需要紧急医疗关注，请立即前往最近医院急诊科或拨打120。</p>
        </div>
        """, unsafe_allow_html=True)
        st.error(f"严重度: {level.upper()} — {severity.get('reason', '')}")

    elif level == "high":
        st.warning(f"⚠️ 高风险 — {severity.get('reason', '')}，建议尽快就医。")
    elif level == "medium":
        st.info(f"中等风险 — {severity.get('reason', '')}，建议近期就诊。")
    else:
        st.success(f"低风险 — {severity.get('reason', '')}")

    st.caption("⚠️ 本建议仅供参考，不能替代专业医疗诊断。如有不适请及时就医。")
