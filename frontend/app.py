# frontend/app.py
import streamlit as st
from frontend.api_client import APIClient
from frontend.components.chat import render_chat_input
from frontend.components.result import render_result
from frontend.components.alert import render_alert


st.set_page_config(
    page_title="智能医疗问诊助手",
    page_icon="🏥",
    layout="wide",
)

st.title("🩺 智能医疗问诊助手")
st.caption("基于 AI 的智能症状分析系统 — 输入您的症状，获取个性化健康建议")

client = APIClient(base_url="http://localhost:8000")

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

with st.sidebar:
    st.header("📋 历史记录")
    for idx, item in enumerate(reversed(st.session_state.history[-10:])):
        with st.expander(f"{item['symptoms'][:20]}...", expanded=False):
            st.write(f"**严重度**: {item.get('severity', 'N/A')}")
            if st.button("查看详情", key=f"hist_{idx}"):
                st.session_state.last_result = item
                st.rerun()

symptoms, age, gender, medical_history, submitted = render_chat_input()

if submitted and symptoms.strip():
    with st.spinner("正在分析您的症状..."):
        try:
            result = client.consult(
                symptoms=symptoms,
                age=age,
                gender=gender,
                medical_history=[h for h in medical_history if h != "无"],
            )
            st.session_state.last_result = {
                "symptoms": symptoms[:100],
                "severity": result["severity"]["level"],
                "analysis": result["analysis"],
                "severity_detail": result["severity"],
            }
            st.session_state.history.append(st.session_state.last_result)
            st.rerun()
        except Exception as e:
            st.error(f"分析失败: {e}")

if st.session_state.last_result:
    severity_detail = st.session_state.last_result.get("severity_detail", {})
    render_alert(severity_detail)
    render_result(st.session_state.last_result.get("analysis", {}))
