import streamlit as st
import uuid
from frontend.api_client import APIClient
from frontend.components.alert import render_alert

st.set_page_config(
    page_title="智能医疗问诊助手",
    page_icon="🏥",
    layout="wide",
)

st.title("🩺 智能医疗问诊助手")
st.caption("基于 AI 的智能症状分析系统 — 描述您的症状，支持多轮追问")

client = APIClient(base_url="http://localhost:8000")

# --- Session state ---
if "messages" not in st.session_state:
    st.session_state.messages = []  # [(role, content)]

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]

if "profile_set" not in st.session_state:
    st.session_state.profile_set = False

if "last_severity" not in st.session_state:
    st.session_state.last_severity = None

# --- Sidebar: profile + controls ---
with st.sidebar:
    st.header("🪪 个人信息")

    with st.form("profile_form"):
        age = st.number_input("年龄", 0, 150, 30, 1, key="profile_age")
        gender = st.selectbox("性别", ["male", "female", "other"],
                              format_func=lambda x: {"male": "男", "female": "女", "other": "其他"}[x],
                              key="profile_gender")
        med_hist = st.multiselect("既往病史", ["高血压", "糖尿病", "冠心病", "哮喘", "无"],
                                  default=["无"], key="profile_history")
        if st.form_submit_button("保存", use_container_width=True):
            st.session_state.profile_set = True
            st.success("已保存")

    st.divider()
    st.caption(f"会话 ID: `{st.session_state.session_id}`")

    if st.button("🔄 新建会话", use_container_width=True):
        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.session_state.messages = []
        st.session_state.last_severity = None
        st.rerun()

    if st.button("🗑️ 清除对话", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_severity = None
        st.rerun()

# --- Main chat area ---
chat_container = st.container()

with chat_container:
    # Show welcome message
    if not st.session_state.messages:
        st.info("👋 您好！请先填写左侧个人信息（年龄/性别/病史），然后在下方输入框中描述您的症状或问题进行咨询。")

    # Render conversation history
    for role, content in st.session_state.messages:
        if role == "user":
            with st.chat_message("user"):
                st.markdown(content)
        else:
            with st.chat_message("assistant"):
                st.markdown(content)

# --- Alert for last severity ---
if st.session_state.last_severity:
    with st.container():
        render_alert(st.session_state.last_severity)

# --- Input area ---
if prompt := st.chat_input("请描述您的症状，或继续追问..."):
    if not st.session_state.profile_set and not st.session_state.messages:
        st.warning("请先在左侧填写年龄和性别信息")
        st.stop()

    st.session_state.messages.append(("user", prompt))

    with st.spinner("正在分析..."):
        try:
            age_val = st.session_state.get("profile_age", None)
            gender_val = st.session_state.get("profile_gender", None)
            history_val = [h for h in st.session_state.get("profile_history", []) if h != "无"]

            result = client.consult(
                symptoms=prompt,
                age=age_val if st.session_state.profile_set else None,
                gender=gender_val if st.session_state.profile_set else None,
                medical_history=history_val,
                session_id=st.session_state.session_id,
            )

            reply = result["analysis"]["health_advice"]
            st.session_state.messages.append(("assistant", reply))
            st.session_state.last_severity = result["severity"]
            st.rerun()

        except Exception as e:
            st.error(f"分析失败: {e}")
