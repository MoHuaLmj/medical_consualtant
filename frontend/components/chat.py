# frontend/components/chat.py
import streamlit as st
from typing import Optional


def render_chat_input() -> tuple:
    with st.container():
        symptoms = st.text_area(
            "请描述您的症状",
            placeholder="例如: 头痛发烧三天，体温38.5度，伴有咳嗽...",
            height=100,
            key="symptoms_input",
        )
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("年龄", min_value=0, max_value=150, value=30, step=1)
        with col2:
            gender = st.selectbox("性别", ["male", "female", "other"], format_func=lambda x: {"male": "男", "female": "女", "other": "其他"}[x])

        medical_history = st.multiselect(
            "既往病史",
            ["高血压", "糖尿病", "冠心病", "哮喘", "肝炎", "肾炎", "甲亢", "甲减", "无"],
            default=["无"],
        )

        submitted = st.button("开始分析", type="primary", use_container_width=True)

    return symptoms, age, gender, medical_history, submitted
