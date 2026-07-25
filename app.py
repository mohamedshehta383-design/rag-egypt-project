"""
app.py
------
واجهة ويب تفاعلية بسيطة لنظام RAG عن الحضارة المصرية القديمة، باستخدام Streamlit.

تشغيل:
    streamlit run app.py
"""

import os
import streamlit as st
from rag_pipeline import (
    build_index_from_data,
    ask,
    TOP_K,
)

st.set_page_config(
    page_title="نظام RAG | الحضارة المصرية القديمة",
    page_icon="🏺",
    layout="centered",
)

# ---------------------------------------------------------------------------
# تنسيق بسيط لدعم الاتجاه من اليمين لليسار (RTL) للنصوص العربية
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp, .stMarkdown, .stTextInput, p, h1, h2, h3 {
        direction: rtl;
        text-align: right;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🏺 مساعد الحضارة المصرية القديمة")
st.caption("نظام RAG (Retrieval-Augmented Generation) — اسأل أي سؤال عن الأهرامات، الفراعنة، الهيروغليفية، وغيرها.")

# ---------------------------------------------------------------------------
# الشريط الجانبي: إعدادات
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ الإعدادات")
    api_key_input = st.text_input(
        "مفتاح Groq API (مجاني - بدون بطاقة ائتمان)",
        type="password",
        help="احصل على مفتاح مجاني من console.groq.com/keys. لو سبتها فاضية، النظام هيرجعلك أقرب المقاطع النصية بدل إجابة مصاغة بالكامل.",
    )
    if api_key_input:
        os.environ["GROQ_API_KEY"] = api_key_input

    st.markdown(
        "[🔑 احصل على مفتاح Groq مجاني من هنا](https://console.groq.com/keys)"
    )

    k = st.slider("عدد المقاطع المسترجعة (Top-K)", min_value=1, max_value=5, value=TOP_K)

    st.divider()
    st.markdown(
        "**المصادر المتاحة:**\n"
        "- أهرامات الجيزة\n"
        "- توت عنخ آمون\n"
        "- كليوباترا السابعة\n"
        "- الهيروغليفية وحجر رشيد\n"
        "- نهر النيل\n"
        "- الديانة والآلهة\n"
        "- التحنيط\n"
        "- رمسيس الثاني\n"
        "- أبو الهول"
    )

# ---------------------------------------------------------------------------
# بناء الفهرس مرة واحدة وتخزينه في الـ session (عشان الأداء)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="جاري تحميل نموذج الـ embeddings وبناء الفهرس (أول مرة بس)...")
def get_index():
    return build_index_from_data()

rag_index = get_index()

# ---------------------------------------------------------------------------
# سجل المحادثة
# ---------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

for entry in st.session_state.history:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        if entry.get("sources"):
            with st.expander("📚 المصادر المسترجعة"):
                for source, score in entry["sources"]:
                    st.markdown(f"- **{source}** (تشابه: {score:.2f})")

query = st.chat_input("اكتب سؤالك هنا...")

if query:
    st.session_state.history.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("جاري البحث والإجابة..."):
            answer, retrieved = ask(rag_index, query, k=k)
        st.markdown(answer)
        sources = [(chunk.source, score) for chunk, score in retrieved]
        with st.expander("📚 المصادر المسترجعة"):
            for source, score in sources:
                st.markdown(f"- **{source}** (تشابه: {score:.2f})")

    st.session_state.history.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
