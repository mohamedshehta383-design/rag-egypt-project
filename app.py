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
@import url('https://fonts.googleapis.com/css2?family=Amiri:wght@400;700&family=Cairo:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    direction: rtl;
    font-family: 'Cairo', sans-serif;
}

.stApp {
    background: radial-gradient(ellipse at top, #0d211c 0%, #06120f 60%);
    color: #ece1c8;
}

h1, h2, h3 {
    font-family: 'Amiri', serif !important;
    color: #e8c874 !important;
    text-align: right;
}

h1 {
    position: relative;
    padding: 18px 24px !important;
    border: 2px solid #c9a227;
    border-radius: 40px;
    background: linear-gradient(180deg, rgba(201,162,39,0.08), rgba(0,0,0,0));
    box-shadow: 0 0 18px rgba(201,162,39,0.35), inset 0 0 12px rgba(201,162,39,0.15);
}

h1::before {
    content: "𓋹 𓂀 𓆣";
    display: block;
    font-size: 0.35em;
    letter-spacing: 10px;
    color: #2b8c7c;
    text-align: center;
    margin-bottom: 6px;
    opacity: 0.85;
}

h1::after {
    content: "";
    display: block;
    height: 2px;
    margin-top: 14px;
    background: linear-gradient(90deg, transparent, #e8c874, transparent);
    animation: scanline 3s linear infinite;
}

@keyframes scanline {
    0%   { opacity: 0.2; transform: scaleX(0.3); }
    50%  { opacity: 1;   transform: scaleX(1); }
    100% { opacity: 0.2; transform: scaleX(0.3); }
}

p {
    color: #c9bfa3 !important;
    text-align: right;
}

section[data-testid="stSidebar"] {
    background: #0a1a17;
    border-left: 1px solid #c9a227;
}

section[data-testid="stSidebar"] * {
    color: #ece1c8 !important;
}

[data-testid="stChatMessage"] {
    background: #0d211c !important;
    border: 1px solid #2b8c7c;
    border-radius: 14px !important;
    box-shadow: 0 0 10px rgba(43,140,124,0.25);
}

[data-testid="stChatInput"] textarea,
.stTextInput input {
    background-color: #0a1a17 !important;
    color: #ece1c8 !important;
    border: 1px solid #c9a227 !important;
    border-radius: 24px !important;
}

button {
    background-color: #16332c !important;
    color: #e8c874 !important;
    border: 1px solid #c9a227 !important;
    border-radius: 20px !important;
}

hr {
    border-color: #2b8c7c !important;
    opacity: 0.4;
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
