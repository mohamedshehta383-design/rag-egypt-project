# Lab 7 — RAG System | الحضارة المصرية القديمة

مشروع تعليمي لبناء نظام **Retrieval-Augmented Generation (RAG)** كامل من الصفر، بيانات المشروع عن **الحضارة المصرية القديمة** (الأهرامات، توت عنخ آمون، كليوباترا، الهيروغليفية، نهر النيل، الأساطير، التحنيط، رمسيس الثاني، أبو الهول).

## 📁 هيكل المشروع

```
rag_project/
├── data/                      # المستندات المصدرية (10 ملفات .txt)
│   ├── doc_01_pyramids.txt
│   ├── doc_02_tutankhamun.txt
│   ├── doc_03_cleopatra.txt
│   ├── doc_04_hieroglyphs.txt
│   ├── doc_05_nile_river.txt
│   ├── doc_06_mythology.txt
│   ├── doc_07_mummification.txt
│   ├── doc_08_ramses_ii.txt
│   └── doc_09_sphinx.txt
├── rag_pipeline.py            # كل منطق الـ RAG كـ سكريبت Python قابل لإعادة الاستخدام
├── Lab7_RAG.ipynb              # نفس المنطق لكن كـ Notebook تفاعلي خطوة بخطوة
├── app.py                     # واجهة ويب تفاعلية (Streamlit) بشكل chat
├── requirements.txt
└── README.md
```

## ⚙️ التقنيات المستخدمة

| المرحلة | الأداة |
|---|---|
| Embeddings | `sentence-transformers` (نموذج `paraphrase-multilingual-MiniLM-L12-v2` — يدعم عربي وإنجليزي) |
| Vector Store | `FAISS` (محلي، مجاني، سريع) |
| Generation (LLM) | `OpenAI API` (اختياري — النظام شغال حتى من غيره) |

## 🚀 طريقة التشغيل

### الخيار 1: Jupyter Notebook (موصى به للتعلم)
```bash
pip install -r requirements.txt
jupyter notebook Lab7_RAG.ipynb
```
نفّذ الخلايا بالترتيب من فوق لتحت.

### الخيار 2: تشغيل السكريبت مباشرة
```bash
pip install -r requirements.txt
python rag_pipeline.py
```

### الخيار 3: واجهة ويب تفاعلية (Streamlit) 🌐
```bash
pip install -r requirements.txt
streamlit run app.py
```
هتفتح واجهة chat في المتصفح، فيها:
- خانة لإدخال مفتاح OpenAI API (اختياري) من الشريط الجانبي
- سلايدر للتحكم في عدد المقاطع المسترجعة (Top-K)
- عرض المصادر المسترجعة تحت كل إجابة
- سجل محادثة كامل خلال الجلسة

## 🔑 استخدام مفتاح OpenAI (اختياري)

النظام هيشتغل من غير مفتاح API، لكن هيرجعلك أقرب المقاطع النصية كإجابة احتياطية بدل إجابة مصاغة بالكامل.

لتفعيل التوليد الكامل بالـ LLM:
```bash
export OPENAI_API_KEY="sk-..."
```
أو لو في الـ notebook، اكتبها في الخلية المخصصة:
```python
os.environ["OPENAI_API_KEY"] = "sk-..."
```

## ➕ إضافة بيانات جديدة

ببساطة ضيف أي ملف `.txt` جديد داخل مجلد `data/` وأعد تشغيل خطوات بناء الفهرس (chunking + embedding). النظام هيتعامل معاه تلقائيًا.

## 💡 أفكار للتوسّع

- استبدال FAISS بـ Chroma أو Pinecone أو Weaviate.
- استخدام نموذج embeddings عربي متخصص (مثل `CAMeL-Lab` أو `AraBERT`-based embeddings).
- استبدال OpenAI بنموذج مفتوح المصدر عبر Hugging Face أو Groq API.
- إضافة واجهة ويب باستخدام Streamlit أو Gradio.
- تقييم جودة الاسترجاع باستخدام مقاييس مثل Recall@k أو MRR.
