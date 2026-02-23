import io
import re
from html import escape as html_escape

import nltk
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.stem import WordNetLemmatizer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from wordcloud import WordCloud

st.set_page_config(
    page_title="COVID-19 Tweet Sentiment and Topic Analysis",
    page_icon="",
    layout="wide",
)

@st.cache_resource
def init_nlp():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("vader_lexicon", quiet=True)
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
    analyzer = SentimentIntensityAnalyzer()
    return stop_words, lemmatizer, analyzer


STOP_WORDS, LEMMATIZER, SIA = init_nlp()
SENTIMENT_ORDER = ["Positive", "Neutral", "Negative"]
SENTIMENT_COLORS = {
    "Positive": "#2fbf71",
    "Neutral": "#6d7d93",
    "Negative": "#de5d68",
}
SENTIMENT_ICONS = {
    "Total Tweets Analyzed": "📊",
    "Positive Count": "✅",
    "Neutral Count": "➖",
    "Negative Count": "⚠️",
}

st.markdown(
    """
<style>
:root {
    --bg: #0d1117;
    --card: #161b22;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #2f81f7;
    --positive: #2fbf71;
    --neutral: #6d7d93;
    --negative: #de5d68;
}
.stApp {
    background:
      radial-gradient(1200px 500px at -10% -20%, #12213a 0%, transparent 50%),
      radial-gradient(900px 380px at 100% 0%, #0d2b4a 0%, transparent 45%),
      var(--bg);
    color: var(--text);
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1220 0%, #0a1423 100%);
    border-right: 1px solid #202938;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 6px 8px;
    transition: background 0.2s ease, border-color 0.2s ease;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: rgba(88, 166, 255, 0.08);
    border-color: rgba(88, 166, 255, 0.3);
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: rgba(47, 129, 247, 0.2);
    border-color: rgba(47, 129, 247, 0.55);
    box-shadow: inset 0 0 0 1px rgba(88, 166, 255, 0.2);
}
.block-container {
    max-width: 1400px;
    padding-top: 2.4rem;
    padding-bottom: 1.4rem;
}
header[data-testid="stHeader"] {
    display: none;
}
.dashboard-title {
    display: block;
    font-size: 2.25rem;
    font-weight: 800;
    line-height: 1.28;
    letter-spacing: 0.2px;
    margin: 0.35rem 0 0.2rem 0;
    padding-top: 0.2rem;
    overflow: visible;
}
.dashboard-subtitle {
    color: var(--muted);
    margin-bottom: 1rem;
}
.hero-strip {
    background: linear-gradient(90deg, rgba(47,129,247,0.18), rgba(88,166,255,0.06));
    border: 1px solid #22314a;
    border-radius: 14px;
    padding: 14px 18px;
    margin-bottom: 1rem;
}
.metric-card {
    background: linear-gradient(145deg, #111a2c, #151d2e);
    border: 1px solid #2a3a57;
    border-radius: 14px;
    padding: 16px 18px;
    margin-bottom: 12px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.22);
}
.metric-label {
    color: var(--muted);
    font-size: 0.85rem;
}
.metric-value {
    font-size: 1.45rem;
    font-weight: 700;
    color: var(--text);
}
.panel-title {
    font-size: 1.07rem;
    font-weight: 600;
    margin-bottom: 0.35rem;
}
footer {visibility: hidden;}
[data-testid="stToolbar"] {visibility: hidden;}
.kpi-card {
    background: linear-gradient(160deg, #111827 0%, #1b2436 100%);
    border: 1px solid #2a354b;
    border-radius: 16px;
    padding: 16px 18px;
    min-height: 110px;
    box-shadow: 0 10px 26px rgba(0,0,0,0.25);
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
}
.kpi-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 16px 30px rgba(0,0,0,0.34);
}
.kpi-title {
    color: #9da8b8;
    font-size: 0.85rem;
    margin-bottom: 8px;
}
.kpi-value {
    color: #f4f7fb;
    font-size: 2rem;
    font-weight: 700;
    line-height: 1.1;
}
.kpi-icon {
    font-size: 1.1rem;
    margin-right: 6px;
}
.kpi-positive { border-left: 4px solid var(--positive); }
.kpi-neutral { border-left: 4px solid var(--neutral); }
.kpi-negative { border-left: 4px solid var(--negative); }
.kpi-total { border-left: 4px solid #4d9fff; }
.insight-box {
    background: linear-gradient(155deg, rgba(26,36,54,0.92), rgba(20,28,41,0.92));
    border: 1px solid #2a3a55;
    border-radius: 14px;
    padding: 14px 18px 12px 22px;
    margin: 0.4rem 0 1rem 0;
}
.wordcloud-subtitle {
    color: #9aa7b8;
    margin-top: -0.25rem;
    margin-bottom: 0.8rem;
    font-size: 0.9rem;
}
.project-footer {
    margin-top: 2rem;
    border-top: 1px solid #233149;
    color: #99a6b8;
    padding-top: 1rem;
    padding-bottom: 0.8rem;
    font-size: 0.9rem;
    text-align: center;
}
</style>
    """,
    unsafe_allow_html=True,
)


def clean_text(text: str) -> str:
    text = re.sub(r"http\S+", "", str(text))
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = text.lower()
    tokens = text.split()
    tokens = [LEMMATIZER.lemmatize(w) for w in tokens if w.isalpha()]
    tokens = [w for w in tokens if w not in STOP_WORDS and len(w) > 2]
    return " ".join(tokens)


def sentiment_label(text: str) -> str:
    score = SIA.polarity_scores(text)["compound"]
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


def metric_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(title: str, value: str, tone: str = "total") -> None:
    tone_class = {
        "positive": "kpi-positive",
        "neutral": "kpi-neutral",
        "negative": "kpi-negative",
        "total": "kpi-total",
    }.get(tone, "kpi-total")
    icon = SENTIMENT_ICONS.get(title, "📌")
    st.markdown(
        f"""
        <div class="kpi-card {tone_class}">
            <div class="kpi-title"><span class="kpi-icon">{icon}</span>{title}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_sentiment_summary(sentiment_counts: pd.DataFrame, total_count: int) -> pd.DataFrame:
    summary = sentiment_counts.copy()
    summary["Percent"] = np.where(
        total_count > 0,
        (summary["Count"] / total_count * 100).round(2),
        0,
    )
    return summary


def compute_model_evaluation(y_true: pd.Series, y_pred: pd.Series):
    labels = SENTIMENT_ORDER
    accuracy = accuracy_score(y_true, y_pred)
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    report_rows = []
    for name in labels + ["macro avg", "weighted avg"]:
        stats = report_dict.get(name, {})
        report_rows.append(
            {
                "Class": name,
                "Precision": float(stats.get("precision", 0)),
                "Recall": float(stats.get("recall", 0)),
                "F1-score": float(stats.get("f1-score", 0)),
                "Support": int(stats.get("support", 0)),
            }
        )
    report_rows.append(
        {
            "Class": "accuracy",
            "Precision": float(accuracy),
            "Recall": float(accuracy),
            "F1-score": float(accuracy),
            "Support": int(len(y_true)),
        }
    )
    report_df = pd.DataFrame(report_rows)
    for col in ["Precision", "Recall", "F1-score"]:
        report_df[col] = pd.to_numeric(report_df[col], errors="coerce").fillna(0).round(3)
    report_df["Support"] = pd.to_numeric(report_df["Support"], errors="coerce").fillna(0).astype(int)

    macro_precision = float(report_dict.get("macro avg", {}).get("precision", 0))
    macro_recall = float(report_dict.get("macro avg", {}).get("recall", 0))
    macro_f1 = float(report_dict.get("macro avg", {}).get("f1-score", 0))

    conf_mat = confusion_matrix(y_true, y_pred, labels=labels)
    conf_mat_df = pd.DataFrame(conf_mat, index=labels, columns=labels)
    metrics = {
        "accuracy": accuracy,
        "precision": macro_precision,
        "recall": macro_recall,
        "f1": macro_f1,
    }
    return metrics, report_df, conf_mat_df


def generate_sentiment_insights(
    sentiment_summary: pd.DataFrame,
    total: int,
    peak_time_text: str | None = None,
) -> list[str]:
    if sentiment_summary.empty or total == 0:
        return ["No insights available because no valid tweets were processed."]

    max_row = sentiment_summary.sort_values("Percent", ascending=False).iloc[0]
    min_row = sentiment_summary.sort_values("Percent", ascending=True).iloc[0]

    insights = [
        f"Dominant sentiment is {max_row['Sentiment']} at {max_row['Percent']:.2f}% ({int(max_row['Count']):,} tweets).",
        f"Least represented sentiment is {min_row['Sentiment']} at {min_row['Percent']:.2f}% ({int(min_row['Count']):,} tweets).",
        f"Total analyzed tweets: {total:,} after preprocessing and filtering.",
    ]
    if peak_time_text:
        insights.append(f"Peak tweet activity window observed at {peak_time_text}.")

    spread = float(max_row["Percent"] - min_row["Percent"])
    insights.append(f"Sentiment spread is {spread:.2f} percentage points between top and bottom classes.")
    return insights[:5]


def _pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_simple_pdf_report(title: str, lines: list[str]) -> bytes:
    y_start = 790
    line_step = 16
    safe_lines = [title] + lines

    content_parts = ["BT", "/F1 14 Tf", f"40 {y_start} Td", f"({_pdf_escape(safe_lines[0])}) Tj", "/F1 10 Tf"]
    y_cursor = y_start
    for line in safe_lines[1:]:
        y_cursor -= line_step
        if y_cursor < 40:
            break
        content_parts.append(f"0 -{line_step} Td")
        content_parts.append(f"({_pdf_escape(line)}) Tj")
    content_parts.append("ET")
    content_stream = "\n".join(content_parts).encode("latin-1", errors="replace")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(content_stream)} >>\nstream\n".encode("latin-1") + content_stream + b"\nendstream\nendobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF"
        ).encode("latin-1")
    )
    return bytes(pdf)


def build_topic_model(df: pd.DataFrame, num_topics: int = 5):
    vectorizer = CountVectorizer(max_df=0.95, min_df=2, max_features=900)
    matrix = vectorizer.fit_transform(df["clean_text"])
    lda = LatentDirichletAllocation(n_components=num_topics, random_state=42)
    topic_matrix = lda.fit_transform(matrix)
    terms = vectorizer.get_feature_names_out()
    dominant_topic = topic_matrix.argmax(axis=1) + 1
    return lda, terms, dominant_topic


@st.cache_data(show_spinner=False)
def load_dataset(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def prepare_analysis_df(df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    data = df.dropna(subset=["text"]).copy().head(max_rows)
    data["text"] = data["text"].astype(str)
    data["clean_text"] = data["text"].apply(clean_text)
    data = data[data["clean_text"].str.strip() != ""].copy()
    data["sentiment"] = data["text"].apply(sentiment_label)
    return data


@st.cache_data(show_spinner=False)
def cached_topic_model(df: pd.DataFrame, num_topics: int):
    return build_topic_model(df, num_topics=num_topics)


def infer_topic_interpretation(keywords: list[str]) -> str:
    keyset = set(keywords)
    if keyset & {"case", "cases", "death", "deaths", "report", "reported", "update"}:
        return "Primarily discusses case counts and death reporting trends."
    if keyset & {"vaccine", "vaccination", "dose", "booster", "immunity"}:
        return "Focuses on vaccine rollout, doses, and immunization discussion."
    if keyset & {"policy", "government", "lockdown", "restriction", "guideline"}:
        return "Centers on policy actions, restrictions, and governance response."
    if keyset & {"hospital", "doctor", "patient", "icu", "healthcare"}:
        return "Highlights healthcare capacity, hospitals, and medical response."
    if keyset & {"economy", "job", "market", "business", "work"}:
        return "Reflects economic impact, jobs, and business-related concerns."
    return "General public discourse around COVID-19 events and reactions."


def format_topic_title(topic_num: int) -> str:
    return f"topic=Topic {topic_num}"


def normalize_sentiment_label(value: str) -> str:
    raw = str(value).strip().lower()
    if raw in {"positive", "pos", "1", "2"}:
        return "Positive"
    if raw in {"negative", "neg", "-1", "0"}:
        return "Negative"
    return "Neutral"


def detect_datetime_column(df: pd.DataFrame):
    preferred = [
        "created_at",
        "date",
        "datetime",
        "timestamp",
        "tweet_created_at",
        "tweet_date",
        "time",
    ]
    lower_to_actual = {str(col).strip().lower(): col for col in df.columns}
    candidates = [lower_to_actual[c] for c in preferred if c in lower_to_actual]
    candidates += [
        col for col in df.columns
        if col not in candidates and any(k in str(col).lower() for k in ("date", "time"))
    ]

    for col in candidates:
        parsed = pd.to_datetime(df[col], errors="coerce", utc=True)
        if parsed.notna().mean() >= 0.5:
            return col, parsed
    return None, None


@st.cache_data(show_spinner=False)
def prepare_sentiment_df(df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    data = df.copy().head(max_rows)
    _, parsed_time = detect_datetime_column(data)
    if parsed_time is not None:
        data["tweet_time"] = parsed_time
    data["text"] = data["text"].astype(str)
    data = data.dropna(subset=["text"])
    data["clean_text"] = data["text"].apply(clean_text)
    data = data[data["clean_text"].str.strip() != ""].copy()

    label_columns = ["sentiment", "label", "target", "sentiment_label"]
    label_col = next((c for c in label_columns if c in data.columns), None)
    if label_col:
        data["target_sentiment"] = data[label_col].apply(normalize_sentiment_label)
    else:
        data["target_sentiment"] = data["text"].apply(sentiment_label)
    columns = ["text", "clean_text", "target_sentiment"]
    if "tweet_time" in data.columns:
        columns.append("tweet_time")
    return data[columns]


@st.cache_data(show_spinner=False)
def train_and_predict_sentiment(data: pd.DataFrame):
    vectorizer = CountVectorizer(max_features=6000, ngram_range=(1, 2), min_df=2)
    x = vectorizer.fit_transform(data["clean_text"])
    y = data["target_sentiment"].values

    if len(np.unique(y)) < 2:
        return y, np.array(["Neutral"])

    model = LogisticRegression(max_iter=350, random_state=42)
    model.fit(x, y)
    preds = model.predict(x)
    return preds, vectorizer.get_feature_names_out()


st.markdown(
    '<div class="dashboard-title">COVID-19 Tweet Intelligence Dashboard</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="dashboard-subtitle">Professional dashboard for sentiment intelligence and LDA topic discovery.</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero-strip">Upload a CSV with <b>text</b> column, then switch sections from the sidebar.</div>',
    unsafe_allow_html=True,
)


nav_options = ["Upload Dataset", "Sentiment Analysis", "Topic Analysis", "Insights"]
if "page_nav" not in st.session_state:
    st.session_state.page_nav = "Upload Dataset"

with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Go to section",
        nav_options,
        key="page_nav",
    )

    st.markdown("---")
    uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])
    max_rows = st.slider("Rows for fast analysis", 5000, 100000, 25000, 5000)
    st.caption("Required text column: `text`")

if uploaded_file is not None:
    with st.spinner("Loading dataset..."):
        raw_df = load_dataset(uploaded_file.getvalue())
    if "text" not in raw_df.columns:
        st.error("Dataset must contain a `text` column.")
        st.stop()
else:
    st.info("Upload a dataset from the sidebar to begin analysis.")
    st.stop()

if page == "Upload Dataset":
    row_count = len(raw_df)
    left, right = st.columns([1, 2])
    with left:
        metric_card("Total Uploaded Rows", f"{row_count:,}")
        metric_card("Rows Selected for Analysis", f"{min(max_rows, row_count):,}")
    with right:
        st.markdown('<div class="panel-title">Dataset Preview</div>', unsafe_allow_html=True)
        st.dataframe(raw_df[["text"]].head(20), use_container_width=True)

if page in {"Topic Analysis", "Insights"}:
    with st.spinner("Preprocessing tweets for analysis..."):
        data = prepare_analysis_df(raw_df[["text"]], max_rows=max_rows)
    if data.empty:
        st.warning("No usable text found after preprocessing.")
        st.stop()

if page == "Sentiment Analysis":
    with st.spinner("Training Logistic Regression sentiment model..."):
        sentiment_df = prepare_sentiment_df(raw_df, max_rows=max_rows)
        predictions, _ = train_and_predict_sentiment(sentiment_df)
    sentiment_df["predicted_sentiment"] = predictions

    total = len(sentiment_df)
    pos_count = int((sentiment_df["predicted_sentiment"] == "Positive").sum())
    neu_count = int((sentiment_df["predicted_sentiment"] == "Neutral").sum())
    neg_count = int((sentiment_df["predicted_sentiment"] == "Negative").sum())

    st.subheader("Sentiment Overview")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card("Total Tweets Analyzed", f"{total:,}", tone="total")
    with k2:
        kpi_card("Positive Count", f"{pos_count:,}", tone="positive")
    with k3:
        kpi_card("Neutral Count", f"{neu_count:,}", tone="neutral")
    with k4:
        kpi_card("Negative Count", f"{neg_count:,}", tone="negative")

    st.markdown("<div style='height: 16px'></div>", unsafe_allow_html=True)
    st.subheader("Sentiment Distribution")
    c1, c2 = st.columns([1.3, 1])
    sentiment_counts = (
        sentiment_df["predicted_sentiment"]
        .value_counts()
        .reindex(SENTIMENT_ORDER, fill_value=0)
        .reset_index()
    )
    sentiment_counts.columns = ["Sentiment", "Count"]
    sentiment_summary = build_sentiment_summary(sentiment_counts, total)

    with c1:
        fig_bar = px.bar(
            sentiment_counts,
            x="Sentiment",
            y="Count",
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS,
            template="plotly_dark",
            title="Tweet Sentiment Distribution (Count by Class)",
        )
        fig_bar.update_traces(
            hovertemplate="<b>%{x}</b><br>Tweets: %{y:,}<extra></extra>"
        )
        fig_bar.update_layout(
            height=420,
            margin=dict(l=20, r=10, t=52, b=10),
            showlegend=False,
            xaxis_title="Sentiment Class",
            yaxis_title="Tweet Count",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis=dict(
                gridcolor="rgba(154,169,186,0.16)",
                zeroline=False,
                title_font=dict(size=14),
                tickfont=dict(size=12),
            ),
            xaxis=dict(showgrid=False, title_font=dict(size=14), tickfont=dict(size=12)),
            title_font=dict(size=16),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with c2:
        pie = go.Figure(
            data=[
                go.Pie(
                    labels=sentiment_counts["Sentiment"],
                    values=sentiment_counts["Count"],
                    hole=0.32,
                    textinfo="percent+label",
                    textposition="inside",
                    marker=dict(
                        colors=[SENTIMENT_COLORS[s] for s in SENTIMENT_ORDER],
                        line=dict(color="#0d1117", width=1),
                    ),
                    hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
                )
            ]
        )
        pie.update_layout(
            template="plotly_dark",
            height=420,
            margin=dict(l=10, r=10, t=48, b=10),
            legend=dict(orientation="h", y=-0.1),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            title="Share of Tweets by Sentiment",
            title_font=dict(size=16),
        )
        st.plotly_chart(pie, use_container_width=True)

    st.markdown("<div style='height: 6px'></div>", unsafe_allow_html=True)
    st.subheader("Model Evaluation")
    eval_metrics, report_df, conf_mat_df = compute_model_evaluation(
        sentiment_df["target_sentiment"],
        sentiment_df["predicted_sentiment"],
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{eval_metrics['accuracy']:.3f}")
    m2.metric("Precision (Macro)", f"{eval_metrics['precision']:.3f}")
    m3.metric("Recall (Macro)", f"{eval_metrics['recall']:.3f}")
    m4.metric("F1-score (Macro)", f"{eval_metrics['f1']:.3f}")

    cm_fig = px.imshow(
        conf_mat_df,
        text_auto=True,
        color_continuous_scale="Blues",
        template="plotly_dark",
        title="Confusion Matrix: True vs Predicted Sentiment",
    )
    cm_fig.update_traces(
        hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>"
    )
    cm_fig.update_layout(
        height=420,
        margin=dict(l=40, r=10, t=55, b=10),
        coloraxis_colorbar=dict(title="Count"),
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        xaxis=dict(title_font=dict(size=14), tickfont=dict(size=12)),
        yaxis=dict(title_font=dict(size=14), tickfont=dict(size=12)),
        title_font=dict(size=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(cm_fig, use_container_width=True)

    st.markdown("#### Classification Report")
    class_order = SENTIMENT_ORDER + ["accuracy", "macro avg", "weighted avg"]
    report_df["Class"] = report_df["Class"].astype(str)
    report_df["sort_key"] = report_df["Class"].apply(
        lambda x: class_order.index(x) if x in class_order else 999
    )
    report_table = report_df.sort_values("sort_key").drop(columns=["sort_key"]).copy()
    st.dataframe(report_table, use_container_width=True, hide_index=True)

    st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)
    st.subheader("Time-Based Sentiment Trend")
    peak_time_text = None
    if "tweet_time" in sentiment_df.columns:
        trend_data = sentiment_df.dropna(subset=["tweet_time"]).copy()
        if trend_data.empty:
            st.info("No valid timestamps available to build trend.")
        else:
            min_time = trend_data["tweet_time"].min()
            max_time = trend_data["tweet_time"].max()
            span_hours = max((max_time - min_time).total_seconds() / 3600, 0)

            if span_hours >= 24 * 30:
                trend_freq = "D"
                x_label = "Date (Daily)"
            elif span_hours >= 24 * 7:
                trend_freq = "12H"
                x_label = "Date-Time (12h)"
            elif span_hours >= 24:
                trend_freq = "6H"
                x_label = "Date-Time (6h)"
            elif span_hours >= 6:
                trend_freq = "H"
                x_label = "Date-Time (Hourly)"
            else:
                trend_freq = "30min"
                x_label = "Date-Time (30 min)"

            trend_counts = (
                trend_data
                .groupby([pd.Grouper(key="tweet_time", freq=trend_freq), "predicted_sentiment"])
                .size()
                .unstack(fill_value=0)
                .reindex(columns=["Positive", "Neutral", "Negative"], fill_value=0)
                .reset_index()
                .melt(id_vars="tweet_time", var_name="predicted_sentiment", value_name="Count")
            )

            points_per_series = trend_counts.groupby("predicted_sentiment")["tweet_time"].nunique().max()
            if points_per_series < 2:
                st.info("Only one time bucket found in selected rows, so showing sentiment counts instead of lines.")
                single_bucket = (
                    trend_counts.groupby("predicted_sentiment", as_index=False)["Count"].sum()
                    .rename(columns={"predicted_sentiment": "Sentiment"})
                )
                fig_trend_bar = px.bar(
                    single_bucket,
                    x="Sentiment",
                    y="Count",
                    color="Sentiment",
                    color_discrete_map=SENTIMENT_COLORS,
                    template="plotly_dark",
                    title="Sentiment Trend Fallback (Single Time Bucket)",
                )
                fig_trend_bar.update_traces(
                    hovertemplate="<b>%{x}</b><br>Tweets: %{y:,}<extra></extra>"
                )
                fig_trend_bar.update_layout(
                    height=420,
                    margin=dict(l=20, r=10, t=52, b=10),
                    showlegend=False,
                    xaxis_title="Sentiment Class",
                    yaxis_title="Tweet Count",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    yaxis=dict(
                        gridcolor="rgba(154,169,186,0.16)",
                        zeroline=False,
                        title_font=dict(size=14),
                        tickfont=dict(size=12),
                    ),
                    xaxis=dict(showgrid=False, title_font=dict(size=14), tickfont=dict(size=12)),
                    title_font=dict(size=16),
                )
                st.plotly_chart(fig_trend_bar, use_container_width=True)
            else:
                fig_trend = px.line(
                    trend_counts,
                    x="tweet_time",
                    y="Count",
                    color="predicted_sentiment",
                    color_discrete_map=SENTIMENT_COLORS,
                    template="plotly_dark",
                    markers=True,
                    title="Sentiment Trend Over Time",
                )
                fig_trend.update_traces(
                    hovertemplate="Time: %{x}<br>Sentiment: %{fullData.name}<br>Tweets: %{y:,}<extra></extra>"
                )
                fig_trend.update_layout(
                    height=420,
                    margin=dict(l=20, r=10, t=52, b=10),
                    xaxis_title=x_label,
                    yaxis_title="Tweet Count",
                    legend_title="Sentiment",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    yaxis=dict(
                        gridcolor="rgba(154,169,186,0.16)",
                        zeroline=False,
                        title_font=dict(size=14),
                        tickfont=dict(size=12),
                    ),
                    xaxis=dict(
                        gridcolor="rgba(154,169,186,0.08)",
                        title_font=dict(size=14),
                        tickfont=dict(size=11),
                    ),
                    title_font=dict(size=16),
                )
                st.plotly_chart(fig_trend, use_container_width=True)
                overall_trend = (
                    trend_data.groupby(pd.Grouper(key="tweet_time", freq=trend_freq))
                    .size()
                    .rename("Count")
                    .reset_index()
                )
                if not overall_trend.empty:
                    peak_row = overall_trend.loc[overall_trend["Count"].idxmax()]
                    peak_time_text = f"{peak_row['tweet_time']} ({int(peak_row['Count']):,} tweets)"
    else:
        st.info("Trend chart needs a date/time column (for example: `created_at`, `date`, or `timestamp`).")

    st.subheader("Key Insights")
    auto_insights = generate_sentiment_insights(
        sentiment_summary=sentiment_summary,
        total=total,
        peak_time_text=peak_time_text,
    )
    insight_lines = "".join(f"<li>{html_escape(text)}</li>" for text in auto_insights)
    st.markdown(f"<div class='insight-box'><ul>{insight_lines}</ul></div>", unsafe_allow_html=True)

    st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)
    st.subheader("Most Frequent Words")
    st.markdown(
        "<div class='wordcloud-subtitle'>Built from cleaned tweets after URL/user mention removal, stopword filtering, and lemmatization.</div>",
        unsafe_allow_html=True,
    )
    word_freq_text = " ".join(sentiment_df["clean_text"].tolist())
    wc = WordCloud(
        width=1400,
        height=460,
        background_color="#0e1420",
        colormap="Blues",
        max_words=160,
        collocations=False,
        stopwords=STOP_WORDS,
    ).generate(word_freq_text if word_freq_text.strip() else "covid data analysis")
    st.image(wc.to_array(), use_container_width=True)

    st.markdown("<div style='height: 12px'></div>", unsafe_allow_html=True)
    report_lines = [
        f"Total tweets analyzed: {total:,}",
        f"Positive tweets: {pos_count:,}",
        f"Neutral tweets: {neu_count:,}",
        f"Negative tweets: {neg_count:,}",
        f"Positive share: {float(sentiment_summary.loc[sentiment_summary['Sentiment'] == 'Positive', 'Percent'].iloc[0]):.2f}%",
        f"Neutral share: {float(sentiment_summary.loc[sentiment_summary['Sentiment'] == 'Neutral', 'Percent'].iloc[0]):.2f}%",
        f"Negative share: {float(sentiment_summary.loc[sentiment_summary['Sentiment'] == 'Negative', 'Percent'].iloc[0]):.2f}%",
        f"Accuracy: {eval_metrics['accuracy']:.3f}",
        f"Precision (macro): {eval_metrics['precision']:.3f}",
        f"Recall (macro): {eval_metrics['recall']:.3f}",
        f"F1-score (macro): {eval_metrics['f1']:.3f}",
    ]
    report_lines.extend([f"- {item}" for item in auto_insights])
    report_bytes = build_simple_pdf_report(
        title="COVID-19 Tweet Sentiment Analysis Report",
        lines=report_lines,
    )
    st.download_button(
        "Download Analysis Summary (PDF)",
        data=report_bytes,
        file_name="covid_tweet_sentiment_report.pdf",
        mime="application/pdf",
    )

if page == "Topic Analysis":
    st.subheader("Topic Intelligence")
    topic_count = st.slider("Select number of topics (LDA)", min_value=3, max_value=8, value=5, step=1)
    with st.spinner("Running LDA topic intelligence analysis..."):
        lda_model, terms, dominant_topic = cached_topic_model(data[["clean_text"]], num_topics=topic_count)

    st.markdown("### Multi-Topic Comparison")
    topic_colors = [
        "#3f8cff", "#4ea1ff", "#63b3ff", "#79c5ff",
        "#8ad0ff", "#9bdbff", "#acdfff", "#b9e6ff",
    ]

    topic_summaries = []
    charts_per_row = 2
    for row_start in range(0, topic_count, charts_per_row):
        cols = st.columns(charts_per_row)
        for idx_in_row, topic_idx in enumerate(range(row_start, min(row_start + charts_per_row, topic_count))):
            topic_weights = lda_model.components_[topic_idx]
            top_idx = topic_weights.argsort()[-10:][::-1]
            top_terms = terms[top_idx]
            top_values = topic_weights[top_idx]

            topic_df = pd.DataFrame(
                {"term": top_terms, "weight": top_values}
            ).sort_values("weight", ascending=True)

            interpretation = infer_topic_interpretation(top_terms.tolist())
            topic_summaries.append(
                {
                    "Topic Number": f"Topic {topic_idx + 1}",
                    "Top Keywords": ", ".join(top_terms[:6]),
                    "Interpretation": interpretation,
                }
            )

            with cols[idx_in_row]:
                st.markdown(f"**{format_topic_title(topic_idx + 1)}**")
                fig_topic = px.bar(
                    topic_df,
                    x="weight",
                    y="term",
                    orientation="h",
                    template="plotly_dark",
                )
                fig_topic.update_traces(marker_color=topic_colors[topic_idx % len(topic_colors)])
                fig_topic.update_layout(
                    xaxis_title="weight",
                    yaxis_title="term",
                    height=330,
                    margin=dict(l=10, r=10, t=5, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    yaxis=dict(showgrid=False),
                    xaxis=dict(gridcolor="rgba(154,169,186,0.12)"),
                )
                st.plotly_chart(fig_topic, use_container_width=True)

    st.markdown("### Topic Distribution")
    topic_series = pd.Series(dominant_topic).value_counts().sort_index()
    topic_labels = [f"Topic {i}" for i in topic_series.index]
    topic_percent = (topic_series / topic_series.sum() * 100).round(1)
    distribution_df = pd.DataFrame(
        {"Topic Number": topic_labels, "% Share": topic_percent.values}
    )

    left, right = st.columns([1.15, 1.85])
    with left:
        donut = go.Figure(
            data=[
                go.Pie(
                    labels=topic_labels,
                    values=topic_series.values,
                    hole=0.56,
                    text=[f"{p}%" for p in topic_percent],
                    textinfo="text",
                    textposition="inside",
                    marker=dict(colors=topic_colors[:topic_count]),
                    hovertemplate="<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>",
                )
            ]
        )
        donut.update_layout(
            template="plotly_dark",
            height=420,
            margin=dict(l=10, r=10, t=10, b=10),
            legend=dict(orientation="v", x=1.02, y=0.5, xanchor="left", yanchor="middle"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(donut, use_container_width=True)

    with right:
        st.markdown("### Topic Similarity / Difference Analysis")
        topic_table = pd.DataFrame(topic_summaries)
        topic_table = topic_table.merge(distribution_df, on="Topic Number", how="left")
        topic_table = topic_table[["Topic Number", "Top Keywords", "% Share", "Interpretation"]]
        topic_table["% Share"] = topic_table["% Share"].map(lambda x: f"{x:.1f}%")
        st.dataframe(topic_table, use_container_width=True, hide_index=True)

    st.markdown("### Topic Insights Summary")
    dominant_idx = int(topic_series.idxmax())
    least_idx = int(topic_series.idxmin())
    dominant_share = float(topic_percent.loc[dominant_idx])
    least_share = float(topic_percent.loc[least_idx])
    dominant_keywords = topic_table.loc[topic_table["Topic Number"] == f"Topic {dominant_idx}", "Top Keywords"].iloc[0]
    least_keywords = topic_table.loc[topic_table["Topic Number"] == f"Topic {least_idx}", "Top Keywords"].iloc[0]
    dominant_interp = topic_table.loc[topic_table["Topic Number"] == f"Topic {dominant_idx}", "Interpretation"].iloc[0]

    summary_text = (
        f"The dominant topic (Topic {dominant_idx} - {dominant_share:.1f}%) primarily focuses on {dominant_keywords}. "
        f"{dominant_interp} Topic {least_idx} appears least discussed ({least_share:.1f}%), "
        f"with keywords around {least_keywords}, indicating comparatively lower public engagement in that area."
    )
    st.info(summary_text)

if page == "Insights":
    st.subheader("Key Insights")
    col1, col2, col3 = st.columns(3)
    with col1:
        metric_card("Total Processed Tweets", f"{len(data):,}")
    with col2:
        metric_card("Most Common Sentiment", data["sentiment"].mode()[0])
    with col3:
        avg_len = int(data["text"].astype(str).str.split().str.len().mean())
        metric_card("Average Tweet Length", f"{avg_len} words")

    st.markdown("### Analytical Notes")
    st.write("- Sentiment labels are generated using VADER polarity scores.")
    st.write("- Topic clusters are produced with LDA (`n_components=5`) on cleaned tweet text.")
    st.write("- Use the Topic Analysis section to inspect weighted terms for each topic.")



