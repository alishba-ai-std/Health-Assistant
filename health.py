# health_pro_app_plus.py — Pro Edition (Aug 2025) — UPDATED
# -------------------------------------------------------------
# Changes in this version:
# - Modes appear at the TOP of the sidebar
# - If user uploads PDF(s), app attempts to extract intake fields and skips manual intake (preview + override allowed)
# - Listen Assistant now supports multiple languages via gTTS (fallback to pyttsx3)
# - Kept all previous functionality, DB, RAG, exports, vitals, reminders, etc.
# -------------------------------------------------------------

import os
import io
import json
import re
import csv
import datetime as dt
import tempfile
import sqlite3
from typing import List, Tuple, Optional

import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt

# Optional deps (fail gracefully)
try:
    from docx import Document  # python-docx
except Exception:
    Document = None

try:
    import pandas as pd
except Exception:
    pd = None

try:
    import pyttsx3
except Exception:
    pyttsx3 = None

try:
    import speech_recognition as sr
except Exception:
    sr = None

try:
    from googletrans import Translator
except Exception:
    Translator = None

try:
    from reportlab.pdfgen import canvas as rl_canvas
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.utils import ImageReader
except Exception:
    rl_canvas = None
    letter = None
    ImageReader = None

# gTTS for multilingual TTS
try:
    from gtts import gTTS
except Exception:
    gTTS = None

# PDF parsing (for intake extraction) - use PyPDF2 as fallback for simple text extraction if PyPDFLoader not available
try:
    import PyPDF2
except Exception:
    PyPDF2 = None

# LLM + RAG deps (graceful fallback)
from dotenv import load_dotenv
try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain.prompts import ChatPromptTemplate
    from langchain_community.document_loaders import PyPDFLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings
except Exception:
    ChatGoogleGenerativeAI = None
    ChatPromptTemplate = None
    PyPDFLoader = None
    RecursiveCharacterTextSplitter = None
    FAISS = None
    HuggingFaceEmbeddings = None

# ------------------------------
# Config
# ------------------------------
st.set_page_config(page_title="Health Assistant Pro", page_icon="🩺", layout="wide")

# Pseudo dark mode (CSS override only for quick theming)
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

# Topbar
col_h1, col_theme = st.columns([0.9, 0.1])
with col_h1:
    st.title("🩺 Health Assistant Pro")
    st.caption("⚠️ Educational guidance only — not a substitute for professional medical care.")
with col_theme:
    st.session_state.dark_mode = st.toggle("🌙 Dark", value=st.session_state.dark_mode)

if st.session_state.dark_mode:
    st.markdown(
        """
        <style>
        .stApp { background: #0f172a; color: #e2e8f0; }
        .stTextInput, .stSelectbox, .stNumberInput, .stDateInput, .stMultiSelect, .stSlider { color: #0f172a; }
        div[data-baseweb="select"] span { color: #0f172a !important; }
        .stButton>button { background:#1f2937; color:#e5e7eb; border-radius:12px; }
        .metric-card { padding:14px; border-radius:12px; background:rgba(148,163,184,0.15); }
        </style>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------
# Env + LLM Init
# ------------------------------
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if GOOGLE_API_KEY is None:
    st.warning("⚠️ GOOGLE_API_KEY not found in environment (.env). Some features will be disabled.")

llm = None
if ChatGoogleGenerativeAI and GOOGLE_API_KEY:
    try:
        llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=GOOGLE_API_KEY)
    except Exception as e:
        st.error(f"LLM init failed: {e}")

# Prompts
system_safety_prompt = (
    "You are an AI healthcare assistant. Provide safe, structured, empathetic guidance. "
    "Do not provide definitive diagnoses, prescriptions, medication names, or dosages. "
    "Encourage professional care for medium/high risk and red-flag symptoms. Keep answers concise with bullets and headings."
)

if ChatPromptTemplate:
    chat_template = ChatPromptTemplate.from_messages([
        ("system", system_safety_prompt),
        ("human", (
            """Patient Info:\n{patient_info}\n\nRetrieved Context (may be empty):\n{context}\n\nQuestion:\n{query}\n\n"""
            "Answer with sections: Possible Causes, Self-care, When to Seek Care, Next Steps."
        )),
    ])

    report_template = ChatPromptTemplate.from_messages([
        ("system", "Generate a concise patient report with headings (Summary, Symptoms, Risk Assessment, Recommendations, Follow-up). Avoid meds/doses."),
        ("human", "Patient Info:\n{patient_info}\n\nContext:\n{context}\n\nGenerate report."),
    ])
else:
    chat_template = None
    report_template = None

# ------------------------------
# Database
# ------------------------------
DB_PATH = "reports.db"

SCHEMA = {
    "reports": """
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            patient_info TEXT,
            symptoms TEXT,
            severity INTEGER,
            risk_level TEXT,
            report_text TEXT
        )
    """,
    "notes": """
        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            report_id INTEGER,
            note_text TEXT,
            created_at TEXT,
            FOREIGN KEY(report_id) REFERENCES reports(id)
        )
    """,
    "reminders": """
        CREATE TABLE IF NOT EXISTS reminders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            details TEXT,
            due_at TEXT,
            repeat TEXT,
            created_at TEXT
        )
    """,
    "vitals": """
        CREATE TABLE IF NOT EXISTS vitals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            bp_sys INTEGER,
            bp_dia INTEGER,
            heart_rate INTEGER,
            glucose REAL,
            weight REAL,
            notes TEXT
        )
    """,
}


def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    for ddl in SCHEMA.values():
        c.execute(ddl)
    conn.commit(); conn.close()

init_db()

# ------------------------------
# Reports + Notes helpers
# ------------------------------

def save_report(patient_info: str, symptoms_list: List[str], severity: int, risk_level: str, report_text: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        c.execute(
            "INSERT INTO reports (created_at, patient_info, symptoms, severity, risk_level, report_text) VALUES (?, ?, ?, ?, ?, ?)",
            (
                dt.datetime.now().isoformat(),
                patient_info,
                json.dumps(symptoms_list, ensure_ascii=False),
                int(severity),
                risk_level,
                report_text,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def add_note(report_id: int, note_text: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        c.execute(
            "INSERT INTO notes (report_id, note_text, created_at) VALUES (?, ?, ?)",
            (report_id, note_text, dt.datetime.now().isoformat()),
        )
        conn.commit()
    finally:
        conn.close()


def get_reports(limit: int = 200, risk: str = "All", start: Optional[str] = None, end: Optional[str] = None):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    query = "SELECT id, created_at, patient_info, symptoms, severity, risk_level FROM reports"
    filters = []
    params = []
    if risk and risk != "All":
        filters.append("risk_level = ?"); params.append(risk)
    if start:
        filters.append("created_at >= ?"); params.append(start)
    if end:
        filters.append("created_at <= ?"); params.append(end)
    if filters:
        query += " WHERE " + " AND ".join(filters)
    query += " ORDER BY id DESC LIMIT ?"; params.append(limit)
    try:
        rows = c.execute(query, params).fetchall()
    finally:
        conn.close()
    return rows


def get_notes(report_id: int):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        rows = c.execute("SELECT id, note_text, created_at FROM notes WHERE report_id = ? ORDER BY id DESC", (report_id,)).fetchall()
    finally:
        conn.close()
    return rows

# ------------------------------
# Reminders helpers
# ------------------------------

def add_reminder(title: str, details: str, due_at: dt.datetime, repeat: str):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        c.execute(
            "INSERT INTO reminders (title, details, due_at, repeat, created_at) VALUES (?,?,?,?,?)",
            (title, details, due_at.isoformat(), repeat, dt.datetime.now().isoformat()),
        ); conn.commit()
    finally:
        conn.close()


def get_reminders() -> List[Tuple]:
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        rows = c.execute("SELECT id, title, details, due_at, repeat, created_at FROM reminders ORDER BY due_at ASC").fetchall()
    finally:
        conn.close()
    return rows


def delete_reminder(rid: int):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        c.execute("DELETE FROM reminders WHERE id=?", (rid,)); conn.commit()
    finally:
        conn.close()

# ------------------------------
# Vitals helpers
# ------------------------------

def add_vitals(bp_sys: int, bp_dia: int, heart_rate: int, glucose: float, weight: float, notes: str = ""):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        c.execute(
            "INSERT INTO vitals (created_at, bp_sys, bp_dia, heart_rate, glucose, weight, notes) VALUES (?,?,?,?,?,?,?)",
            (dt.datetime.now().isoformat(), bp_sys, bp_dia, heart_rate, glucose, weight, notes),
        ); conn.commit()
    finally:
        conn.close()


def get_vitals(limit: int = 365):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        rows = c.execute("SELECT created_at, bp_sys, bp_dia, heart_rate, glucose, weight, notes FROM vitals ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    finally:
        conn.close()
    return rows[::-1]  # chronological

# ------------------------------
# Utilities
# ------------------------------
RED_FLAGS = {"Chest pain", "Shortness of breath", "Loss of consciousness", "Severe bleeding"}


def assess_risk(symptoms_list: List[str], severity_score: int, age_value: int, conditions_text: str) -> str:
    text_join = " ".join(s.lower() for s in symptoms_list)
    conditions_lower = (conditions_text or "").lower()
    if any(s in RED_FLAGS for s in symptoms_list):
        return "High"
    if severity_score >= 8:
        return "High"
    if severity_score >= 5:
        return "Medium"
    if ("fever" in text_join and age_value > 60) or ("heart" in conditions_lower) or ("cancer" in conditions_lower):
        return "Medium"
    return "Low"

# Clean text for Text-to-Speech so it doesn’t say “hashtag hashtag” etc.
MARKDOWN_SYMS_RE = re.compile(r"[#*_>`~\[\]\(\)\-]{1,}")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EXTRA_SPACES_RE = re.compile(r"\s{2,}")
EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff]", flags=re.UNICODE)


def clean_tts_text(text: str) -> str:
    if not text:
        return ""
    t = URL_RE.sub(" ", text)
    t = MARKDOWN_SYMS_RE.sub(" ", t)
    t = t.replace("•", " ").replace("·", " ").replace("●", " ")
    t = EMOJI_RE.sub(" ", t)
    t = EXTRA_SPACES_RE.sub(" ", t).strip()
    return t


def voice_to_text() -> str:
    if not sr:
        st.warning("SpeechRecognition not installed.")
        return ""
    r = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            st.info("Recording... Speak now")
            audio = r.listen(source, timeout=7, phrase_time_limit=25)
        return r.recognize_google(audio)
    except Exception:
        return ""


# New: multilingual speak function (gTTS preferred, pyttsx3 fallback)
def speak_text_multilang(text: str, lang: str = "en"):
    text = clean_tts_text(text)
    if not text:
        st.warning("Nothing to speak.")
        return

    # prefer gTTS for multi-language
    if gTTS:
        try:
            tts = gTTS(text=text, lang=lang)
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            tmp.close()
            tts.save(tmp.name)
            # st.audio accepts bytes or filename
            with open(tmp.name, "rb") as f:
                audio_bytes = f.read()
            st.audio(audio_bytes, format="audio/mp3")
            try:
                os.remove(tmp.name)
            except Exception:
                pass
            return
        except Exception:
            # fallback to pyttsx3 if installed
            pass

    if pyttsx3:
        try:
            engine = pyttsx3.init()
            # pyttsx3 doesn't support language codes directly for voices consistently across platforms
            engine.say(text)
            engine.runAndWait()
            return
        except Exception:
            st.warning("Unable to play audio with pyttsx3.")
            return

    st.info("No TTS engine available (install gTTS or pyttsx3).")


def make_health_tip() -> str:
    tips = [
        "Drink water regularly; aim for clear to pale-yellow urine.",
        "Aim for 7–9 hours of sleep; keep a consistent schedule.",
        "Add a serving of fruit or veggies to each meal.",
        "Take short standing/walking breaks every hour.",
        "Practice 5 minutes of deep breathing to reduce stress.",
        "Wash hands for at least 20 seconds, especially before meals.",
        "Limit added sugar and ultra-processed snacks.",
        "Do light stretching to relieve muscle tension.",
    ]
    idx = (dt.date.today().toordinal()) % len(tips)
    return tips[idx]


def parse_patient_field(pi: str, field: str) -> str:
    m = re.search(rf"{re.escape(field)}\s*:\s*(.*)", pi)
    return m.group(1).strip() if m else ""


# ------------------------------
# Small helper to extract intake-like fields from PDF text
# ------------------------------
def extract_intake_from_pdf_bytes(pdf_bytes: bytes) -> dict:
    """
    Try to extract Age, Gender, Symptoms, Conditions, Start Date, Name from a PDF byte stream.
    This is heuristic and simple (looks for patterns). It returns a dict of extracted fields.
    """
    text = ""
    # try PyPDF2 first for basic extraction
    if PyPDF2:
        try:
            reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
            for p in reader.pages[:5]:  # attempt first 5 pages
                try:
                    page_text = p.extract_text() or ""
                except Exception:
                    page_text = ""
                text += "\n" + page_text
        except Exception:
            text = ""
    # fallback: try to find text via naive bytes decode
    if not text:
        try:
            text = pdf_bytes.decode('utf-8', errors='ignore')
        except Exception:
            text = ""

    # normalize
    t = text.lower()

    out = {}
    # age
    m = re.search(r"age[:\s]*([0-9]{1,3})", t)
    if m:
        out["age"] = int(m.group(1))
    else:
        # look for "years" pattern: e.g. "45 years"
        m2 = re.search(r"([0-9]{1,3})\s+years", t)
        if m2:
            out["age"] = int(m2.group(1))

    # gender
    if "male" in t:
        out["gender"] = "Male"
    elif "female" in t:
        out["gender"] = "Female"
    elif "other" in t:
        out["gender"] = "Other"

    # name: look for "name:" pattern
    m = re.search(r"name[:\s]*([a-z ,.-]{2,50})", t)
    if m:
        out["name"] = m.group(1).strip().title()

    # symptoms: look for "symptoms:" or 'complaint' or 'presenting with'
    m = re.search(r"symptoms?[:\s]*([a-z0-9,;:\-\s]{5,200})", t)
    if m:
        s = m.group(1).strip()
        # take up to first sentence delimiter
        s = s.split("\n")[0].split(".")[0]
        out["symptoms"] = [s.strip()]

    else:
        # try "presenting with"
        m2 = re.search(r"presenting with[:\s]*([a-z0-9,;:\-\s]{5,200})", t)
        if m2:
            s = m2.group(1).strip().split(".")[0]
            out["symptoms"] = [s.strip()]

    # conditions / history
    m = re.search(r"(history of|known case of|diagnosed with|conditions?[:\s]*)([a-z0-9,;:\-\s]{3,200})", t)
    if m:
        out["conditions"] = m.group(2).strip().split("\n")[0]

    # start date: look for 'since' patterns like 'since 2 days' or 'since 2023-...'
    m = re.search(r"since\s+([0-9]{4}-[0-9]{2}-[0-9]{2})", t)
    if m:
        out["start"] = m.group(1)
    else:
        m2 = re.search(r"since\s+([0-9]{1,3}\s+(hours|days|weeks|months))", t)
        if m2:
            out["start"] = m2.group(0)

    return out


# ------------------------------
# Sidebar — Modes top, Intake & Uploads & Filters
# ------------------------------

# Put Modes at the TOP of the sidebar (user requested)
st.sidebar.markdown("## 🔀 Modes (select to navigate)")
mode = st.sidebar.radio("Mode", ["Chat", "Reports", "Export", "Dashboard", "Reminders", "Tracker", "Settings"], index=0)

# Patient Intake header still visible but we'll hide manual inputs when PDF upload provides intake
st.sidebar.header("📝 Patient Intake")

# Upload PDFs for RAG and smart intake
st.sidebar.header("📂 Upload PDFs (optional - auto-fill intake)")
uploaded_files = st.sidebar.file_uploader("Health documents (PDF)", type="pdf", accept_multiple_files=True)

# process uploaded_files into vectorstore as before (and collect raw bytes for simple extraction)
vectorstore = None
extracted_intake = {}
if uploaded_files:
    docs = []; temp_paths = []; pdf_bytes_all = b""
    for f in uploaded_files:
        # read bytes
        try:
            content = f.read()
            pdf_bytes_all += content
        except Exception:
            content = None

        # Save temp file for PyPDFLoader if available
        try:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
            if content:
                tmp.write(content)
            tmp.close()
            temp_paths.append(tmp.name)
            if PyPDFLoader:
                try:
                    loader = PyPDFLoader(tmp.name)
                    docs.extend(loader.load())
                except Exception:
                    pass
        except Exception:
            pass

    # Build vectorstore if dependencies present
    if docs and RecursiveCharacterTextSplitter and HuggingFaceEmbeddings and FAISS:
        try:
            splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
            split_docs = splitter.split_documents(docs)
            embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            vectorstore = FAISS.from_documents(split_docs, embeddings)
        except Exception:
            vectorstore = None

    # attempt lightweight intake extraction from bytes (always attempt)
    try:
        if pdf_bytes_all:
            extracted_intake = extract_intake_from_pdf_bytes(pdf_bytes_all)
            # if extraction found any meaningful fields, set a session flag
            if extracted_intake:
                st.session_state["intake_extracted"] = True
                st.session_state["extracted_intake"] = extracted_intake
    except Exception:
        extracted_intake = {}

    # cleanup temp files
    for p in temp_paths:
        try: os.remove(p)
        except Exception: pass

# Language
st.sidebar.header("🌐 Language")
supported_langs = {
    "English": "en", "Urdu": "ur", "Spanish": "es", "French": "fr", "German": "de",
    "Hindi": "hi", "Chinese": "zh-cn", "Japanese": "ja", "Russian": "ru", "Portuguese": "pt",
}
selected_lang = st.sidebar.selectbox("Select Language (for UI & translations)", list(supported_langs.keys()))
lang_code = supported_langs[selected_lang]
translator = Translator() if Translator else None

# Listen Assistant language selection for TTS
st.sidebar.header("🔊 Listen Assistant")
tts_lang_name = st.sidebar.selectbox("Choose TTS language", ["English", "Urdu", "Hindi", "Arabic"], index=0)
TTS_LANG_MAP = {"English": "en", "Urdu": "ur", "Hindi": "hi", "Arabic": "ar"}
tts_lang_code = TTS_LANG_MAP.get(tts_lang_name, "en")

# Risk assessment filters (same as before)
st.sidebar.header("🔎 Report Filters")
filter_risk = st.sidebar.selectbox("Risk", ["All", "High", "Medium", "Low"], index=0)
col_from, col_to = st.sidebar.columns(2)
with col_from:
    start_date = st.date_input("From", value=dt.date.today() - dt.timedelta(days=30))
with col_to:
    end_date = st.date_input("To", value=dt.date.today())

# ------------------------------
# Intake form logic (auto-fill if extracted from PDF)
# ------------------------------

# default intake values (used when not extracted)
default_age = 30
default_gender = "Other"
default_symptoms = ["Fever"]

# If we have extracted intake from PDF, populate session_state so it's used across UI
if st.session_state.get("intake_extracted", False):
    # show extraction result in sidebar and allow override
    st.sidebar.markdown("### 📄 Intake auto-extracted from uploaded PDF")
    ex = st.session_state.get("extracted_intake", {})
    ex_age = ex.get("age", default_age)
    ex_gender = ex.get("gender", default_gender)
    ex_symptoms = ex.get("symptoms", [])
    ex_conditions = ex.get("conditions", "")
    # show preview
    st.sidebar.markdown(f"- **Name:** {ex.get('name','(not found)')}")
    st.sidebar.markdown(f"- **Age:** {ex_age}")
    st.sidebar.markdown(f"- **Gender:** {ex_gender}")
    st.sidebar.markdown(f"- **Symptoms (preview):** {', '.join(ex_symptoms) if ex_symptoms else '(not found)'}")
    st.sidebar.markdown(f"- **Conditions:** {ex_conditions or '(not found)'}")
    st.sidebar.markdown("You can override these values in the main intake panel if needed.")

# The actual intake UI is shown in the main app area or can be skipped based on extraction
# But still define variables so other parts (like patient_info) work consistently

# If intake extracted, pre-fill variables from extracted_intake else default/inputs
if st.session_state.get("intake_extracted", False):
    ex = st.session_state.get("extracted_intake", {})
    age = ex.get("age", default_age)
    # create sidebar inputs but prefilled (so user can change if they open Intake mode)
    age = st.sidebar.number_input("Age", min_value=0, max_value=120, value=int(age))
    gender = st.sidebar.selectbox("Gender", ["Male", "Female", "Other"], index=["Male","Female","Other"].index(ex.get("gender", default_gender)) if ex.get("gender") in ["Male","Female","Other"] else 2)
    symptom_start_date = st.sidebar.date_input("When did symptoms start?", value=dt.date.today())
    COMMON_SYMPTOMS = [
        "Fever", "Cough", "Shortness of breath", "Chest pain", "Headache", "Nausea",
        "Vomiting", "Diarrhea", "Dizziness", "Fatigue", "Sore throat", "Loss of taste/smell", "Abdominal pain",
    ]
    # If we extracted symptoms, preselect closest matching; otherwise default
    preselect = ex.get("symptoms", []) or ["Fever"]
    # try to map extracted string to present symptom options
    preselected_list = []
    for s in preselect:
        for opt in COMMON_SYMPTOMS:
            if s and opt.lower() in s.lower():
                preselected_list.append(opt)
    if not preselected_list:
        preselected_list = [preselect[0]] if isinstance(preselect, list) and preselect else ["Fever"]
    symptoms = st.sidebar.multiselect("Symptoms", COMMON_SYMPTOMS, default=preselected_list)
    severity = st.sidebar.slider("Severity (0-10)", 0, 10, 4)
    conditions = st.sidebar.text_input("Existing conditions (diabetes, hypertension, etc.)", value=ex.get("conditions", ""))
else:
    # No PDF-extracted intake — normal manual intake controls
    age = st.sidebar.number_input("Age", min_value=0, max_value=120, value=30)
    gender = st.sidebar.selectbox("Gender", ["Male", "Female", "Other"])
    symptom_start_date = st.sidebar.date_input("When did symptoms start?", value=dt.date.today())
    COMMON_SYMPTOMS = [
        "Fever", "Cough", "Shortness of breath", "Chest pain", "Headache", "Nausea",
        "Vomiting", "Diarrhea", "Dizziness", "Fatigue", "Sore throat", "Loss of taste/smell", "Abdominal pain",
    ]
    symptoms = st.sidebar.multiselect("Symptoms", COMMON_SYMPTOMS, default=["Fever"])
    severity = st.sidebar.slider("Severity (0-10)", 0, 10, 4)
    conditions = st.sidebar.text_input("Existing conditions (diabetes, hypertension, etc.)")

# risk assessment
risk_level = assess_risk(symptoms, severity, age, conditions)
if risk_level == "High":
    st.sidebar.markdown("### 🔴 HIGH Risk")
elif risk_level == "Medium":
    st.sidebar.markdown("### 🟡 MEDIUM Risk")
else:
    st.sidebar.markdown("### 🟢 LOW Risk")

# Mode already chosen at top; other sidebar items present above

# ------------------------------
# Helper: patient_info block
# ------------------------------
patient_info = (
    f"Age:{age}\n"
    f"Gender:{gender}\n"
    f"Symptoms:{', '.join(symptoms)}\n"
    f"Severity:{severity}\n"
    f"Start:{symptom_start_date} ({(dt.date.today() - symptom_start_date).days} days)\n"
    f"Conditions:{conditions}\n"
    f"Risk:{risk_level}"
)

# ------------------------------
# DAILY TIP WIDGET
# ------------------------------
st.info(f"💡 Health Tip: {make_health_tip()}")

# ------------------------------
# Modes
# ------------------------------
if mode == "Dashboard":
    st.header("📊 Dashboard")

    # Pull reports with filters
    start_iso = dt.datetime.combine(start_date, dt.time.min).isoformat()
    end_iso = dt.datetime.combine(end_date, dt.time.max).isoformat()
    rows = get_reports(limit=1000, risk=filter_risk, start=start_iso, end=end_iso)

    # KPIs
    total = len(rows)
    high = sum(1 for r in rows if r[5] == "High")
    med = sum(1 for r in rows if r[5] == "Medium")
    low = sum(1 for r in rows if r[5] == "Low")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Total Reports", total); st.markdown('</div>', unsafe_allow_html=True)
    with k2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("High Risk", high); st.markdown('</div>', unsafe_allow_html=True)
    with k3:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Medium Risk", med); st.markdown('</div>', unsafe_allow_html=True)
    with k4:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Low Risk", low); st.markdown('</div>', unsafe_allow_html=True)

    # Risk distribution chart
    fig1, ax1 = plt.subplots()
    ax1.bar(["High", "Medium", "Low"], [high, med, low])
    ax1.set_title("Risk Distribution"); ax1.set_ylabel("Count")
    st.pyplot(fig1)

    # Severity trend over time (avg by day)
    if rows:
        data = {}
        for _, created_at, *_rest, severity_val, _risk in rows:
            day = created_at[:10]
            data.setdefault(day, []).append(severity_val)
        days = sorted(data.keys())
        avg_sev = [sum(v)/len(v) for v in (data[d] for d in days)]
        fig2, ax2 = plt.subplots()
        ax2.plot(days, avg_sev, marker="o")
        ax2.set_title("Average Severity by Day"); ax2.set_ylabel("Severity (0-10)"); ax2.set_xlabel("Date")
        plt.xticks(rotation=45, ha='right')
        st.pyplot(fig2)
    else:
        st.write("No data found for selected filters.")

elif mode == "Chat":
    st.header("💬 Health Assistant")

    # Optional quick triage
    with st.expander("🧭 Quick triage (optional)"):
        q_col1, q_col2 = st.columns(2)
        with q_col1:
            red_flag_chest = st.checkbox("Chest pain")
            red_flag_breath = st.checkbox("Shortness of breath")
        with q_col2:
            red_flag_faint = st.checkbox("Loss of consciousness")
            red_flag_bleed = st.checkbox("Severe bleeding")
        if any([red_flag_chest, red_flag_breath, red_flag_faint, red_flag_bleed]):
            st.error("🚨 Potential emergency. Please seek urgent medical care immediately.")

    # Voice input
    vcol1, vcol2 = st.columns([1, 1])
    with vcol1:
        if st.button("🎤 Use Voice Input"):
            st.session_state["voice_query"] = voice_to_text()
    user_query = st.text_area(
        "Describe your health issue:",
        value=st.session_state.get("voice_query", ""),
        height=150,
    )

    if st.button("Get Advice"):
        if not user_query.strip():
            st.warning("Enter symptoms or question.")
        else:
            # Translate to English for LLM (auto-detect input language if possible)
            if translator:
                try:
                    detected = translator.detect(user_query)
                    src_lang = detected.lang if hasattr(detected, 'lang') else None
                except Exception:
                    src_lang = None
            else:
                src_lang = None

            if translator:
                try:
                    query_en = translator.translate(user_query, dest="en").text if (src_lang != "en") else user_query
                except Exception:
                    query_en = user_query
            else:
                query_en = user_query

            # Retrieve context
            retrieved_context = ""
            if vectorstore:
                try:
                    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
                    docs = retriever.get_relevant_documents(query_en)
                    retrieved_context = "\n\n".join([d.page_content for d in docs])
                except Exception:
                    retrieved_context = ""

            answer_en = "LLM disabled. Provide general safety guidance."
            if llm and chat_template:
                try:
                    prompt_msgs = chat_template.format_messages(
                        patient_info=patient_info, context=retrieved_context, query=query_en
                    )
                    response = llm.invoke(prompt_msgs)
                    answer_en = response.content if hasattr(response, "content") else str(response)
                except Exception as e:
                    answer_en = f"(LLM error) Basic guidance: stay hydrated, rest, and consult a clinician if symptoms persist or worsen. Error: {e}"

            # Translate back to selected language
            if translator and lang_code != "en":
                try:
                    answer_local = translator.translate(answer_en, dest=lang_code).text
                except Exception:
                    answer_local = answer_en
            else:
                answer_local = answer_en

            st.session_state["ai_answer"] = answer_local
            st.session_state["ai_answer_en"] = answer_en
            save_report(patient_info, symptoms, severity, risk_level, answer_en)

    if st.session_state.get("ai_answer"):
        st.subheader("🩺 Health Guidance")
        st.write(st.session_state["ai_answer"])  # keep markdown in UI
        if st.button("🔊 Listen to Assistant Response"):
            # use multilingual TTS with the user's TTS language choice
            speak_text_multilang(st.session_state.get("ai_answer", ""), lang=tts_lang_code)

elif mode == "Export":
    st.header("📄 Export Health Report")

    # Build context
    retrieved_context = ""
    if vectorstore:
        try:
            retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
            docs = retriever.get_relevant_documents("general health summary relevant to patient's symptoms")
            retrieved_context = "\n\n".join([d.page_content for d in docs])
        except Exception:
            retrieved_context = ""

    # LLM report
    report_text_en = "LLM disabled; include safety tips and follow-up in your report."
    if llm and report_template:
        try:
            prompt_msgs = report_template.format_messages(patient_info=patient_info, context=retrieved_context)
            response = llm.invoke(prompt_msgs)
            report_text_en = response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            report_text_en = f"(LLM error) Summary: Symptoms recorded; follow basic self-care and seek care if red flags occur. Error: {e}"

    # Localized preview
    if translator and lang_code != "en":
        try:
            report_local = translator.translate(report_text_en, dest=lang_code).text
        except Exception:
            report_local = report_text_en
    else:
        report_local = report_text_en

    st.subheader("📑 AI Report Preview")
    st.write(report_local)

    # Chart (symptoms weighted by severity)
    fig, ax = plt.subplots()
    if symptoms:
        counts = [severity] * len(symptoms)
        ax.barh(symptoms, counts)
        ax.set_xlabel("Severity Score (0-10)")
        ax.set_title("Reported Symptoms (weighted by severity)")
        plt.tight_layout()
    st.pyplot(fig)

    # Save a PNG of the chart for embedding in PDF/DOCX
    img_buf = io.BytesIO(); fig.savefig(img_buf, format="PNG", bbox_inches="tight"); img_buf.seek(0)

    # Save to DB (English master)
    if st.button("💾 Save Report to DB"):
        save_report(patient_info, symptoms, severity, risk_level, report_text_en)
        st.success("Saved to database.")

    # PDF Export
    if rl_canvas and letter and ImageReader:
        if st.button("⬇️ Download PDF"):
            pdf_buf = io.BytesIO(); c = rl_canvas.Canvas(pdf_buf, pagesize=letter); width, height = letter
            c.setFont("Helvetica-Bold", 16); c.drawString(40, height - 50, "AI-Generated Health Report")
            y = height - 80; c.setFont("Helvetica", 10)
            for line in patient_info.split("\n"):
                c.drawString(40, y, line); y -= 14
            c.setFont("Helvetica-Bold", 11); c.drawString(40, y - 4, f"Risk Level: {risk_level}"); y -= 24
            c.setFont("Helvetica", 10)
            lines = []
            for para in report_local.split("\n"):
                cur = ""
                for word in para.split(" "):
                    next_text = (cur + " " + word).strip()
                    if c.stringWidth(next_text, "Helvetica", 10) < width - 80:
                        cur = next_text
                    else:
                        lines.append(cur); cur = word
                lines.append(cur); lines.append("")
            for line in lines:
                if y < 80:
                    c.showPage(); y = height - 50; c.setFont("Helvetica", 10)
                c.drawString(40, y, line); y -= 12
            c.showPage(); c.setFont("Helvetica-Bold", 14); c.drawString(40, height - 50, "Symptoms Chart")
            img_buf.seek(0); pil_img = Image.open(img_buf); img_reader = ImageReader(pil_img)
            scale = min((width - 80) / pil_img.width, (height - 140) / pil_img.height)
            c.drawImage(img_reader, 40, height - 140 - pil_img.height * scale, width=pil_img.width * scale, height=pil_img.height * scale)
            c.showPage(); c.save(); pdf_buf.seek(0)
            st.download_button("Download PDF", data=pdf_buf.getvalue(), file_name="health_report.pdf", mime="application/pdf")
    else:
        st.info("Install reportlab for PDF export: pip install reportlab")

    # DOCX Export
    if Document:
        if st.button("⬇️ Download DOCX"):
            doc = Document(); doc.add_heading("AI-Generated Health Report", level=1)
            doc.add_paragraph(patient_info); doc.add_paragraph(""); doc.add_paragraph(report_local)
            tmp_png = tempfile.NamedTemporaryFile(delete=False, suffix=".png").name
            with open(tmp_png, "wb") as f: f.write(img_buf.getvalue())
            try: doc.add_picture(tmp_png, width=None)
            except Exception: pass
            doc_buf = io.BytesIO(); doc.save(doc_buf); doc_buf.seek(0)
            st.download_button("Download DOCX", data=doc_buf.getvalue(), file_name="health_report.docx", mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
            try: os.remove(tmp_png)
            except Exception: pass
    else:
        st.info("Install python-docx for Word export: pip install python-docx")

    # XLSX Export (tabular patient/report data)
    if pd is not None:
        if st.button("⬇️ Download XLSX"):
            df = pd.DataFrame([
                {
                    "created_at": dt.datetime.now().isoformat(),
                    "age": age,
                    "gender": gender,
                    "symptoms": ", ".join(symptoms),
                    "severity": severity,
                    "risk": risk_level,
                }
            ])
            xls_buf = io.BytesIO()
            with pd.ExcelWriter(xls_buf, engine="xlsxwriter") as writer:
                df.to_excel(writer, index=False, sheet_name="Report")
            xls_buf.seek(0)
            st.download_button("Download XLSX", data=xls_buf.getvalue(), file_name="health_report.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    else:
        st.info("Install pandas and xlsxwriter for Excel export: pip install pandas xlsxwriter")

elif mode == "Reports":
    st.header("🗂️ Reports & Notes")
    start_iso = dt.datetime.combine(start_date, dt.time.min).isoformat()
    end_iso = dt.datetime.combine(end_date, dt.time.max).isoformat()
    rows = get_reports(limit=500, risk=filter_risk, start=start_iso, end=end_iso)

    if not rows:
        st.write("No reports found for selected filters.")
    else:
        if pd is not None:
            df = pd.DataFrame([{
                "id": r[0],
                "created_at": r[1],
                "age": parse_patient_field(r[2], "Age"),
                "gender": parse_patient_field(r[2], "Gender"),
                "symptoms": ", ".join(json.loads(r[3])) if r[3] and r[3].strip().startswith("[") else (r[3] or ""),
                "severity": r[4],
                "risk": r[5],
            } for r in rows])
            st.dataframe(df, use_container_width=True)
        else:
            for r in rows:
                st.write(r)

        st.markdown("---"); st.subheader("📝 Add Doctor Note")
        report_ids = [r[0] for r in rows]
        sel_id = st.selectbox("Select Report ID", report_ids)
        note_text = st.text_area("Note", placeholder="Clinical observations, follow-up plan, etc.")
        if st.button("Save Note"):
            if note_text.strip():
                add_note(sel_id, note_text.strip()); st.success("Note saved.")
            else:
                st.warning("Write something before saving.")

        st.subheader("📒 Notes for Selected Report")
        if sel_id:
            notes = get_notes(sel_id)
            if notes:
                for nid, ntext, ncreated in notes:
                    st.markdown(f"**{ncreated}** — {ntext}")
            else:
                st.write("No notes yet.")

elif mode == "Reminders":
    st.header("⏰ Reminders (meds / checkups)")
    with st.form("rem_form", clear_on_submit=True):
        r_title = st.text_input("Title", placeholder="e.g., Morning medication / Follow-up visit")
        r_details = st.text_input("Details", placeholder="Optional notes (avoid meds/doses)")
        r_date = st.date_input("Due date", value=dt.date.today())
        r_time = st.time_input("Time", value=dt.time(hour=9, minute=0))
        r_repeat = st.selectbox("Repeat", ["None", "Daily", "Weekly", "Monthly"])
        submitted = st.form_submit_button("Add Reminder")
        if submitted:
            due_at = dt.datetime.combine(r_date, r_time)
            if r_title.strip():
                add_reminder(r_title.strip(), r_details.strip(), due_at, r_repeat)
                st.success("Reminder added.")
            else:
                st.warning("Please add a title.")

    st.markdown("---")
    rems = get_reminders()
    now = dt.datetime.now()
    if rems:
        for rid, title, details, due_at, repeat, created in rems:
            due = dt.datetime.fromisoformat(due_at)
            due_str = due.strftime("%Y-%m-%d %H:%M")
            cols = st.columns([0.55, 0.25, 0.1, 0.1])
            with cols[0]:
                st.markdown(f"**{title}** — {details or ''}")
                st.caption(f"Due: {due_str} • Repeat: {repeat}")
            with cols[1]:
                if due < now:
                    st.error("Overdue")
                elif (due - now).total_seconds() < 3600:
                    st.warning("Due soon")
                else:
                    st.success("Scheduled")
            with cols[2]:
                st.write("")
            with cols[3]:
                if st.button("🗑️", key=f"del_{rid}"):
                    delete_reminder(rid); st.experimental_rerun()
    else:
        st.info("No reminders yet.")

elif mode == "Tracker":
    st.header("📈 Vitals Tracker")

    with st.form("vitals_form", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            bp_sys = st.number_input("BP Systolic (mmHg)", 70, 250, 120)
            heart_rate = st.number_input("Heart Rate (bpm)", 30, 220, 75)
        with c2:
            bp_dia = st.number_input("BP Diastolic (mmHg)", 40, 150, 80)
            glucose = st.number_input("Glucose (mg/dL)", 40.0, 600.0, 95.0, step=1.0)
        with c3:
            weight = st.number_input("Weight (kg)", 20.0, 300.0, 70.0, step=0.1)
            v_notes = st.text_input("Notes", placeholder="e.g., fasting, post-meal, exercise")
        sub_v = st.form_submit_button("Add Entry")
        if sub_v:
            add_vitals(int(bp_sys), int(bp_dia), int(heart_rate), float(glucose), float(weight), v_notes)
            st.success("Vitals saved.")

    vitals = get_vitals()
    if vitals:
        dates = [v[0][:16].replace('T', ' ') for v in vitals]
        bp_sys_l = [v[1] for v in vitals]; bp_dia_l = [v[2] for v in vitals]
        hr_l = [v[3] for v in vitals]; glu_l = [v[4] for v in vitals]; wt_l = [v[5] for v in vitals]

        # Charts (each own plot)
        fig_bp, ax_bp = plt.subplots(); ax_bp.plot(dates, bp_sys_l, marker='o', label='Systolic'); ax_bp.plot(dates, bp_dia_l, marker='o', label='Diastolic'); ax_bp.set_title('Blood Pressure'); ax_bp.set_xlabel('Date'); ax_bp.set_ylabel('mmHg'); ax_bp.legend(); plt.xticks(rotation=45, ha='right'); st.pyplot(fig_bp)
        fig_hr, ax_hr = plt.subplots(); ax_hr.plot(dates, hr_l, marker='o'); ax_hr.set_title('Heart Rate'); ax_hr.set_xlabel('Date'); ax_hr.set_ylabel('bpm'); plt.xticks(rotation=45, ha='right'); st.pyplot(fig_hr)
        fig_glu, ax_glu = plt.subplots(); ax_glu.plot(dates, glu_l, marker='o'); ax_glu.set_title('Glucose'); ax_glu.set_xlabel('Date'); ax_glu.set_ylabel('mg/dL'); plt.xticks(rotation=45, ha='right'); st.pyplot(fig_glu)
        fig_wt, ax_wt = plt.subplots(); ax_wt.plot(dates, wt_l, marker='o'); ax_wt.set_title('Weight'); ax_wt.set_xlabel('Date'); ax_wt.set_ylabel('kg'); plt.xticks(rotation=45, ha='right'); st.pyplot(fig_wt)

        # CSV export
        if st.button("⬇️ Download Vitals CSV"):
            csv_buf = io.StringIO(); writer = csv.writer(csv_buf)
            writer.writerow(["created_at", "bp_sys", "bp_dia", "heart_rate", "glucose", "weight", "notes"]) 
            for v in vitals:
                writer.writerow(v)
            st.download_button("Download CSV", data=csv_buf.getvalue(), file_name="vitals.csv", mime="text/csv")
    else:
        st.info("No vitals yet. Add an entry above.")

elif mode == "Settings":
    st.header("⚙️ Settings & About")
    st.markdown("""
    **Theme**: toggle dark mode in the top right.  
    **Language**: set in the sidebar (supports Urdu and more).  
    **Data**: stored locally in `reports.db`. You can delete the file to reset.

    **LLM**: set `GOOGLE_API_KEY` in your `.env`. If missing, app falls back to generic safety tips.  
    **Safety**: This app avoids diagnoses/prescriptions and encourages professional care when risks are medium/high or red flags are present.
    """)

# ------------------------------
# Footer
# ------------------------------
st.markdown("""
---
Made with ❤️  •  This assistant does **not** provide medical advice. For emergencies, seek immediate professional care.
""")
