import sqlite3
import hashlib
import json
import re
import io
import os
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# File parsing imports
from pypdf import PdfReader
import docx
from PIL import Image
import pytesseract

# ==========================================
# 1. PAGE & THEME SETUP (DARK SAAS DESIGN)
# ==========================================
st.set_page_config(
    page_title="Scan2Skill - AI Resume Analyzer",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Dark SaaS UI & removing white top space
st.markdown("""
<style>
    /* Remove default Streamlit top padding and header space */
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 2rem !important;
    }
    header[data-testid="stHeader"] {
        background-color: transparent !important;
    }
    
    /* Dark Theme Core Styles */
    body, .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Card Component Styles */
    .saas-card {
        background-color: #161e2e;
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3), 0 2px 4px -1px rgba(0, 0, 0, 0.24);
    }
    
    .saas-badge {
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
        color: white;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
    }

    /* Metric & Highlight Cards */
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #38bdf8;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Custom Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 1rem;
        transition: all 0.2s ease-in-out;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #4338ca 0%, #6d28d9 100%);
        box-shadow: 0 0 12px rgba(99, 102, 241, 0.5);
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1f2937;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. DATABASE CONFIGURATION (AUTO-RESET/RECREATE)
# ==========================================
DB_FILE = "scan2skill.db"

def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    
    # Force recreate tables if columns mismatch
    try:
        c.execute("SELECT username FROM users LIMIT 1")
    except sqlite3.OperationalError:
        c.execute("DROP TABLE IF EXISTS users")
        c.execute("DROP TABLE IF EXISTS scan_history")

    # Users table
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT,
            full_name TEXT,
            target_role TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    # Scan history table
    c.execute('''
        CREATE TABLE IF NOT EXISTS scan_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            file_name TEXT,
            extracted_skills TEXT,
            ats_score REAL,
            matched_role TEXT,
            scanned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    conn.commit()
    conn.close()

init_db()

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def create_user(username, password, full_name, target_role):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    try:
        c.execute("INSERT INTO users (username, password, full_name, target_role) VALUES (?, ?, ?, ?)",
                  (username, hash_password(password), full_name, target_role))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()

def authenticate_user(username, password):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("SELECT id, username, full_name, target_role FROM users WHERE username = ? AND password = ?",
              (username, hash_password(password)))
    user = c.fetchone()
    conn.close()
    return user

def save_scan(user_id, file_name, extracted_skills, ats_score, matched_role):
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""
        INSERT INTO scan_history (user_id, file_name, extracted_skills, ats_score, matched_role)
        VALUES (?, ?, ?, ?, ?)
    """, (user_id, file_name, json.dumps(extracted_skills), ats_score, matched_role))
    conn.commit()
    conn.close()

def get_scan_history(user_id):
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query("SELECT id, file_name, extracted_skills, ats_score, matched_role, scanned_at FROM scan_history WHERE user_id = ? ORDER BY scanned_at DESC", conn, params=(user_id,))
    conn.close()
    return df


# ==========================================
# 3. EXTRACTION & AI LOGIC
# ==========================================
SKILLS_LIST = [
    "Python", "Java", "C++", "JavaScript", "TypeScript", "React", "Angular", "Vue", "Node.js",
    "Express", "Django", "Flask", "SQL", "MySQL", "PostgreSQL", "MongoDB", "Redis", "Firebase",
    "Machine Learning", "Deep Learning", "Artificial Intelligence", "Data Science", "NLP",
    "Computer Vision", "Data Analytics", "Pandas", "NumPy", "Matplotlib", "Seaborn", "Scikit-Learn",
    "TensorFlow", "Keras", "PyTorch", "Hadoop", "Spark", "Hive", "Kafka", "AWS", "Azure", "GCP",
    "Docker", "Kubernetes", "Git", "GitHub", "Linux", "Excel", "Power BI", "Tableau", "REST API", "GraphQL"
]

JOB_DATABASE = {
    "Data Scientist": ["Python", "Machine Learning", "Pandas", "NumPy", "SQL", "Deep Learning", "NLP", "Scikit-Learn"],
    "Data Analyst": ["Python", "SQL", "Excel", "Power BI", "Tableau", "Pandas", "Data Analytics"],
    "Frontend Developer": ["JavaScript", "TypeScript", "React", "Angular", "Vue", "HTML", "CSS", "Git"],
    "Machine Learning Engineer": ["Python", "TensorFlow", "PyTorch", "Machine Learning", "Deep Learning", "Docker", "AWS"],
    "Backend Developer": ["Java", "Python", "Node.js", "SQL", "PostgreSQL", "MongoDB", "REST API", "Docker", "Git"]
}

# Market Analytics Dataset
MARKET_DEMAND_DATA = {
    "Role": ["Data Scientist", "Data Analyst", "Frontend Developer", "Machine Learning Engineer", "Backend Developer"],
    "Open Positions": [28500, 42100, 35400, 19800, 48200],
    "YoY Growth Rate (%)": [22.5, 18.2, 12.4, 34.1, 15.8],
    "Avg Salary ($k)": [132, 85, 105, 148, 120],
    "In-Demand Core Skill": ["Python & ML", "SQL & PowerBI", "React & TypeScript", "PyTorch & MLOps", "Node.js & System Design"]
}

def extract_text_from_file(uploaded_file):
    filename = uploaded_file.name.lower()
    text = ""
    try:
        if filename.endswith(".pdf"):
            reader = PdfReader(uploaded_file)
            for page in reader.pages:
                text += page.extract_text() or ""
        elif filename.endswith(".docx"):
            doc = docx.Document(uploaded_file)
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
        elif filename.endswith((".png", ".jpg", ".jpeg")):
            image = Image.open(uploaded_file)
            text = pytesseract.image_to_string(image)
    except Exception as e:
        st.error(f"Error reading file: {str(e)}")
    return text

def extract_skills(text):
    text_lower = text.lower()
    found_skills = []
    for skill in SKILLS_LIST:
        pattern = r"\b" + re.escape(skill.lower()) + r"\b"
        if re.search(pattern, text_lower):
            found_skills.append(skill)
    return sorted(list(set(found_skills)))

def evaluate_ats(resume_skills, target_skills):
    if not target_skills:
        return 0.0, [], []
    resume_set = set(resume_skills)
    target_set = set(target_skills)
    
    matched = list(resume_set.intersection(target_set))
    missing = list(target_set - resume_set)
    score = round((len(matched) / len(target_set)) * 100, 2)
    return score, matched, missing


# ==========================================
# 4. SESSION MANAGEMENT & AUTH UI
# ==========================================
if "user" not in st.session_state:
    st.session_state.user = None

def render_auth_page():
    st.markdown("<h1 style='text-align: center;'>🚀 Scan2Skill</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #94a3b8;'>Next-Gen AI Resume Scanner & Job Matching SaaS</p>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        tab1, tab2 = st.tabs(["🔐 Login", "📝 Sign Up"])
        
        with tab1:
            st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
            username = st.text_input("Username", key="login_user")
            password = st.text_input("Password", type="password", key="login_pwd")
            if st.button("Sign In", use_container_width=True):
                user = authenticate_user(username, password)
                if user:
                    st.session_state.user = {"id": user[0], "username": user[1], "full_name": user[2], "target_role": user[3]}
                    st.success("Login successful!")
                    st.rerun()
                else:
                    st.error("Invalid credentials.")
            st.markdown("</div>", unsafe_allow_html=True)
            
        with tab2:
            st.markdown("<div class='saas-card'>", unsafe_allow_html=True)
            new_name = st.text_input("Full Name")
            new_user = st.text_input("Choose Username")
            new_pwd = st.text_input("Choose Password", type="password")
            target_role = st.selectbox("Primary Role Focus", list(JOB_DATABASE.keys()))
            
            if st.button("Create Account", use_container_width=True):
                if new_user and new_pwd and new_name:
                    if create_user(new_user, new_pwd, new_name, target_role):
                        st.success("Account created successfully! Please log in.")
                    else:
                        st.error("Username already exists.")
                else:
                    st.warning("Please fill all required fields.")
            st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# 5. MAIN DASHBOARD UI
# ==========================================
def render_dashboard():
    st.sidebar.markdown(f"### 🚀 **Scan2Skill**")
    st.sidebar.markdown(f"Welcome, **{st.session_state.user['full_name']}**")
    st.sidebar.markdown("---")
    
    # Updated menu navigation including Job Market Trends
    menu = st.sidebar.radio(
        "Navigation", 
        ["🔍 Resume Scanner", "📈 Job Market Trends", "📜 Scan History", "👤 My Profile"]
    )
    
    if st.sidebar.button("Log Out"):
        st.session_state.user = None
        st.rerun()
        
    # --- PAGE 1: RESUME SCANNER ---
    if menu == "🔍 Resume Scanner":
        st.markdown("## 📄 Resume Scanner & Analysis")
        st.markdown("Upload your resume in PDF, DOCX, or Image format to evaluate ATS compatibility.")
        
        col_up, col_role = st.columns([2, 1])
        with col_up:
            uploaded_file = st.file_uploader(
                "Drag & Drop your resume here", 
                type=["pdf", "docx", "png", "jpg", "jpeg"]
            )
        with col_role:
            selected_role = st.selectbox(
                "Target Job Role", 
                list(JOB_DATABASE.keys()), 
                index=list(JOB_DATABASE.keys()).index(st.session_state.user['target_role']) 
                if st.session_state.user['target_role'] in JOB_DATABASE else 0
            )

        if uploaded_file is not None:
            with st.spinner("Extracting content and evaluating ATS Score..."):
                raw_text = extract_text_from_file(uploaded_file)
                extracted_skills = extract_skills(raw_text)
                target_skills = JOB_DATABASE[selected_role]
                ats_score, matched_skills, missing_skills = evaluate_ats(extracted_skills, target_skills)
                
                save_scan(st.session_state.user['id'], uploaded_file.name, extracted_skills, ats_score, selected_role)

            st.markdown("---")
            
            # Metrics Top Bar
            m1, m2, m3, m4 = st.columns(4)
            m1.markdown(f"<div class='saas-card'><div class='metric-label'>ATS Score</div><div class='metric-value'>{ats_score}%</div></div>", unsafe_allow_html=True)
            m2.markdown(f"<div class='saas-card'><div class='metric-label'>Skills Detected</div><div class='metric-value'>{len(extracted_skills)}</div></div>", unsafe_allow_html=True)
            m3.markdown(f"<div class='saas-card'><div class='metric-label'>Matched Skills</div><div class='metric-value'>{len(matched_skills)}</div></div>", unsafe_allow_html=True)
            m4.markdown(f"<div class='saas-card'><div class='metric-label'>Missing Skills</div><div class='metric-value'>{len(missing_skills)}</div></div>", unsafe_allow_html=True)
            
            # Charts Section
            chart_col1, chart_col2 = st.columns(2)
            
            with chart_col1:
                st.markdown("### 📊 Skill Match Distribution")
                pie_data = pd.DataFrame({
                    "Status": ["Matched Skills", "Missing Skills"],
                    "Count": [len(matched_skills), len(missing_skills)]
                })
                fig_pie = px.pie(
                    pie_data, values="Count", names="Status", 
                    color_discrete_sequence=["#38bdf8", "#f43f5e"],
                    hole=0.4
                )
                fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0")
                st.plotly_chart(fig_pie, use_container_width=True)

            with chart_col2:
                st.markdown("### 🎯 Job Role Alignment")
                role_scores = []
                for role, skills in JOB_DATABASE.items():
                    s, _, _ = evaluate_ats(extracted_skills, skills)
                    role_scores.append({"Role": role, "Match Score (%)": s})
                df_roles = pd.DataFrame(role_scores)
                
                fig_bar = px.bar(
                    df_roles, x="Match Score (%)", y="Role", orientation='h',
                    color="Match Score (%)", color_continuous_scale="Viridis"
                )
                fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0")
                st.plotly_chart(fig_bar, use_container_width=True)

            # Recommendations
            st.markdown("---")
            st.markdown("### 🏆 Top Job Recommendations")
            
            best_roles = df_roles.sort_values(by="Match Score (%)", ascending=False).head(3)
            rec_cols = st.columns(3)
            
            for idx, (_, row) in enumerate(best_roles.iterrows()):
                with rec_cols[idx]:
                    st.markdown(f"""
                    <div class='saas-card'>
                        <span class='saas-badge'>Match #{idx+1}</span>
                        <h3 style='margin-top: 10px;'>{row['Role']}</h3>
                        <p style='font-size: 1.5rem; color: #4ade80; font-weight: bold;'>{row['Match Score (%)']}% Compatibility</p>
                        <p style='color: #94a3b8; font-size: 0.85rem;'>Based on detected skill overlap with target requirements.</p>
                    </div>
                    """, unsafe_allow_html=True)

            # Export Report
            st.markdown("---")
            st.markdown("### 📥 Download Analysis Report")
            
            report_data = {
                "User": st.session_state.user['full_name'],
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Resume File": uploaded_file.name,
                "Target Role": selected_role,
                "ATS Score": f"{ats_score}%",
                "Extracted Skills": extracted_skills,
                "Matched Skills": matched_skills,
                "Missing Skills": missing_skills
            }
            
            report_json = json.dumps(report_data, indent=4)
            st.download_button(
                label="Download Full JSON Report",
                data=report_json,
                file_name=f"scan2skill_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )

    # --- PAGE 2: NEW JOB MARKET TRENDS PAGE ---
    elif menu == "📈 Job Market Trends":
        st.markdown("## 📈 Tech Job Market Demand Dashboard")
        st.markdown("Real-time analysis of job postings volume, salary ranges, and year-over-year tech growth metrics.")
        
        df_market = pd.DataFrame(MARKET_DEMAND_DATA)
        
        # Top Metrics Cards
        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.markdown("""
        <div class='saas-card'>
            <div class='metric-label'>Highest Growth Field</div>
            <div class='metric-value' style='color: #a855f7;'>ML Engineer</div>
            <p style='color: #4ade80; font-weight: 600;'>+34.1% YoY Demand Increase</p>
        </div>
        """, unsafe_allow_html=True)
        
        col_m2.markdown("""
        <div class='saas-card'>
            <div class='metric-label'>Most Hiring Volume</div>
            <div class='metric-value' style='color: #38bdf8;'>Backend Dev</div>
            <p style='color: #94a3b8; font-weight: 600;'>48,200 Active Openings</p>
        </div>
        """, unsafe_allow_html=True)
        
        col_m3.markdown("""
        <div class='saas-card'>
            <div class='metric-label'>Highest Avg Base Pay</div>
            <div class='metric-value' style='color: #facc15;'>$148,000</div>
            <p style='color: #94a3b8; font-weight: 600;'>Machine Learning Engineer</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Interactive Visualizations
        g_col1, g_col2 = st.columns(2)
        
        with g_col1:
            st.markdown("### 🔥 Active Open Positions by Role")
            fig_pos = px.bar(
                df_market, x="Role", y="Open Positions", color="Open Positions",
                color_continuous_scale="Blues", text_auto=True
            )
            fig_pos.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0"
            )
            st.plotly_chart(fig_pos, use_container_width=True)

        with g_col2:
            st.markdown("### 💵 Salary vs. Growth Rate Analysis")
            fig_bubble = px.scatter(
                df_market, x="Avg Salary ($k)", y="YoY Growth Rate (%)",
                size="Open Positions", color="Role", text="Role", size_max=40
            )
            fig_bubble.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0"
            )
            st.plotly_chart(fig_bubble, use_container_width=True)

        st.divider()
        st.markdown("### 📋 Detailed Industry Market Table")
        st.dataframe(
            df_market,
            column_config={
                "Role": "Job Role",
                "Open Positions": st.column_config.NumberColumn("Openings", format="%d"),
                "YoY Growth Rate (%)": st.column_config.NumberColumn("YoY Growth", format="%.1f%%"),
                "Avg Salary ($k)": st.column_config.NumberColumn("Avg Salary ($)", format="$%d,000"),
                "In-Demand Core Skill": "Top Required Skill Combination"
            },
            use_container_width=True,
            hide_index=True
        )

    # --- PAGE 3: SCAN HISTORY ---
    elif menu == "📜 Scan History":
        st.markdown("## 📜 Previous Scan History")
        history_df = get_scan_history(st.session_state.user['id'])
        
        if not history_df.empty:
            history_df['extracted_skills'] = history_df['extracted_skills'].apply(lambda x: ", ".join(json.loads(x)))
            st.dataframe(
                history_df,
                column_config={
                    "id": "Scan ID",
                    "file_name": "File Name",
                    "extracted_skills": "Skills Found",
                    "ats_score": st.column_config.NumberColumn("ATS Score", format="%.2f%%"),
                    "matched_role": "Target Role",
                    "scanned_at": "Scan Date"
                },
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No scan history found. Run your first resume scan!")

    # --- PAGE 4: MY PROFILE ---
    elif menu == "👤 My Profile":
        st.markdown("## 👤 Account Profile")
        st.markdown(f"""
        <div class='saas-card'>
            <h3>{st.session_state.user['full_name']}</h3>
            <p><strong>Username:</strong> {st.session_state.user['username']}</p>
            <p><strong>Primary Target Role:</strong> {st.session_state.user['target_role']}</p>
            <p><strong>Account ID:</strong> #{st.session_state.user['id']}</p>
        </div>
        """, unsafe_allow_html=True)

# Main entry point
if __name__ == "__main__":
    if st.session_state.user is None:
        render_auth_page()
    else:
        render_dashboard()