# type: ignore
"""
Maternal Risk Detection System — Streamlit Dashboard
Run with:  streamlit run app.py
"""

import re
import uuid
from datetime import date, timedelta

import pandas as pd
import plotly.express as px 
import plotly.graph_objects as go 
import streamlit as st 

import database as db
from model import predict, load_model, train_model
from email_service import (
    send_post_visit_email,
    send_appointment_reminder_email,
    send_missed_appointment_email,
)

# Page Config 
st.set_page_config(
    page_title="Maternal Risk Detection System",
    page_icon="🤰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Bootstrap DB & Model 
db.init_db()

@st.cache_resource(show_spinner="Loading AI model …")
def get_model():
    return load_model()

try:
    clf, le = get_model()
    model_ready = True
except Exception:
    model_ready = False

# ── Colour Helpers ─────────────────────────────────────────────────────────────
RISK_COLOUR = {
    "high risk": "#ef4444",
    "mid risk":  "#f59e0b",
    "low risk":  "#22c55e",
}
RISK_BG = {
    "high risk": "#fef2f2",
    "mid risk":  "#fffbeb",
    "low risk":  "#f0fdf4",
}
RISK_EMOJI = {
    "high risk": "🔴",
    "mid risk":  "🟡",
    "low risk":  "🟢",
}

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Global ── */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* ── Sidebar ── */
  section[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #1e1b4b 0%, #312e81 100%);
    color: white;
  }
  section[data-testid="stSidebar"] * { color: white !important; }
  section[data-testid="stSidebar"] .stSelectbox label,
  section[data-testid="stSidebar"] .stRadio label { color: #c7d2fe !important; }

  /* ── Metric cards ── */
  .metric-card {
    background: white;
    border-radius: 14px;
    padding: 20px 24px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.08);
    border-left: 5px solid;
    margin-bottom: 12px;
  }
  .metric-label { font-size: 13px; color: #6b7280; font-weight: 500; margin-bottom: 4px; }
  .metric-value { font-size: 32px; font-weight: 700; color: #111827; }
  .metric-sub   { font-size: 12px; color: #9ca3af; margin-top: 2px; }

  /* ── Risk badge ── */
  .risk-badge {
    display: inline-block;
    padding: 6px 16px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 14px;
    letter-spacing: .5px;
    text-transform: uppercase;
  }

  /* ── SHAP bar ── */
  .shap-bar-pos { background: #ef4444; height: 8px; border-radius: 4px; }
  .shap-bar-neg { background: #22c55e; height: 8px; border-radius: 4px; }

  /* ── Section header ── */
  .section-header {
    font-size: 20px;
    font-weight: 700;
    color: #1e1b4b;
    border-bottom: 3px solid #6366f1;
    padding-bottom: 6px;
    margin-bottom: 18px;
  }

  /* ── Alert box ── */
  .alert-high {
    background: #fef2f2;
    border: 1.5px solid #fca5a5;
    border-radius: 10px;
    padding: 14px 18px;
    color: #991b1b;
  }
  .alert-mid {
    background: #fffbeb;
    border: 1.5px solid #fcd34d;
    border-radius: 10px;
    padding: 14px 18px;
    color: #92400e;
  }
  .alert-low {
    background: #f0fdf4;
    border: 1.5px solid #86efac;
    border-radius: 10px;
    padding: 14px 18px;
    color: #166534;
  }

  /* ── Patient card ── */
  .patient-card {
    background: white;
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.07);
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 16px;
  }
  .avatar {
    width: 44px; height: 44px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 20px;
    flex-shrink: 0;
  }

  /* ── Realtime alert ── */
  .rt-alert {
    background: #ef4444;
    color: white;
    border-radius: 10px;
    padding: 12px 18px;
    font-weight: 600;
    animation: pulse 1.5s infinite;
  }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.75} }

  div[data-testid="stTabs"] button { font-weight: 600; font-size: 14px; }
</style>
""", unsafe_allow_html=True)


# SIDEBAR
with st.sidebar:
    st.markdown("## 🤰 MamaGuard")
    st.markdown("*Maternal Risk Detection System*")
    st.divider()

    page = st.radio(
        "Navigate",
        ["📊 Dashboard", "➕ New Visit", "👩 Patient Records",
         "📅 Appointments", "📧 Email Log", "⚙️ Settings"],
        label_visibility="collapsed",
    )
    st.divider()

    if not model_ready:
        if st.button("Train AI Model", width="stretch"):
            with st.spinner("Training model on synthetic data …"):
                train_model()
                st.cache_resource.clear()
            st.success("Model trained!")
            st.rerun()
    else:
        st.success("AI model ready")

    st.markdown("""
    <div style="font-size:11px;color:#a5b4fc;margin-top:20px">
    Built for Kenyan maternal health.<br>
    Powered by XGBoost + SHAP.<br>
    Email via SMTP.
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# HELPER WIDGETS
# ═══════════════════════════════════════════════════════════════════════════════
def metric_card(label, value, sub="", colour="#6366f1"):
    st.markdown(f"""
    <div class="metric-card" style="border-left-color:{colour}">
      <div class="metric-label">{label}</div>
      <div class="metric-value">{value}</div>
      <div class="metric-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)


def risk_badge(risk_level):
    colour = RISK_COLOUR.get(risk_level, "#6b7280")
    bg     = RISK_BG.get(risk_level, "#f9fafb")
    emoji  = RISK_EMOJI.get(risk_level, "⚪")
    st.markdown(f"""
    <span class="risk-badge" style="background:{bg};color:{colour};border:2px solid {colour}">
      {emoji} {risk_level.upper()}
    </span>
    """, unsafe_allow_html=True)


def shap_chart(shap_reasons: dict):
    """Render a horizontal SHAP importance bar chart."""
    if not shap_reasons:
        return
    labels = list(shap_reasons.keys())
    values = list(shap_reasons.values())
    colours = ["#ef4444" if v > 0 else "#22c55e" for v in values]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=colours,
        text=[f"{v:+.3f}" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        title="🔍 AI Reasoning — Feature Contributions",
        xaxis_title="Impact on Risk Score",
        height=280,
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(size=12),
        xaxis=dict(zeroline=True, zerolinecolor="#e5e7eb"),
    )
    st.plotly_chart(fig, width="stretch")


def trend_chart(visits: list[dict], patient_name: str):
    """BP & Blood Sugar trend over visits."""
    if len(visits) < 2:
        st.info("Need at least 2 visits to show trends.")
        return
    df = pd.DataFrame(visits).sort_values("visit_date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["visit_date"], y=df["systolic_bp"],
        name="Systolic BP", line=dict(color="#ef4444", width=2), mode="lines+markers",
    ))
    fig.add_trace(go.Scatter(
        x=df["visit_date"], y=df["diastolic_bp"],
        name="Diastolic BP", line=dict(color="#f59e0b", width=2), mode="lines+markers",
    ))
    fig.add_trace(go.Scatter(
        x=df["visit_date"], y=df["blood_sugar"],
        name="Blood Sugar (mmol/L)", line=dict(color="#6366f1", width=2),
        mode="lines+markers", yaxis="y2",
    ))

    # Safe-zone shading
    fig.add_hrect(y0=90, y1=135, fillcolor="#22c55e", opacity=0.06,
                  line_width=0, annotation_text="Safe BP zone")

    fig.update_layout(
        title=f"📈 {patient_name}'s Health Trend",
        xaxis_title="Visit Date",
        yaxis_title="Blood Pressure (mmHg)",
        yaxis2=dict(title="Blood Sugar (mmol/L)", overlaying="y", side="right"),
        height=350,
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(orientation="h", y=-0.2),
        margin=dict(l=10, r=10, t=50, b=10),
    )
    st.plotly_chart(fig, width="stretch")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    st.markdown('<div class="section-header">📊 Clinical Overview Dashboard</div>',
                unsafe_allow_html=True)

    patients = db.list_patients()
    n_patients = len(patients)

    with db.get_conn() as conn:
        high_risk_count = conn.execute(
            """SELECT COUNT(DISTINCT patient_id) FROM predictions
               WHERE pred_id IN (SELECT MAX(pred_id) FROM predictions GROUP BY patient_id)
               AND risk_level='high risk'"""
        ).fetchone()[0]

        today_visits = conn.execute(
            "SELECT COUNT(*) FROM visits WHERE visit_date=date('now')"
        ).fetchone()[0]

        pending_appts = conn.execute(
            "SELECT COUNT(*) FROM appointments WHERE status='scheduled' AND scheduled_date >= date('now')"
        ).fetchone()[0]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("👩 Registered Patients", n_patients,
                    "Total in system", "#6366f1")
    with col2:
        metric_card("🔴 High Risk", high_risk_count,
                    "Require urgent attention", "#ef4444")
    with col3:
        metric_card("🏥 Today's Visits", today_visits,
                    f"Date: {date.today()}", "#0ea5e9")
    with col4:
        metric_card("📅 Pending Appointments", pending_appts,
                    "Upcoming", "#22c55e")

    st.markdown("---")

    # High-risk priority list
    col_left, col_right = st.columns([1.5, 1])

    with col_left:
        st.markdown("#### 🚨 High-Priority Patients")
        high_risk = db.get_high_risk_patients()
        if not high_risk:
            st.success("No high-risk patients at this time. 🎉")
        else:
            for p in high_risk[:8]:
                score_pct = int(p.get("risk_score", 0))
                st.markdown(f"""
                <div class="patient-card">
                  <div class="avatar" style="background:#fef2f2">🔴</div>
                  <div style="flex:1">
                    <div style="font-weight:600;color:#111827">{p['full_name']}</div>
                    <div style="font-size:12px;color:#6b7280">
                      ID: {p['patient_id']} · Risk score: {score_pct}%
                    </div>
                    <div style="font-size:12px;color:#9ca3af;margin-top:2px">
                      {p.get('suggested_action','')[:80]}…
                    </div>
                  </div>
                  <div>
                    <span style="background:#fef2f2;color:#ef4444;border:1.5px solid #ef4444;
                          border-radius:99px;padding:4px 12px;font-size:12px;font-weight:600">
                      {score_pct}%
                    </span>
                  </div>
                </div>
                """, unsafe_allow_html=True)

    with col_right:
        st.markdown("#### 📊 Risk Distribution")
        with db.get_conn() as conn:
            dist = conn.execute(
                """SELECT risk_level, COUNT(*) as cnt FROM predictions
                   WHERE pred_id IN (SELECT MAX(pred_id) FROM predictions GROUP BY patient_id)
                   GROUP BY risk_level"""
            ).fetchall()
        if dist:
            df_dist = pd.DataFrame([dict(r) for r in dist])
            fig = px.pie(
                df_dist, names="risk_level", values="cnt",
                color="risk_level",
                color_discrete_map={
                    "high risk": "#ef4444",
                    "mid risk":  "#f59e0b",
                    "low risk":  "#22c55e",
                },
                hole=0.55,
            )
            fig.update_traces(textposition="outside", textinfo="percent+label")
            fig.update_layout(
                height=280, margin=dict(l=0, r=0, t=20, b=0),
                showlegend=False, paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("No predictions yet. Run a new visit first.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: NEW VISIT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "➕ New Visit":
    st.markdown('<div class="section-header">➕ Record New Visit & AI Assessment</div>',
                unsafe_allow_html=True)

    tab_reg, tab_vitals = st.tabs(["🆕 Patient Registration", "💉 Vitals Entry & Prediction"])

    # ── TAB 1: Registration ──────────────────────────────────────────────────
    with tab_reg:
        st.markdown("**Register a new patient or confirm existing patient details.**")
        with st.form("patient_form"):
            col1, col2 = st.columns(2)
            with col1:
                full_name  = st.text_input("Full Name *", placeholder="Jane Doe")
                phone      = st.text_input("Phone Number *", placeholder="+254712345678")
                email      = st.text_input("Email Address *", placeholder="jane.doe@example.com")
                age        = st.number_input("Age (years) *", 14, 55, 25)
            with col2:
                weeks_preg = st.number_input("Weeks Pregnant", 0, 42, 20)
                prev_preg  = st.number_input("Previous Pregnancies", 0, 10, 0)
                fam_htn    = st.checkbox("Family History of Hypertension")

            submitted = st.form_submit_button("💾 Save Patient", width="stretch")
            if submitted:
                email_valid = re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email or "")
                if not full_name or not phone or not email:
                    st.error("Name, phone, and email are required.")
                elif not email_valid:
                    st.error("Please enter a valid email address.")
                else:
                    pid = str(uuid.uuid4())[:8].upper()
                    db.upsert_patient(
                        pid, full_name, phone, age,
                        weeks_preg, prev_preg, fam_htn,
                        email=email,
                    )
                    st.success(f"✅ Patient registered! ID: **{pid}**")
                    st.info("Go to 'Vitals Entry' tab to record this visit.")

    # ── TAB 2: Vitals ────────────────────────────────────────────────────────
    with tab_vitals:
        patients = db.list_patients()
        if not patients:
            st.warning("No patients registered yet. Please register a patient first.")
        else:
            patient_options = {
                f"{p['full_name']} ({p['patient_id']})": p
                for p in patients
            }
            selected_label = st.selectbox("Select Patient", list(patient_options.keys()))
            patient = patient_options[selected_label]
            prev_visits = db.get_patient_visits(patient["patient_id"])

            st.divider()
            st.markdown("#### 📋 Enter Today's Vitals")

            # Real-time validation hints
            col1, col2, col3 = st.columns(3)
            with col1:
                systolic  = st.number_input("Systolic BP (mmHg) *", 60, 220, 120)
                diastolic = st.number_input("Diastolic BP (mmHg) *", 40, 140, 80)
            with col2:
                bs        = st.number_input("Blood Sugar (mmol/L) *", 3.0, 20.0, 7.5, 0.1)
                body_temp = st.number_input("Body Temp (°C) *", 35.0, 40.0, 36.8, 0.1)
            with col3:
                heart_rate  = st.number_input("Heart Rate (bpm) *", 40, 160, 76)
                weight_kg   = st.number_input("Weight (kg)", 35.0, 150.0, 65.0, 0.5)
                height_cm   = st.number_input("Height (cm)", 140.0, 200.0, 165.0, 0.5)

                # Real time bmi calculation
                if weight_kg and height_cm:
                    bmi = weight_kg / (height_cm / 100) ** 2
                else:
                    bmi = None

                # Display the bmi
                if bmi:
                    st.markdown(f"**BMI:** {bmi:.1f} kg/m²")

                # Show is BMI is in the healthy range
                if bmi and (bmi < 18.5 or bmi > 24.9):
                    st.warning(f"⚠️ BMI {bmi:.1f} is outside the healthy range (18.5–24.9).")
            
                proteinuria = st.checkbox("Proteinuria Detected?")

            notes = st.text_area("Clinical Notes", placeholder="Any observations…", height=80)

            # ── Real-time critical BP warning (Phase 1) ───────────────────
            if systolic >= 160 or diastolic >= 110:
                st.markdown(
                    '<div class="rt-alert">⚡ CRITICAL BP DETECTED — '
                    f'{systolic}/{diastolic} mmHg. Immediate medical attention required!</div>',
                    unsafe_allow_html=True,
                )
            elif systolic >= 140 or diastolic >= 90:
                st.warning(f"⚠️ Elevated BP: {systolic}/{diastolic} mmHg. Monitor closely.")

            if bs > 11.0:
                st.warning(f"⚠️ High blood sugar: {bs} mmol/L — Gestational Diabetes risk.")

            st.divider()

            if st.button("🚀 Save Visit & Run AI Assessment", width="stretch",
                          type="primary"):
                if not model_ready:
                    st.error("Model not ready. Go to Settings and train the model first.")
                else:
                    # Previous visit data for velocity calculation
                    prev_systolic = prev_visits[0]["systolic_bp"] if prev_visits else None
                    prev_weight   = prev_visits[0]["weight_kg"]  if prev_visits else None

                    visit_id = db.save_visit(
                        patient["patient_id"], systolic, diastolic, bs,
                        body_temp, heart_rate, weight_kg, proteinuria, notes,
                    )

                    with st.spinner("🧠 AI engine analysing …"):
                        result = predict(
                            age=patient["age"],
                            systolic_bp=systolic,
                            diastolic_bp=diastolic,
                            blood_sugar=bs,
                            body_temp=body_temp,
                            heart_rate=heart_rate,
                            prev_systolic=prev_systolic,
                            prev_weight=prev_weight,
                            curr_weight=weight_kg,
                            family_hypertension=bool(patient["family_hypertension"]),
                            proteinuria=proteinuria,
                        )

                    db.save_prediction(
                        visit_id,
                        patient["patient_id"],
                        result["risk_level"],
                        result["risk_score"],
                        result["top_risks"],
                        result["shap_reasons"],
                        result["suggested_action"],
                    )

                    # Auto-book follow-up
                    days_ahead = 3 if result["risk_level"] == "high risk" else \
                                 14 if result["risk_level"] == "mid risk" else 28
                    next_date = (date.today() + timedelta(days=days_ahead)).isoformat()
                    db.schedule_appointment(
                        patient["patient_id"], next_date,
                        f"Follow-up: {result['risk_level']}"
                    )

                    # Send SMS to patient
                    if patient.get("email"):
                        send_post_visit_email(
                            patient["patient_id"],
                            patient["full_name"],
                            patient["email"],
                            next_date,
                        )

                    # ── RESULTS PANEL ─────────────────────────────────────
                    st.markdown("---")
                    st.markdown("### 🤖 AI Assessment Results")

                    r1, r2, r3 = st.columns([1, 1.2, 1])
                    with r1:
                        st.markdown("**Risk Classification**")
                        risk_badge(result["risk_level"])
                        st.metric("Risk Score", f"{result['risk_score']}%")

                    with r2:
                        st.markdown("**Probability Breakdown**")
                        probs = result["probabilities"]
                        for risk, pct in probs.items():
                            colour = RISK_COLOUR.get(risk, "#6b7280")
                            st.markdown(f"""
                            <div style="margin-bottom:6px">
                              <span style="font-size:12px;color:#374151;font-weight:500">
                                {RISK_EMOJI.get(risk,'')} {risk.title()}
                              </span>
                              <div style="background:#f3f4f6;border-radius:99px;height:10px;margin-top:2px">
                                <div style="background:{colour};width:{pct}%;height:10px;border-radius:99px"></div>
                              </div>
                              <span style="font-size:11px;color:#6b7280">{pct}%</span>
                            </div>
                            """, unsafe_allow_html=True)

                    with r3:
                        st.markdown("**Top Risk Conditions**")
                        for cond in result["top_risks"]:
                            st.markdown(f"• {cond}")
                        if result.get("bp_velocity", 0) > 0:
                            st.markdown(
                                f"• BP ↑ {result['bp_velocity']:.0f} mmHg since last visit"
                            )

                    # SHAP explanation
                    st.markdown("---")
                    shap_chart(result["shap_reasons"])

                    # Action plan
                    alert_cls = (
                        "alert-high" if result["risk_level"] == "high risk"
                        else "alert-mid" if result["risk_level"] == "mid risk"
                        else "alert-low"
                    )
                    st.markdown(f"""
                    <div class="{alert_cls}">
                      <strong>📋 Suggested Action Plan</strong><br>
                      {result['suggested_action']}
                    </div>
                    """, unsafe_allow_html=True)

                    st.success(f"✅ Visit saved. Next appointment auto-booked: **{next_date}**. "
                               f"Email sent to {patient['full_name']}.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: PATIENT RECORDS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "👩 Patient Records":
    st.markdown('<div class="section-header">👩 Patient Records & History</div>',
                unsafe_allow_html=True)

    patients = db.list_patients()
    if not patients:
        st.info("No patients registered yet.")
    else:
        search = st.text_input("🔍 Search by name or ID", "")
        filtered = [
            p for p in patients
            if search.lower() in p["full_name"].lower()
            or search.lower() in p["patient_id"].lower()
        ] if search else patients

        selected_p = st.selectbox(
            "Select patient to view",
            [f"{p['full_name']} ({p['patient_id']})" for p in filtered]
        )
        pid = selected_p.split("(")[-1].rstrip(")")
        patient = db.get_patient(pid)

        if patient:
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown(f"""
                <div class="metric-card" style="border-left-color:#6366f1">
                  <div style="font-size:36px;margin-bottom:8px">🤰</div>
                  <div style="font-size:20px;font-weight:700">{patient['full_name']}</div>
                  <div style="color:#6b7280;font-size:13px">ID: {patient['patient_id']}</div>
                  <div style="margin-top:10px;font-size:13px">
                    📱 {patient['phone']}<br>
                    🗓️ Age: {patient['age']} yrs<br>
                    🤱 {patient['weeks_pregnant']} weeks pregnant<br>
                    👶 {patient['prev_pregnancies']} previous pregnancy(ies)<br>
                    {'⚠️ Family hypertension' if patient['family_hypertension'] else ''}
                  </div>
                </div>
                """, unsafe_allow_html=True)

                pred = db.get_latest_prediction(pid)
                if pred:
                    st.markdown("**Latest AI Assessment**")
                    risk_badge(pred["risk_level"])
                    st.metric("Risk Score", f"{pred['risk_score']}%")

            with col2:
                visits = db.get_patient_visits(pid)
                if visits:
                    trend_chart(visits, patient["full_name"])
                    with st.expander("📋 Visit History Table"):
                        df_v = pd.DataFrame(visits)[[
                            "visit_date", "systolic_bp", "diastolic_bp",
                            "blood_sugar", "heart_rate", "weight_kg",
                        ]]
                        df_v.columns = ["Date", "Systolic", "Diastolic",
                                         "Blood Sugar", "HR", "Weight kg"]
                        st.dataframe(df_v, width="stretch", hide_index=True)
                else:
                    st.info("No visit history for this patient.")

            if pred:
                st.markdown("---")
                st.markdown("**🔍 AI Reasoning (SHAP)**")
                shap_chart(pred["shap_reasons"])
                alert_cls = (
                    "alert-high" if pred["risk_level"] == "high risk"
                    else "alert-mid" if pred["risk_level"] == "mid risk"
                    else "alert-low"
                )
                st.markdown(f"""
                <div class="{alert_cls}">
                  <strong>Action:</strong> {pred['suggested_action']}
                </div>
                """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: APPOINTMENTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📅 Appointments":
    st.markdown('<div class="section-header">📅 Appointment Management</div>',
                unsafe_allow_html=True)

    tab_up, tab_mark, tab_new = st.tabs(
        ["📌 Upcoming", "✅ Mark Attendance", "➕ Book Appointment"]
    )

    with tab_up:
        upcoming = db.get_upcoming_appointments(days_ahead=14)
        if not upcoming:
            st.info("No upcoming appointments in the next 14 days.")
        else:
            for a in upcoming:
                days_left = (
                    pd.to_datetime(a["scheduled_date"]) - pd.Timestamp.today()
                ).days
                colour = "#ef4444" if days_left <= 1 else "#f59e0b" if days_left <= 3 else "#22c55e"
                st.markdown(f"""
                <div class="patient-card">
                  <div class="avatar" style="background:{colour}22">📅</div>
                  <div style="flex:1">
                    <div style="font-weight:600">{a['full_name']}</div>
                    <div style="font-size:12px;color:#6b7280">
                      {a['scheduled_date']} · {a.get('reason','')}
                    </div>
                    <div style="font-size:12px;color:#9ca3af">{a['phone']}</div>
                  </div>
                  <span style="background:{colour}22;color:{colour};border:1.5px solid {colour};
                        border-radius:99px;padding:3px 10px;font-size:12px;font-weight:600">
                    {days_left}d
                  </span>
                </div>
                """, unsafe_allow_html=True)

    with tab_mark:
        with db.get_conn() as conn:
            pending = conn.execute(
                """SELECT a.appt_id, a.scheduled_date, a.reason,
                          p.full_name, p.patient_id
                   FROM appointments a JOIN patients p ON a.patient_id=p.patient_id
                   WHERE a.status='scheduled'
                   ORDER BY a.scheduled_date"""
            ).fetchall()
        if not pending:
            st.info("No pending appointments.")
        else:
            opts = {
                f"{r['full_name']} — {r['scheduled_date']} (ID {r['appt_id']})": r
                for r in pending
            }
            sel = st.selectbox("Select Appointment", list(opts.keys()))
            appt = opts[sel]
            c1, c2 = st.columns(2)
            with c1:
                if st.button("✅ Mark Attended", width="stretch"):
                    db.mark_appointment_attended(appt["appt_id"])
                    st.success("Marked as attended!")
                    st.rerun()
            with c2:
                if st.button("❌ Mark Missed", width="stretch"):
                    db.mark_appointment_missed(appt["appt_id"])
                    patient = db.get_patient(appt["patient_id"])
                    if patient and patient.get("email"):
                        send_missed_appointment_email(
                            appt["patient_id"], appt["full_name"], patient["email"]
                        )
                    st.warning("Marked as missed. Email sent to patient.")
                    st.rerun()

    with tab_new:
        patients = db.list_patients()
        if not patients:
            st.info("Register a patient first.")
        else:
            with st.form("book_appt"):
                p_opts = {f"{p['full_name']} ({p['patient_id']})": p for p in patients}
                sel_p  = st.selectbox("Patient", list(p_opts.keys()))
                appt_date = st.date_input("Appointment Date",
                                           value=date.today() + timedelta(days=7))
                reason    = st.text_input("Reason", "Antenatal follow-up")
                if st.form_submit_button("Book & Send Reminder", width="stretch"):
                    p = p_opts[sel_p]
                    db.schedule_appointment(p["patient_id"], str(appt_date), reason)
                    if p.get("email"):
                        send_appointment_reminder_email(
                            p["patient_id"], p["full_name"], p["email"], str(appt_date)
                        )
                    st.success(f"✅ Appointment booked for {str(appt_date)}. Reminder email sent.")
# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: SMS LOG
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📧 Email Log":
    st.markdown('<div class="section-header">📧 Email Communication Log</div>',
                unsafe_allow_html=True)

    logs = db.get_email_log()
    if not logs:
        st.info("No emails sent yet.")
    else:
        df = pd.DataFrame(logs)
        df["status_icon"] = df["status"].map(
            {"sent": "✅", "mock_success": "🔵", "failed": "❌", "queued": "⏳"}
        )
        st.dataframe(
            df[["sent_at", "patient_id", "email", "message_type", "status_icon", "subject"]],
            width="stretch",
            hide_index=True,
            column_config={
                "sent_at":      "Time",
                "patient_id":   "Patient ID",
                "email":        "Email",
                "message_type": "Type",
                "status_icon":  "Status",
                "subject":      st.column_config.TextColumn("Subject", width="large"),
            },
        )

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: SETTINGS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "⚙️ Settings":
    st.markdown('<div class="section-header">⚙️ System Settings</div>',
                unsafe_allow_html=True)

    tab_model, tab_seed, tab_email = st.tabs(
        ["🧠 Model", "🌱 Seed Demo Data", "📧 Email Config"]
    )

    with tab_model:
        st.markdown("**Retrain the AI model on fresh synthetic data:**")
        n_samples = st.slider("Training samples", 500, 3000, 1500, 100)
        if st.button("🔁 Retrain Model", width="stretch", type="primary"):
            from data_generator import generate_maternal_dataset
            with st.spinner("Training …"):
                df_train = generate_maternal_dataset(n_samples)
                train_model(df_train)
                st.cache_resource.clear()
            st.success("✅ Model retrained!")
            st.rerun()

        st.markdown("---")
        st.markdown("""
        **Model Architecture:**
        - 🌲 Primary: XGBoost (falls back to RandomForest if XGBoost unavailable)
        - 🔍 Explainability: SHAP TreeExplainer (falls back to feature importance × delta)
        - 📊 Classes: `low risk` / `mid risk` / `high risk`
        - 🧮 Features: Age, BP, Blood Sugar, Temp, Heart Rate, Pulse Pressure, MAP, BP Velocity, Weight Velocity, Family History, Proteinuria
        """)

    with tab_seed:
        st.markdown("**Populate the database with demo patients for testing:**")
        n_demo = st.slider("Number of demo patients", 5, 50, 10)
        if st.button("🌱 Seed Demo Patients", width="stretch"):
            import random
            FIRST_NAMES = ["Amina","Wanjiku","Aisha","Grace","Mary","Fatuma","Joyce","Esther","Lilian","Zawadi"]
            LAST_NAMES  = ["Mwangi","Odhiambo","Kamau","Kimani","Otieno","Njenga","Wanjiru","Achieng","Njoroge","Hassan"]
            from data_generator import generate_maternal_dataset, generate_patient_history
            df_demo = generate_maternal_dataset(n_demo)
            risks = df_demo["RiskLevel"].tolist()

            for i, risk in enumerate(risks[:n_demo]):
                pid  = str(uuid.uuid4())[:8].upper()
                name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
                phone = f"+2547{''.join([str(random.randint(0,9)) for _ in range(8)])}"
                age   = int(df_demo.iloc[i]["Age"])
                db.upsert_patient(pid, name, phone, age,
                                   weeks_pregnant=random.randint(8, 38),
                                   prev_pregnancies=random.randint(0, 4),
                                   family_hypertension=bool(random.randint(0,1)))

                history = generate_patient_history(pid, n_visits=3, base_risk=risk)
                prev_s = None
                prev_w = None
                for visit in history:
                    vid = db.save_visit(
                        pid, visit["SystolicBP"], visit["DiastolicBP"],
                        visit["BS"], visit["BodyTemp"], visit["HeartRate"],
                        visit["Weight_kg"],
                    )
                    if model_ready:
                        res = predict(
                            age, visit["SystolicBP"], visit["DiastolicBP"],
                            visit["BS"], visit["BodyTemp"], visit["HeartRate"],
                            prev_systolic=prev_s,
                        )
                        db.save_prediction(vid, pid, res["risk_level"],
                                            res["risk_score"], res["top_risks"],
                                            res["shap_reasons"], res["suggested_action"])
                        prev_s = visit["SystolicBP"]
                        prev_w = visit["Weight_kg"]

                # Book a future appointment
                days = 3 if risk == "high risk" else 14 if risk == "mid risk" else 28
                next_d = (date.today() + timedelta(days=days)).isoformat()
                db.schedule_appointment(pid, next_d, f"Auto follow-up: {risk}")

            st.success(f"✅ {n_demo} demo patients seeded!")
            st.rerun()

    with tab_email:
        st.markdown("""
        **Configure SMTP credentials:**

        Set these in a `.env` file in the project root:
```env
        SMTP_HOST=smtp.gmail.com
        SMTP_PORT=587
        SMTP_USERNAME=your_username@example.com
        SMTP_PASSWORD=your_app_password
        SMTP_USE_TLS=true
        CLINIC_EMAIL=clinic@example.com
```

        - Use an app-specific password if your provider requires 2FA (e.g. Gmail App Passwords)
        - Without credentials, emails are printed to the terminal (mock mode)
        """)
        st.info("🔵 Current mode: **MOCK** (no SMTP credentials detected). "
                "Emails are logged to the database and printed to terminal.")

