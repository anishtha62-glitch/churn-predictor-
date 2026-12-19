import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
[data-testid="stAppViewContainer"] {background: linear-gradient(160deg, #0b1120 0%, #111827 100%);}
[data-testid="stHeader"] {background: transparent;}
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.hero, .kpi, .panel {font-family: 'Poppins', sans-serif;}
footer {visibility: hidden;}
.block-container {padding-top: 1.5rem; max-width: 1200px;}
.hero {background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 55%, #3b82f6 100%);
       padding: 34px 38px; border-radius: 16px; color: white; margin-bottom: 20px;
       border: 1px solid rgba(255,255,255,0.08);}
.hero h1 {margin: 0; font-size: 2.2rem; color: white;}
.hero p {margin: 8px 0 0 0; opacity: .88; font-size: 1.05rem; color: white;}
.kpi {background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.12);
      border-radius: 14px; padding: 16px 18px; color: #e5e7eb;}
.kpi small {opacity: .65; letter-spacing: .5px; font-size: .75rem;}
.kpi .val {font-size: 1.7rem; font-weight: 700; margin-top: 4px;}
.panel {background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.12);
        border-radius: 14px; padding: 20px 22px; color: #e5e7eb;}
.tag {display: inline-block; padding: 5px 13px; border-radius: 20px; margin: 4px 5px 4px 0;
      background: rgba(239,68,68,0.15); color: #f87171; font-size: .85rem;}
.badge {display: inline-block; padding: 6px 16px; border-radius: 20px; color: white;
        font-weight: 600; font-size: .95rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("model/churn_model.pkl"), joblib.load("model/columns.pkl")


@st.cache_data
def load_data():
    try:
        return pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    except Exception:
        return None


# ---------- Hero ----------
st.markdown("""
<div class="hero">
  <h1>📉 Customer Churn Predictor</h1>
  <p>Spot customers who are likely to leave, understand why, and act before you lose them.</p>
</div>
""", unsafe_allow_html=True)

# ---------- Load model (show a clear error if it fails) ----------
try:
    model, columns = load_model()
except Exception as err:
    st.error(f"Could not load the model files from the model/ folder: {err}")
    st.stop()

data = load_data()

# ---------- KPI strip ----------
if data is not None:
    churn_rate = (data["Churn"] == "Yes").mean() * 100
    kpis = [
        ("CUSTOMERS ANALYZED", f"{len(data):,}"),
        ("OVERALL CHURN RATE", f"{churn_rate:.1f}%"),
        ("AVG TENURE", f"{data['tenure'].mean():.0f} months"),
        ("AVG MONTHLY BILL", f"${data['MonthlyCharges'].mean():.0f}"),
    ]
    kcols = st.columns(4)
    for kc, (label, value) in zip(kcols, kpis):
        kc.markdown(f'<div class="kpi"><small>{label}</small><div class="val">{value}</div></div>',
                    unsafe_allow_html=True)
    st.write("")

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Predict", "📊 Insights", "ℹ️ About", "🗂️ Records"])

# ================= PREDICT =================
with tab1:
    yn = ["No", "Yes"]
    svc = ["No", "Yes", "No internet service"]

    with st.form("customer_form"):
        a, b, c = st.columns(3)
        with a:
            st.markdown("##### 👤 Profile")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", yn)
            partner = st.selectbox("Partner", yn)
            dependents = st.selectbox("Dependents", yn)
            tenure = st.slider("Tenure (months)", 0, 72, 12)
        with b:
            st.markdown("##### 📡 Services")
            phone = st.selectbox("Phone Service", yn)
            multiple = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            security = st.selectbox("Online Security", svc)
            backup = st.selectbox("Online Backup", svc)
        with c:
            st.markdown("##### 🛠️ Add-ons")
            device = st.selectbox("Device Protection", svc)
            tech = st.selectbox("Tech Support", svc)
            tv = st.selectbox("Streaming TV", svc)
            movies = st.selectbox("Streaming Movies", svc)

        st.markdown("##### 💳 Billing")
        d, e, f, g = st.columns(4)
        contract = d.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = e.selectbox("Paperless Billing", yn)
        payment = f.selectbox("Payment Method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly = g.number_input("Monthly Charges ($)", 18.0, 120.0, 70.0)

        submitted = st.form_submit_button("Predict churn risk", type="primary",
                                          use_container_width=True)

    if submitted:
        row = {
            "gender": gender, "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner, "Dependents": dependents, "tenure": tenure,
            "PhoneService": phone, "MultipleLines": multiple,
            "InternetService": internet, "OnlineSecurity": security,
            "OnlineBackup": backup, "DeviceProtection": device,
            "TechSupport": tech, "StreamingTV": tv, "StreamingMovies": movies,
            "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly,
            "TotalCharges": monthly * tenure,
        }
        X = pd.get_dummies(pd.DataFrame([row]))
        X = X.reindex(columns=columns, fill_value=0).astype(float)
        prob = float(model.predict_proba(X)[0][1])
        pct = round(prob * 100)

        # ---- save this prediction to records ----
        if "history" not in st.session_state:
            st.session_state.history = []
        st.session_state.history.append({
            "Time": pd.Timestamp.now().strftime("%d %b %Y %H:%M"),
            "Contract": contract, "Internet": internet, "Tenure": tenure,
            "Monthly $": monthly, "Churn %": pct,
            "Risk": "High" if prob >= 0.6 else "Medium" if prob >= 0.3 else "Low",
        })

        if prob >= 0.6:
            level, color = "High risk", "#ef4444"
        elif prob >= 0.3:
            level, color = "Medium risk", "#f59e0b"
        else:
            level, color = "Low risk", "#22c55e"

        dash = prob * 339.3
        gauge = f"""
        <svg width="190" height="190" viewBox="0 0 140 140">
          <circle cx="70" cy="70" r="54" fill="none" stroke="rgba(255,255,255,0.12)" stroke-width="14"/>
          <circle cx="70" cy="70" r="54" fill="none" stroke="{color}" stroke-width="14"
                  stroke-linecap="round" stroke-dasharray="{dash} 339.3" transform="rotate(-90 70 70)"/>
          <text x="70" y="78" text-anchor="middle" font-size="26" font-weight="700" fill="{color}">{pct}%</text>
        </svg>"""

        st.write("")
        left, right = st.columns([1, 2])
        with left:
            st.markdown(
                f'<div class="panel" style="text-align:center"><small>CHURN PROBABILITY</small><br>'
                f'{gauge}<br><span class="badge" style="background:{color}">{level}</span></div>',
                unsafe_allow_html=True)

        with right:
            factors = []
            if contract == "Month-to-month": factors.append("Month-to-month contract")
            if tenure < 12: factors.append("Short tenure (under 12 months)")
            if internet == "Fiber optic": factors.append("Fiber optic plan")
            if payment == "Electronic check": factors.append("Pays by electronic check")
            if tech == "No": factors.append("No tech support")
            if security == "No": factors.append("No online security")
            if monthly > 80: factors.append("High monthly bill")

            tags = ("".join(f'<span class="tag">{x}</span>' for x in factors)
                    if factors else "No common risk factors found.")

            if prob >= 0.6:
                actions = ["Call the customer within 48 hours",
                           "Offer a discounted 1-year contract",
                           "Add free tech support or security for 3 months"]
            elif prob >= 0.3:
                actions = ["Send a satisfaction survey",
                           "Highlight services they are not using yet",
                           "Review this customer again next month"]
            else:
                actions = ["Keep the current service level",
                           "Consider a loyalty reward or referral offer"]
            action_html = "".join(f"<li>{x}</li>" for x in actions)

            st.markdown(
                f'<div class="panel"><h4 style="margin-top:0">Risk factors present</h4>{tags}'
                f'<h4>Suggested actions</h4><ul>{action_html}</ul>'
                f'<small style="opacity:.6">Risk factors are common patterns in the training data, '
                f'not the exact reasoning of the model.</small></div>',
                unsafe_allow_html=True)
    else:
        st.info("Fill in the customer details above and click **Predict churn risk**.")

# ================= INSIGHTS =================
with tab2:
    if data is None:
        st.warning("Dataset not found in the data/ folder, so charts are unavailable.")
    else:
        dd = data.copy()
        dd["ChurnFlag"] = (dd["Churn"] == "Yes") * 100

        st.markdown("#### What drives churn in this dataset")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Churn rate (%) by contract type**")
            st.bar_chart(dd.groupby("Contract")["ChurnFlag"].mean())
        with c2:
            st.markdown("**Churn rate (%) by internet service**")
            st.bar_chart(dd.groupby("InternetService")["ChurnFlag"].mean())

        c3, c4 = st.columns(2)
        with c3:
            st.markdown("**Churn rate (%) by tenure (months)**")
            dd["TenureGroup"] = pd.cut(dd["tenure"], [-1, 12, 24, 48, 72],
                                       labels=["0-12", "13-24", "25-48", "49-72"])
            st.bar_chart(dd.groupby("TenureGroup", observed=True)["ChurnFlag"].mean())
        with c4:
            st.markdown("**Churn rate (%) by payment method**")
            st.bar_chart(dd.groupby("PaymentMethod")["ChurnFlag"].mean())

        st.markdown("**Top 10 features the model relies on**")
        try:
            imp = pd.Series(model.feature_importances_, index=columns)
            st.bar_chart(imp.sort_values(ascending=False).head(10))
        except Exception:
            st.caption("Feature importance is not available for this model.")

# ================= ABOUT =================
with tab3:
    l, r = st.columns(2)
    with l:
        st.markdown("""
<div class="panel">
<h4 style="margin-top:0">The problem</h4>
Winning a new customer costs far more than keeping an existing one, but a company
cannot contact every customer. This tool ranks customers by their risk of leaving,
so retention offers go to the right people.
<h4>How it works</h4>
1. The model learned from 7,000+ past telecom customers.<br>
2. You enter a customer's profile, services and billing.<br>
3. It returns a churn probability, risk factors and suggested actions.
</div>""", unsafe_allow_html=True)
    with r:
        st.markdown("""
<div class="panel">
<h4 style="margin-top:0">Tech stack</h4>
Python, pandas, scikit-learn, XGBoost, Streamlit
<h4>Dataset</h4>
Telco Customer Churn (7,043 customers, 21 columns)
<h4>Note</h4>
This is a portfolio project built on a public dataset. Predictions are estimates
and should support, not replace, human judgment.
</div>""", unsafe_allow_html=True)

# ================= RECORDS =================
with tab4:
    st.markdown("#### Prediction records")
    hist = st.session_state.get("history", [])
    if not hist:
        st.info("No predictions yet. Run one in the Predict tab and it will appear here.")
    else:
        rec = pd.DataFrame(hist)
        m1, m2, m3 = st.columns(3)
        m1.metric("Predictions made", len(rec))
        m2.metric("High-risk customers", int((rec["Risk"] == "High").sum()))
        m3.metric("Average churn risk", f"{rec['Churn %'].mean():.0f}%")
        st.dataframe(rec.iloc[::-1], use_container_width=True, hide_index=True)
        st.download_button("Download records (CSV)", rec.to_csv(index=False),
                           "churn_records.csv", "text/csv")
        if st.button("Clear records"):
            st.session_state.history = []
            st.rerun()