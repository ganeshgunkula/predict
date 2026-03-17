import streamlit as st
import requests
from PIL import Image

API_URL = "http://localhost:5000/predict"

st.set_page_config(page_title="Healthcare AI Prediction", layout="centered")

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "prediction" not in st.session_state:
    st.session_state.prediction = None

# Login page
if not st.session_state.logged_in:
    st.markdown("# Doctor Login")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Login")
    if submitted:
        if username.strip() and password.strip():
            st.session_state.logged_in = True
            st.success("Login successful.")
            # continue rendering the page (no rerun required)
        else:
            st.error("Please enter both username and password.")
            st.stop()
    else:
        st.stop()

# Patient registration + clinical form
st.markdown("# Patient Registration + Clinical Data")
with st.form("patient_form"):
    name = st.text_input("Patient Name")
    age = st.number_input("Age", min_value=0, max_value=120, step=1)
    sex = st.radio("Sex", ["Male", "Female"])
    t3 = st.number_input("T3", format="%.2f")
    tsh = st.number_input("TSH", format="%.2f")
    t4u = st.number_input("T4U", format="%.2f")
    tt4 = st.number_input("TT4", format="%.2f")
    fti = st.number_input("FTI", format="%.2f")
    notes = st.text_area("Additional Notes")
    image_file = st.file_uploader("Upload Ultrasound Image", type=["png", "jpg", "jpeg"])

    submit = st.form_submit_button("Predict")

if submit:
    if not name or not image_file:
        st.error("Please provide Patient Name and upload an image.")
    else:
        with st.spinner("Running prediction..."):
            files = {"image": (image_file.name, image_file, image_file.type)}
            data = {
                "name": name,
                "age": str(age),
                "gender": sex,
                "TSH": str(tsh),
                "T3 measured": str(t3),
                "T4U": str(t4u),
                "TT4": str(tt4),
                "FTI": str(fti),
                "notes": notes,
            }
            try:
                resp = requests.post(API_URL, data=data, files=files, timeout=45)
                resp.raise_for_status()
                st.session_state.prediction = resp.json()
                st.success("Prediction successfully returned.")
            except Exception as e:
                st.error(f"Prediction API failed: {e}")
                st.session_state.prediction = None

# Result page
if st.session_state.prediction:
    pred = st.session_state.prediction
    st.markdown("# Prediction Result")
    col1, col2 = st.columns(2)

    image_probability = float(pred.get("img_prob", 0))
    clinical_probability = float(pred.get("clinical_prob", 0))
    final_score = float(pred.get("risk_score", 0))
    confidence = float(pred.get("confidence_pct", 0))

    risk_label = "Low Risk"
    risk_color = "green"
    if final_score >= 0.6:
        risk_label = "High Risk"
        risk_color = "red"
    elif final_score >= 0.3:
        risk_label = "Medium Risk"
        risk_color = "orange"

    with col1:
        st.write(f"**Image Probability:** {image_probability:.3f}")
        st.write(f"**Clinical Probability:** {clinical_probability:.3f}")
        st.markdown(f"**Final Result:** <span style='color:{risk_color};'>{risk_label}</span>", unsafe_allow_html=True)
        st.write(f"**Confidence:** {confidence:.2f}%")
        st.write(f"**Advice:** {pred.get('message','No immediate concern')}")

    with col2:
        st.write("**Uploaded image**")
        if "image_path" in pred and pred.get("image_path"):
            try:
                img = Image.open(pred.get("image_path"))
                st.image(img, use_column_width=True)
            except Exception:
                st.warning("Could not load image from server path; showing uploaded file preview")
                image_file.seek(0)
                st.image(Image.open(image_file), use_column_width=True)
        else:
            image_file.seek(0)
            st.image(Image.open(image_file), use_column_width=True)

    if st.button("Reset"):
        st.session_state.prediction = None
        st.experimental_rerun() if hasattr(st, 'experimental_rerun') else None
