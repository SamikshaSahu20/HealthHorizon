import csv
import io
import os
import re
import requests
from datetime import date
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import Column, Date, Float, Integer, String, create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")

engine = create_engine("sqlite:///patients.db", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(engine)
Base = declarative_base()


class Patient(Base):
    __tablename__ = "patients"
    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String, nullable=False)
    dob = Column(Date, nullable=False)
    email = Column(String, nullable=False)
    glucose = Column(Float, nullable=False)
    haemoglobin = Column(Float, nullable=False)
    cholesterol = Column(Float, nullable=False)
    remarks = Column(String, nullable=True)
    suggestions = Column(String, nullable=True)


Base.metadata.create_all(bind=engine)


def add_missing_columns():
    try:
        with engine.begin() as conn:
            res = conn.execute(text("PRAGMA table_info(patients);"))
            cols = [r[1] for r in res.fetchall()]
            if "suggestions" not in cols:
                conn.exec_driver_sql("ALTER TABLE patients ADD COLUMN suggestions TEXT;")
    except Exception as e:
        print(f"Warning: could not check/update columns — {e}")


add_missing_columns()


def validate_email(email):
    return re.match(r"^[\w\.-]+@[\w\.-]+\.\w+$", email) is not None


def validate_dob(dob):
    return dob <= date.today()


def get_health_remarks(glucose, haemoglobin, cholesterol, dob):
    age = int((date.today() - dob).days / 365.25)
    prompt = (
        f"Patient age {age}, glucose {glucose}, haemoglobin {haemoglobin}, "
        f"cholesterol {cholesterol}. Provide a concise possible health risk remark."
    )

    if HUGGINGFACE_TOKEN:
        try:
            url = "https://api-inference.huggingface.co/models/google/flan-t5-small"
            headers = {"Authorization": f"Bearer {HUGGINGFACE_TOKEN}"}
            resp = requests.post(url, headers=headers, json={"inputs": prompt}, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list) and data and "generated_text" in data[0]:
                    return data[0]["generated_text"].strip()
                if isinstance(data, dict) and "error" in data:
                    return basic_health_summary(glucose, haemoglobin, cholesterol, age)
                if isinstance(data, list):
                    return " ".join([item.get("generated_text", "") for item in data]).strip()
        except Exception:
            return basic_health_summary(glucose, haemoglobin, cholesterol, age)

    return basic_health_summary(glucose, haemoglobin, cholesterol, age)


def generate_suggestions(glucose, haemoglobin, cholesterol, age):
    actions = []
    all_normal = True

    if glucose >= 200:
        all_normal = False
        actions.append(
            "Glucose is very high — please see a doctor soon. Avoid sugary food and drinks, "
            "cut down on refined carbs like white bread and rice, and try to get at least 30 minutes "
            "of light exercise daily. A fasting blood sugar test would help confirm if it's diabetes."
        )
    elif glucose >= 140:
        all_normal = False
        actions.append(
            "Glucose is a bit above normal — this could be early prediabetes. Try reducing sugar intake, "
            "eating smaller meals more often, and walking after meals. Retest in about 3 months."
        )

    if haemoglobin < 10:
        all_normal = False
        actions.append(
            "Haemoglobin is quite low — this level of anaemia needs medical attention. See a doctor, "
            "and in the meantime eat more iron-rich foods like spinach, lentils, red meat, and beans. "
            "Vitamin C with meals helps absorb iron better."
        )
    elif haemoglobin < 12:
        all_normal = False
        actions.append(
            "Haemoglobin is slightly low — mild anaemia. Try adding more iron-rich foods to your diet "
            "(leafy greens, eggs, fortified cereals) and get a GP review if tiredness or breathlessness persists."
        )
    elif haemoglobin > 18:
        all_normal = False
        actions.append(
            "Haemoglobin is higher than normal — this can sometimes mean dehydration or a blood disorder. "
            "Drink more water and get a clinical review to rule out anything serious."
        )

    if cholesterol >= 240:
        all_normal = False
        actions.append(
            "Cholesterol is high and poses a cardiovascular risk. Cut back on fried food, processed snacks, "
            "and fatty meats. Add more fibre (oats, fruits, vegetables) and exercise regularly. "
            "Talk to your doctor — medication may be needed depending on other risk factors."
        )
    elif cholesterol >= 200:
        all_normal = False
        actions.append(
            "Cholesterol is borderline high. Switch to healthier fats (olive oil, nuts, avocado), "
            "reduce red meat and dairy, and aim for 30 minutes of cardio most days. Recheck in 3 months."
        )

    if age >= 65:
        actions.append(
            "At this age, it's worth getting a full health checkup at least once a year — blood pressure, "
            "bone density, vision, and kidney function are all worth keeping an eye on."
        )
    elif age >= 45:
        actions.append("Regular health screenings every 1–2 years are a good habit at this age.")

    if all_normal:
        return (
            "All values look healthy — keep it up! Stay active, eat a balanced diet, "
            "drink plenty of water, and get a routine checkup once a year."
        )

    return " | ".join(actions)


def basic_health_summary(glucose, haemoglobin, cholesterol, age):
    notes = []

    if glucose >= 200:
        notes.append("Blood glucose is very high — possible diabetes risk")
    elif glucose >= 140:
        notes.append("Glucose is elevated — keep an eye on it, could be prediabetes")
    else:
        notes.append("Glucose looks normal")

    if haemoglobin < 12:
        notes.append("Haemoglobin is low — could be anaemia")
    elif haemoglobin > 18:
        notes.append("Haemoglobin is high — may be dehydration or something else worth checking")
    else:
        notes.append("Haemoglobin is fine")

    if cholesterol >= 240:
        notes.append("Cholesterol is high — cardiovascular risk, needs attention")
    elif cholesterol >= 200:
        notes.append("Cholesterol is borderline high")
    else:
        notes.append("Cholesterol is within range")

    if age >= 65:
        notes.append("Given the age, regular checkups are especially important")

    return "; ".join(notes)


def patient_exists(db, email):
    return db.query(Patient).filter(Patient.email == email.strip().lower()).first() is not None


def create_patient(db, **kwargs):
    patient = Patient(**kwargs)
    db.add(patient)
    db.commit()
    db.refresh(patient)
    return patient


def get_all_patients(db):
    return db.query(Patient).order_by(Patient.id.desc()).all()


def get_patient(db, patient_id):
    return db.query(Patient).filter(Patient.id == patient_id).first()


def update_patient(db, patient_id, **kwargs):
    patient = get_patient(db, patient_id)
    if not patient:
        return None
    for k, v in kwargs.items():
        setattr(patient, k, v)
    db.commit()
    db.refresh(patient)
    return patient


def delete_patient(db, patient_id):
    patient = get_patient(db, patient_id)
    if not patient:
        return False
    db.delete(patient)
    db.commit()
    return True


def load_local_css():
    css_file = Path(__file__).resolve().parent / "assets" / "styles.css"
    if css_file.exists():
        st.markdown(f"<style>{css_file.read_text()}</style>", unsafe_allow_html=True)


def patients_to_csv(records):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["ID", "Full Name", "DOB", "Email", "Glucose", "Haemoglobin", "Cholesterol", "Remarks", "Suggestions"])
    for p in records:
        writer.writerow([
            p.id,
            p.full_name,
            p.dob,
            p.email,
            p.glucose,
            p.haemoglobin,
            p.cholesterol,
            p.remarks or "",
            p.suggestions or "",
        ])
    return buffer.getvalue().encode("utf-8")


def main():
    st.set_page_config(page_title="Health Horizon", layout="wide")
    load_local_css()
    st.markdown("# Health Horizon — Patient Records")
    st.markdown("#### Track blood test results and get quick health insights for each patient.")

    db = SessionLocal()

    with st.sidebar:
        st.title("Patient Form")
        if "edit_id" not in st.session_state:
            st.session_state.edit_id = None
        if "form_key" not in st.session_state:
            st.session_state.form_key = 0
        if st.button("New Patient", use_container_width=True):
            st.session_state.edit_id = None
            st.session_state.form_key += 1
            st.rerun()

        edit_id = st.session_state.get("edit_id")
        patient_to_edit = None
        if edit_id:
            patient_to_edit = get_patient(db, edit_id)

        with st.form(f"patient_form_{st.session_state.form_key}"):
            full_name = st.text_input("Full Name", value=(patient_to_edit.full_name if patient_to_edit else ""), placeholder="e.g. Samiksha Sahu")
            dob = st.date_input(
                "Date of Birth",
                value=(patient_to_edit.dob if patient_to_edit else None),
                min_value=date(1900, 1, 1),
                max_value=date.today(),
            )
            email = st.text_input("Email Address", value=(patient_to_edit.email if patient_to_edit else ""), placeholder="e.g. name@example.com")
            glucose = st.text_input("Glucose", value=(str(patient_to_edit.glucose) if patient_to_edit else ""), placeholder="mg/dL")
            haemoglobin = st.text_input("Haemoglobin", value=(str(patient_to_edit.haemoglobin) if patient_to_edit else ""), placeholder="g/dL")
            cholesterol = st.text_input("Cholesterol", value=(str(patient_to_edit.cholesterol) if patient_to_edit else ""), placeholder="mg/dL")
            submitted = st.form_submit_button("Save", use_container_width=True)

            if submitted:
                errors = []
                if not full_name.strip():
                    errors.append("Full name is required")
                elif not re.match(r"^[a-zA-Z\s\-\']+$", full_name.strip()):
                    errors.append("Name should only contain letters, spaces, or hyphens")
                if not validate_email(email):
                    errors.append("Invalid email format")
                if dob is None:
                    errors.append("Please select a date of birth")
                elif not validate_dob(dob):
                    errors.append("Date of birth cannot be in the future")
                try:
                    g = float(glucose)
                    h = float(haemoglobin)
                    c = float(cholesterol)
                    if g <= 0:
                        errors.append("Glucose must be a positive value")
                    elif g > 600:
                        errors.append("Glucose value looks unrealistic — please double-check")
                    if h <= 0:
                        errors.append("Haemoglobin must be a positive value")
                    elif h > 30:
                        errors.append("Haemoglobin value looks unrealistic — please double-check")
                    if c <= 0:
                        errors.append("Cholesterol must be a positive value")
                    elif c > 500:
                        errors.append("Cholesterol value looks unrealistic — please double-check")
                except ValueError:
                    errors.append("Glucose, Haemoglobin and Cholesterol must be numeric")

                if errors:
                    for e in errors:
                        st.error(e)
                else:
                    remarks = get_health_remarks(g, h, c, dob)
                    suggestions = generate_suggestions(g, h, c, int((date.today() - dob).days / 365.25))
                    if edit_id:
                        update_patient(
                            db,
                            edit_id,
                            full_name=full_name.strip(),
                            dob=dob,
                            email=email.strip(),
                            glucose=g,
                            haemoglobin=h,
                            cholesterol=c,
                            remarks=remarks,
                            suggestions=suggestions,
                        )
                        st.success("Changes saved!")
                        st.session_state.edit_id = None
                        st.session_state.form_key += 1
                        st.rerun()
                    else:
                        if patient_exists(db, email):
                            st.error("A patient with this email already exists — use Edit to update their record.")
                        else:
                            create_patient(
                                db,
                                full_name=full_name.strip(),
                                dob=dob,
                                email=email.strip(),
                                glucose=g,
                                haemoglobin=h,
                                cholesterol=c,
                                remarks=remarks,
                                suggestions=suggestions,
                            )
                            st.success("Patient added!")
                            st.session_state.form_key += 1
                            st.rerun()

    all_patients = get_all_patients(db)
    search_query = st.text_input("Search patient", placeholder="Search by name, email, or ID")
    patients = all_patients
    if search_query:
        query_lower = search_query.strip().lower()
        patients = [
            p
            for p in all_patients
            if query_lower in p.full_name.lower()
            or query_lower in p.email.lower()
            or query_lower in str(p.id)
        ]

    count = len(patients)
    st.markdown(f"### Patient Records ({count})")

    if count:
        summary_cols = st.columns([1, 1, 1, 1])
        avg_glucose = sum(p.glucose for p in patients) / count
        avg_chol = sum(p.cholesterol for p in patients) / count
        summary_cols[0].metric("Total Patients", count)
        summary_cols[1].metric("Avg Glucose", f"{avg_glucose:.1f} mg/dL")
        summary_cols[2].metric("Avg Cholesterol", f"{avg_chol:.1f} mg/dL")
        summary_cols[3].download_button(
            label="Download CSV",
            data=patients_to_csv(patients),
            file_name="patients.csv",
            mime="text/csv; charset=utf-8",
        )

    if not patients:
        if search_query and all_patients:
            st.warning("Nothing came up for that search — try a different name, email, or ID.")
        else:
            st.info("No patients added yet. Fill in the form on the left to get started.")

    for p in patients:
        with st.expander(f"{p.full_name} — {p.email}", expanded=False):
            st.markdown(
                f"""
                <div class='patient-card'>
                    <div class='patient-meta'>
                        <span class='patient-pill'><strong>ID:</strong> {p.id}</span>
                        <span class='patient-pill'><strong>DOB:</strong> {p.dob}</span>
                    </div>
                    <p><span class='small-label'>Glucose:</span> {p.glucose}</p>
                    <p><span class='small-label'>Haemoglobin:</span> {p.haemoglobin}</p>
                    <p><span class='small-label'>Cholesterol:</span> {p.cholesterol}</p>
                    <p><span class='small-label'>Remarks:</span> {p.remarks or 'Nothing noted yet'}</p>
                    <p><span class='small-label'>Suggestions:</span> {p.suggestions or 'No suggestions yet'}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            edit, delete = st.columns(2)
            if edit.button("Edit", key=f"edit-{p.id}"):
                st.session_state.edit_id = p.id
                st.rerun()

            if delete.button("Delete", key=f"delete-{p.id}"):
                delete_patient(db, p.id)
                st.success("Patient deleted")
                st.rerun()

    db.close()


if __name__ == "__main__":
    main()
