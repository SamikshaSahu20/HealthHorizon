import csv
import io
import os
import re
import requests
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import Column, Date, Float, Integer, String, create_engine, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import Session, sessionmaker

load_dotenv()

HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_API_TOKEN")

DATABASE_URL = "sqlite:///patients.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)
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


def ensure_suggestions_column():
    # Add `suggestions` column to existing table if missing (SQLite)
    try:
        with engine.begin() as conn:
            res = conn.execute(text("PRAGMA table_info(patients);"))
            cols = [r[1] for r in res.fetchall()]
            if "suggestions" not in cols:
                conn.exec_driver_sql("ALTER TABLE patients ADD COLUMN suggestions TEXT;")
    except Exception:
        # best-effort; ignore failures
        pass


ensure_suggestions_column()


def validate_email(email: str) -> bool:
    pattern = r"^[\w\.-]+@[\w\.-]+\.\w+$"
    return re.match(pattern, email) is not None


def validate_dob(dob: date) -> bool:
    return dob <= date.today()


def get_prediction_text(glucose: float, haemoglobin: float, cholesterol: float, dob: date) -> str:
    age = int((date.today() - dob).days / 365.25)
    prompt = (
        f"Patient age {age}, glucose {glucose}, haemoglobin {haemoglobin}, "
        f"cholesterol {cholesterol}. Provide a concise possible health risk remark."
    )

    if HUGGINGFACE_TOKEN:
        try:
            model = "google/flan-t5-small"
            url = f"https://api-inference.huggingface.co/models/{model}"
            headers = {"Authorization": f"Bearer {HUGGINGFACE_TOKEN}"}
            resp = requests.post(url, headers=headers, json={"inputs": prompt}, timeout=30)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list) and len(data) > 0 and "generated_text" in data[0]:
                    return data[0]["generated_text"].strip()
                # Some models return plain text
                if isinstance(data, dict) and "error" in data:
                    return local_rule_based_prediction(glucose, haemoglobin, cholesterol, age)
                # Fallback: join text pieces
                if isinstance(data, list):
                    return " ".join([item.get("generated_text", "") for item in data]).strip()
        except Exception:
            return local_rule_based_prediction(glucose, haemoglobin, cholesterol, age)

    return local_rule_based_prediction(glucose, haemoglobin, cholesterol, age)


def generate_suggestions(glucose: float, haemoglobin: float, cholesterol: float, age: int) -> str:
    actions = []
    all_normal = True
    if glucose >= 140:
        all_normal = False
        if glucose >= 200:
            actions.append("High glucose: see GP; test for diabetes; consider medication")
        else:
            actions.append("Elevated glucose: lifestyle changes, re-test in 3 months")

    if haemoglobin < 12 or haemoglobin > 18:
        all_normal = False
        if haemoglobin < 12:
            actions.append("Low haemoglobin: check iron status, consider supplements and GP review")
        else:
            actions.append("High haemoglobin: check hydration and consider clinical review")

    if cholesterol >= 200:
        all_normal = False
        if cholesterol >= 240:
            actions.append("High cholesterol: assess diet, consider statin therapy after GP assessment")
        else:
            actions.append("Borderline cholesterol: diet, exercise, re-check in 3 months")

    if age >= 65:
        actions.append("Regular age-related checkups recommended")

    if all_normal:
        return "All measures within typical ranges — continue healthy lifestyle and routine checks."

    return "; ".join(actions)


def local_rule_based_prediction(glucose: float, haemoglobin: float, cholesterol: float, age: int) -> str:
    notes = []
    if glucose >= 200:
        notes.append("Very high blood glucose — possible diabetes risk")
    elif glucose >= 140:
        notes.append("Elevated glucose — monitor for prediabetes/diabetes")
    else:
        notes.append("Glucose within typical range")

    if haemoglobin < 12:
        notes.append("Low haemoglobin — possible anemia")
    elif haemoglobin > 18:
        notes.append("High haemoglobin — evaluate for dehydration or other causes")
    else:
        notes.append("Haemoglobin within typical range")

    if cholesterol >= 240:
        notes.append("High cholesterol — cardiovascular risk")
    elif cholesterol >= 200:
        notes.append("Borderline high cholesterol")
    else:
        notes.append("Cholesterol within typical range")

    if age >= 65:
        notes.append("Age-related increased risk — regular checkups recommended")

    return "; ".join(notes)


# CRUD helpers
def create_patient(db: Session, **kwargs) -> Patient:
    patient = Patient(**kwargs)
    db.add(patient)
    db.commit()
    db.refresh(patient)
    return patient


def get_all_patients(db: Session):
    return db.query(Patient).order_by(Patient.id.desc()).all()


def get_patient(db: Session, patient_id: int) -> Optional[Patient]:
    return db.query(Patient).filter(Patient.id == patient_id).first()


def update_patient(db: Session, patient_id: int, **kwargs) -> Optional[Patient]:
    patient = get_patient(db, patient_id)
    if not patient:
        return None
    for k, v in kwargs.items():
        setattr(patient, k, v)
    db.commit()
    db.refresh(patient)
    return patient


def delete_patient(db: Session, patient_id: int) -> bool:
    patient = get_patient(db, patient_id)
    if not patient:
        return False
    db.delete(patient)
    db.commit()
    return True




def load_local_css() -> None:
    css_file = Path(__file__).resolve().parent / "assets" / "styles.css"
    if css_file.exists():
        css = css_file.read_text()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def patients_to_csv(patients: list[Patient]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["ID", "Full Name", "DOB", "Email", "Glucose", "Haemoglobin", "Cholesterol", "Remarks", "Suggestions"])
    for p in patients:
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
    return buffer.getvalue()


def main():
    st.set_page_config(page_title="Health Prediction App", layout="wide")
    load_local_css()
    st.markdown("# Health Prediction — Patient Records")
    st.markdown("#### Manage patient blood test values, AI health risk remarks, and suggestions.")

    db = SessionLocal()

    with st.sidebar:
        st.title("Add / Edit Patient")
        st.caption("Enter patient details and save to update the record.")
        if "edit_id" not in st.session_state:
            st.session_state.edit_id = None
        if st.button("New Patient", use_container_width=True):
            st.session_state.edit_id = None

        edit_id = st.session_state.get("edit_id")
        patient_to_edit = None
        if edit_id:
            patient_to_edit = get_patient(db, edit_id)

        with st.form("patient_form"):
            full_name = st.text_input("Full Name", value=(patient_to_edit.full_name if patient_to_edit else ""), placeholder="e.g. Priya Patel")
            dob = st.date_input(
                "Date of Birth",
                value=(patient_to_edit.dob if patient_to_edit else date.today()),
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
                if not validate_email(email):
                    errors.append("Invalid email format")
                if not validate_dob(dob):
                    errors.append("Date of birth cannot be in the future")
                try:
                    g = float(glucose)
                    h = float(haemoglobin)
                    c = float(cholesterol)
                except Exception:
                    errors.append("Glucose, Haemoglobin and Cholesterol must be numeric")

                if errors:
                    for e in errors:
                        st.error(e)
                else:
                    remarks = get_prediction_text(g, h, c, dob)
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
                        st.success("Patient updated")
                        st.session_state.edit_id = None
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
                        st.success("Patient created")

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
            mime="text/csv",
        )

    if not patients:
        if search_query and all_patients:
            st.warning("No records match that search. Try a different name, email, or ID.")
        else:
            st.info("No patients yet. Use the sidebar form to add the first record.")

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
                    <p><span class='small-label'>Remarks:</span> {p.remarks or 'No remark available'}</p>
                    <p><span class='small-label'>Suggestions:</span> {p.suggestions or 'No suggestions available'}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            edit, delete = st.columns(2)
            if edit.button("Edit", key=f"edit-{p.id}"):
                st.session_state.edit_id = p.id

            if delete.button("Delete", key=f"delete-{p.id}"):
                delete_patient(db, p.id)
                st.success("Patient deleted")


if __name__ == "__main__":
    main()
