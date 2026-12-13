import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
sys.path.insert(0, str(ROOT / "part_b_images"))
sys.path.insert(0, str(ROOT / "part_c_text"))
import features as F
from text_clean import clean_text

st.set_page_config(page_title="ML Project – Prediction Demo", layout="wide")

EDU = {0: "None", 1: "Primary (4th grade)", 2: "5th to 9th grade", 3: "Secondary", 4: "Higher education"}
TRAVEL = {1: "Under 15 min", 2: "15 to 30 min", 3: "30 min to 1 hour", 4: "Over 1 hour"}
STUDY = {1: "Under 2 hours", 2: "2 to 5 hours", 3: "5 to 10 hours", 4: "Over 10 hours"}
FAILURES = {0: "None", 1: "1", 2: "2", 3: "3 or more"}
LOW_HIGH = {1: "1 – very low", 2: "2 – low", 3: "3 – medium", 4: "4 – high", 5: "5 – very high"}
BAD_GOOD = {1: "1 – very bad", 2: "2 – bad", 3: "3 – average", 4: "4 – good", 5: "5 – very good"}
JOBS = {"teacher": "Teacher", "health": "Health care", "services": "Civil services",
        "at_home": "At home", "other": "Other"}
REASONS = {"home": "Close to home", "reputation": "School reputation", "course": "Course preference",
           "other": "Other"}


@st.cache_resource
def load_models():
    def meta(name):
        return json.loads((MODELS_DIR / name).read_text(encoding="utf-8"))
    return {
        "a": {"lr": joblib.load(MODELS_DIR / "part_a_linreg.joblib"),
              "knn": joblib.load(MODELS_DIR / "part_a_knn.joblib"),
              "meta": meta("part_a_meta.json")},
        "b": {"lr": joblib.load(MODELS_DIR / "part_b_logreg.joblib"),
              "knn": joblib.load(MODELS_DIR / "part_b_knn.joblib"),
              "km": joblib.load(MODELS_DIR / "part_b_kmeans.joblib"),
              "meta": meta("part_b_meta.json")},
        "c": {"lr": joblib.load(MODELS_DIR / "part_c_logreg.joblib"),
              "svm": joblib.load(MODELS_DIR / "part_c_svm.joblib"),
              "meta": meta("part_c_meta.json")},
    }


def choice(label, options, default, labels=None, key=None):
    fmt = (lambda v: labels.get(v, v)) if labels else str
    return st.selectbox(label, options, index=options.index(default), format_func=fmt, key=key)


def yes_no(label, default="no", key=None):
    return st.radio(label, ["yes", "no"], index=["yes", "no"].index(default), horizontal=True, key=key)


def part_a(models):
    m = models["a"]
    meta = m["meta"]
    num = meta["numeric"]
    st.subheader("Predict a student's final grade (G3, 0–20)")

    with st.form("student_form"):
        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            st.markdown("**Student**")
            subject = choice("Subject", ["math", "portuguese"], "portuguese",
                             {"math": "Mathematics", "portuguese": "Portuguese"})
            school = choice("School", ["GP", "MS"], "GP", {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"})
            sex = choice("Sex", ["F", "M"], "F", {"F": "Female", "M": "Male"})
            age = st.number_input("Age", num["age"]["min"], num["age"]["max"], 17, step=1)
            address = choice("Home address", ["U", "R"], "U", {"U": "Urban", "R": "Rural"})
            reason = choice("Reason for choosing the school", list(REASONS), "course", REASONS)
            traveltime = choice("Travel time to school", list(TRAVEL), 1, TRAVEL)
            st.markdown("**Grades so far**")
            g1 = st.number_input("First period grade (G1)", 0, 20, int(num["G1"]["median"]), step=1)
            g2 = st.number_input("Second period grade (G2)", 0, 20, int(num["G2"]["median"]), step=1)
        with c2:
            st.markdown("**Family**")
            famsize = choice("Family size", ["LE3", "GT3"], "GT3", {"LE3": "3 or fewer", "GT3": "More than 3"})
            pstatus = choice("Parents", ["T", "A"], "T", {"T": "Living together", "A": "Living apart"})
            guardian = choice("Guardian", ["mother", "father", "other"], "mother",
                              {"mother": "Mother", "father": "Father", "other": "Other"})
            medu = choice("Mother's education", list(EDU), 3, EDU)
            fedu = choice("Father's education", list(EDU), 2, EDU)
            mjob = choice("Mother's job", list(JOBS), "other", JOBS)
            fjob = choice("Father's job", list(JOBS), "other", JOBS)
            famrel = choice("Family relationships", list(BAD_GOOD), 4,
                            {**BAD_GOOD, 5: "5 – excellent"})
        with c3:
            st.markdown("**School life**")
            studytime = choice("Weekly study time", list(STUDY), 2, STUDY)
            failures = choice("Past class failures", list(FAILURES), 0, FAILURES)
            absences = st.number_input("Absences", num["absences"]["min"], num["absences"]["max"],
                                       int(num["absences"]["median"]), step=1)
            freetime = choice("Free time after school", list(LOW_HIGH), 3, LOW_HIGH)
            goout = choice("Going out with friends", list(LOW_HIGH), 3, LOW_HIGH)
            dalc = choice("Workday alcohol use", list(LOW_HIGH), 1, LOW_HIGH)
            walc = choice("Weekend alcohol use", list(LOW_HIGH), 2, LOW_HIGH)
            health = choice("Health", list(BAD_GOOD), 4, BAD_GOOD)
        st.markdown("**Support and activities**")
        y1, y2, y3, y4 = st.columns(4, gap="large")
        with y1:
            schoolsup = yes_no("Extra school support", key="schoolsup")
            famsup = yes_no("Family study support", "yes", key="famsup")
        with y2:
            paid = yes_no("Paid extra classes", key="paid")
            activities = yes_no("Extra activities", "yes", key="activities")
        with y3:
            nursery = yes_no("Attended nursery", "yes", key="nursery")
            higher = yes_no("Wants higher education", "yes", key="higher")
        with y4:
            internet = yes_no("Internet at home", "yes", key="internet")
            romantic = yes_no("In a relationship", key="romantic")
        submitted = st.form_submit_button("Predict final grade", type="primary")

    if not submitted:
        return

    row = pd.DataFrame([{
        "school": school, "sex": sex, "age": age, "address": address, "famsize": famsize,
        "Pstatus": pstatus, "Medu": medu, "Fedu": fedu, "Mjob": mjob, "Fjob": fjob, "reason": reason,
        "guardian": guardian, "traveltime": traveltime, "studytime": studytime, "failures": failures,
        "schoolsup": schoolsup, "famsup": famsup, "paid": paid, "activities": activities,
        "nursery": nursery, "higher": higher, "internet": internet, "romantic": romantic,
        "famrel": famrel, "freetime": freetime, "goout": goout, "Dalc": dalc, "Walc": walc,
        "health": health, "absences": absences, "G1": g1, "G2": g2, "subject": subject,
    }])
    r1, r2 = st.columns(2, gap="large")
    for col, key, name in ((r1, "lr", "Linear Regression"), (r2, "knn", "KNN")):
        grade = min(max(float(m[key].predict(row)[0]), 0.0), 20.0)
        with col, st.container(border=True):
            st.metric(name, f"{grade:.1f} / 20")


def verdict(label, value):
    with st.container(border=True):
        st.caption(label)
        st.markdown(f"#### {value}")


def part_b(models):
    m = models["b"]
    st.subheader("Classify a fruit image")
    image_file = st.file_uploader("Fruit image (JPG or PNG)", type=["jpg", "jpeg", "png"])
    if image_file is None:
        return

    try:
        img = F.load_image(image_file)
    except Exception:
        st.error("This file could not be read as an image. Try a JPG or PNG file.")
        return

    x = F.extract(img).reshape(1, -1)
    x_km = F.color_histogram(img).reshape(1, -1)
    cluster = str(int(m["km"].predict(x_km)[0]))
    results = {
        "Logistic Regression": m["lr"].predict(x)[0],
        "KNN": m["knn"].predict(x)[0],
        "K-Means": m["meta"]["kmeans_params"]["mapping"][cluster],
    }
    st.image(img, caption=image_file.name, width=200)
    for col, (name, label) in zip(st.columns(3), results.items()):
        with col:
            verdict(name, label)


def part_c(models):
    m = models["c"]
    st.subheader("Is this SMS spam?")
    text = st.text_area("Message", height=110, placeholder="Type or paste an SMS message")
    if not text.strip():
        return

    cleaned = clean_text(text)
    labels = m["meta"]["labels"]
    for col, key, name in zip(st.columns(2), ("lr", "svm"), ("Logistic Regression", "Linear SVM")):
        with col:
            verdict(name, labels[str(int(m[key].predict([cleaned])[0]))].capitalize())


def main():
    st.title("Machine Learning Project")
    missing = [p.name for p in (MODELS_DIR / n for n in (
        "part_a_linreg.joblib", "part_a_knn.joblib", "part_b_logreg.joblib", "part_b_knn.joblib",
        "part_b_kmeans.joblib", "part_c_logreg.joblib", "part_c_svm.joblib")) if not p.exists()]
    if missing:
        st.error("Missing model files: " + ", ".join(missing) + ". Run the notebooks first.")
        st.stop()
    models = load_models()
    tab_a, tab_b, tab_c = st.tabs(["Part A · Student grade", "Part B · Fruit image", "Part C · SMS spam"])
    with tab_a:
        part_a(models)
    with tab_b:
        part_b(models)
    with tab_c:
        part_c(models)


main()
