import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
FRUITS_DIR = ROOT / "part_b_images" / "fruits_data"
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
SAMPLE_SPAM = ("Congratulations! Your mobile number has won a £500 shopping voucher. "
               "Text CLAIM to 80086 now to collect it. T&Cs apply.")
SAMPLE_HAM = "Hey, are we still meeting for lunch tomorrow? I can pick you up at 1."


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


def part_b(models):
    m = models["b"]
    meta = m["meta"]
    st.subheader("Classify a fruit image")

    source = st.radio("Image source", ["Pick a dataset image", "Upload my own"], horizontal=True)
    image_file, caption = None, ""
    if source == "Upload my own":
        image_file = st.file_uploader("JPG or PNG", type=["jpg", "jpeg", "png"])
        if image_file is not None:
            caption = image_file.name
    else:
        s1, s2 = st.columns(2)
        cls = s1.selectbox("Fruit folder", meta["classes"])
        files = sorted((FRUITS_DIR / cls).glob("*.jpg"),
                       key=lambda p: (p.name.startswith("r_"), int(p.name.split("_")[-2])))
        names = [p.name for p in files]
        default = "170_100.jpg" if cls == "Banana" and "170_100.jpg" in names else names[0]
        name = s2.selectbox("Image", names, index=names.index(default))
        image_file = FRUITS_DIR / cls / name
        caption = f"{cls} / {name}"

    if image_file is None:
        return

    try:
        img = F.load_image(image_file)
    except Exception:
        st.error("This file could not be read as an image. Try a JPG or PNG file.")
        return

    x_main = F.extract(img, meta["features"]["logreg"]).reshape(1, -1)
    x_km = F.extract(img, meta["features"]["kmeans"]).reshape(1, -1)

    left, right = st.columns([1, 4], gap="large")
    with left:
        st.image(img, caption=caption, width="stretch")
    with right:
        c1, c2, c3 = st.columns(3, gap="medium")
        lr_proba = m["lr"].predict_proba(x_main)[0]
        with c1, st.container(border=True):
            verdict("Logistic Regression", m["lr"].classes_[int(np.argmax(lr_proba))])
            st.dataframe(pd.DataFrame({"class": m["lr"].classes_, "probability": lr_proba}),
                         hide_index=True, width="stretch",
                         column_config={"probability": st.column_config.ProgressColumn(
                             "probability", min_value=0.0, max_value=1.0, format="%.2f")})
        knn_votes = m["knn"].predict_proba(x_main)[0]
        k = meta["knn_params"]["n_neighbors"]
        with c2, st.container(border=True):
            verdict(f"KNN (k = {k})", m["knn"].classes_[int(np.argmax(knn_votes))])
            st.dataframe(pd.DataFrame({"class": m["knn"].classes_, "neighbours": np.round(knn_votes * k).astype(int)}),
                         hide_index=True, width="stretch",
                         column_config={"neighbours": st.column_config.ProgressColumn(
                             "nearest neighbours", min_value=0, max_value=k, format="%d")})
        cluster = int(m["km"].predict(x_km)[0])
        with c3, st.container(border=True):
            verdict("K-Means (unsupervised)", meta["kmeans_params"]["mapping"][str(cluster)])
            st.dataframe(pd.DataFrame({"cluster": list(meta["kmeans_params"]["mapping"]),
                                       "named": list(meta["kmeans_params"]["mapping"].values())}),
                         hide_index=True, width="stretch")


def verdict(label, value):
    st.caption(label)
    st.markdown(f"#### {value}")


def set_message(text):
    st.session_state["sms_text"] = text


def part_c(models):
    m = models["c"]
    meta = m["meta"]
    st.subheader("Is this SMS spam?")

    b1, b2, _ = st.columns([1, 1, 4])
    b1.button("Try a spam example", on_click=set_message, args=(SAMPLE_SPAM,), width="stretch")
    b2.button("Try a normal example", on_click=set_message, args=(SAMPLE_HAM,), width="stretch")
    text = st.text_area("Message", key="sms_text", height=110, placeholder="Type or paste an SMS message")

    if not text.strip():
        return

    cleaned = clean_text(text, **meta["clean_options"])
    labels = meta["labels"]
    lr, svm = m["lr"], m["svm"]
    p_spam = float(lr.predict_proba([cleaned])[0, 1])
    score = float(svm.decision_function([cleaned])[0])

    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(border=True):
        verdict("Logistic Regression", labels[str(int(lr.predict([cleaned])[0]))].capitalize())
        st.progress(p_spam, text=f"Probability of spam: {p_spam:.2f}")
    with c2, st.container(border=True):
        verdict("Linear SVM", labels[str(int(svm.predict([cleaned])[0]))].capitalize())
        st.caption(f"Decision score: {score:+.2f}")

    st.markdown("**What the models see after cleaning**")
    st.code(cleaned or "(nothing left: every word was a stopword, number or symbol)", language=None)

    vec = lr.named_steps["tfidf"]
    weights = vec.transform([cleaned]).toarray()[0] * lr.named_steps["model"].coef_[0]
    used = np.nonzero(weights)[0]
    if len(used):
        words = vec.get_feature_names_out()[used]
        contrib = pd.DataFrame({"word": words, "push": weights[used]}).sort_values("push", ascending=False)
        contrib["direction"] = np.where(contrib["push"] > 0, "towards spam", "towards ham")
        st.markdown("**Words that pushed the Logistic Regression decision**")
        st.dataframe(contrib.head(8), hide_index=True, width="stretch",
                     column_config={"push": st.column_config.NumberColumn("weight × TF-IDF", format="%+.2f")})


def main():
    st.title("Machine Learning Project")
    missing = [p.name for p in (MODELS_DIR / n for n in (
        "part_a_linreg.joblib", "part_a_knn.joblib", "part_b_logreg.joblib", "part_b_knn.joblib",
        "part_b_kmeans.joblib", "part_c_logreg.joblib", "part_c_svm.joblib")) if not p.exists()]
    if missing:
        st.error("Missing model files: " + ", ".join(missing) + ". Run the notebooks or the part_*_model.py scripts first.")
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
