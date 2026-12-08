import streamlit as st
import cv2
import numpy as np
import pandas as pd
import sqlite3
import os
import re

from datetime import date, datetime


# ---------------- CONFIGURATION ----------------

st.set_page_config(
    page_title="AI Attendance System",
    page_icon="📸",
    layout="wide"
)

DB_NAME = "attendance.db"
FACE_DIR = "faces"

os.makedirs(FACE_DIR, exist_ok=True)


# ---------------- DATABASE ----------------

def connect_db():

    conn = sqlite3.connect(DB_NAME)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS students (
            student_id TEXT PRIMARY KEY,
            name TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT,
            name TEXT,
            attendance_date TEXT,
            attendance_time TEXT,
            UNIQUE(student_id, attendance_date)
        )
    """)

    conn.commit()

    return conn


connect_db()


# ---------------- FACE DETECTION ----------------

def get_face(photo):

    image = cv2.imdecode(
        np.frombuffer(photo.getvalue(), np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        return None

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(80, 80)
    )

    if len(faces) == 0:
        return None

    # Select largest face
    x, y, w, h = max(
        faces,
        key=lambda f: f[2] * f[3]
    )

    face = gray[y:y+h, x:x+w]

    face = cv2.resize(face, (200, 200))

    return face


# ---------------- REGISTER STUDENT ----------------

def save_face(student_id, face):

    safe_id = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        student_id
    )

    folder = os.path.join(FACE_DIR, safe_id)

    os.makedirs(folder, exist_ok=True)

    count = len(os.listdir(folder))

    filename = os.path.join(
        folder,
        f"face_{count + 1}.jpg"
    )

    cv2.imwrite(filename, face)


# ---------------- TRAIN MODEL ----------------

def train_model():

    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "OpenCV contrib is required. Install opencv-contrib-python."
        )

    recognizer = cv2.face.LBPHFaceRecognizer_create()

    faces = []
    labels = []
    label_names = {}

    conn = connect_db()

    students = conn.execute(
        "SELECT student_id, name FROM students"
    ).fetchall()

    conn.close()

    for label, (student_id, name) in enumerate(students):

        safe_id = re.sub(
            r"[^a-zA-Z0-9_-]",
            "_",
            student_id
        )

        folder = os.path.join(
            FACE_DIR,
            safe_id
        )

        if not os.path.exists(folder):
            continue

        label_names[label] = (student_id, name)

        for file in os.listdir(folder):

            path = os.path.join(folder, file)

            image = cv2.imread(
                path,
                cv2.IMREAD_GRAYSCALE
            )

            if image is not None:

                image = cv2.resize(
                    image,
                    (200, 200)
                )

                faces.append(image)
                labels.append(label)

    if len(faces) == 0:
        return None, {}

    recognizer.train(
        faces,
        np.array(labels, dtype=np.int32)
    )

    return recognizer, label_names


# ---------------- SIDEBAR ----------------

st.sidebar.title("🎓 AI Attendance System")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Register Student",
        "Mark Attendance",
        "Attendance Records"
    ]
)


# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.title("🎓 AI Face Recognition Attendance")

    conn = connect_db()

    total_students = conn.execute(
        "SELECT COUNT(*) FROM students"
    ).fetchone()[0]

    today_attendance = conn.execute(
        "SELECT COUNT(*) FROM attendance WHERE attendance_date=?",
        (str(date.today()),)
    ).fetchone()[0]

    total_attendance = conn.execute(
        "SELECT COUNT(*) FROM attendance"
    ).fetchone()[0]

    conn.close()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Students",
        total_students
    )

    col2.metric(
        "Today's Attendance",
        today_attendance
    )

    col3.metric(
        "Total Attendance",
        total_attendance
    )

    st.info(
        "Register students and mark attendance using face recognition."
    )


# ---------------- REGISTER STUDENT ----------------

elif page == "Register Student":

    st.title("Register Student")

    student_id = st.text_input("Enter Student ID")

    name = st.text_input("Enter Student Name")

    photo = st.camera_input(
        "Capture Student Face"
    )

    if st.button("Register Student"):

        if not student_id or not name:

            st.error("Please enter Student ID and Name.")

        elif photo is None:

            st.error("Please capture student face.")

        else:

            face = get_face(photo)

            if face is None:

                st.error("No face detected. Try again.")

            else:

                conn = connect_db()

                try:

                    conn.execute(
                        "INSERT INTO students VALUES (?, ?)",
                        (student_id, name)
                    )

                    conn.commit()

                    save_face(student_id, face)

                    st.success(
                        f"Student {name} registered successfully!"
                    )

                except sqlite3.IntegrityError:

                    st.warning("Student ID already exists.")

                finally:

                    conn.close()


# ---------------- MARK ATTENDANCE ----------------

elif page == "Mark Attendance":

    st.title("Mark Attendance")

    photo = st.camera_input(
        "Show your face to the camera"
    )

    if photo is not None:

        st.success("Photo captured successfully!")

    if st.button("Recognize Face & Mark Attendance"):

        if photo is None:

            st.error("Please capture your face first.")

        else:

            try:

                recognizer, label_names = train_model()

                if recognizer is None:

                    st.error(
                        "No registered faces found. Register students first."
                    )

                else:

                    face = get_face(photo)

                    if face is None:

                        st.error(
                            "No face detected. Please try again."
                        )

                    else:

                        label, confidence = recognizer.predict(face)

                        if label in label_names and confidence < 75:

                            student_id, name = label_names[label]

                            today = str(date.today())

                            now = datetime.now().strftime(
                                "%I:%M:%S %p"
                            )

                            conn = connect_db()

                            try:

                                conn.execute("""
                                    INSERT INTO attendance
                                    (student_id, name, attendance_date, attendance_time)
                                    VALUES (?, ?, ?, ?)
                                """, (
                                    student_id,
                                    name,
                                    today,
                                    now
                                ))

                                conn.commit()

                                st.success(
                                    f"Attendance Marked Successfully!\n\n"
                                    f"Name: {name}\n\n"
                                    f"Date: {today}\n\n"
                                    f"Time: {now}"
                                )

                            except sqlite3.IntegrityError:

                                st.warning(
                                    f"Attendance already marked today for {name}."
                                )

                            finally:

                                conn.close()

                        else:

                            st.error(
                                "Face not recognized. Please register first."
                            )

            except RuntimeError as e:

                st.error(str(e))


# ---------------- ATTENDANCE RECORDS ----------------

elif page == "Attendance Records":

    st.title("Date-wise Attendance Records")

    selected_date = st.date_input(
        "Select Date",
        value=date.today()
    )

    conn = connect_db()

    rows = conn.execute("""
        SELECT student_id, name, attendance_date, attendance_time
        FROM attendance
        WHERE attendance_date=?
        ORDER BY attendance_time
    """, (str(selected_date),)).fetchall()

    conn.close()

    if rows:

        df = pd.DataFrame(
            rows,
            columns=[
                "Student ID",
                "Name",
                "Date",
                "Time"
            ]
        )

        st.dataframe(
            df,
            use_container_width=True
        )

        csv = df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Attendance CSV",
            data=csv,
            file_name=f"attendance_{selected_date}.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No attendance records found for this date."
        )
