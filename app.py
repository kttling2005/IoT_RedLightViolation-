
import streamlit as st
import mysql.connector
from pathlib import Path
from datetime import datetime
from db_config import DB_CONFIG

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="Traffic Violation Management",
    page_icon="🚦",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent


# =====================================
# DATABASE
# =====================================

def get_connection():
    return mysql.connector.connect(**DB_CONFIG)


def get_violations():
    conn = get_connection()
    cursor = conn.cursor(dictionary=True)

    try:
        query = """
            SELECT
                v.violation_id,
                v.vehicle_type,
                v.violation_time,
                v.light_state,
                v.evidence_path,
                v.vehicle_image_path,

                p.recognition_id,
                p.predicted_plate,
                p.ocr_confidence,
                p.plate_image_path,
                p.is_verified,

                g.ground_truth_plate

            FROM violation_event v

            LEFT JOIN plate_recognition p
                ON v.violation_id = p.violation_id

            LEFT JOIN plate_ground_truth g
                ON v.violation_id = g.violation_id

            ORDER BY v.violation_time DESC
        """

        cursor.execute(query)
        return cursor.fetchall()

    finally:
        cursor.close()
        conn.close()


def confirm_plate(violation_id, recognition_id, plate_number):
    conn = get_connection()
    cursor = conn.cursor()

    try:
        # Insert or update verified plate
        query = """
            INSERT INTO plate_ground_truth (
                violation_id,
                ground_truth_plate,
                verified_at
            )
            VALUES (%s, %s, %s)
            ON DUPLICATE KEY UPDATE
                ground_truth_plate = VALUES(ground_truth_plate),
                verified_at = VALUES(verified_at)
        """

        cursor.execute(
            query,
            (
                violation_id,
                plate_number,
                datetime.now()
            )
        )

        # Update OCR verification status
        if recognition_id is not None:
            cursor.execute(
                """
                UPDATE plate_recognition
                SET is_verified = TRUE
                WHERE recognition_id = %s
                """,
                (recognition_id,)
            )

        conn.commit()
        return True

    except Exception:
        conn.rollback()
        raise

    finally:
        cursor.close()
        conn.close()


# =====================================
# IMAGE DISPLAY
# =====================================

def show_evidence(image_path, title):
    st.subheader(title)

    if not image_path:
        st.info("Chưa có ảnh.")
        return

    path = (BASE_DIR / image_path).resolve()

    # Prevent paths outside project directory
    if not path.is_relative_to(BASE_DIR.resolve()):
        st.warning("Đường dẫn ảnh không hợp lệ.")
        return

    if path.exists():
        st.image(str(path), use_container_width=True)
    else:
        st.warning(f"Không tìm thấy ảnh: {image_path}")


# =====================================
# MAIN UI
# =====================================

st.title("🚦 Traffic Violation Management")

st.caption(
    "Hệ thống quản lý và xác nhận vi phạm giao thông"
)

try:
    violations = get_violations()

    total = len(violations)

    pending = sum(
        1 for item in violations
        if not item["is_verified"]
    )

    col1, col2 = st.columns(2)

    col1.metric("Tổng số vi phạm", total)
    col2.metric("Chờ xác nhận", pending)

    st.divider()

    if not violations:
        st.info("Chưa có dữ liệu vi phạm.")

    else:
        for item in violations:

            violation_id = item["violation_id"]

            verified = bool(item["is_verified"])

            status = (
                "Đã xác nhận"
                if verified
                else "Chờ xác nhận"
            )

            with st.expander(
                f"Vi phạm #{violation_id} - "
                f"{item['vehicle_type']} - {status}"
            ):

                col1, col2 = st.columns(2)

                with col1:
                    show_evidence(
                        item["evidence_path"],
                        "Ảnh bằng chứng"
                    )

                with col2:
                    st.subheader("Thông tin phương tiện")

                    st.write(
                        "Loại xe:",
                        item["vehicle_type"]
                    )

                    st.write(
                        "Thời gian:",
                        item["violation_time"]
                    )

                    st.write(
                        "Trạng thái đèn:",
                        item["light_state"]
                    )

                    show_evidence(
                        item["vehicle_image_path"],
                        "Ảnh phương tiện"
                    )

                st.divider()

                col3, col4 = st.columns(2)

                with col3:
                    show_evidence(
                        item["plate_image_path"],
                        "Ảnh biển số"
                    )

                with col4:
                    st.subheader("Kết quả nhận diện OCR")

                    predicted = (
                            item["predicted_plate"] or "UNKNOWN"
                    )

                    st.write(
                        "Biển số OCR:",
                        predicted or "Chưa nhận diện"
                    )

                    confidence = item["ocr_confidence"]

                    if confidence is not None:
                        st.write(
                            "Độ tin cậy:",
                            f"{float(confidence):.2%}"
                        )

                    st.write(
                        "Trạng thái:",
                        status
                    )

                    if verified:
                        st.success(
                            "Biển số đã được xác nhận."
                        )

                        st.write(
                            "Biển số xác nhận:",
                            item["ground_truth_plate"]
                        )

                    else:
                        with st.form(
                            key=f"confirm_{violation_id}"
                        ):

                            plate_number = st.text_input(
                                "Nhập biển số xác nhận",
                                value="" if predicted == "UNKNOWN" else predicted,
                                placeholder="Ví dụ: 29A12345"
                            )

                            submitted = st.form_submit_button(
                                "Xác nhận biển số",
                                type="primary"
                            )

                            if submitted:
                                plate_number = (
                                    plate_number.strip().upper()
                                )

                                if not plate_number:
                                    st.error(
                                        "Vui lòng nhập biển số."
                                    )

                                else:
                                    try:
                                        confirm_plate(
                                            violation_id,
                                            item["recognition_id"],
                                            plate_number
                                        )

                                        st.success(
                                            "Đã lưu biển số xác nhận!"
                                        )

                                        st.rerun()

                                    except Exception as e:
                                        st.error(
                                            f"Lỗi lưu database: {e}"
                                        )

except Exception as e:
    st.error(
        f"Lỗi kết nối hoặc truy vấn database: {e}"
    )
