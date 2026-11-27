
import mysql.connector
from mysql.connector import Error
from db_config import DB_CONFIG


def get_connection():
    try:
        return mysql.connector.connect(**DB_CONFIG)
    except Error as e:
        print(f"[DB ERROR] Connection failed: {e}")
        return None


def insert_violation(
    camera_id,
    vehicle_type,
    tracker_vehicle_id,
    violation_time,
    confidence,
    evidence_path=None,
    vehicle_image_path=None,
    frame_id=None
):
    connection = get_connection()

    if connection is None:
        return None

    cursor = None

    try:
        cursor = connection.cursor()

        sql = """
            INSERT INTO violation_event (
                camera_id,
                vehicle_type,
                tracker_vehicle_id,
                violation_type,
                light_state,
                violation_time,
                confidence,
                evidence_path,
                vehicle_image_path,
                frame_id
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """

        values = (
            camera_id,
            vehicle_type,
            tracker_vehicle_id,
            "RED_LIGHT",
            "RED",
            violation_time,
            confidence,
            evidence_path,
            vehicle_image_path,
            frame_id
        )

        cursor.execute(sql, values)
        connection.commit()

        violation_id = cursor.lastrowid

        print(f"[DB] Violation saved! ID = {violation_id}")

        return violation_id

    except Error as e:
        connection.rollback()
        print(f"[DB ERROR] Insert violation failed: {e}")
        return None

    finally:
        if cursor:
            cursor.close()
        connection.close()


def insert_plate_recognition(
    violation_id,
    predicted_plate,
    ocr_confidence,
    plate_image_path=None
):
    connection = get_connection()

    if connection is None:
        return False

    cursor = None

    try:
        cursor = connection.cursor()

        sql = """
            INSERT INTO plate_recognition (
                violation_id,
                predicted_plate,
                ocr_confidence,
                plate_image_path
            )
            VALUES (%s, %s, %s, %s)
        """

        values = (
            violation_id,
            predicted_plate,
            ocr_confidence,
            plate_image_path
        )

        cursor.execute(sql, values)
        connection.commit()

        print("[DB] Plate recognition saved!")
        return True

    except Error as e:
        connection.rollback()
        print(f"[DB ERROR] Insert plate failed: {e}")
        return False

    finally:
        if cursor:
            cursor.close()
        connection.close()
