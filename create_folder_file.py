
from datetime import datetime
from database import insert_violation

violation_id = insert_violation(
    camera_id=1,
    vehicle_type="motorcycle",
    tracker_vehicle_id=3,
    violation_time=datetime.now(),
    confidence=0.95,
    evidence_path="evidence/frames/test_frame.jpg",
    vehicle_image_path="evidence/vehicles/test_vehicle.jpg",
    frame_id=100
)

if violation_id:
    print("Test insert successful!")
else:
    print("Test insert failed!")
