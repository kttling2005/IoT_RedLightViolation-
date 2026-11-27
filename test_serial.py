import serial
import time

esp32 = serial.Serial(
    "/dev/cu.usbserial-0001",
    115200,
    timeout=1
)

time.sleep(2)

print("Dang cho du lieu tu ESP32...")

try:
    while True:
        raw = esp32.readline()

        if raw:
            print("RAW:", repr(raw))

            message = raw.decode(
                "utf-8",
                errors="ignore"
            ).strip()

            print("Trang thai den:", message)

except KeyboardInterrupt:
    esp32.close()
    print("Da dong ket noi.")