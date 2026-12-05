# Shared vision pipeline: camera -> preprocessing -> CNN -> tracker -> controller.
# Used by firmware/ (Tello/MSP companion) and drone/ (ESP-Drone flight controller).
idf_component_register(
    SRCS "camera.cc" "image_proc.cc" "detector.cc" "tracker.cc" "controller.cc" "mission.cc"
         "model_data.cc"
    INCLUDE_DIRS "."
    REQUIRES espressif__esp32-camera
    PRIV_REQUIRES espressif__esp-tflite-micro esp_timer)
