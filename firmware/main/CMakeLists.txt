idf_component_register(
    SRCS "main.cc" "camera.cc" "detector.cc" "debug_stream.cc" "flight_link.cc"
         "image_proc.cc" "tracker.cc" "controller.cc" "rc_output.cc" "model_data.cc"
    INCLUDE_DIRS "."
    PRIV_REQUIRES esp_driver_uart esp_driver_usb_serial_jtag esp_timer)
