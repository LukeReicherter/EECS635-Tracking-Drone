idf_component_register(
    SRCS "main.cc" "debug_stream.cc" "flight_link.cc" "rc_output.cc"
    INCLUDE_DIRS "."
    REQUIRES tracking
    PRIV_REQUIRES esp_driver_uart esp_driver_usb_serial_jtag esp_timer)
