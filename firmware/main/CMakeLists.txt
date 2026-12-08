idf_component_register(
    SRCS "main.cc" "debug_stream.cc" "flight_link.cc" "rc_output.cc" "tello_link.cc" "link_test.cc" "status_led.cc"
    INCLUDE_DIRS "."
    REQUIRES tracking
    PRIV_REQUIRES esp_driver_gpio esp_driver_uart esp_driver_usb_serial_jtag esp_timer
                  esp_wifi esp_netif esp_event nvs_flash lwip)
