#pragma once

// Tello WiFi link test (CONFIG_DRONE_TELLO_LINK_TEST): joins the Tello's WiFi
// and logs reply time / lost replies / signal / battery once a second, forever.
// With CONFIG_DRONE_TELLO_LINK_TEST_FLY it also does one takeoff, 5 s hover,
// land. Needs no camera.
void RunTelloLinkTest();
