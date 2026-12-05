// DJI/Ryze Tello over WiFi (Tello SDK: text commands over UDP to
// 192.168.10.1:8889). Used to TEST the vision + control pipeline on a drone
// that already flies itself, before the custom ESP-Drone build is ready.
#pragma once

#include "controller.h"

namespace tello {

// Joins the Tello's WiFi (first network named TELLO-xxxx, or
// CONFIG_DRONE_TELLO_SSID), enters SDK mode with "command" and starts the rc
// sender task. Blocks until connected. In dry-run mode takeoff/land/rc are
// logged instead of sent; the connection and battery query are real.
bool Start(bool dry_run);

int Battery();   // percent, or -1 if no answer
bool Takeoff();  // blocks until the Tello reports it's done (~5 s)
bool Land();     // blocks until landed

// Latest vision command. rc is only sent while active (in the air). If
// commands stop arriving the sender hovers, then lands after 2 s.
void Publish(const Command& c, bool active);

// True once the link itself landed the drone because vision commands stopped.
bool FailsafeLanded();

}  // namespace tello
