// Sends commands to the flight controller at a fixed rate from its own task,
// independent of the (slower, variable) vision loop.
#pragma once

#include "controller.h"

namespace flight_link {

// Starts the sender task. In dry-run mode nothing is sent to any FC; the
// commands are only logged (use this for all bench testing).
void Start();

// Latest command from the vision loop. If no command arrives for
// CONFIG_DRONE_CMD_TIMEOUT_MS the link sends neutral sticks / hover throttle.
void Publish(const Command& c);

}  // namespace flight_link
