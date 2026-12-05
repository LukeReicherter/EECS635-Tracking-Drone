#!/bin/sh
# Builds and runs the host-side tests for the platform-independent firmware code.
set -e
cd "$(dirname "$0")"
# MSYS2 UCRT g++ on Windows needs its own bin dir on PATH to find cc1plus DLLs.
[ -d /c/msys64/ucrt64/bin ] && PATH=/c/msys64/ucrt64/bin:$PATH
T=../components/tracking
g++ -std=c++17 -O2 -Wall -Wextra -I../main -I$T -o test_host \
  test_host.cc $T/tracker.cc $T/controller.cc $T/image_proc.cc $T/mission.cc ../main/rc_output.cc
./test_host
