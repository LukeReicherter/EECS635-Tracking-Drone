"""Offline Tello connection check. Join the TELLO-xxxxxx WiFi, then:

    ../.venv/bin/python tello_check.py

Checks, in order: WiFi address, ping, command link (UDP 8889), video (UDP 11111).
Prints what to fix at the first step that fails, and saves everything to
tello_check.log (next to this script) so it can be read after reconnecting
to the internet.
"""
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

TELLO = ("192.168.10.1", 8889)
LOG = Path(__file__).with_name("tello_check.log")
_log = open(LOG, "w")


def out(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    _log.write(line + "\n")
    _log.flush()


def sh(*cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def fail(msg):
    out("FAIL:", msg)
    out(f"\n(saved to {LOG})")
    sys.exit(1)


out("time:", time.strftime("%Y-%m-%d %H:%M:%S"))

# 1. WiFi interface, network name and address (waits for DHCP)
ports = sh("networksetup", "-listallhardwareports")
m = re.search(r"Hardware Port: Wi-Fi\nDevice: (\S+)", ports)
dev = m.group(1) if m else "en0"
out("1. WiFi interface:", dev)
ip = ""
for i in range(20):
    ip = sh("ipconfig", "getifaddr", dev).strip()
    if ip.startswith("192.168.10."):
        break
    if i == 0:
        out("   waiting for an address from the Tello (up to 20 s)...")
    time.sleep(1)
summary = sh("ipconfig", "getsummary", dev)
ssid = re.search(r"^\s+SSID : (.*)$", summary, re.M)
out("   network:", ssid.group(1) if ssid else "(unknown)")
out("   address:", ip or "(none)")
out("   routes to 192.168.10.1:", sh("route", "-n", "get", "192.168.10.1").replace("\n", " | ")[:300])
if not ip.startswith("192.168.10."):
    if ip.startswith("169.254."):
        fail("joined WiFi but got no address from the Tello (169.254 = self-assigned). "
             "Power-cycle the Tello, forget TELLO-xxxxxx in WiFi settings, and rejoin.")
    fail("not on the Tello network. Join TELLO-xxxxxx (blinking yellow light). If the Mac keeps "
         "switching back, turn off Auto-Join for your usual network in System Settings > Wi-Fi.")

# 1b. Ping
p = sh("ping", "-c", "3", "-t", "5", "192.168.10.1")
out("   ping:", (p.strip().splitlines() or ["(no output)"])[-2:])

# 2. Command link
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    s.bind(("", 9000))
except OSError as e:
    fail(f"port 9000 busy ({e}). Close tello_laptop.py or any other Tello script first.")
def drain():
    """Drop stale/unrelated packets so each reply lines up with its command."""
    s.settimeout(0.3)
    try:
        while True:
            junk = s.recv(2048)
            out(f"   (dropped stale packet: {junk[:24].hex()})")
    except OSError:
        pass


def ask(cmd, timeout=5.0):
    drain()
    s.sendto(cmd.encode(), TELLO)
    s.settimeout(timeout)
    try:
        r = s.recv(2048)
        txt = r.decode(errors="replace").strip()
        return txt if txt.isprintable() else f"(binary) {r[:24].hex()}"
    except OSError:
        return "(no reply)"


reply = None
for attempt in range(4):
    try:
        drain()
        s.sendto(b"command", TELLO)
        s.settimeout(3)
        reply = s.recv(64).decode(errors="replace").strip()
        break
    except PermissionError as e:
        fail(f"{e}. macOS is blocking local network access: System Settings > Privacy & Security > "
             "Local Network > turn on the app you run this from, then quit and reopen it.")
    except OSError as e:
        out(f"   attempt {attempt + 1}: {e or 'no reply'}")
        if "route" in str(e).lower():
            fail("macOS Local Network permission: System Settings > Privacy & Security > "
                 "Local Network > turn on the app you run this from, then quit and reopen it.")
out("2. 'command' reply:", reply)
if not reply:
    fail("Tello didn't answer commands. Close the Tello phone app / turn off phone WiFi (only one "
         "controller at a time), then power-cycle the Tello and rejoin its WiFi.")
out("   battery?", ask("battery?"))
wifi = ask("wifi?")      # SDK 1.3+ only
out("   wifi? (needs Tello firmware 01.04+)", wifi)
out("   sdk? (Tello EDU / SDK 2.0 only; 'unknown' is normal on a plain Tello)", ask("sdk?"))

# 3. Video (bind first so the first packets aren't missed)
v = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
try:
    v.bind(("", 11111))
except OSError as e:
    fail(f"video port 11111 busy ({e}). Close tello_laptop.py or any other Tello program first.")
sr = ask("streamon")
out("3. streamon reply:", sr)
if "unknown" in sr.lower() or "unkown" in sr.lower():
    fail("the Tello doesn't know 'streamon': its firmware is too old for video (needs SDK 1.3, "
         "firmware 01.04+). Fix: join TELLO-xxxxxx with your PHONE, open the official Tello app, "
         "and install the firmware update it offers (keep the Tello charged and on during it). "
         "Then rerun this check.")
v.settimeout(3)
n, t0 = 0, time.time()
while time.time() - t0 < 8:
    try:
        n += len(v.recv(4096))
    except OSError as e:
        out("   video recv:", e)
        break
v.close()
ask("streamoff", timeout=2)
out(f"   video: {n / 1024:.0f} KB")
if n == 0:
    fail("streamon accepted but no video arrived. Power-cycle the Tello, rejoin its WiFi, and "
         "rerun. If it persists, run the check from Terminal (not an editor) in case Local Network "
         "permission is blocking incoming UDP.")
out("\nAll good. Run: ../.venv/bin/python tello_laptop.py")
out(f"(saved to {LOG})")
