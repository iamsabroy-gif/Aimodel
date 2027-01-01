"""Uses the installed app the way a person would, in an emulator: python android/check.py app-release.apk screenshots

Install, chat, load a notes file, back up, close and reopen, break something, restore.
"""
import json
import os
import urllib.request
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile


def adb(*args, check=True, binary=False):
    done = subprocess.run(["adb", *args], capture_output=True, timeout=240)
    if check and done.returncode:
        raise RuntimeError(f"adb {args}: {done.stderr.decode()} {done.stdout.decode()}")
    return done.stdout if binary else done.stdout.decode(errors="replace")


def screen():
    """[(text, resource id, class, (x, y))] for everything on the screen now."""
    adb("shell", "rm", "-f", "/sdcard/ui.xml")
    adb("shell", "uiautomator", "dump", "/sdcard/ui.xml", check=False)
    try:
        tree = ET.fromstring(adb("exec-out", "cat", "/sdcard/ui.xml", check=False))
    except ET.ParseError:
        return []
    found = []
    for n in tree.iter("node"):
        x1, y1, x2, y2 = map(int, re.findall(r"-?\d+", n.get("bounds")))
        text = n.get("text") or n.get("content-desc") or ""
        if x2 > x1 and y2 > y1:
            found.append((text, n.get("resource-id", ""), n.get("class", ""), ((x1 + x2) // 2, (y1 + y2) // 2)))
    return found


def wait(pattern, seconds=60, last=False):
    """Where the text matching `pattern` is, once it shows."""
    end = time.time() + seconds
    seen = []
    while time.time() < end:
        seen = screen() or seen
        hits = [s for s in seen if any(re.search(pattern, part) for part in s[:3])]
        if hits:
            return hits[-1 if last else 0]
        # A slow emulator's own box, over whichever app is open. One about Opachi still fails the check.
        if any(s[0] == "System UI isn't responding" for s in seen):
            for s in seen:
                if s[0] == "Wait":
                    adb("shell", "input", "tap", *map(str, s[3]))
        time.sleep(1)
    picture("failed")
    print(adb("logcat", "-d", "-s", "Opachi", "python.stderr", "AndroidRuntime", "chromium", check=False)[-4000:])
    raise SystemExit(f"FAILED: {pattern!r} did not show. On the screen: {[s[0] for s in seen if s[0]]}")


def tap(pattern, seconds=60, last=False):
    x, y = wait(pattern, seconds, last)[3]
    for _ in range(10):  # a window still sliding in, or a list still scrolling, isn't where it will be
        time.sleep(0.7)
        before, (x, y) = (x, y), wait(pattern, seconds, last)[3]
        if (x, y) == before:
            break
    adb("shell", "input", "tap", str(x), str(y))
    time.sleep(1)


def reach(pattern):
    """Tap something further down the page."""
    wide, high = map(int, re.findall(r"\d+", adb("shell", "wm", "size"))[-2:])
    for _ in range(12):
        if any(re.search(pattern, s[0]) and s[3][1] < 0.85 * high for s in screen()):
            return tap(pattern)
        adb("shell", "input", "swipe", str(wide // 2), str(int(0.7 * high)), str(wide // 2), str(int(0.45 * high)), "400")
        time.sleep(1)
    picture("failed")
    raise SystemExit(f"FAILED: could not reach {pattern}")


def reach_text(pattern):
    reach(pattern)  # tapping plain text does nothing


def choose(pattern):
    """Tap a file in the system's file list, again if the list was not ready for the first tap."""
    for _ in range(5):
        x, y = wait(pattern)[3]
        if SDK <= 30:  # its list ignores `input tap`, which is not marked as a finger there
            adb("emu", "event", "mouse", str(x), str(y), "0", "1")
            adb("emu", "event", "mouse", str(x), str(y), "0", "0")
        else:
            adb("shell", "input", "tap", str(x), str(y))
        time.sleep(2)
        if not any(re.search(pattern, s[0]) for s in screen()):
            return
    picture("failed")
    raise SystemExit(f"FAILED: could not choose {pattern}")


def picture(name):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".png"), "wb") as f:
        f.write(adb("exec-out", "screencap", "-p", binary=True))


def say(text, answer, seconds=60):
    tap(BOX)
    adb("shell", "input", "text", text.replace(" ", "%s").replace("?", r"\?"))
    adb("shell", "input", "keyevent", "66")
    wait(answer, seconds)
    print("ok:", text)


def launch():
    adb("shell", "am", "start", "-W", "-n", "app.opachi/.MainActivity")
    began = time.time()
    wait(BOX, 90)
    print(f"ok: opened in about {time.time() - began:.0f} s")


BOX = r"EditText$"  # the message box: the only one on the Chat tab
APK, OUT = sys.argv[1], sys.argv[2]
SDK = int(adb("shell", "getprop", "ro.build.version.sdk"))
adb("install", "-r", APK)
notes = "/sdcard/Download/notes.txt"
with open("notes.txt", "w") as f:
    f.write("The car insurance expires on 14 March 2027.\nMy dentist is Dr Mehta.\n")
adb("push", "notes.txt", notes)
adb("shell", "am", "broadcast", "-a", "android.intent.action.MEDIA_SCANNER_SCAN_FILE", "-d", "file://" + notes)

with open("shared.txt", "w") as f:
    f.write("The library closes at 6:30 pm.\n")
with zipfile.ZipFile("letter.docx", "w") as z:
    z.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
               "<w:body><w:p><w:r><w:t>The gym membership ends on 30 June 2027.</w:t></w:r></w:p></w:body></w:document>")
adb("push", "letter.docx", "/sdcard/Download/letter.docx")
adb("shell", "am", "broadcast", "-a", "android.intent.action.MEDIA_SCANNER_SCAN_FILE", "-d", "file:///sdcard/Download/letter.docx")

launch()
say("My sister Priya lives in Delhi", "Got it: Your sister Priya lives in Delhi")
say("Where does my sister live?", r"^Your sister Priya lives in Delhi")
picture("1-chat")

tap("Train$")
tap("Tap to choose files")
choose(r"^notes\.txt$")
wait("Tap to choose files")
time.sleep(3)
picture("2-train")
tap("Chat$")
say("When does the car insurance expire?", r"14 March 2027")

tap("^Attach a file$")
choose(r"^letter\.docx$")
wait(r"^I've read letter\.docx and learned", 60)
say("When does the gym membership end?", r"30 June 2027")
picture("2b-attached")

tap("Brain$")
picture("3-brain")
reach("^Save a backup$")
tap("(?i)^save$", last=True)
time.sleep(4)
wait("^Save a backup$")
reach_text("^app 1")
print("ok: backup saved")

# Share > Opachi: text while it is open, then a file from the Files app
adb("shell", "am", "start", "-a", "android.intent.action.SEND", "-t", "text/plain", "--es", "android.intent.extra.TEXT",
    "'The plumber is called Ravi.'", "-n", "app.opachi/.MainActivity")
tap("^Learn it$")
wait("^I've read the shared text and learned")
say("Who is the plumber?", r"^The plumber is called Ravi")
if SDK > 30:  # Android 11's file list ignores simulated touches, so it can't be held down there
    adb("push", "shared.txt", "/sdcard/Download/shared.txt")
    adb("shell", "am", "start", "-a", "android.intent.action.VIEW_DOWNLOADS")
    x, y = wait(r"^shared\.txt$")[3]
    adb("shell", "input", "swipe", str(x), str(y), str(x), str(y), "1200")
    tap("^Share$")
    tap("^Opachi$")
    wait("^Learn it$")
    time.sleep(2)
    picture("3a-shared-file")
    tap("^Learn it$")  # one tap must do: the keyboard from the last question once came back over this button
    wait(r"^I've read shared\.txt and learned")
    say("When does the library close?", r"6:30 pm")
picture("3b-shared")

say("Remember that the gate code is 4471", "^Got it: The gate code is 4471")
say("What is the gate code?", r"^The gate code is 4471")
say("Forget the gate code", "^Forgotten: The gate code is 4471")
tap("Teach$")
tap("^Forget: The plumber is called Ravi", 60)
time.sleep(2)
assert not any("The plumber is called Ravi" in s[0] for s in screen()), "the note is still listed"
picture("3c-notes")
print("ok: a note was deleted from the list")

adb("shell", "am", "force-stop", "app.opachi")
launch()
say("My sister Priya lives in Pune", "Pune")
tap("Brain$")
reach("^Restore$")
tap("^OK$")
choose(r"^opachi-backup\.zip$")
time.sleep(4)
wait(BOX, 60)
say("Where does my sister live?", r"^Your sister Priya lives in Delhi")
picture("4-restored")
print("ok: closed, reopened and restored")

# the chat helper: fetch the small model, then have it write something on the phone itself
tap("Brain$")
reach(r"^Get Smaller \(639 MB\)$")
wait("^Ready. It uses 664 MB", 900)
picture("5-helper-ready")
tap("Chat$")
say("Write a two line poem about rain", "^not from your notes, may be wrong", 240)
picture("6-helper")
say("Where does my sister live?", r"^Your sister Priya lives in Delhi")
say("What is my blood group?", "^I don.t know how to reply to that yet")
print("ok: the chat helper wrote on the phone, and my notes still answer first")
# another app on the phone asks Opachi, with the key from the Brain tab
tap("Brain$")
reach("^Let other apps connect")
time.sleep(3)
if any(re.search("(?i)^allow$", s[0]) for s in screen()):  # the notification, on newer phones
    tap("(?i)^allow$")
reach_text("^http://127.0.0.1:8765/v1$")
words = [s[0] for s in screen()]
key = next(w for w in words if re.fullmatch(r"[\w-]{24}", w))
adb("forward", "tcp:8765", "tcp:8765")
ask = urllib.request.Request("http://127.0.0.1:8765/v1/chat/completions", b'{"messages": [{"role": "user", "content": "Where does my sister live?"}]}',
                             {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
adb("shell", "input", "keyevent", "KEYCODE_HOME")  # Opachi is in the background now
time.sleep(5)
with urllib.request.urlopen(ask, timeout=60) as r:
    got = json.load(r)["choices"][0]["message"]["content"]
assert "Delhi" in got, got
print("ok: another app got an answer while Opachi was in the background")
adb("reboot")
time.sleep(20)
adb("wait-for-device")
for _ in range(60):  # nobody opens Opachi after the restart
    time.sleep(5)
    try:
        adb("forward", "tcp:8765", "tcp:8765")
        with urllib.request.urlopen(ask, timeout=60) as r:
            assert "Delhi" in json.load(r)["choices"][0]["message"]["content"]
        break
    except (OSError, RuntimeError, ValueError):
        pass
else:
    print(adb("logcat", "-d", "-s", "Opachi", "python.stderr", "AndroidRuntime", "ActivityManager", check=False)[-4000:])
    raise SystemExit("FAILED: Opachi did not come back after the phone restarted")
print("ok: it came back by itself after the phone restarted")
launch()

# the microphone: fetch the voice model, allow listening once, and turn what it hears into text
tap("Brain$")
reach(r"^Add Voice")
wait("^Ready. It uses 1683 MB", 900)
tap("Chat$")
tap("^Speak$")
tap("(?i)^(while using the app|only this time|allow)$")
wait("^Stop listening$")
time.sleep(4)
picture("7-listening")
tap("^Stop listening$")
wait("^Speak$", 300)
picture("8-heard")
shown = [s[0] for s in screen()]
assert not any("can't use the microphone" in t or "stopped" in t or "Error" in t for t in shown), shown
print("ok: the microphone was heard and turned into text on the phone")
crashes = adb("logcat", "-d", "-b", "crash")
assert "app.opachi" not in crashes, crashes
