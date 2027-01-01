"""Uses the installed app the way a person would, in an emulator: python android/check.py app-release.apk screenshots

Install, chat, load a notes file, back up, close and reopen, break something, restore.
"""
import os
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


def say(text, answer):
    tap(BOX)
    adb("shell", "input", "text", text.replace(" ", "%s").replace("?", r"\?"))
    adb("shell", "input", "keyevent", "66")
    wait(answer)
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
wait("^app 1")
picture("3-brain")
tap("^Save a backup$")
tap("(?i)^save$", last=True)
time.sleep(4)
wait("^Save a backup$")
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
    spot = wait("^Learn it$")[3]
    time.sleep(3)
    picture("3a-before-learn")
    def focus(when):
        out = adb("shell", "dumpsys", "window", check=False)
        print(when, spot, [s for s in screen() if s[0] in ("Learn it", "Not now", "Send")])
        print("\n".join(l.strip() for l in out.splitlines() if re.search("mCurrentFocus|mFocusedApp|mInputMethodTarget|imeLayeringTarget", l)))
        tops = adb("shell", "dumpsys", "activity", "activities", check=False)
        print("\n".join(l.strip() for l in tops.splitlines() if re.search("ResumedActivity|app.opachi/.MainActivity", l))[:1500])
    focus("before the tap")
    for n in range(3):
        adb("shell", "input", "tap", *map(str, wait("^Learn it$", 5)[3]))
        time.sleep(3)
        focus(f"after tap {n + 1}")
        if not any(s[0] == "Learn it" for s in screen()):
            break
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
tap("^Restore$")
tap("^OK$")
choose(r"^opachi-backup\.zip$")
time.sleep(4)
wait(BOX, 60)
say("Where does my sister live?", r"^Your sister Priya lives in Delhi")
picture("4-restored")
print("ok: closed, reopened and restored")
crashes = adb("logcat", "-d", "-b", "crash")
assert "app.opachi" not in crashes, crashes
