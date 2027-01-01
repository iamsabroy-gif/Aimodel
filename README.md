# Opachi: a personal assistant that runs on your own device

Opachi answers from what you tell it and the files you give it, on your phone or computer. It is one system made of
parts: its own code for notes, facts and logic, and small open models that write, listen and read photos.

| Part | What it does | Made by |
|---|---|---|
| Opachi's own code (Python and numpy) | Learns your notes, answers from them, works things out, shows its evidence. Always asked first | this project |
| Granite 4.0 1B, or a Qwen3 model | Writes messages, translates, chats, answers general facts | IBM, Alibaba |
| MiniLM | Finds notes that say it in other words | Sentence Transformers |
| Qwen3-ASR 0.6B | Turns speech into text | Alibaba |
| Qwen3.5 2B | Reads the text in photos | Alibaba |

The models are optional downloads, used as their makers published them; Opachi decides when each is asked and checks
what comes back. See *Opachi's models* below.

![How a message becomes an answer: Opachi's own code first, then notes with a similar meaning, then the writing model and its checks](docs/how-opachi-answers.png)

**What it can't do:** make or edit pictures, describe a photo beyond the text in it, read video, remind you or set
alarms, or copy notes between your devices (use a backup). It works offline once its models are downloaded; looking things
up on Wikipedia is a switch.

Opachi was called Aimodel until December 2026 (the name joins Opus and Sabyasachi). The GitHub address and a few
file names (`aimodel_settings.json`, `.aimodel_version`) keep the old name, and `python -m aimodel` still works.

### Names and versions

A model is named **Opachi-generation-size**, as models usually are (SmolLM2-135M, Llama-3.2-1B):

- **Generation** is the writer's design: **1** is the original GPT-style writer, **2** the Llama-style one
  (`train_writer --arch llama`). A new design is a new generation.
- **Size** is the writer's parameter count, worked out from the writer you load, so it changes as you train
  bigger ones: **0.2M** (`--size tiny`), **1M** (`small`), **3M** (`base`, the default), **6M** or **7M** (`large`), or about **7M** (`xl` with the Llama design).
- Without a writer it is plain **Opachi** (answers worded by templates).

These names are about the writer you can train yourself (*Your own transformer*), not the downloaded models.

So the default Kaggle writer is **Opachi-1-3M**, and a Llama-design one **Opachi-2-3M**. The app's title,
`/writer`, `/stats` and the training output show the name of the one in use.

## Run it

```bash
pip install -r requirements.txt
python3 -m opachi                 # saves what it learns to brain.json (+ brain.neural.npz)
python3 -m opachi --offline       # never look things up on the web
python3 -m opachi --brain me.json # use a different brain file
```

## Run it on a Mac (Apple silicon)

Chatting, studying, evaluating and using a trained writer need only Python 3.9+ and numpy. Open
**Terminal** (Cmd+Space, type "Terminal"):

1. **Check Python:** `python3 --version` should say 3.9 or higher. If macOS offers to install the
   "command line developer tools", accept (it also gives you `git`). Otherwise install Python from
   python.org or with `brew install python`.
2. **Get the code**, either with git:
   ```bash
   cd ~ && git clone -b main https://github.com/iamsabroy-gif/Aimodel.git && cd Aimodel
   ```
   or without git: download <https://github.com/iamsabroy-gif/Aimodel/archive/refs/heads/main.zip>,
   unzip it, and `cd ~/Downloads/Aimodel-main`.
3. **Set it up** (once). The prompt then starts with `(.venv)`:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
   ```
4. **Start it:** `python -m opachi`. You should see `Loaded brain from brain.json ...` and a `you>` prompt.
   Try `hello`, `My name is <you>`, `/teach <question> => <answer>`, `/read <a text file>` (drag the
   file into Terminal to paste its path), `/why`, `/quiz`, `/help`. Type `/quit` to leave.
5. **Next time:** `cd ~/Aimodel && source .venv/bin/activate && python -m opachi`. It saves as it goes
   (`brain.json` and `brain.neural.npz` in that folder); copy those files to back it up.
   Opachi can read older compressed neural files. When the network changes, it saves the arrays
   uncompressed to reduce chat latency. Allow extra disk space for these files.
6. **Use the writer you trained on Kaggle:** download `writer.npz` from your private Kaggle dataset
   "Aimodel starter writer", put it in the `Aimodel` folder and restart. It says
   `Using your trained writer`. `/writer off` switches it off.
7. **Check how it is doing:** `/evaluate quick` (a second) or `/evaluate` (about 20 seconds).
8. **Update later:** `cd ~/Aimodel && git pull` (ZIP users: download again). Your brain files are not touched.

Trouble? `command not found: git` means run `xcode-select --install` or use the ZIP. `No module named numpy`
means run `source .venv/bin/activate` first. `python: command not found` means use `python3` (or activate
the environment). To start fresh, delete `brain.json`, `brain.neural.npz`, `brain.writer.npz`,
`brain.eval.json`. Web lookups need internet (`--offline` turns them off).

**What it costs** (measured on a Linux server; a 16 GB Mac has plenty of room): the whole chat with the
3-million-parameter writer loaded uses about 64 MB of memory. A typical answer takes about 7 ms with
1,000 sentences read, about 50 ms with 5,000 and about 200 ms with 20,000 (`tests/test_speed.py` fails if
5,000 sentences ever take more than 300 ms again). The first answer after you teach it something is slower
(about 0.6 seconds at 5,000 sentences), because its search indexes are rebuilt. A full `/evaluate` takes
about 20 seconds.

**Training the writer on the Mac** needs PyTorch (`pip install torch`) and is the one heavy job:

```bash
python -m opachi.train_writer --data writer_data --size small --device mps
```

- `--device mps` uses the Apple GPU. Without it, training uses the CPU, which is far slower: on a 4-core
  cloud server the full-size (`base`) writer took about 9 seconds per step, so about 15 hours for the
  default 6,000 steps (a Kaggle GPU does it in 5 minutes). Apple silicon is much faster than that server,
  but I could not measure it. Time a short run first (`--steps 50`) and multiply.
- `--size small` (about 1 million parameters) is a gentler choice for a laptop; `base` (3 million)
  peaked at about 4.4 GB of memory at batch size 32, which also fits in 16 GB.
- `--device mps` has not been tested by me (I have no Mac). If it complains, use `--device cpu` or train on
  Kaggle and copy `writer.npz` back.

## Run it on Android

**The Opachi app (easiest).** One file to install, nothing else needed: the model runs inside the app, on the phone
(Android 7 or newer, 64-bit). Open the `.apk` file on the phone and allow the install when Android asks.

- Your notes stay on the phone. Web lookups start **off**; switch them on in **Brain** if you want them.
- **Brain > Save a backup** writes everything it knows to one file you choose, and **Restore** brings it back. Removing
  the app deletes its notes, so save a backup first. The file is not encrypted.
- **Brain > Opachi's models** adds writing, voice and photos, each with one tap. All of them need about 4 GB of storage.
- **Brain > Use Opachi in other apps** lets apps on the phone ask it (see *Opachi's models*). Off at first.
- **Share > Opachi** in another app (WhatsApp, Gmail, Files) sends it text, a link, a photo, or a PDF, Word, text or CSV file.
  It shows what arrived and learns it only when you tap **Learn it**.
- To update, install a newer app file over the old one; your notes stay. The app does not update itself from GitHub.

To build it yourself (Android SDK, JDK 17+, Gradle 8.13+ and Python 3.13):
`cd android && gradle assembleRelease -Pabi=arm64-v8a`. Set `OPACHI_KEYSTORE` and `OPACHI_KEY_PASSWORD` to sign it with
your own key (alias `opachi`). Android only installs an update signed with the same key as the app it replaces, so keep
that key safe and never commit it. Raise `versionCode` in `android/app/build.gradle` for each new version.

**Pydroid 3:** install *Pydroid 3* from the Play Store, then
Menu → Pip → install `numpy`. Download this repo as a ZIP (Code → Download
ZIP), unzip it, open `run.py` in Pydroid and press ▶.

**Termux:** install Termux from F-Droid (not the Play Store), then:

```bash
pkg update && pkg install python python-numpy git
git clone -b main https://github.com/iamsabroy-gif/Aimodel.git
cd Aimodel && python run.py
```

Run `termux-setup-storage` once to read your files, e.g.
`/read /sdcard/Download/notes.txt`. Use `pkg install python-numpy`, not
`pip install numpy` (pip tries to build numpy on the phone).

## Opachi's models (optional downloads)

**Opachi** is the whole system: its own code for notes, facts and logic, and a few small models it calls on for the rest.
Its own part works without any download. Add the others in **Brain > Opachi's models**; each downloads once and then runs
on the device, so your messages, voice, photos and notes are not sent anywhere.

| For | Choice in the app | Model | Download | Device memory |
|---|---|---|---|---|
| Writing and talking (pick one) | **Recommended** | Granite 4.0 1B | 1.0 GB | 4 GB |
| | Warmer writing | Qwen3 1.7B | 1.1 GB | 6 GB |
| | Smaller | Qwen3 0.6B | 639 MB | 3 GB |
| | Smartest, slow (best of these at Hindi and Bengali) | Qwen3 4B | 2.5 GB | 8 GB |
| | Best, for computers | Qwen3 8B | 5.0 GB | 16 GB |
| Finding notes by meaning | comes with any of them | MiniLM L6 | 25 MB | |
| Voice | Add Voice | Qwen3-ASR 0.6B | 1.0 GB | 4 GB |
| Photos | Add Photos | Qwen3.5 2B | 1.9 GB | 6 GB |

- **Your notes come first.** The writing model is asked only when Opachi has no answer of its own, and never fills gaps
  about something your notes name. What it writes is not learned.
- **Found by meaning:** it may read an answer out of your notes, but only if the words and every number are in one note.
  *Why?* shows that note. It can still miss the point of a question, so check what matters.
- **General facts** are shown only when it gives the same answer three times. That catches many made-up answers, not all.
- **Drafts** are checked against your notes, and names, numbers and dates you never mentioned are listed.
- **Voice:** tap the microphone, speak (up to a minute), tap it again. The text appears in the message box for you to
  check and send. English works best; Hindi is usable; Bengali is not supported.
- **Photos:** choose or share a picture of a bill, receipt or screenshot. Opachi shows the text it read for you to correct,
  and learns it only when you tap **Learn it**. It takes a minute or more on most devices.
- It stays out of medical, legal and safety questions, and of questions about you.
- Only one big model is in memory at a time, and it is let go after five minutes without use. After its first longer
  reply, the app shows how fast each size would be on your device.

On a computer (Mac, Linux, Windows) install [llama.cpp](https://github.com/ggml-org/llama.cpp), which includes
`llama-server` (`brew install llama.cpp` on a Mac), then start the app as below. The Android app has it built in.
Downloads are checked against fixed SHA-256 sums.

**Use Opachi from other apps:** while it runs on your computer, apps that accept a custom OpenAI-style address can use all
of it (notes, logic and models) as one model. Give them `http://127.0.0.1:8765/v1`, the model name `opachi`, and any text
as the key. What you tell it there is remembered as in its own chat.

On the phone, switch on **Brain > Use Opachi in other apps** and copy the address and key it shows. It is off at first, and
a notification stays while it is on. Opachi also comes back after the phone restarts; some phones still close apps to save
battery, so allow Opachi to run in the background in Android's battery settings. In MyHarness: **Settings > Accounts and keys > Model services > Opachi** (version 1.0.92 or later), paste the key, then pick *opachi* as the model.
Only the newest message is read, and a picture comes back as the text in it. Opachi doesn't use the other app's tools.
You can also mark text in most apps and choose **Opachi** in the menu, to learn it, translate it or write a reply.

**Licences:** Granite (IBM), Qwen3, Qwen3.5 and Qwen3-ASR (Alibaba) and MiniLM (Sentence Transformers)
are under Apache 2.0, and llama.cpp is under MIT. All of them allow commercial use if their notices stay with the app.
Check the terms of any dataset you ship, too: Wikipedia text needs credit and the same licence.

## The mobile app

A phone-friendly app (installable to your home screen) where you add datasets, train, and chat. It is a
small web app served by the model itself, so there is nothing extra to install (numpy only).

```bash
./start.sh            # first run sets everything up, then starts the app on this device
./start.sh --phone    # same, but your phone on the same Wi-Fi can connect (prints a link)
```

On Windows use `start.bat` / `start.bat --phone`. Or run it yourself:
`python3 -m opachi.server` (this device only, `http://127.0.0.1:8765`) or
`python3 -m opachi.server --host 0.0.0.0` (other devices on your Wi-Fi too).

- **This device only** means just that: without a token the server refuses requests that come from other websites or
  other addresses. Scripts must send `Content-Type: application/json`.
- **On the phone itself (Android):** run it in Termux (see *Run it on Android*), then open
  `http://127.0.0.1:8765` in Chrome and choose **Add to Home screen**.
- **From a computer to your phone:** use `--host 0.0.0.0`. It prints a link with a private access token,
  such as `http://192.168.1.20:8765/?token=...`. Open it on the phone (same Wi-Fi). Anyone with that link
  can use and teach your model, so keep it to a network you trust. (Add to Home screen needs HTTPS or
  `localhost` to install as an app; over plain Wi-Fi it still works as a normal web page.)
- **Chat** tab: talk to it; tap the paper clip to give it a file and ask about it right away; 👍/👎 teach it what you like (👎 lets you type a better answer); *Why?* shows its reasoning.
- **Train** tab: pick dataset files (`.txt`, `.md`, `.docx`, `.pdf`, `.csv`, `.tsv`, `.json`, `.jsonl`), paste text, or give a web link.
  Files with question/answer columns (`question`/`answer`, `prompt`/`response`, `instruction`/`output`...) become
  taught replies (up to 5,000 rows per file); other text is read as knowledge. Then run *Start training*,
  a *Study session*, a *Quiz*, or the standard scorecard.
- **Teach** tab: teach one reply directly; browse the facts and replies it has learned.
- **Brain** tab: Opachi's models, other apps (on the phone), web lookups on/off, backup, forget, erase everything, the
  scorecard, statistics and the version.
- The line beside an answer shows where it came from: solid yellow for your notes, dashed for what a model wrote.

It saves to `brain.json` (use `--brain` for another file), the same brain the terminal chat uses.
The neural network's training happens on the device running the server, so the 3-million-parameter
transformer writer is still trained on Kaggle (it is used if `writer.npz` is next to the brain).

### Getting new code pushed to GitHub

The app updates itself. Open **Brain → App version** to see which version this copy is and what is on GitHub.
When new code has been pushed, a bar appears at the top of the app ("A new version is available") with an
**Update now** button; it fetches the code, restarts the server and reloads the page, keeping the same access link.
**Update automatically** (on by default) does the same without asking: every 30 minutes the server looks at GitHub and,
when nothing is running, brings in the new code and restarts. Switch it off if you would rather press the button.

- A copy made with `git clone` is **fast-forwarded** only. It never merges, and it refuses to touch a copy that has
  changes of its own (it tells you so). Your brain, writer and anything git does not track are never touched.
- A copy from a downloaded ZIP (or Pydroid) has no git, so the updater downloads the latest ZIP and copies its files
  over this folder; your brain files are not in the ZIP, so they stay.
- What gets updated is the copy the server runs from (your computer, or your phone if you run it in Termux), so the
  phone's browser shows the new version as soon as that server has restarted.
- **Only tested versions are installed.** Before installing, it asks GitHub whether the tests passed for that exact
  version. If they failed, are still running, or it can't tell, it waits and says why. It then installs that
  exact version, even if something newer has just been pushed (set `OPACHI_REQUIRE_TESTS=0`
  for a copy of the code that has no tests on GitHub).
- **A version that won't start is undone.** After copying the new code in, it tries that code out before
  restarting: it answers one question, then really starts the app on a spare port with an empty brain and opens it. If that fails, it puts the previous
  version back, keeps running, and never tries that version again. A downloaded copy keeps the replaced files in
  `.opachi_previous/` until the next update.
- An update that needs a new Python package says so on the next run (`pip install -r requirements.txt`); the updater does
  not install packages.
- The first time, on a copy from before this feature, run `git pull` once and restart; after that it takes care of itself.

## Run it on Kaggle

**Easiest:** import `notebooks/opachi_on_kaggle.ipynb` (Kaggle: **Create → New Notebook →
File → Import Notebook**, paste this repo's GitHub link or upload the file), set it **Private**,
turn **Internet** on, and **Run all**. It gets the code, brings back your saved brain, checks that
everything works (including a toy training run), and has switches to chat (`CHAT = True`) and to
train your transformer writer (`TRAIN = True`, with a GPU). Or do it by hand:

Create a notebook and turn **Internet on** (Session options). Then:

```python
!git clone -b main https://github.com/iamsabroy-gif/Aimodel.git
%cd Aimodel

from opachi.cli import main                # interactive chat; /quit to stop
main(["--brain", "/kaggle/working/brain.json"])
```

Or use it from code (see *Use it from code* below). Upload your `.txt` files
with **+ Add Input** and `m.read("/kaggle/input/<dataset>/notes.txt")`.
Kaggle wipes the session when it ends, so download `brain.json` and
`brain.neural.npz` from `/kaggle/working/`, or save them as a dataset and copy
them back next time.

Your brain files work anywhere: train on Kaggle, keep using them on your phone.

## How it works

When you type something, it:

1. **Checks what you taught it:** replies you taught it, matched by meaning. Then
   **greetings** ("hello", "thanks", "bye"), which need no knowledge.
2. **Remembers facts you state:** "My sister lives in Delhi" becomes a fact.
   Later, "Where does my sister live?" gets "Your sister lives in Delhi."
3. **Reasons over what it knows** (your files, pages it read, facts) and
   writes an answer in its own words.
4. **Looks things up:** for a question it can't answer, it reads Wikipedia
   and tries again (if web lookups are on).
5. **Asks its models, if you added them:** first for an answer in notes that use other words, then for an answer of their
   own, which is marked *not from your notes, may be wrong*. Requests to write or translate go straight to the writing model.
6. **Asks you:** if it still doesn't know, you teach it.

Most of what follows is about Opachi's own code, which works without any download.

### Managing what it remembers
- **Save:** tell it a fact, or "Remember that my flight to Goa is on 12 January". It can't remind you or set alarms.
- **Change:** tell it the new fact. "My sister lives in Pune" replaces "My sister lives in Delhi", along with any answer
  you liked that was built from the old one.
- **Forget:** "Forget my flight to Goa". If several notes match, it lists them and deletes nothing until you say which
  one, or "Forget everything about the car".
- **See it all:** the **Teach** tab lists its notes, files and taught replies, each with a button to delete it.
  **Brain > Erase everything** starts again. Deleting can't be undone, and a backup saved earlier still has the note.

### Everyday requests

Opachi uses what it has read to handle four everyday kinds of request. Tap **Why?** to check its evidence.
For newly studied documents it keeps the original wording for summary quotes, even when it replaces a pronoun
with a name for search. Older brains may only have the rewritten sentence.
For questions like "Does pipe A carry more water than pipe B?", Opachi compares rates only when both
measurements use matching units and time periods. Missing or conflicting measurements leave the question open.

| Ask | What it does |
|---|---|
| "Who was Marie Curie?" then "Where was she born?", "What about Venus?" | **Follow-ups:** "she/he" means the person just talked about, "it/its" the thing; "What about X?" asks the last question again about X. The **Why?** list says what it took them to mean. |
| "Compare Mars and Venus", "What is the difference between A and B?", "A vs B" | **Compares:** what each one is, then the sentences about the same thing side by side (size, length of a day...). "Which is bigger, A or B?" works out the answer from the numbers. |
| "Summarise the article about honeybees", "...the Mars article in two sentences", "Summarise this" | **Summarises** one of your documents: its opening sentence and the ones that share the most with the rest, in their order (three unless you say). |
| "Explain how bees make honey", "Explain the waggle dance to a child", "Tell me about Olympus Mons" | **Explains:** a how/why question, or what it read about the topic, leading with what it is and does rather than its history. "To a child" or "simply" picks fewer, shorter sentences. |

With web lookups on, a comparison or explanation of something it hasn't read looks each thing up on Wikipedia
first; a summary is always of your own documents. Poems, stories and translations need a writing model.

Each test set runs as one conversation. The original holdout `sample_data/everyday2` now serves as a regression
set because its errors informed the comparison, summary and follow-up fixes. Run either set with
`python -m opachi.devset sample_data/everyday2 --misses` or substitute `sample_data/everyday`.

| | before | now |
|---|---|---|
| everyday (built against) | 12 of 23 right, 1 wrong | 23 of 23, 0 wrong |
| everyday2 (regression) | 13 of 22 right, 3 wrong | 22 of 22, 0 wrong |

`sample_data/everyday3` is the current **holdout**: six original articles (Ada Lovelace, Charles Darwin, the Danube,
the Rhine, the barn owl, Mount Etna) and 40 questions written before the fixes that followed it. Look only at its
totals, never at its misses, or it stops measuring anything. It scored 27 of 34 with 4 wrong before those fixes and the same
after, declining all 6 it should both times. (A looser yes/no rule reached 28, but it also said yes to swapped roles.)

Both declined all 5 requests they should (a poem, a translation, things never read).

The fictional towns in `sample_data/dialogue` test topic changes, names at sentence starts and population
questions. Run `python -m opachi.devset sample_data/dialogue --misses`. The first run got 6 of 9 answerable
questions right. After using those misses to improve the model, it gets 9 of 9 and declines all 3 unsupported
questions. This is a regression check. Use different conversations to estimate performance on new material.

### Feedback and conversation memory

A rating on a follow-up applies to the expanded question, such as "Where was Marie Curie born?".
Quizzes and evaluations preserve the active conversation. Teaching the same reply again reinforces it
even if the question's spacing, case or final question mark changes. Sleep also combines such repeated
lessons in older brains. Different answers stay separate and reduce confidence when they compete for the
same question. Confidence is a heuristic score, not a measured probability.

When direct facts both affirm and deny the same classification, Opachi reports the disagreement and
shows both sources. A positive rating cannot turn that warning into a taught answer.

The same goes for numbers: if it read "The tower is 34 metres tall" in one place and "67 metres tall" in another,
it answers "My sources disagree:" and quotes both, instead of picking one. What you tell it yourself is an update,
not a disagreement: "Rex is 6 years old" replaces your earlier "Rex is 5 years old". This is only for things that
have one value, such as a height or an opening year. Repeated events ("erupted in 1669", "erupted in 2001") and
figures for different years are both right, so they are not called a disagreement.

Yes/no questions are answered from a sentence that says so: "Did Marie Curie win a Nobel Prize?" gets
"Probably yes." with the sentence quoted. The sentence must have the same subject doing the same thing to the same
object ("Tom hit Sam" is no answer to "Did Sam hit Tom?"), and it must have happened: "failed to win", "almost won"
and "scientists once thought" are never a yes. When in doubt it says it can't prove a yes or no.

`tests/fixtures/traps.json` holds 116 questions that invite a confident wrong answer: swapped roles, things that
nearly happened, repeated events. They run with the tests.

"He" and "she" are remembered separately, so after "My brother Arjun works in Pune" and a question about
Marie Curie, "Where does he work?" still means Arjun. "What time is it?" and "What day is it?" are read from
the device's clock (and never stored as a taught answer); the "it" there never means the last topic.

A comparison is answered from one sentence that states it ("Jupiter is much bigger than Earth" answers "Is Jupiter
bigger than Earth?" and "Is Earth bigger than Jupiter?") when no chain of comparisons settles it. A negated
or contradicted comparison is left open.

`tests/fixtures/chat_release.json` holds 100 short chats (20 patterns with five sets of names). Score them with
`python -m opachi.chat_release_trial tests/fixtures/chat_release.json`, adding a writer `.npz` to compare it
too. Without a writer it scores 100 of 100, and the test suite keeps it there. The chats are short and tidy, so
this checks the rules, not how well it handles real documents.

Sums, unit conversions and short number stories ("Tom has 5 apples and buys 3 more...") are worked out exactly by
code, not guessed. A story it can't follow for certain is declined. If you taught it an answer to exactly the same
question (`/teach what is 9/11? => ...`), your answer wins over the calculator.

### Greetings and small talk

It already knows how to be polite: hello, good morning/afternoon/evening/night, how are you,
what's up, who are you, what can you do, thanks, sorry, bye and more (25 kinds, plus a few
greetings from other languages). Several replies per kind, so it doesn't repeat itself.

- **Strict matching:** after ignoring filler ("there", "so much", your name), the whole message
  must equal a known greeting, so "What is the name of the capital?" is never mistaken for small talk.
  It also copes with "heyyy", "hii", "thx", "byeee". "Hi, what is Rex?" greets you and answers.
- **It learns your name:** "My name is Sam" (or "call me Sam", "I'm Sam") and it greets you by name.
- **You train it:** `/greet namaste => Namaste {name}!` teaches a phrase or one more reply for a
  phrase, in any language (`{name}` becomes your name). `/greet` lists what it knows;
  `/greet forget <phrase>` removes one. Replies you taught with `/teach` always win.
- **It learns your taste:** `/good` makes the reply it just gave more likely, `/bad` less likely
  (and lets you type the reply you wanted).

### Reasoning and its own explanations

Every sentence it reads is turned into simple **facts** (subject → verb →
object), e.g. "Cats are mammals" → `Cats | are | mammals`. It uses them to:

- **Prove things it was never told** by chaining facts:
  *Is a cat a living thing?* → "Yes. Cats are mammals, and mammals are
  warm-blooded animals, and animals are living things, so a cat is a living thing."
- **Say no** when a fact rules it out: *Is a snake a mammal?* → "No. Snakes are not mammals."
- **Explain why** by finding a stated cause: *Why is the sky blue?* →
  "The reason is that air molecules scatter blue sunlight more than red sunlight."
- **Explain how** as ordered steps: *How do I make tea?* → "Here's how:
  First, … Then, … Finally, …"
- **Connect facts:** *What is my dog called?* → "Your dog is called Rex,
  which is a golden retriever."
- **Talk to you about you:** "I", "my" in your notes become "you", "your".

### Working things out from your notes

It also answers questions that no single note answers, and shows the notes it used:

| You told it | You ask | It says |
|---|---|---|
| My father is Suresh. Suresh's mother is Leela. | Who is my grandmother? | Leela |
| Anna is taller than Ben. Ben is taller than Cara. | Who is the shortest? Put them in order from tallest to shortest. | Cara; Anna, Ben, Cara |
| The rent is 18,000 rupees a month. The gym costs 12,000 rupees a year. | How much are the rent and the gym together? | 19,000 rupees a month |
| If it rains, the match is cancelled. It is raining. | Is the match cancelled? Why? | Yes, with both notes |
| Every dog barks. My dog is called Rex. Rex is a dog. | Does my dog bark? | Yes |
| The keys are in the drawer or in the car. The keys are not in the car. | Where are the keys? | In the drawer |
| The dentist is open Monday to Saturday from 10 am to 7 pm. | Is the dentist open at 8 pm? | No |

Rules can use *all, every, no, only, if, unless, only if, either ... or* and *over 18*. The rules it follows:

- **Yes or no only when the notes prove it.** "If it rains, the match is cancelled" does not make a cancelled match mean rain.
- **"Usually" stays "probably"**: "Cats are lazy" gives "Probably yes". Maybes, opinions and hearsay prove nothing.
- **Notes that contradict each other are shown**, not picked from.
- **Forgetting or changing a note changes everything that followed from it.**
- **Can I, should I, is it safe** (`advice.py`): "Bleach must not be mixed with vinegar" answers "Can I mix vinegar with bleach?" with "No".
  A note with a condition the question leaves out ("babies under one year") gives "It depends" and the note.
- **How long:** "Cooked food keeps for three to four days in the fridge" answers "How long can I keep cooked food in the fridge?"
- **Different kinds of things rule each other out** (`kinds.py`): "Is India a fruit?" gives "No. India is a country, not a fruit."
  Words with two meanings, such as Apple or Mercury, are left open.

It reads plain sentences like those above; a rule worded in an unusual way may not be understood.
Code: `logic.py` (rules), `kin.py` (family), `scales.py` (order, amounts, time), `deduce.py` (puts them together).
Score it with `python -m opachi.deduction_trial tests/fixtures/deduction.json --misses`.

`/why` shows every step: which facts and evidence it used, where each came
from, and what it inferred. `/facts <topic>` lists what it knows.

### Neural networks

- **Word-meaning network** (`neural.py`): a word2vec (skip-gram) neural
  network written in numpy. It trains on everything it reads and learns which
  words are related (`/similar <word>`, `/train`). It **grows automatically**:
  once it knows 8,000 words it rebuilds itself with bigger vectors (48 → 96),
  and again at 30,000 words (→ 160). Its opinion counts more as it reads more
  (full trust after about 50,000 words), so a young network can't cause wrong
  matches.
- **Feedback network** (`ranker.py`): a small neural network that learns from
  your `/good` and `/bad` which kind of evidence makes a good answer, so its
  choices move toward your taste.
- **Pretrained word vectors** (optional, `vectors.py`): load GloVe or fastText
  vectors with `/vectors <file>` to give it knowledge of billions of words from
  day one (e.g. that "job" ≈ "work"). Get `glove.6B.50d.txt` from
  <https://nlp.stanford.edu/projects/glove/>, or on Kaggle add the
  "glove6b50dtxt" dataset and run
  `/vectors /kaggle/input/glove6b50dtxt/glove.6B.50d.txt`.

### Study mode: learning like a child

Reading isn't learning. A child sorts what matters, looks up words, gets
tested, forgets what they never use and sleeps on the rest. `study.py` does the same:

| A child... | The model... |
|---|---|
| Doesn't memorise a whole book | **Sorts by importance.** A long web page is studied only for its important sentences (the opening, definitions, ideas that recur, your interests, the question you asked). The rest go on a **shelf** and are looked up when a question needs them |
| Remembers what is used and confirmed, forgets the rest | **Memory strength.** Every sentence has a strength: it rises when used, confirmed (`/good`) or recalled in an exam and fades if never used. After about two weeks unused web text moves to the shelf. **What you taught or gave it is never forgotten** |
| Reviews at growing intervals | **Spaced repetition.** Each correct recall doubles the wait before that fact is due again; a miss brings it back tomorrow |
| Looks up words in a dictionary | **Dictionary.** Unknown words in your question are looked up and learned (`/define <word>`) |
| Takes exams | **`/quiz`**: it writes questions from its facts, answers them *from memory* (no peeking at the source) and grades itself. `/quiz me` quizzes you |
| Sleeps on it | **`/sleep`** consolidates: fades unused things, merges repeats, settles contradictions (keeps what you said over the web, asks you when it can't tell) and replays what it studied. It also runs by itself after a day away |
| Updates what they know | Tell it "My sister lives in Mumbai" and it replaces "Delhi" (but "I like tea" and "I like coffee" are both kept) |
| Gets curious about what it missed | Questions it couldn't answer and exam misses become **study goals**. `/curious` reads up on them (shelf, dictionary, web) and checks it can now answer. `/study` does a whole school day: curiosity, an exam, then sleep |

`/progress` shows how it's going, including exam scores over time.

### Your own transformer: the writer

Everything above decides **what** is true. The writer decides **how to say it**.
Out of the box, answers are worded with sentence templates. You can train your
own tiny transformer (GPT-style, about 3 million parameters) to word them instead.
It is trained on **your** data on **Kaggle**, and it runs on your phone with numpy
only. Nothing is sent to any AI company.

```
question -> memory, facts, reasoning, study -> evidence -> [ transformer writes ] -> check -> answer
```

- **How it learns** (`train_writer.py`): it practises predicting the next piece of
  text it has read (language), and writing answers from evidence (only the answer is
  scored). Text is split into **BPE tokens** like GPT: common pieces such as
  " mammal" become one token, so it trains faster and copies names more easily.
- **What it learns from** (`/export`): your real questions and its answers, your
  `/good` ratings (weight 2) and `/bad` corrections (weight 3, the strongest
  signal), practice questions written from everything it knows, and replies you taught it.
- **It reads instead of reciting.** During training, names in the examples are
  randomly swapped for made-up words (consistently in question, evidence and
  answer). Memorising never pays, so it learns to copy facts *from the evidence*.
- **It can only write allowed words** (`writer.WordGuard`). While it writes, any piece of text that would
  make a word the check below rejects is skipped, and it takes its next choice instead. So it can't misspell a
  name ("Stest" for "Sest"), a capital in mid-sentence must be a name from the question or evidence, and a word
  can't follow itself. On the starter data (two short CPU runs), this raised the held-out answers that pass the
  full check from 40% to 86% (gpt) and 64% to 94% (llama). With names it had never seen, they rose from 0% to 12%
  and 2% to 32%. It still has to learn to *read* names, so training matters as much as before.
  `write(..., limit_words=False)` turns it off.
- **Every draft is checked before you see it** (`writer.check_draft`). It is rejected, and the
  template answer used instead, unless: every meaningful word is in the question or the evidence;
  nothing is repeated; every statement, read as a fact (subject, verb, object, yes/no), is backed by
  the evidence (so "the grass eats sheep" fails for "the sheep eats grass", and "whales are fish" fails
  for "whales are not fish"); a yes/no answer says the same yes or no as the template; and nothing
  important is left out. `/why` says which writer worded the answer, or why a draft was rejected.
  This is a guard against the failures I found while testing, not a proof of correctness.
- **The model** (`transformer.py`): token embeddings, then layers of masked self-attention and a
  feed-forward network, each with a normalisation and a residual connection, then a softmax over the
  vocabulary. It writes one token at a time and caches past keys and values so each new token is cheap.
  There are two designs, chosen with `train_writer --arch`:

  | | `--arch gpt` (default) | `--arch llama` |
  |---|---|---|
  | Like | GPT-2 (2019) | today's small open models (SmolLM2, Qwen3) |
  | Word positions | a learned table | rotary positions (RoPE) |
  | Normalisation | LayerNorm | RMSNorm |
  | Feed-forward | GELU | gated SwiGLU |
  | Attention | every head has its own keys and values | heads share them (grouped-query), a smaller cache |
  | Biases | yes | none |

  A writer keeps its design when you `--resume` it, and writers trained before this option are `gpt`.
  The design alone doesn't make it a large language model: size and training data matter far more.

**Train it on Kaggle (gradually):**

1. In Opachi: `/export` creates a `writer_data` folder.
2. On Kaggle: **Create → New Dataset**, upload the folder's files, keep it **Private**.
3. Easiest: use `notebooks/opachi_on_kaggle.ipynb` (step 6, `TRAIN = True`, GPU on); it
   exports from your brain itself, so there is no dataset to upload. Or use
   `notebooks/train_writer_on_kaggle.ipynb` with your exported dataset added as an input,
   the **GPU** and **Internet** on, then **Run all**.
4. Download `writer.npz` and in Opachi type `/writer load writer.npz`.
5. Later, after teaching it more: export again and train with
   `--resume writer.npz` so it keeps what it already learned.

**Starter data.** `sample_data/` holds a ready-made training set in exactly the format `/export`
writes (about 790 examples: animals, countries, causes, how-tos, Python, 40 made-up people, and
examples of `/bad` corrections). Rebuild it with `python -m opachi.sample_data --out sample_data`.
A writer trained on it learns the *skill* of wording an answer from evidence; the facts are only
examples. Your own `/export` data teaches it your wording.

**Compare local writers.** Training needs PyTorch. In a fresh output directory, use the same seed,
training budget and data for each size. This CPU pilot uses only answer prediction. The corpus still
contributes vocabulary and unrelated evidence for practice.

```sh
mkdir -p writer_data/phase4
for size in base xl; do
  python -m opachi.train_writer --arch llama --size "$size" --steps 400 --batch 8 --lm-mix 0 --seed 0 --data sample_data --out "writer_data/phase4/$size.npz"
done
python -m opachi.train_writer --arch llama --size base --steps 400 --batch 8 --lm-mix 0 --seed 0 --swap 0.15 --data sample_data --out writer_data/phase4/base-low-swap.npz
OPENBLAS_NUM_THREADS=1 python -m opachi.benchmark_writer --data sample_data --seed 0 writer_data/phase4/base.npz writer_data/phase4/xl.npz writer_data/phase4/base-low-swap.npz
```

Training groups questions by case, whitespace and trailing punctuation before fitting the tokenizer.
Repeated examples with the same answer and evidence keep the highest weight. The benchmark regenerates
the split from the original files and seed. It tests all held-out questions, then only examples changed
by name substitution. A question can be new even when its facts appear in the corpus. Resuming a writer
trained on different splits can invalidate this comparison.

`answer_loss` is mean negative log likelihood per answer token. Compare it only with the same tokenizer and name handling.
`accepted` counts drafts passing the application checks. `exact` ignores punctuation and case.
`median_ms` includes NumPy generation and verification. The app retains its template if the writer
changes numbers, negation count or the key words in a derived conclusion. Check the drafts manually
before choosing a writer. Passing automated checks alone does not establish correctness.

**Pilot results** on the bundled sample data, with 713 training examples and 58 held-out questions.
Each run used 400 steps with a batch size of 8 and one seed. Time is the median per original question
on this CPU with one OpenBLAS thread. Each count is out of 58.

| Writer | Name replacement | Answer loss | Accepted | Exact | Accepted after renaming | Median |
|---|---:|---:|---:|---:|---:|---:|
| Opachi-2-3M | 85% | 1.7659 | 1 | 0 | 1 | 146 ms |
| Opachi-2-7M | 85% | 1.7429 | 4 | 0 | 0 | 389 ms |
| Opachi-2-3M | 15% | 1.3248 | 9 | 4 | 2 | 159 ms |

None of the writers matched a renamed reference exactly. The lower replacement rate was a follow-up
experiment after inspecting the baseline, so validate it on fresh questions before changing defaults.
The checkpoints are experimental. Keep template answers enabled for normal use.

#### Copying unfamiliar names

A writer trained with `--copy-names` uses up to eight temporary labels per question. It assigns
them from the question and evidence before seeing an answer, skipping letters already in use.
For example, “Łódź is in Poland” can become “X is in Y”. The writer restores the source spellings
before verification. A wrong choice of label can still produce a wrong answer. The checkpoint stores
the option, so earlier writers continue to receive ordinary text. Use the updated Opachi code to
load checkpoints trained with labels.

To continue the 400-step low-swap pilot to 6,000 total steps, run these commands from the repository root.
The 640 generated practice questions describe fictional examples. Supplemental questions already present
in the original split are excluded. The resume command restores model weights and starts a new optimizer.

```sh
mkdir -p writer_data/phase5
python -m opachi.copy_practice > writer_data/phase5/practice.jsonl
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m opachi.train_writer --data sample_data \
  --augment writer_data/phase5/practice.jsonl --resume writer_data/phase4/base-low-swap.npz \
  --steps 5600 --batch 2 --lr 0.00035 --lm-mix 0 --swap 0.15 --copy-names \
  --out writer_data/phase5/opachi-2-3m.npz
OPENBLAS_NUM_THREADS=1 python -m opachi.benchmark_writer --data sample_data \
  --augment writer_data/phase5/practice.jsonl --external tests/fixtures/writer_real_world.json \
  --details writer_data/phase4/base-low-swap.npz writer_data/phase5/opachi-2-3m.npz \
  > writer_data/phase5/results.json
```

The external benchmark supplies the evidence and reference for each of 20 real-world questions.
It measures how the writer uses given facts. It does not test whether Opachi can retrieve the facts.
The benchmark rejects external prompts matching original or supplemental training questions.
Use `--details` only when it is appropriate to include actual questions and answers in the output.

**6,000-step experiment.** Both checkpoints below were scored with the updated NumPy decoder
and verification rules. Each cell shows accepted drafts / normalized exact matches out of the stated
number of questions. The 50-question score shown at training time uses a smaller sample and a
different name-substitution pool. The 20-question set was written separately before this run,
but some question patterns resemble training examples.

| Checkpoint | Original (58) | Renamed (58) | External (20) |
|---|---:|---:|---:|
| 400 steps | 9 / 4 | 2 / 0 | 0 / 0 |
| 6,000 steps | 41 / 38 | 24 / 22 | 4 / 3 |

The trial changed training time, data and name handling together. The individual effects are unknown.
Some accepted drafts omitted details, such as “eucalyptus” from “eucalyptus leaves”. Keep the writer
optional. To try it in the CLI, enter `/writer load writer_data/phase5/opachi-2-3m.npz`.
Use `/writer off` to return to templates.

#### Phase 6 writer experiment

The supplemental dataset contains 5,000 fictional practice questions and 5,000 questions
derived from GeoNames. The 500-question evaluation uses supplied evidence and covers 280
held-out city names, 200 periodic-table questions and the 20 Phase 5 real-world questions.
The city questions share a task and data source with some training examples. See the
generated `SOURCE.txt` for attribution.

```sh
python -m pip install geonamescache==3.0.0
python -m opachi.phase6_data
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m opachi.train_writer --data sample_data \
  --augment writer_data/phase6/practice.jsonl --resume writer_data/phase5/opachi-2-3m.npz \
  --steps 1200 --batch 4 --lr 0.00015 --lm-mix 0 --swap 0.1 \
  --out writer_data/phase6/candidate.npz
OPENBLAS_NUM_THREADS=1 python -m opachi.benchmark_writer --data sample_data \
  --augment writer_data/phase6/practice.jsonl --external writer_data/phase6/external.json \
  --details writer_data/phase5/opachi-2-3m.npz writer_data/phase6/candidate.npz
```

For the 9.85M-parameter architecture trial, use `--size 10m --arch llama --copy-names
--vocab 512` in place of `--resume`. The 100-step CPU trial checks training and NumPy export.

**Historical Kaggle results.** The following 3M results predate the grouped question split and
updated draft checks. The training budget and scoring differ from the CPU pilot.

| Test | Passes the full safety check |
|---|---|
| Held-out questions from the training data | 98% |
| The same questions with names it has never seen | 94% |
| New animals, same sentence shapes | 90% (36 of 40; every miss was one garbled name) |
| New sentence shapes and topics | 43% (6 of 14) |
| Unusual names (Kuala Lumpur, Zephyr, cross-stitch) | 63% (5 of 8) |

Everything that failed was caught and replaced by the template answer: garbled names ("basp"),
a hallucinated animal, a wrong "Yes", run-ons and repeats. So the writer helps most on sentence
shapes like the ones it trained on, and falls back to templates elsewhere. Training on your own
`/export` data (your sentence shapes) is what widens that. It starts out imitating the templates;
it moves beyond them through your `/good` ratings and `/bad` corrections, which count two and three
times as much in training. An earlier version looked excellent (94%) but scored 0% on new names; the
fix was training that swaps nearly every name for a made-up or different word, so memorising never helps.

**Use a trained writer:** put `writer.npz` next to your brain (it is picked up automatically), or type
`/writer load writer.npz`.

| Command | What it does |
|---|---|
| `/export [folder]` | save training data for the writer |
| `/writer` | which writer is wording answers, and how often the transformer passes the check |
| `/writer load <file>` | use a writer you trained |
| `/writer on` / `off` | switch it on or off |

## Files it can read

`/read <file>` in the terminal, and the app's **Train** tab, accept:

- **Text** (`.txt`), **CSV / TSV / JSON / JSONL** (question/answer columns become taught replies).
- **Markdown** (`.md`): the symbols are removed and the words kept: headings and code blocks are skipped, links
  keep their text, bullets become sentences, and a table row becomes a fact ("Emperor: Height 1.1 m, Weight 35 kg.").
- **PDF** (`.pdf`): needs one extra package, `pip install pypdf` (pure Python, so it also works in Termux). Lines broken
  at the page margin are joined, hyphenated words are repaired, and headers, footers and page numbers that repeat on
  most pages are dropped. A scanned PDF with no text layer can't be read (share its pages as photos instead); password-protected and
  damaged files give a clear message instead of an error.

## Checking it on real text

The built-in benchmark uses a made-up world, so it flatters the model. `python -m opachi.devset <folder>` scores it on
real Wikipedia introductions and `--misses` lists what it got wrong (add `--vectors builtin` to use word vectors;
the scorer starts from a blank model, so they are off unless you ask). There are seven sets in `sample_data/devset`
to `devset7` (about 50 questions each, written before the model was run; about 10 of each are unanswerable and should
be declined). Answerable questions right, with word vectors:

| set | right | wrongly answered | declined correctly | status |
|---|---|---|---|---|
| devset | 38/42 (90%) | 3 | 10/10 | tuned on, and the ranking was learned from it |
| devset2 | 38/44 (86%) | 3 | 10/10 | tuned on, and learned from |
| devset3 | 34/45 (76%) | 7 | 10/10 | tuned on a little, and learned from |
| devset4 | 37/43 (86%) | 4 | 9/10 | tuned on, and learned from |
| devset5 | 35/45 (78%) | 3 | 9/10 | held out while the ranking was learned; scored again since |
| devset6 | 48/48 (100%) | 0 | 10/10 | its misses were read and fixed (it was a clean 79% before): tuned on |
| devset7 | **38/47 (81%)** | 1 | 8/10 | **clean holdout, scored once, misses unread** (74% / 10 of 10 without vectors) |

Read the last row. Devset7 is the honest one: on its five unseen articles the code before the devset6 fixes
scored 34/47 (72%) with vectors and 30/47 (64%) without; after them 38/47 (81%) and 35/47 (74%), with fewer
wrong answers (3 to 1 with vectors, 4 to 2 without) and one more decline in the vectors run (7 to 8 of 10). So the
devset6 fixes carried over to new text, but modestly: about 4 questions out of 47, not the 79% to 100% that devset6
itself shows. The fixes were general rules (not per-question answers): "he/she" resolved to the person a biography
is about, dates in brackets kept for "when" questions, other forms of a word (die/died, teach/educated), and a word
that only a vector says is rare no longer counts as the question's key word. Earlier in this file's history,
devset6 scored 38/48 before its misses were read; devset7's misses are left unread for now.

## How it ranks sentences

When a question comes in, the model finds up to 60 candidate sentences and scores each on fifteen features: how well
the words and meanings match, how much of the question it covers (and of the part that matters), whether it is the
text's opening or a definition, whether it states a location or a manner when asked "where" or "how", and so on.
The first scoring was set by hand. It is now learned: `python -m opachi.ranking sample_data/devset ...` fits the
weights so that the sentence holding the answer ranks first, and saves them to `opachi/data/rank_weights.json`.
The hand-made score is still what decides how sure the model is, so what it answers and what it declines are
unchanged. Your 👍/👎 still adjusts the ranking on top of this.

Measured on the question sets (weights learned from `devset` to `devset4`; `devset5` was held out):

| | hand-made order | learned order |
|---|---|---|
| devset5: the answer sentence ranks first | 16 of 39 (mean reciprocal rank 0.59) | 25 of 39 (0.74) |
| devset5: the reply's first sentence holds the answer | 24 of 40 | 26 of 40 |
| devset5: answerable questions right / declined | 34 of 45 / 9 of 10 | 35 of 45 / 9 of 10 |
| first sentence holds the answer, summed over all five sets | 133 of 194 | 145 of 194 |

Putting the best-ranked sentence ahead of the facts was tried and made answers worse (148 to 144 right), so facts
still come first. The honest limit: the learned order was fitted on 153 questions, so rare features (like "how")
could be over-weighted, which is why weights are capped.

## Word vectors

Word vectors are lists of numbers, one per word, learned by others from billions of words, so that words with
similar meanings get similar lists. Opachi ships 30,000 common words (GloVe 6B, 50 dimensions, 3 MB, public
domain; see `opachi/data/`). They are **on by default** for the terminal chat and the app, and are not copied into
your brain files. Turn them off with `/vectors off` or the **Brain → Use word vectors** switch (the choice is
remembered); `/vectors builtin` turns them back on. They are used two ways: to compare a question with whole sentences by
meaning, and to widen a question word by up to 3 very close words. Letting them widen question words more freely
let wrong sentences in (answers it should have declined), so that is kept tight. A bigger file works too:
`/vectors glove.6B.100d.txt 50000`, but a measured comparison found no benefit: on the four tuned-on sets, GloVe at
50, 100, 200 and 300 dimensions and 30,000 or 100,000 words all landed within 6 questions of each other out of 174
(139 right with no vectors, 145 to 149 with any of them), centering the vectors changed nothing, and the 3 MB
50-dimension set shipped here was as good as any. More dimensions did not mean better answers.

## Evaluating it from time to time

`/evaluate` (or `python -m opachi.evaluation --brain brain.json`) runs one standard scorecard. It keeps a
history next to your brain (`brain.eval.json`), compares each run with the last one, and marks
anything that got worse. Nothing in it changes your brain: no learning, no web, same questions in the
same order every time, so a difference between two runs is real.

It has two halves, and the difference matters:

**Fixed tests (A-C)** use a small made-up world, so they don't depend on your data and mean the same
thing on every run. They are regression guards: **after updating the code or retraining, none of these
may get worse.** (`/evaluate quick` runs only these, in under a second.)

| | Metric | What it tells you | Target |
|---|---|---|---|
| A | **Answers correct** (25 questions: lookups, lists, chains, negation, causes, steps, personal facts) | Does the reasoning work? | ≥ 90% |
| A | **Says "I don't know" when it should** (10 things it was never told) | Does it avoid guessing? | ≥ 90% |
| A | **Wrong among its answers** | When it answers, how often is it wrong? | ≤ 5% |
| A | **Answers with words not in its sources** | Does it invent things? | 0% |
| A | *Harder questions answered* (synonyms, typos, "which animals...") | **Room to grow**: no target, watch it rise as you improve the model | - |
| B | **Corrupted drafts caught** (7 kinds: wrong yes/no, dropped "not", swapped roles, wrong animal, invented fact, repeat, left out) | Does the writer's safety check work? | ≥ 95% |
| B | **Good drafts wrongly rejected** | Is the check too strict? | ≤ 10% |
| C | **Greetings recognised** (46) | Is it polite? | ≥ 95% |
| C | **Questions mistaken for greetings** (22) | Does it ignore real questions? | 0% |

The **regression index** (0-100) averages A-C into one number to chart over time.

**Your brain (D-F)** measure the model you have built. They change as you teach it, so they show progress,
not regressions.

| | Metric | What it tells you | Target |
|---|---|---|---|
| D | **Its own questions answered right** (every fact, taught reply and chain, graded; up to 200 sampled) | Does it remember what it knows? | ≥ 85% |
| D | Facts, sentences, replies taught, parameters, size on disk | How big it has grown | - |
| E | **Fading share** (things about to be forgotten) | Is knowledge decaying unused? (`/study` or `/quiz` strengthens it) | ≤ 20% |
| E | **Rated answers you approved** (last 200) | Are you happy with it? | ≥ 80% |
| E | Open study goals, corrections you typed, strongly remembered | Where it is weak; how much you are correcting it | - |
| F | **Writer drafts passing the check**, and **with names it has never seen** | Is the transformer writer reliable on your data? | ≥ 90%, ≥ 80% |
| F | Recent answers it worded, why drafts were rejected, time per answer | How much the writer is used and where it fails | - |
| | **Slowest 5% answer time** | Is it still fast on your device? | ≤ 500 ms |

**When to run it**

| When | Run | Look at |
|---|---|---|
| After any code update, or before sharing a change | `/evaluate quick` | The regression index must not drop; nothing newly WORSE |
| After you retrain the writer | `/evaluate` | F (both pass rates) and B; compare with the run before |
| After a teaching or study session | `/evaluate` | D (recall), E (fading, approval) |
| Once a week or month | `/evaluate history` | The trend in index, recall, approval, writer |

**Baseline** (2026-10-01, the starter brain with the Kaggle-trained writer): index 99.5; answers correct
100%; "I don't know" 100%; wrong 3%; invented words 0%; harder questions 50%; corrupted drafts caught
100%; good drafts wrongly rejected 0%; greetings 100% / 0% false; own-question recall 97%; writer passes
90% (82% with new names). Since then it fixes typos ("Whre") and synonyms ("dwell"), lists members ("Which animals are birds?",
"Name all the birds."), answers either/or questions ("Is it a bird or a mammal?"), says "No, not as far as I
know" to "Does the lorpan eat meat?" (naming what it does know, never guessing about things it has never heard
of) and finds what two things share ("What do mammals and birds have in common?"). It also passes on what a kind
is like ("Does a quillet have feathers?" gets "Probably yes", because it is a bird and birds have feathers).
The harder set grew from 6 to 13 questions and it passes 12 (92%). Still missed today: comparisons
("What is the difference between a mimbat and a quillet?").
`train_writer --size large` (about 7M parameters) is available for a bigger writer, but it only rewords
answers; it does not add reasoning.

## Commands

| Command | What it does |
|---|---|
| *(just type)* | chat or ask a question |
| `/teach hi => Hello!` | teach a reply directly |
| `/greet [<phrase> => <reply>]` | list greetings it knows / teach a greeting (`{name}` = your name) |
| `/greet forget <phrase>` | forget a greeting you taught |
| `/good` | trust the last reply more (a good researched answer becomes a memory) |
| `/bad` | trust it less and give a better answer |
| `/read <file or url>` | learn from a text file or web page |
| `/web <question>` | look it up on Wikipedia now |
| `/online on\|off` | allow automatic web lookups |
| `/why` | show the reasoning behind the last answer |
| `/facts [topic]` | list facts it has learned |
| `/vectors <file> [max words]` | load pretrained word vectors (GloVe / fastText) |
| `/quiz [n]` / `/quiz me [n]` | it takes an exam and grades itself / it quizzes you |
| `/sleep` | consolidate: forget unused, merge repeats, settle contradictions, replay |
| `/curious` | study its open questions (shelf, dictionary, web) |
| `/study` | a full session: be curious, take an exam, sleep |
| `/define <word>` | look a word up in the dictionary |
| `/progress` | how studying is going |
| `/evaluate [quick \| history]` | the standard scorecard, compared with your last run |
| `/export [folder]` | save training data for your transformer writer |
| `/writer [load <file> \| on \| off]` | use a writer you trained on Kaggle |
| `/train [epochs]` | extra neural network training on everything it knows |
| `/similar <word>` | words the network thinks are related |
| `/gen [words]` | generate text in your writing style |
| `/forget <text>`, `/stats`, `/help`, `/quit` | |

Everything is saved after every step, so it keeps learning between sessions.

## Example

```
you> /read notes.txt
ai> I read 5 new sentences and trained my network on them.
you> My sister lives in Delhi
ai> Got it: Your sister lives in Delhi.
you> Is a cat a living thing?
ai> Yes. Cats are mammals, and mammals are warm-blooded animals, and animals are
    living things, so a cat is a living thing.
    (from reasoning over 1 source, confidence 0.80; /why, /good or /bad)
you> /quiz 3
  [OK ] What are cats?
         I said: Cats are mammals, which are warm-blooded animals.
  ...
ai> Self-exam: 3/3 correct.
you> /why
ai> To answer 'Is a cat a living thing?' I used:
  1. [fact] Cats are mammals.
     source: notes.txt
  2. [fact] Mammals are warm-blooded animals.
     source: notes.txt
  3. [fact] Animals are living things.
     source: notes.txt
  4. [reasoning] Chained 3 facts: cat -> mammal -> animal -> thing
```

## How it compares with small chat models

This compares Opachi's **own code, without any downloaded model**, with small chat models. Measured on 2026-12-31 on a 4-core cloud computer: the clean holdout `devset7` (five Wikipedia articles, 47
questions they answer and 10 they don't), with every article given to each model. The chat models were told to
answer only from the articles and to say "I don't know" otherwise, and were graded by the same rule as Opachi.

| | Opachi (word vectors on) | SmolLM2-135M-Instruct | Qwen3-0.6B |
|---|---|---|---|
| Answerable questions right | **42 of 47** | 31–32 of 47 | 35 of 47 |
| Wrong answers | **0** | 15–16 | 7 |
| Unanswerable questions declined | 8 of 10 | 0 of 10 | **9 of 10** |
| Time per answer | **about 10 ms** | 4–7 s | 10–21 s |
| Memory | **about 70 MB** | about 1.2 GB | about 4.7 GB |

On devset3, Opachi's weakest set, it scored 35 of 45 with 7 wrong; SmolLM2 scored 20 of 45 with 25 wrong. The
grader checks for the expected words, which is strict in places ("E=mc²" did not count), so the chat models may be
a point or two better than shown. SmolLM2's declines were real failures: it invented a burial city, a bread price
and a visitor count.

**On answering from your own documents, it is ahead of these small chat models: more right, far fewer made up,
and hundreds of times faster.** Outside that it is behind. Given ten everyday requests, Opachi first did 2 (a
lookup and a percentage). With the everyday requests above it does 4 offline (adding the summary and the
comparison) and 6 with web lookups on (adding "the capital of Japan is Tokyo" and "Jupiter is about eleven times
wider than the Earth"). Its own code can't write a poem or translate, which is what the writing model is for, and "Where was he born?" got "German-born" because
the article never names the town. SmolLM2 attempted all ten, fluently but often wrongly ("the capital of Japan is
Kyoto", "15% of 80 is 15", Jupiter and Kilimanjaro "are both volcanoes in Africa").

## Limits (honestly)

Opachi is a *small* system that runs on a phone. The downloaded models can be wrong, above all about facts, and Granite is
weak at Hindi and Bengali. Photos took about a minute each on a test computer, and voice is best in English. Nothing here has been
measured on a real phone or Mac yet: the phone app is tested on simulated Android 11 and 15 phones.

The rest is about Opachi's own code. Its explanations are built from facts and sentences it has read, combined with its own sentence patterns and
reasoning steps. The transformer writer only rewords answers the reasoning has
already found; it doesn't add knowledge or reasoning of its own. It does not invent new ideas or write long essays like a
large language model (those have billions of parameters). Fact extraction
uses simple grammar patterns, so complicated sentences are used as evidence
rather than as facts. It gets better the more you feed it: `/read` your data,
let it read the web, load pretrained vectors, and give `/good` / `/bad` feedback.

## Use it from code

```python
from opachi import LearningModel

m = LearningModel.load("brain.json")
m.read("notes.txt")                          # your data
m.learn("what's your name", "I'm Sage.")    # teach it
reply, confidence = m.respond("What is photosynthesis?", use_web=True)
print(reply, m.last_trace)                   # answer + reasoning steps
m.respond("My sister lives in Delhi")         # it learns facts you state
m.load_vectors("glove.6B.50d.txt")           # optional word knowledge
exam = m.quiz(5)                             # it quizzes itself: exam["score"], exam["results"]
m.sleep()                                    # consolidate (forget unused, merge, replay)
m.study_session(use_web=True)                # curiosity + exam + sleep
m.feedback(good=True)
m.save("brain.json")
```

## Tests

```bash
python3 -m unittest    # runs offline; the internet is faked in tests
```

The training test runs only where PyTorch is installed (it is on Kaggle). Training
needs PyTorch; using a trained writer needs only numpy.
