"""Managing what it remembers: remember, forget, list, erase - and dates that repeat."""
import json
import os
import tempfile
import unittest

from opachi.model import LearningModel
from opachi.server import AppState


def model(*docs):
    m = LearningModel(seed=0)
    for i, d in enumerate(docs):
        m.add_document(d, f"note{i}.txt")
    return m


def ask(m, q, learn=True):
    return m.respond(q, learn=learn)[0] or ""


class TestRemember(unittest.TestCase):
    def test_what_follows_is_kept(self):
        m = model()
        for said, kept in (("Remember that my flight to Goa is on 12 January", "Your flight to Goa is on 12 January."),
                           ("Please remember my dentist is Dr Mehta", "Your dentist is Dr Mehta."),
                           ("Don't forget that the rent is 18,000 rupees", "The rent is 18,000 rupees."),
                           ("Can you remember that the gate code is 4471?", "The gate code is 4471."),
                           ("Keep in mind that I am allergic to peanuts", "You are allergic to peanuts.")):
            self.assertEqual(ask(m, said), "Got it: " + kept)
        self.assertIn("12 January", ask(m, "When is my flight to Goa?"))
        self.assertIn("4471", ask(m, "What is the gate code?"))

    def test_other_uses_of_the_words_are_left_alone(self):
        for text in ("Remember to buy milk", "Remember when we met?", "Save water every day", "Note paper is cheap today",
                     "Remember me", "Remember the gate code", "I remember that day well"):
            self.assertIsNone(LearningModel.told_to_remember(text), text)

    def test_it_says_it_cannot_remind(self):
        m = model()
        self.assertIn("can't remind you", ask(m, "Remind me to call mum at 5"))
        self.assertEqual(m.knowledge, [])


class TestForget(unittest.TestCase):
    def test_one_note(self):
        m = model("The car insurance expires on 14 March 2027.")
        ask(m, "My sister Priya lives in Delhi")
        self.assertIn("Forgotten", ask(m, "Forget where my sister lives") + ask(m, "Forget my sister"))
        self.assertEqual(ask(m, "Where does my sister live?"), "")
        self.assertNotIn("Delhi", json.dumps(m.to_dict()))
        self.assertIn("2027", ask(m, "When does the car insurance expire?"))

    def test_a_polite_request(self):
        m = model("The gate code is 4471.")
        self.assertIn("Forgotten", ask(m, "Can you forget the gate code?"))

    def test_other_uses_of_forget_delete_nothing(self):
        m = model("The gate code is 4471. The car is blue.")
        for q in ("I forgot the gate code", "I always forget my keys", "Don't forget the gate code", "What did I forget?",
                  "Forget about the gate code, what is the car?"):
            ask(m, q)
            self.assertLessEqual({"The gate code is 4471.", "The car is blue."}, {k["text"] for k in m.knowledge}, q)

    def test_several_notes_are_listed_not_deleted(self):
        m = model("The car insurance expires on 14 March 2027. The car is a blue Honda City.")
        self.assertIn("2 notes", ask(m, "Forget the car"))
        self.assertEqual(len(m.knowledge), 2)
        ask(m, "Forget everything about the car")
        self.assertEqual(m.knowledge, [])

    def test_vague_or_unknown_requests_delete_nothing(self):
        m = model("The car is a blue Honda City.")
        for q in ("Forget it", "Forget everything", "Forget my yacht", "Forget about it", "Did you forget the car?"):
            ask(m, q)
            self.assertEqual(len(m.knowledge), 1, q)

    def test_nothing_is_deleted_when_it_must_not_learn(self):
        m = model("The car is a blue Honda City.")
        ask(m, "Forget the car", learn=False)
        self.assertEqual(len(m.knowledge), 1)

    def test_a_liked_answer_goes_when_the_fact_changes(self):
        m = model()
        ask(m, "My sister Priya lives in Delhi")
        ask(m, "Where does my sister live?")
        m.feedback(True)
        ask(m, "My sister Priya lives in Pune")
        self.assertIn("Pune", ask(m, "Where does my sister live?"))

    def test_a_reply_you_taught_stays(self):
        m = model("The car is a blue Honda City.")
        m.learn("good night", "Sleep well!")
        ask(m, "Forget the car")
        self.assertEqual(ask(m, "good night"), "Sleep well!")

    def test_answers_are_fresh_after_one_out_and_one_in(self):
        m = model("Anna is taller than Ben.", "The car is blue.")
        self.assertIn("Yes", ask(m, "Is Anna taller than Ben?"))
        ask(m, "Forget that Anna is taller than Ben")
        m.add_document("Ben is taller than Anna.", "new.txt")
        self.assertNotIn("Yes", ask(m, "Is Anna taller than Ben?"))


class TestRepeatingDates(unittest.TestCase):
    def test_when_and_what_time(self):
        for doc, questions in (
                ("The electricity bill is due on the 5th of every month.", ("When is the electricity bill due?", "What day is the electricity bill due?")),
                ("My salary is credited on the last day of the month.", ("When is my salary credited?",)),
                ("The school fees are due quarterly.", ("When are the school fees due?",)),
                ("The bins are collected every Tuesday.", ("What day are the bins collected?",)),
                ("The gym is open from 6 am to 10 pm.", ("What time does the gym open?",)),
                ("The bakery opens at 7 in the morning.", ("What time does the bakery open?",)),
                ("Dinner is at half past eight.", ("What time is dinner?",))):
            for q in questions:
                self.assertEqual(ask(model(doc), q, learn=False).lower().replace("your", "my"), doc.lower(), q)

    def test_nine_am_stays_am(self):
        self.assertIn("9 am", ask(model("The doctor's clinic opens at 9 am."), "When does the doctor's clinic open?", learn=False))

    def test_no_time_means_no_answer(self):
        self.assertEqual(ask(model("The gym is open every day."), "What time does the gym open?", learn=False), "")
        self.assertEqual(ask(model("The train leaves from platform 5."), "What time does the train leave?", learn=False), "")
        self.assertEqual(ask(model("The bill is on the 5th floor."), "When is the bill due?", learn=False), "")


class TestTheAppsList(unittest.TestCase):
    def test_list_delete_and_erase(self):
        with tempfile.TemporaryDirectory() as d:
            brain = os.path.join(d, "brain.json")
            state = AppState(brain)
            state.chat("My sister Priya lives in Delhi")
            state.model.add_document("The car is blue. The bike is red.", "home.txt")
            listed = state.notes("")
            self.assertEqual((listed["total"], len(listed["sources"])), (3, 2))
            self.assertEqual([n["text"] for n in state.notes("bike")["notes"]], ["The bike is red."])
            self.assertEqual(state.forget_note("The bike is red.", "home.txt", False), 1)
            self.assertEqual(state.forget_note("", "home.txt", True), 1)
            state.erase()
            self.assertEqual(AppState(brain).notes("")["total"], 0)
            with open(brain, encoding="utf-8") as f:
                self.assertNotIn("Delhi", f.read())


if __name__ == "__main__":
    unittest.main()
