import unittest

from aimodel import LearningModel
from aimodel.mathsolver import solve


class TestMathSolver(unittest.TestCase):
    def test_calculations(self):
        for text, answer in [("what is 12 * (3 + 4)?", "84"), ("15% of 200", "30"), ("square root of 144", "12"),
                             ("twelve plus five", "17"), ("what is 2^10", "1024"), ("10 / 4", "2.5"),
                             ("7 is what percent of 28", "25%"), ("average of 4, 8 and 12", "8"),
                             ("what is 3 squared", "9"), ("twenty one times two", "42"), ("5!", "120"),
                             ("What is 100 minus 37?", "63"), ("2 + 3 * 4", "14"), ("1/3 + 1/6", "0.5")]:
            self.assertEqual(solve(text)["answer"], answer, text)

    def test_steps_are_shown(self):
        self.assertEqual(solve("(3 + 4) * 5")["steps"], ["3 + 4 = 7", "7 * 5 = 35"])

    def test_division_by_zero_is_reported(self):
        self.assertIn("zero", solve("1/0")["error"])

    def test_ordinary_text_is_not_maths(self):
        for text in ["Rex is 5 years old", "capital of France", "hello", "I am 5 and she is 3", "42"]:
            self.assertIsNone(solve(text), text)

    def test_model_calculates_instead_of_searching(self):
        m = LearningModel(seed=0)
        reply, confidence = m.respond("what is 12 * (3 + 4)?")
        self.assertIn("84", reply)
        self.assertEqual(m.last_source, "calculation")
        self.assertEqual(confidence, 1.0)
        self.assertTrue(m.last_trace)

    def test_a_taught_memory_never_overrides_the_calculator(self):
        m = LearningModel(seed=0)
        m.learn("3+3", "6")
        for text, answer in [("5 + 7", "12"), ("what is 25 + 17?", "42"), ("add 5 and 7", "12"),
                             ("what is the sum of 12 and 30", "42"), ("how much is 9 + 8", "17")]:
            self.assertIn(answer, m.respond(text)[0], text)
            self.assertEqual(m.last_source, "calculation", text)

    def test_an_exact_taught_answer_wins(self):
        m = LearningModel(seed=0)
        m.learn("What is 9/11?", "The attacks of 11 September 2001.")
        self.assertIn("September", m.respond("what is 9/11")[0])
        self.assertEqual(m.last_source, "memory")
        self.assertIn("0.75", m.respond("what is 9/12")[0])
        m.respond("what is 9/11")
        m.feedback(good=False)  # no longer trusted: back to the calculator
        self.assertIn("0.818", m.respond("what is 9/11")[0])

    def test_commas(self):
        for text, answer in [("average of 4,8,12", "8"), ("sum of 1,2 and 3", "6"), ("sum of 1,2,3", "6"),
                             ("product of 2,3,4", "24"), ("average of 100,200,300", "200"), ("add 2, 3 and 4", "9"),
                             ("1,200 + 300", "1500"), ("what is 1,234,567 + 1", "1234568"),
                             ("sum of 1,200 and 1,300", "2500"), ("average of 1,200, 1,300 and 1,400", "1300"),
                             ("average of four, eight and twelve", "8"), ("sum of five and six", "11"),
                             ("average of 4 and -8", "-2"), ("10 minus the sum of 2 and 3", "5")]:
            self.assertEqual((solve(text) or {}).get("answer"), answer, text)
        for text in ["sum of 1,200 and 300", "what is 2, 3 + 4", "12 34 + 1"]:
            self.assertIsNone(solve(text), text)

    def test_number_words(self):
        for text, answer in [("two hundred and five plus one", "206"), ("2 thousand and 5 plus 1", "2006"),
                             ("three thousand four hundred and twenty one plus 0", "3421"),
                             ("one million two hundred thousand plus 1", "1200001"), ("1.5 million / 3", "500000")]:
            self.assertEqual((solve(text) or {}).get("answer"), answer, text)

    def test_verbs(self):
        for text, answer in [("multiply 3 by 4", "12"), ("divide 10 by 2", "5"), ("subtract 3 from 10", "7"),
                             ("add 5 to 10", "15")]:
            self.assertEqual((solve(text) or {}).get("answer"), answer, text)

    def test_huge_calculations_stop_at_once(self):
        for text in ["1000000000!", "171!", "999999^1000", "((1/7)^1000)^1000", "factorial of 5000000"]:
            self.assertIn("too big", solve(text)["error"], text)
        self.assertTrue(solve("170!")["answer"].startswith("7257415615"))


class TestStories(unittest.TestCase):
    def test_simple_stories_are_worked_out(self):
        from aimodel.wordproblems import solve_story
        for text, answer in [
            ("Tom has 5 apples and buys 3 more. How many apples does he have now?", "8"),
            ("Tom has 5 apples. He eats 2. How many apples are left?", "3"),
            ("A shop had 50 pens. It sold 20 and then received 30 more. How many pens does it have now?", "60"),
            ("There are 4 boxes with 6 pencils each. How many pencils are there in total?", "24"),
            ("24 sweets are shared equally among 6 children. How many sweets does each child get?", "4"),
            ("Ann has 12 books. Bob has 8 books. How many more books does Ann have than Bob?", "4"),
            ("There are 15 birds on a tree. 6 fly away. How many birds remain?", "9"),
            ("Tom had 10 apples. Ann gave him 4. How many does he have now?", "14"),
            ("Tom had 10 apples. Ann gave Tom 4 apples. How many apples does Tom have now?", "14"),
            ("Tom has 5 apples. He gives 2 to Ann. How many apples does he have left?", "3"),
            ("There are 6 children who shared 24 sweets equally. How many does each child get?", "4"),
            ("Tom has 24 sweets. He shares them equally among 6 friends. How many does each friend get?", "4"),
            ("Tom reads 5 pages each day. He read for 3 days. How many pages in total?", "15"),
            ("There are 4 boxes. Each box has 6 pencils. How many pencils are there altogether?", "24"),
            ("Tom buys 3 pens. Each pen costs 2 dollars. How much does he spend in total?", "6"),
            ("Tom has $20. He spends $5 on a book. How much money does he have left?", "15"),
            ("A town has 1,200 trees. It plants 300 more. How many trees does it have now?", "1500"),
            ("There are 5 apples. Tom eats 2. How many apples are left?", "3"),
            ("Ann has 12 books. Bob has 8 books. How many fewer books does Bob have than Ann?", "4")]:
            self.assertEqual((solve_story(text) or {}).get("answer"), answer, text)

    def test_unclear_stories_are_not_guessed(self):
        from aimodel.wordproblems import solve_story
        for text in ["Tom has 5 apples and 3 oranges. How many apples does he have?",
                     "Tom has 5 apples. He does something with 2. How many are left?",
                     # somebody else's, or something else
                     "Tom has 5 apples. He gives 2 to Ann. How many apples does Ann have?",
                     "Tom has 5 apples. Ann buys 3 oranges. How many apples does Tom have?",
                     "Tom has 5 apples. Ann buys 3 apples. How many apples does Tom have?",
                     "Sam is 10 years old. He finds 3 shells. How many shells does he have?",
                     "Tom has 5 red pens. He buys 3 blue pens. How many red pens does he have?",
                     "Tom has 5 boxes of apples. He buys 3 more. How many apples does he have?",
                     "Tom has 5 apples. He buys 3 apples for Ann. How many apples does he have?",
                     "Tom has 5 apples. He gives 2 to Ann. She eats 1. How many apples does Tom have?",
                     "Tom has 5 apples. Ann has a dog. She buys 3 apples. How many apples does Tom have?",
                     "Tom and Ann have 5 apples. Ann eats 2. How many apples does Ann have?",
                     # not what was asked
                     "Tom has 5 apples. He buys 3 more. How many apples did he have at first?",
                     "Tom has 5 apples. He buys 3 more. How many apples did he buy?",
                     "24 sweets are shared equally among 6 children. How many children are there?",
                     "Ann has 12 books. Bob has 8 books. How many more books does Bob have than Ann?",
                     # amounts that are not given, or did not happen
                     "Tom has 10 apples. He eats half. He buys 2 more. How many apples does he have?",
                     "Tom has 5 apples. He eats an apple. He buys 3 more. How many apples does he have?",
                     "Tom has 5 apples. He wants to buy 3 more. How many apples does he have?",
                     "Tom has 5 apples. He did not eat 2. How many apples are left?",
                     "Tom ate 5 apples. He bought 3 more. How many apples does he have?",
                     "Sara has 8 pens. She leaves 3 at home. How many pens does she have?",
                     "Sara has 8 pens. She found 3 were broken. How many pens does she have?",
                     # groups that do not belong together
                     "Each box holds 6 eggs. Tom sold 2 eggs. How many eggs are left?",
                     "Tom has 3 dogs. Each day he walks 2 miles. How many miles does he walk in total?",
                     "The Nile is 6650 kilometers long. How long is it?", "Tom has 5 apples."]:
            self.assertIsNone(solve_story(text), text)

    def test_the_model_answers_a_story(self):
        m = LearningModel(seed=0)
        reply = m.respond("Tom has 5 apples and buys 3 more. How many apples does he have now?")[0]
        self.assertIn("8", reply)
        self.assertEqual(m.last_source, "calculation")


class TestUnits(unittest.TestCase):
    def test_conversions(self):
        from aimodel.units import convert
        for text, answer in [("convert 5 km to miles", "3.10686 miles"), ("how many meters in 3 km?", "3000 meters"),
                             ("how many minutes are in 2 hours", "120 minutes"), ("what is 12 inches in feet", "1 feet"),
                             ("100 degrees celsius to fahrenheit", "212 fahrenheit"), ("two hours in minutes", "120 minutes")]:
            self.assertEqual(convert(text)["answer"], answer, text)

    def test_things_that_are_not_conversions(self):
        from aimodel.units import convert
        for text in ["5 km in France", "convert 5 kg to meters", "how many days in a year", "hello"]:
            self.assertIsNone(convert(text), text)


if __name__ == "__main__":
    unittest.main()
