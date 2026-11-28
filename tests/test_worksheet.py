import unittest
from gsm8k_review.verification.equations import calculate
from gsm8k_review.verification.worksheet_study import vote, worksheet_gate


class WorksheetTests(unittest.TestCase):
    def test_exact_relations_and_functions(self):
        expr = "Target: flights\nall_flights = 88\nremaining = all_flights*(1-.75)\nanswer = remaining/2"
        self.assertEqual(calculate(expr), ("11", None))
        self.assertEqual(calculate("answer = round(-2.5) + ceil(6/5)"), ("-1", None))

    def test_unusable_candidates(self):
        for expr in ("answer=a+1", "x=2\nx=3\nanswer=x", "answer=4/0", "answer=2**100", "answer=(1).__class__"):
            with self.subTest(expr=expr):
                self.assertIsNone(calculate(expr)[0])
        self.assertIsNone(calculate("share=1/3", stop="length")[0])
        self.assertEqual(calculate("share=1/3"), ("1/3", None))

    def test_route_and_vote(self):
        self.assertEqual(worksheet_gate("Final answer: 0.5", {"value":"1/2"}), ("B","agreement"))
        self.assertEqual(worksheet_gate("Final answer: 1", {"value":"1/2"}), (None,"needs_third"))
        self.assertEqual(worksheet_gate("Final answer: 1", {"value":"1/2"}, "Final answer: 0.5"), ("E","corroborated"))
        self.assertEqual(worksheet_gate("Final answer: 1", {"value":None}), ("B","candidate_unparseable"))
        for values, chosen in [((1,2,2),1), ((1,2,3),0)]:
            self.assertEqual(vote([{"reply":f"Final answer: {n}"} for n in values]), chosen)
