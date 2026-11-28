import unittest
from gsm8k_review.verification.adaptive_vote import FIVE, route


class AdaptiveVoteTests(unittest.TestCase):
    def choose(self, numbers):
        replies = {k:f"Final answer: {n}" for k,n in zip(FIVE,numbers)}
        return route(replies)

    def test_early_stop_is_a_real_tradeoff(self):
        outcome = self.choose([1,1,2,2,2])
        self.assertEqual(outcome["adaptive"], ("B",("B","R")))
        self.assertEqual(outcome["fixed"], ("S1",FIVE))

    def test_tie_uses_the_exact_initial_reply(self):
        self.assertEqual(self.choose([1,2,2,1,3])["adaptive"], ("B",FIVE))

    def test_missing_numbers_do_not_vote(self):
        self.assertEqual(self.choose([None,None,3,3,4])["adaptive"], ("S1",FIVE))

    def test_plurality_can_rescue_an_answer(self):
        self.assertEqual(self.choose([1,2,3,3,4])["adaptive"], ("S1",FIVE))
        self.assertEqual(self.choose([1,2,3,3,4])["strict"], ("B",FIVE))
