import unittest

from gsm8k_review.verification.first_difference import need_sixth, prepare_pair, messages, verdict


class FirstDifferenceTests(unittest.TestCase):
    def test_early_stop_ignores_unused_candidates(self):
        replies = {"B":"Final answer: 3","R":"Final answer: 3","S1":"Final answer: 1"}
        pair = prepare_pair("test-1",replies)
        self.assertEqual(pair["used"],["B","R"])
        self.assertEqual(pair["order"],[])

    def test_only_the_consumed_sixth_vote_enters_baseline(self):
        keys=("B","R","S1","S2","S3","V")
        replies={k:f"Final answer: {n}" for k,n in zip(keys,(1,2,1,2,3,2))}
        self.assertTrue(need_sixth(replies))
        pair=prepare_pair("test-2",replies)
        self.assertEqual(pair["incumbent"],"R")
        self.assertEqual(set(pair["order"]),{"B","R"})
        self.assertTrue(pair["close"])

    def test_grounded_verdict_and_abstentions(self):
        question="Two bags hold four apples each."
        replies={k:f"Final answer: {n}" for k,n in zip(("B","R","S1","S2","S3"),(8,4,8,8,4))}
        pair=prepare_pair("test-3",replies)
        self.assertEqual(pair["incumbent"],"B")
        self.assertIn(question,messages(question,pair,replies)[1]["content"])
        label="AB"[pair["order"].index("R")]
        response=f"Difference: They count different numbers of bags.\nQuote: Two bags\nCheck: 2 * 4 = 8.\nChoice: {label}"
        self.assertEqual(verdict(question,pair,response),("R","switched"))
        self.assertEqual(verdict(question,pair,response.replace("Two bags","ten bags")),("B","unmatched_quote"))
        self.assertEqual(verdict(question,pair,response.replace("Choice: "+label,"Choice: UNSURE")),("B","unsure"))
        self.assertEqual(verdict(question,pair,"Choice: "+label),("B","invalid_format"))
