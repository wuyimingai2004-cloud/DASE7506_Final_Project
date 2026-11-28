"""Verify the nested R1 cohorts and compare the same questions across training caps."""
import csv
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

from ..scoring import paired_counts
from .r1_source import ROOT
from .r1_study import ARMS, BUDGETS, json_lines, read, save


def by_id(rows):
    result = {row["item_id"]: row for row in rows}
    assert len(rows) == len(result)
    return result


def verify_training(folder):
    from safetensors import safe_open

    protocol = read(folder / "protocol.json")
    selection = by_id(json_lines(folder / "selection.jsonl"))
    targets = by_id(json_lines(folder / "targets.jsonl"))
    retained = {key for key, row in selection.items() if row["status"] == "retained"}
    assert set(targets) == retained
    for key, row in targets.items():
        trace = row["with_reasoning"]
        assert trace.startswith("<think>") and trace.count("</think>") == 1
        assert trace.split("</think>", 1)[1] == "\n\n" + row["final_only"]
        assert selection[key]["trace_sequence"] <= protocol["train_context_limit"]
    training = {}
    for arm, field in zip(ARMS, ("final_target", "trace_target")):
        meta = read(folder / "models" / arm / "training.json")
        epochs = protocol["lora"]["epochs"]
        expected_steps = math.ceil(len(retained) / protocol["lora"]["accumulation"]) * epochs
        assert meta["examples"] == len(retained) and meta["steps"] == expected_steps
        assert meta["supervised_tokens"] == epochs * sum(selection[k][field] for k in retained)
        assert len(meta["losses"]) == expected_steps and all(math.isfinite(v) for v in meta["losses"])
        adapter = folder / "models" / arm / "adapter" / "adapter_model.safetensors"
        with safe_open(str(adapter), framework="pt", device="cpu") as f:
            names = [k for k in f.keys() if ".lora_B." in k]
            assert len(names) == 72
            for name in names:
                tensor = f.get_tensor(name)
                assert tensor.isfinite().all() and tensor.count_nonzero().item() > 0
        training[arm] = {k: v for k, v in meta.items() if k != "losses"}
    return selection, targets, training


def verify_scores(folder, stage, training_questions):
    with (folder / "analysis" / stage / "items.csv").open() as f:
        rows = by_id(list(csv.DictReader(f)))
    questions = by_id(json_lines(Path("experiments/solver_distillation/manifests") / f"{stage}.jsonl"))
    assert rows.keys() == questions.keys()
    assert training_questions.isdisjoint(r["question"].strip() for r in questions.values())
    summary = read(folder / "analysis" / stage / "summary.json")
    for arm in ARMS:
        total = Counter()
        for ident, row in rows.items():
            raw = read(folder / "outputs" / stage / f"{ident}.{arm}.json")
            assert raw["item_id"] == ident and raw["arm"] == arm
            assert 0 < raw["output_tokens"] <= max(BUDGETS) and raw["input_tokens"] > 0
            total["input"] += raw["input_tokens"]
            for budget in BUDGETS:
                key = f"{arm}_{budget}"
                value = row[key + "_value"]
                correct = bool(value) and Fraction(value) == Fraction(row["gold"])
                assert correct == bool(int(row[key]))
                total[key] += int(correct)
                total[budget] += min(raw["output_tokens"], budget)
        for budget in BUDGETS:
            key = f"{arm}_{budget}"
            assert total[key] == summary["scores"][key]
            assert total["input"] == summary["totals"][key]["input_tokens"]
            assert total[budget] == summary["totals"][key]["output_tokens"]
    return rows


def compare_contexts():
    expanded = ROOT.with_name("r1_distillation_3072")
    small, original, first_train = verify_training(ROOT)
    large, extended, second_train = verify_training(expanded)
    assert set(small) == set(large) and len(small) == 480
    assert len(original) == 375 and len(extended) == 467
    assert all(extended[k] == r for k, r in original.items())
    extra = set(extended) - set(original)
    assert all(small[k]["status"] == "exceeds_full_context" for k in extra)
    assert all(1536 < large[k]["trace_sequence"] <= 3072 for k in extra)
    output = dict(added_examples=len(extra), training={"1536": first_train, "3072": second_train}, paired={})
    questions = {r["question"].strip() for r in extended.values()}
    for stage, expected in [("held", 384), ("svamp", 1000)]:
        first = verify_scores(ROOT, stage, questions)
        second = verify_scores(expanded, stage, questions)
        assert len(first) == expected and first.keys() == second.keys()
        assert all(first[k]["gold"] == r["gold"] for k, r in second.items())
        result = {}
        for arm in ARMS:
            for budget in BUDGETS:
                key = f"{arm}_{budget}"
                cells = Counter((int(first[i][key]), int(second[i][key])) for i in first)
                result[key] = paired_counts(*(cells[c] for c in [(1,1), (1,0), (0,1), (0,0)]))
        output["paired"][stage] = result
    save(expanded / "analysis" / "context_comparison.json", output)
    print("Verified both cohorts, four adapters, 5536 generations and the scores at both budgets.")


if __name__ == "__main__":
    compare_contexts()
