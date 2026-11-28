"""Generate the frozen conditions on one GPU. Run from the experiment root."""
import argparse
import fcntl
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import vllm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_response(path, row):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "test"])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--pause-after-b", action="store_true", help="Exit after first durable B batch for resume audit")
    args = parser.parse_args()
    output = Path("runs") / args.stage
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = json.loads(Path("config/protocol.json").read_text())
    manifest = Path(f"data/manifests/{args.stage}.jsonl")
    for path in [manifest, *(Path(f"prompts/{c}.txt") for c in "ABC")]:
        assert sha(path.read_bytes()) == protocol["sha256"][str(path)]
    items = [json.loads(line) for line in manifest.read_text().splitlines()]
    prompts = {c: Path(f"prompts/{c}.txt").read_text() for c in "ABC"}
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    eos = json.loads((args.model / "generation_config.json").read_text())["eos_token_id"]
    params = SamplingParams(temperature=0, max_tokens=protocol["max_tokens"],
                            stop_token_ids=eos if isinstance(eos, list) else [eos])
    engine_args = dict(dtype=protocol["dtype"], max_model_len=4096, max_num_seqs=10,
                       enforce_eager=True, gpu_memory_utilization=0.40, seed=7506, generation_config="vllm")
    environment = dict(vllm=vllm.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(), python=platform.python_version(), engine=engine_args,
                       stop_ids=eos, chat_template_sha256=sha(tokenizer.chat_template.encode()),
                       protocol_sha256=sha(Path("config/protocol.json").read_bytes()))
    envfile = Path("config/inference.json")
    if envfile.exists() and json.loads(envfile.read_text()) != environment:
        raise ValueError("Inference configuration differs from saved configuration")
    envfile.write_text(json.dumps(environment, indent=2) + "\n")
    run_id = sha(envfile.read_bytes() + manifest.read_bytes())[:16]
    engine = LLM(model=str(args.model), **engine_args)
    batch_size = protocol["batch_size"]
    for start in range(0, len(items), batch_size):
        group = items[start:start + batch_size]
        for condition in "ABC":
            pending = []
            inputs = []
            for item in group:
                item_id = item["item_id"]
                path = output / f"{item_id}.{condition}.json"
                if path.exists():
                    if json.loads(path.read_text())["run_id"] != run_id:
                        raise ValueError(f"Existing answer is from a different run: {path}")
                    continue
                base = "B" if condition == "C" else condition
                messages = [{"role": "system", "content": protocol["system"]},
                            {"role": "user", "content": item["question"] + "\n\n" + prompts[base]}]
                parent = {}
                if condition == "C":
                    initial = json.loads((output / f"{item_id}.B.json").read_text())
                    assert messages == initial["messages"]
                    messages.extend([{"role": "assistant", "content": initial["reply"]},
                                     {"role": "user", "content": prompts["C"]}])
                    parent = dict(b_response_id=initial["response_id"], b_sha256=sha(initial["reply"].encode()))
                ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
                assert len(ids) + params.max_tokens <= engine_args["max_model_len"]
                inputs.append({"prompt_token_ids": ids})
                pending.append((path, item_id, messages, parent))
            if not pending:
                continue
            started = datetime.now(timezone.utc).isoformat()
            before = time.perf_counter()
            responses = engine.generate(inputs, params, use_tqdm=False)
            seconds = time.perf_counter() - before
            assert len(responses) == len(pending)
            for (path, item_id, messages, parent), inp, result in zip(pending, inputs, responses):
                assert inp["prompt_token_ids"] == list(result.prompt_token_ids)
                generated = result.outputs[0]
                write_response(path, dict(run_id=run_id, response_id=f"{run_id}/{item_id}/{condition}",
                    item_id=item_id, condition=condition, model_revision=protocol["model_revision"],
                    messages=messages, reply=generated.text, stop=generated.finish_reason,
                    input_tokens=len(inp["prompt_token_ids"]), output_tokens=len(generated.token_ids),
                    batch_id=f"{args.stage}-{start}-{condition}", batch_n=len(pending),
                    batch_seconds=seconds, started_utc=started, status="success", **parent))
            print(args.stage, start, condition, len(pending), f"{seconds:.2f}s", flush=True)
            if args.pause_after_b and condition == "B":
                print("Paused after durable B batch for resume check.", flush=True)
                return


if __name__ == "__main__":
    main()
