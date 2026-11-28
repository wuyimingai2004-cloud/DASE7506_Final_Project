"""Run the same solver prompt with the base model or a merged student checkpoint."""
import sys
from time import perf_counter

from .study import MODEL, ROOT, SEED, STUDENT, disputed, manifest, messages, read, save


def run(arm):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    import torch, vllm
    assert arm in ("base", *STUDENT)
    model = MODEL if arm == "base" else ROOT / "models" / arm / "merged"
    tk = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    eos = read(MODEL / "generation_config.json")["eos_token_id"]
    begin = perf_counter()
    engine = LLM(model=str(model.resolve()), tokenizer=str(MODEL), dtype="bfloat16",
                 max_model_len=4096, max_num_seqs=32, max_num_batched_tokens=1536, kv_cache_memory_bytes=768*1024**2,
                 enforce_eager=True, seed=7506, generation_config="vllm", gpu_memory_utilization=.21)
    save(ROOT / "runtime" / f"{arm}.json", dict(load_seconds=perf_counter()-begin, gpu=torch.cuda.get_device_name(),
                                               vllm=vllm.__version__, torch=torch.__version__))
    for stage in (("train", "held") if arm == "base" else ("held", "svamp")):
        items = manifest(stage)
        folder = ROOT / "outputs" / stage
        for offset in range(0,len(items),48):
            for key in (("B", "R", "S") if arm == "base" else (arm,)):
                queued, prompts, params = [], [], []
                for item in items[offset:offset+48]:
                    ident = item["item_id"]
                    path = folder / f"{ident}.{key}.json"
                    if path.exists():
                        continue
                    if key == "S" and not disputed({k:read(folder/f"{ident}.{k}.json") for k in ("B","R")}):
                        continue
                    msg = messages(item["question"], "R" if key == "R" else "B")
                    ids = tk.apply_chat_template(msg, tokenize=True, add_generation_prompt=True)
                    assert len(ids)+512 <= 4096
                    kw = dict(temperature=0, max_tokens=512, stop_token_ids=eos)
                    if key == "S":
                        kw.update(temperature=.7, top_p=.95, n=3, seed=SEED+int(ident.split("-")[-1]))
                    params.append(SamplingParams(**kw))
                    prompts.append(dict(prompt_token_ids=ids))
                    queued.append((ident,path))
                if not queued:
                    continue
                start = perf_counter()
                outputs = engine.generate(prompts, params, use_tqdm=False)
                elapsed = perf_counter()-start
                for (ident,path), out in zip(queued, outputs, strict=True):
                    gens = [dict(reply=g.text, output_tokens=len(g.token_ids), stop=g.finish_reason)
                            for g in sorted(out.outputs,key=lambda g:g.index)]
                    row = dict(item_id=ident, input_tokens=len(out.prompt_token_ids), seconds_share=elapsed/len(outputs))
                    if key == "S":
                        assert len(gens)==3
                        row["samples"] = gens
                    else:
                        row.update(gens[0])
                    save(path,row)
            print(arm,stage,min(offset+48,len(items)),len(items),flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
