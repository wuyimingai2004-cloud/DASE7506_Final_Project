"""Fetch and hash the pinned public PaddlePaddle English DeepSeek-R1 generation records."""
import concurrent.futures
import hashlib
import shutil
import urllib.request
from pathlib import Path

ROOT=Path("experiments/r1_distillation")
REV="6a5ae456f5bd7f739f6cf07b9f0f4add64d5d306"
SHA="17acfc2c7d1f844ca304b6e8466cd0e01598e593d23a6db08524902b49872daa"
SIZE=79978975
REPO="https://huggingface.co/datasets/PaddlePaddle/GSM8K_distilled_zh"
NAME="GSM8K_distilled_zh-train.jsonl"


def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as stream:
        for block in iter(lambda:stream.read(2**20),b""):h.update(block)
    return h.hexdigest()


def fetch():
    out=ROOT/"source";out.mkdir(parents=True,exist_ok=True)
    dest=out/"train.jsonl"
    if not (dest.exists() and digest(dest)==SHA):
        tmp=out/"ranges";tmp.mkdir(exist_ok=True);block=4*1024**2
        def piece(start):
            end=min(start+block,SIZE)-1
            part=tmp/str(start)
            if part.exists() and part.stat().st_size==end-start+1:return part
            for attempt in range(4):
                req=urllib.request.Request(f"{REPO}/resolve/{REV}/{NAME}?start={start}&try={attempt}",
                                           headers={"Range":f"bytes={start}-{end}"})
                try:
                    with urllib.request.urlopen(req,timeout=40) as reply:
                        if reply.status!=206 or reply.headers.get("Content-Range")!=f"bytes {start}-{end}/{SIZE}":
                            raise ValueError("server did not honor range")
                        payload=reply.read()
                    if len(payload)!=end-start+1:raise ValueError("partial HTTP payload")
                    part.write_bytes(payload)
                    return part
                except (OSError, ValueError):
                    if attempt==3:raise
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            parts=list(pool.map(piece,range(0,SIZE,block)))
        assembled=out/"train.assembled"
        with assembled.open("wb") as target:
            for p in parts:
                with p.open("rb") as source:shutil.copyfileobj(source,target)
        assert digest(assembled)==SHA
        assembled.replace(dest)
        for p in parts:p.unlink()
        tmp.rmdir()
    card=out/"SOURCE.md"
    if not card.exists():
        with urllib.request.urlopen(f"{REPO}/raw/{REV}/README.md",timeout=30) as r:card.write_bytes(r.read())
    assert 'deepseek-r1:671b' in card.read_text() and digest(dest)==SHA
    print("verified",REV,SHA,dest.stat().st_size,flush=True)


if __name__=="__main__":
    fetch()
