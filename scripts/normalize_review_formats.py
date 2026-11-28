"""Produce blinded extraction decisions for obvious terminal answers; print ambiguous cases."""
import argparse
import json
import re
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    a=ap.parse_args()
    rows=[json.loads(l) for l in (a.folder/"format_queue.jsonl").read_text().splitlines()]
    # Only normalize a terminal, explicitly labelled number. Anything else goes to text review.
    num=r"([+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+)|[0-9]+)(?:\.[0-9]+)?)"
    choices=[]
    pending=[]
    for row in rows:
        last=row["last"].strip()
        match=re.search(r"(?i)\bfinal answer\s*:\s*\**\s*(\$?)\s*"+num+r"\s*(?:\*\*)?\.?$",last)
        if match and len(re.findall(r"(?i)\bfinal answer\b",last))==1:
            if match[1] and not re.search(r"\$|dollar|money|cost|price|save",row["question"],re.I):
                pending.append(row)
                continue
            choices.append(dict(key=row["key"],value=match[2].replace(",",""),reason="Explicitly labeled terminal number; normalized prose prefix, emphasis, currency sign or final period."))
        else:
            # A standalone final number, or a terminal LaTeX display containing just a number.
            ending=row["reply"].strip()
            boxed=re.search(r"\\boxed\{\s*"+num+r"\s*\}\s*(?:\\\]|\\\)|\$\$?)?\s*\.?$",ending)
            display=re.search(r"\\\[\s*"+num+r"\s*\\\]\s*\.?$",ending)
            plain=re.fullmatch(num,last)
            resolved=boxed or display or plain
            if resolved:
                choices.append(dict(key=row["key"],value=resolved[1].replace(",",""),reason="Standalone final number or final numeric math display."))
            else:
                pending.append(row)
    (a.folder/"auto.jsonl").write_text("".join(json.dumps(x)+"\n" for x in choices))
    (a.folder/"pending.jsonl").write_text("".join(json.dumps(x)+"\n" for x in pending))
    print(len(rows),len(choices),len(pending))
    for row in pending:
        print(row["key"],row["question"][-130:],repr(row["reply"][-255:]))

if __name__=="__main__": main()
