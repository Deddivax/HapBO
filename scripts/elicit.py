"""Generate one official PSL HPO prior with the local Ollama model."""
import argparse
import json
from pathlib import Path
from src.knowledge import elicit
from src.models import hyper_grid

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/base.json")
    p.add_argument("--out",required=True)
    p.add_argument("--model")
    p.add_argument("--url",default="http://127.0.0.1:11434")
    p.add_argument("--context",type=int,default=16384)
    p.add_argument("--timeout",type=float,default=300)
    a=p.parse_args()
    c=json.loads(Path(a.config).read_text(encoding="utf-8"))
    native,Z=hyper_grid(c)
    result=elicit(c,native,Z,a.out,model=a.model or c["llm"]["model"],
                  url=a.url,timeout=a.timeout,context=a.context)
    print("PSL validated; alpha =",result["alpha"],"calls =",result["calls"])
    print("Inspect",Path(a.out)/"psl.json","and use --llm-prior",Path(a.out)/"prior.json")
if __name__=="__main__":
    main()
