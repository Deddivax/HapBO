"""One official PSL task for HPO. No LLM is called during optimization."""
from copy import deepcopy
from pathlib import Path
import hashlib
import ipaddress
import json
import time
from urllib import request, error, parse
import numpy as np
from jsonschema import Draft202012Validator

from .upstream import (UPSTREAM, REVISION, PSL_VERSION, load_psl_schema,
                       assert_schema_matches_card, validate_record, compile_prior,
                       elicit_belief_document, normalize_prior)

CARD=UPSTREAM/"src/prior/expert_knowledge/vocabulary_card.md"
SCHEMA_FILE=CARD.with_name("psl_schema.json")
assert_schema_matches_card(SCHEMA_FILE,CARD)
SCHEMA=load_psl_schema(SCHEMA_FILE)
VOCABULARY=CARD.read_text(encoding="utf-8")
VERSION="hapbo-xgb-light-v1"

def sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                                     separators=(",",":"),allow_nan=False).encode()).hexdigest()

def identity():
    """Fingerprint every included prior, elicitor and BO source, not local caches."""
    files=sorted(p for p in (UPSTREAM/"src").rglob("*")
                 if p.is_file() and p.suffix in {".py",".json",".md"})
    return {"revision":REVISION,"psl_version":PSL_VERSION,
            "source_hashes":{str(p.relative_to(UPSTREAM)).replace("\\","/"):
                             hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}

def task_card(config,native):
    axes=[]
    for name in native[0]:
        vals=sorted({p[name] for p in native})
        axes.append({"name":name,"type":"ordinal","values":vals} if name=="max_depth"
                    else {"name":name,"type":"continuous","range":[min(vals),max(vals)],"scale":"log"})
    return {"schema":{"objective":"maximize","dimensions":axes},
            "grid_levels":{n:sorted({p[n] for p in native}) for n in native[0]},
            "description":("Tune two XGBoost regressors with shared parameters on fictional "
                           "CNS responses. Objective: negative mean of U and H validation RMSE. "
                           "Only the following fictitious preference is available."),
            "fixed_model":{"n_estimators":config["hpo"]["n_estimators"],"colsample_bytree":1.0,
                           "objective":"reg:squarederror"},
            "note":config["llm"]["note"],"grid_sha256":sha(native)}

def task_schema(task):
    s=deepcopy(SCHEMA)
    s["properties"]["schema"]={"const":task["schema"]}
    # Our fictional note is not verified human or literature evidence.
    s["$defs"]["provenance"]={"enum":["llm_domain","llm_default"]}
    return s

# This is the qualitative note shipped in configs/base.json. A custom note
# must remain free to express other valid numerical PSL shapes.
DEFAULT_HPO_NOTE = (
    "I would favor a moderate learning rate and intermediate tree depth. "
    "I have no specific preference for regularization strength."
)

def is_default_note(task):
    return (task["note"].strip()==DEFAULT_HPO_NOTE
            and {d["name"]:d["type"] for d in task["schema"]["dimensions"]}
                =={"learning_rate":"continuous","max_depth":"ordinal",
                   "reg_lambda":"continuous"})

def elicitation_schema(task):
    """Narrow the official schema BEFORE generation; never change PSL semantics."""
    s=task_schema(task)
    variants=s["$defs"]["belief"]["oneOf"]
    # A finite search grid is not necessarily a categorical search space.
    if not any(d["type"]=="categorical" for d in task["schema"]["dimensions"]):
        variants=[v for v in variants if v["properties"]["token"]["const"]!="categorical"]
    if is_default_note(task):
        # The supplied note describes two independent peaks, not categories,
        # interactions or a preference for regularization. Constrain structure
        # only; the model still chooses all locations, intervals and trust.
        bump=next(v for v in variants if v["properties"]["token"]["const"]=="bump")
        variants=[]
        axes=("learning_rate","max_depth")
        for axis in axes:
            v=deepcopy(bump)
            levels=task["grid_levels"][axis]
            props=v["properties"]
            props["dim"]={"const":axis}
            props["mode"]={"enum":levels}
            props["ci"]={"type":"array","items":{"enum":levels},"minItems":2,"maxItems":2}
            props["sign"]={"const":"peak"}
            props["weight"]={"type":"number","exclusiveMinimum":0,"maximum":1}
            v["required"].append("ci")
            variants.append(v)
        beliefs=s["properties"]["beliefs"]
        beliefs.update(minItems=2,maxItems=2)
        # Enforce one peak per axis and exactly one unit weight even when
        # Ollama falls back to JSON mode and ignores the guided schema.
        beliefs["allOf"]=[
            {"contains":{"type":"object","properties":{field:{"const":value}},
                         "required":[field]},"minContains":1,"maxContains":1}
            for field,value in [("dim",a) for a in axes]+[("weight",1.0)]
        ]
    s["$defs"]["belief"]["oneOf"]=variants
    return s

def elicitation_vocabulary(task):
    """For the standard note, send the relevant excerpts of the official card."""
    if not is_default_note(task):
        return VOCABULARY
    # Retain authors' definitions but avoid distracting examples of unrelated
    # tokens (especially categorical) when running a small local model.
    def section(start,end):
        return VOCABULARY.split(start,1)[1].split(end,1)[0].strip()
    return (
        "# HapBO PSL — official vocabulary excerpts for this task\n\n"
        "## Document\n"+section("## 0. What the document must contain","## 1.")+
        "\n\n## Typed space and metadata\n"+section("## 2. The schema (typed search space)","## 4.")+
        "\n\n## Bump\n"+section("#### 4.2 `bump`","#### 4.3")+
        "\n\n## Trust\n"+section("## 5. Trust block","## 6.")+
        "\n\nTASK-SPECIFIC RULE: use exactly TWO bump tokens (not the general "
        "recommendation of 3-8). One bump for learning_rate and one for max_depth. "
        "No other tokens, no belief on reg_lambda. max_depth is ordinal, "
        "NOT categorical. A bump is appropriate for both of these numeric axes."
    )

def evaluate_document(doc,task,native):
    err=next(Draft202012Validator(task_schema(task)).iter_errors(doc),None)
    if err:
        raise ValueError(f"PSL schema mismatch: {err.message[:300]}")
    validate_record(doc,card_human_statement=False)
    if len(doc["beliefs"])>8:
        raise ValueError("Keep the demonstration prior to at most eight beliefs")
    for item in doc["beliefs"]:
        if item.get("token")=="anchors" and len(item.get("points",[]))>8:
            raise ValueError("Use at most eight anchor points")
    c=compile_prior(doc)
    raw=np.asarray(c.pi(native),float)
    # Official BO will min-max normalize the full finite candidate vector itself.
    return raw,normalize_prior(raw),float(c.alpha)

def manual_fixture(task):
    """Explicit, independent fallback demonstration; NOT an elicited LLM result."""
    levels=task["grid_levels"]
    lr=levels["learning_rate"]; depth=levels["max_depth"]
    return {"schema":task["schema"],"beliefs":[
        {"token":"bump","dim":"learning_rate","mode":lr[len(lr)//2],"ci":[lr[0],lr[-1]],
         "weight":1.0,"provenance":"llm_default","note":"Illustrative structural guess."},
        {"token":"bump","dim":"max_depth","mode":depth[len(depth)//2],"ci":[depth[0],depth[-1]],
         "weight":.8,"provenance":"llm_default","note":"Illustrative structural guess."}
        ],"trust":{"overall_confidence":"medium"}}

class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None

class LocalOllama:
    """Small adapter for the official elicitor's client.complete protocol."""
    def __init__(self,url,model,seed,timeout,context,out):
        u=parse.urlsplit(url)
        try:
            local=u.hostname=="localhost" or ipaddress.ip_address(u.hostname).is_loopback
        except (ValueError,TypeError):
            local=False
        if u.scheme!="http" or not local or u.username or u.password or u.path not in ("","/") or u.query or u.fragment:
            raise ValueError("An HTTP loopback Ollama endpoint is required")
        if not model or model.endswith(("-cloud",":cloud")):
            raise ValueError("Use a locally downloaded model")
        self.url=url.rstrip("/"); self.model=model; self.seed=seed
        if timeout<=0 or not 8192<=context<=32768:
            raise ValueError("Invalid timeout/context")
        self.timeout=timeout; self.context=context; self.out=Path(out)
        self.opener=request.build_opener(request.ProxyHandler({}),NoRedirect())
        self.calls=0

    def _json(self,endpoint,payload=None):
        data=None if payload is None else json.dumps(payload).encode()
        req=request.Request(self.url+endpoint,data=data,headers={"Content-Type":"application/json"})
        with self.opener.open(req,timeout=self.timeout) as fd:
            return json.load(fd)

    def metadata(self):
        names={self.model,self.model+":latest"}
        for row in self._json("/api/tags").get("models",[]):
            if row.get("name") in names or row.get("model") in names:
                if row.get("remote_host") or row.get("remote_model") or not row.get("digest"):
                    raise ValueError("Model is not verified local")
                return {"model":row.get("name",self.model),"digest":row["digest"],
                        "ollama_version":self._json("/api/version").get("version"),"seed":self.seed,
                        "context":self.context}
        raise ValueError("Model missing from ollama list")

    def complete(self,prompt,*,system,response_schema=None,seed=None,elicitation_replicate=0):
        # The authors' elicitor provides the vocabulary, hard rules and retries.
        payload={"model":self.model,"messages":[{"role":"system","content":system},
                    {"role":"user","content":prompt}],"stream":False,
                 "format":response_schema if response_schema is not None else "json",
                 "options":{"temperature":0,"seed":self.seed if seed is None else seed,
                            "num_ctx":self.context,"num_predict":2500}}
        # Some Ollama versions reject full JSON Schema; JSON mode is still
        # validated by the official elicitor. Log both requests if needed.
        for mode in ("schema" if response_schema is not None else "json","json"):
            payload["format"]=response_schema if mode=="schema" else "json"
            self.calls+=1; start=time.perf_counter(); result=None
            try:
                result=self._json("/api/chat",payload)
            except error.HTTPError as exc:
                self.log(mode,None,time.perf_counter()-start,f"HTTP {exc.code}",prompt,system)
                if mode=="schema" and exc.code in (400,422):
                    continue
                raise
            self.log(mode,result,time.perf_counter()-start,None,prompt,system)
            # If truncated, return invalid JSON so upstream's retry handles it.
            if not result.get("done") or result.get("done_reason")=="length":
                return ""
            return result["message"]["content"]
        raise RuntimeError("Ollama returned no response")

    def log(self,mode,reply,seconds,err,prompt,system):
        with (self.out/"attempts.jsonl").open("a",encoding="utf-8") as fd:
            fd.write(json.dumps({"mode":mode,"seconds":seconds,"error":err,
                                 "reply":reply,"prompt_sha256":sha(prompt),
                                 "system_sha256":sha(system)},ensure_ascii=False)+"\n")

def elicit(config,native,Z,out,*,model,url="http://127.0.0.1:11434",timeout=300,context=16384):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    task=task_card(config,native);schema=elicitation_schema(task)
    prompt=json.dumps(task,ensure_ascii=False,indent=2)+(
        "\nCopy exactly the schema in the task. Native units only. Use at most 8 beliefs "
        "and 8 anchor points. Use llm_domain or llm_default; these are synthetic assumptions, "
        "not patient, expert or literature observations. Do not invent measured performance. "
        "Use only the note. Output JSON.")
    if not any(d["type"]=="categorical" for d in task["schema"]["dimensions"]):
        prompt += ("\nThere are no categorical dimensions in this task. "
                   "NEVER output a categorical token. A finite ordered grid is not categorical.")
    if is_default_note(task):
        prompt += (
            "\nFor this note output exactly two beliefs, both token=bump, sign=peak "
            "(or omit sign). One dim=learning_rate and one dim=max_depth. "
            "Do not create a belief for reg_lambda. Choose each mode and both endpoints "
            "of its ci from that dimension's grid_levels, in native units. "
            "The ci must be ascending and include the mode. "
            "Exactly one weight must equal 1.0 and the other must be strictly between 0 and 1. "
            "Choose honest provenance and overall_confidence; no invented evidence.")
    vocabulary=elicitation_vocabulary(task)
    (out/"task.json").write_text(json.dumps(task,indent=2),encoding="utf-8")
    (out/"prompt.txt").write_text(prompt,encoding="utf-8")
    (out/"schema.json").write_text(json.dumps(schema,indent=2),encoding="utf-8")
    (out/"vocabulary.txt").write_text(vocabulary,encoding="utf-8")
    client=LocalOllama(url,model,config["llm"]["seed"],timeout,context,out)
    metadata=client.metadata()
    result=elicit_belief_document(client,prompt,schema=schema,vocabulary_card_text=vocabulary,
                                  seed=client.seed,max_attempts=5,card_human_statement=False)
    raw,normalized,alpha=evaluate_document(result.document,task,native)
    attempts=[json.loads(line) for line in (out/"attempts.jsonl").read_text(encoding="utf-8").splitlines()]
    usage={"wall_seconds":sum(a["seconds"] for a in attempts),
           "prompt_tokens":sum(int((a["reply"] or {}).get("prompt_eval_count",0) or 0) for a in attempts),
           "completion_tokens":sum(int((a["reply"] or {}).get("eval_count",0) or 0) for a in attempts)}
    artifact={"version":VERSION,"task_sha256":sha(task),"upstream":identity(),
              "model":metadata,"calls":client.calls,"usage":usage,"document":result.document,
              "document_sha256":sha(result.document),"alpha":alpha,
              "pi_sha256":sha(np.round(raw,12).tolist())}
    (out/"prior.json").write_text(json.dumps(artifact,indent=2),encoding="utf-8")
    (out/"psl.json").write_text(json.dumps(result.document,indent=2),encoding="utf-8")
    return artifact

def load(config,native,path=None):
    task=task_card(config,native)
    if path is None:
        doc=manual_fixture(task)
        raw,normalized,alpha=evaluate_document(doc,task,native)
        return "hapbo_manual",doc,raw,normalized,alpha,None
    art=json.loads(Path(path).read_text(encoding="utf-8"));doc=art["document"]
    if (art["version"]!=VERSION or art["task_sha256"]!=sha(task) or art["upstream"]!=identity()
            or art["document_sha256"]!=sha(doc)):
        raise ValueError("Archive incompatible with current task or upstream code: elicit again")
    raw,normalized,alpha=evaluate_document(doc,task,native)
    if abs(alpha-art["alpha"])>1e-12 or sha(np.round(raw,12).tolist())!=art["pi_sha256"]:
        raise ValueError("Archive compilation differs")
    return "hapbo_llm",doc,raw,normalized,alpha,art
