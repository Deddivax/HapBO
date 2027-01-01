"""Small integration suite; HTTP fixtures are handwritten, not Qwen outputs."""
import copy
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
import numpy as np
from src import problem, models, knowledge
from src.upstream import compile_prior, BayesianOptimization
from scripts.run import episode,run

CONFIG=json.loads((Path(__file__).resolve().parents[1]/"configs/base.json").read_text())

class TestStudy(unittest.TestCase):
    def setUp(self):
        self.c=copy.deepcopy(CONFIG)
        self.native,self.Z=models.hyper_grid(self.c)

    def test_world_and_grid(self):
        self.assertEqual(len(problem.regimen_grid()),132)
        self.assertEqual(len(self.native),27)
        self.assertTrue(np.all((self.Z>=0)&(self.Z<=1)))
        for g in problem.GROUPS:
            X,N,J=problem.population_features(self.c,g)
            values=problem.group_average(problem.responses(X,self.c),N,J)
            self.assertEqual(values.shape,(132,2))
            self.assertTrue(np.isfinite(values).all())
            self.assertTrue(np.any(values[:,1]<=.12))
        self.assertIsNone(problem.candidate_choice(np.array([[.4,.8]]),.12))

    def test_official_compiler_and_lock(self):
        task=knowledge.task_card(self.c,self.native)
        doc=knowledge.manual_fixture(task)
        raw,pi,a=knowledge.evaluate_document(doc,task,self.native)
        official=compile_prior(doc)
        np.testing.assert_array_equal(raw,official.pi(self.native))
        self.assertEqual(a,official.alpha)
        self.assertEqual(pi.min(),0)
        self.assertEqual(pi.max(),1)
        bad=copy.deepcopy(doc);bad["schema"]["objective"]="minimize"
        with self.assertRaises(ValueError):
            knowledge.evaluate_document(bad,task,self.native)
        bad=copy.deepcopy(doc);bad["beliefs"][0]["provenance"]="literature"
        with self.assertRaises(ValueError):
            knowledge.evaluate_document(bad,task,self.native)

    def test_upstream_bo_budget_paired_and_alpha_zero(self):
        self.c["hpo"]["budget"]=4
        calls=[]
        def evaluate(i):
            calls.append(i);return {"loss":abs(i-12)/100}
        initial=[2,10]
        a=episode(self.c,self.Z,evaluate,"ei",42,initial)
        b=episode(self.c,self.Z,evaluate,"guided",42,initial,np.linspace(0,1,len(self.Z)),0.)
        self.assertEqual([r["index"] for r in a],[r["index"] for r in b])
        self.assertEqual(len(set(calls[:4])),4)
        self.assertEqual(len(calls),8)
        # Raw EI vs shaped EI at same history.
        b=episode(self.c,self.Z,evaluate,"guided",42,initial,np.linspace(0,1,len(self.Z)),.6)
        for row in b[2:]:
            self.assertAlmostEqual(row["shaped_ei"],row["raw_ei"]*(.4+.6*row["index"]/26))

    def test_real_http_contract_then_offline_run(self):
        task=knowledge.task_card(self.c,self.native)
        doc=knowledge.manual_fixture(task)
        calls=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def deliver(self,v):
                content=json.dumps(v).encode()
                self.send_response(200);self.send_header("Content-Length",str(len(content)))
                self.send_header("Content-Type","application/json");self.end_headers();self.wfile.write(content)
            def do_GET(self):
                if self.path=="/api/tags":
                    self.deliver({"models":[{"name":"fixture:0","digest":"test-only"}]})
                elif self.path=="/api/version":
                    self.deliver({"version":"fixture"})
                else:
                    self.send_error(404)
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append(body)
                if len(calls)==1:
                    assert body["format"]["properties"]["schema"]["const"]==task["schema"]
                    response=copy.deepcopy(doc);response["schema"]["objective"]="minimize"
                else:
                    assert body["format"]=="json"
                    response=doc
                self.deliver({"done":True,"done_reason":"stop",
                              "message":{"content":json.dumps(response)},"eval_count":100})
        server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/"prior"
            try:
                art=knowledge.elicit(self.c,self.native,self.Z,out,model="fixture:0",timeout=10,
                                     url=f"http://127.0.0.1:{server.server_port}")
                self.assertEqual(art["calls"],2)
                self.assertEqual(len((out/"attempts.jsonl").read_text().splitlines()),2)
            finally:
                server.shutdown();server.server_close();thread.join()
            # Stop the service before BO, test held-out workflow.
            c=copy.deepcopy(self.c);c["hpo"].update(seeds=[1001],budget=4);c["data"]["sizes"]=[200,100,100]
            result=Path(td)/"run"
            run(c,result,out/"prior.json")
            m=json.loads((result/"manifest.json").read_text())
            self.assertEqual(m["status"],"complete")
            self.assertEqual(m["prior_source"],"hapbo_llm")
            self.assertEqual(m["logical_hpo_queries"],12)
            self.assertEqual(m["in_loop_llm_calls"],0)
            self.assertTrue((result/"dose_choices.csv").exists())
            bad=copy.deepcopy(art);bad["document"]["trust"]["overall_confidence"]="high"
            (out/"bad.json").write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                knowledge.load(c,self.native,out/"bad.json")
            # Exercise notebook with the fixture campaign if optional deps installed.
            try:
                import pandas,matplotlib
            except ImportError:
                return
            matplotlib.use("Agg")
            nb=json.loads((Path(__file__).resolve().parents[1]/"notebooks/demo.ipynb").read_text())
            ctx={"display":lambda *args:None}
            for cell in nb["cells"]:
                if cell["cell_type"]=="code":
                    src="".join(cell["source"]).replace('out = root / "results" / "demo"',f"out = Path({str(result)!r})")
                    exec(compile(src,"demo.ipynb","exec"),ctx)
            ctx["plt"].close("all")

if __name__=="__main__":
    unittest.main()
