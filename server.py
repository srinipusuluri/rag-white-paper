"""FastAPI server: REST API + static UI.  Run:  .venv/bin/python server.py"""
import json, os, threading, time, uuid
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Any

from rag.config import RAGConfig, SCHEMA, PRESETS, RAG_TYPES
from rag.pipeline import RAGPipeline
from rag.evaluate import evaluate, benchmark
from rag import report as rpt

ROOT = Path(__file__).parent
SAMPLE = ROOT / "data" / "sample"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

app = FastAPI(title="RAG Lab")
pipe = RAGPipeline()
state = {"eval": [], "jobs": {}}


def load_sample():
    docs = {p.name: p.read_text() for p in sorted(SAMPLE.glob("*.md"))}
    pipe.set_docs(docs)
    state["eval"] = json.loads((ROOT / "data" / "sample_eval.json").read_text())


load_sample()


class Cfg(BaseModel):
    config: dict = {}


class QueryReq(BaseModel):
    query: str
    config: dict = {}
    rag_types: list[str] | None = None


class EvalReq(BaseModel):
    config: dict = {}
    with_generation: bool = False
    detail: bool = False


class BenchReq(BaseModel):
    config: dict = {}
    rag_types: list[str] = RAG_TYPES
    sweep: dict[str, list[Any]] = {}
    with_generation: bool = False
    use_presets: bool = True


class TextDoc(BaseModel):
    doc_id: str
    text: str


@app.exception_handler(Exception)
async def err(_, e):
    return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)


@app.get("/api/schema")
def schema():
    return {"schema": SCHEMA, "defaults": RAGConfig().to_dict(), "presets": PRESETS, "rag_types": RAG_TYPES}


@app.get("/api/docs")
def docs():
    return [{"doc_id": k, "chars": len(v), "preview": v[:160]} for k, v in pipe.docs.items()]


@app.post("/api/docs/text")
def add_text(d: TextDoc):
    pipe.add_doc(d.doc_id, d.text)
    return {"ok": True}


@app.post("/api/docs/upload")
async def upload(files: list[UploadFile] = File(...)):
    for f in files:
        raw = await f.read()
        if f.filename.lower().endswith(".pdf"):
            import io
            from pypdf import PdfReader
            text = "\n\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(raw)).pages)
        else:
            text = raw.decode("utf-8", "ignore")
        pipe.add_doc(f.filename, text)
    return {"ok": True, "n": len(pipe.docs)}


@app.delete("/api/docs/{doc_id}")
def del_doc(doc_id: str):
    pipe.remove_doc(doc_id)
    return {"ok": True}


@app.post("/api/docs/sample")
def sample():
    load_sample()
    return {"ok": True, "n": len(pipe.docs)}


@app.get("/api/eval-set")
def get_eval():
    return state["eval"]


@app.put("/api/eval-set")
def put_eval(items: list[dict]):
    state["eval"] = items
    return {"ok": True, "n": len(items)}


@app.post("/api/chunks")
def chunks(r: Cfg):
    cfg = RAGConfig.from_dict(r.config)
    b = pipe.bundle(cfg)
    return {"stats": pipe.index_stats(cfg), "chunks": [{"id": c.id, "doc_id": c.doc_id, "index": c.index, "text": c.text,
                                                        "parent": c.parent_text} for c in b.chunks]}


@app.post("/api/index")
def index(r: Cfg):
    return pipe.index_stats(RAGConfig.from_dict(r.config))


@app.post("/api/query")
def query(r: QueryReq):
    cfg = RAGConfig.from_dict(r.config)
    if r.rag_types:
        out = {}
        for t in r.rag_types:
            c = RAGConfig.from_dict({**cfg.to_dict(), **PRESETS.get(t, {"rag_type": t})})
            try:
                out[t] = pipe.query(r.query, c)
            except Exception as e:
                out[t] = {"error": str(e)}
        return {"compare": out}
    return pipe.query(r.query, cfg)


@app.post("/api/eval")
def run_eval(r: EvalReq):
    if not state["eval"]:
        raise HTTPException(400, "no evaluation set loaded")
    return evaluate(pipe, state["eval"], RAGConfig.from_dict(r.config), r.with_generation, r.detail)


@app.post("/api/benchmark")
def run_bench(r: BenchReq):
    if not state["eval"]:
        raise HTTPException(400, "no evaluation set loaded")
    jid = uuid.uuid4().hex[:8]
    job = state["jobs"][jid] = {"done": 0, "total": 1, "status": "running", "rows": None}
    base = {**RAGConfig().to_dict(), **r.config}

    def prog(d, t):
        job["done"], job["total"] = d, t

    def work():
        try:
            rows = benchmark(pipe, state["eval"], base, r.rag_types, r.sweep, r.with_generation, prog, r.use_presets)
            job["rows"] = rows
            (RESULTS / f"bench_{jid}.json").write_text(json.dumps(rows, indent=1))
            job["status"] = "done"
        except Exception as e:
            job["status"], job["error"] = "error", f"{type(e).__name__}: {e}"

    threading.Thread(target=work, daemon=True).start()
    return {"job": jid}


@app.get("/api/benchmark/{jid}")
def bench_status(jid: str):
    j = state["jobs"].get(jid)
    if not j:
        raise HTTPException(404, "unknown job")
    return j


class ReportReq(BaseModel):
    rows: list[dict]


@app.post("/api/report")
def report(r: ReportReq):
    meta = {"n_docs": len(pipe.docs), "n_questions": len(state["eval"])}
    return {"markdown": rpt.full_report(r.rows, meta), "latex": rpt.to_latex(r.rows), "csv": rpt.to_csv(r.rows),
            "table_md": rpt.to_markdown_table(r.rows)}


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 8000)))
