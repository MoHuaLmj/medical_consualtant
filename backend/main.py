# backend/main.py
from fastapi import FastAPI
from backend.api.consult import ConsultRequest, ConsultResponse, handle_consult, build_graph

app = FastAPI(title="智能医疗问诊助手", version="0.1.0")


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "medical-consultant"}


@app.post("/api/consult", response_model=ConsultResponse)
async def consult(request: ConsultRequest):
    graph = build_graph()
    return await handle_consult(request, graph)


@app.get("/api/history")
async def history():
    return {"sessions": []}
