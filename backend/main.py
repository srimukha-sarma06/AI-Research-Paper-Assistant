from fastapi import FastAPI

from backend.routes import arxiv, query, summary, youtube

app = FastAPI(title="AI Research Paper Assistant")

# One router per task
for module in (summary, query, arxiv, youtube):
    app.include_router(module.router)


@app.get("/health")
async def health():
    return {"status": "ok"}
