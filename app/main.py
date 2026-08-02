from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

from app.api import routes_upload, routes_chat
from app.core.vector_store import list_documents

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="Local Document Intelligence RAG API",
    description=(
        "A fully local Retrieval-Augmented Generation (RAG) system. "
        "Upload PDFs, index them, and query them using extractive AI."
    ),
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")

app.include_router(routes_upload.router)
app.include_router(routes_chat.router)


@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.get("/chat")
async def chat_page(request: Request):
    return templates.TemplateResponse(request, "chat.html")


@app.get("/health", tags=["system"])
async def health_check():
    """Health check endpoint — returns system status and indexed document count."""
    docs = list_documents()
    return {
        "status": "ok",
        "indexed_documents": len(docs),
        "document_names": list(docs.keys()),
    }