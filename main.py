from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse


app = FastAPI(title="鞋子模型训练")
home_page = Path(__file__).with_name("index.html")


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return home_page.read_text(encoding="utf-8")
