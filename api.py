"""The web app: the idea interview with its patent check, and the knowledge base endpoints.

    python api.py

Then open http://127.0.0.1:8000 for the chat page (see elicitation.py), or
http://127.0.0.1:8000/docs to see and try every endpoint. It has no
password, so it only accepts connections from this computer.
"""

import sqlite3
import sys
import tempfile
import threading
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import FastAPI, HTTPException, Path as InPath, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

import elicitation
import ideas
import knowledge
from models import ModelError, protect_window, without_surrogates

HOST, PORT = '127.0.0.1', 8000
MAX_REQUEST_BYTES = 10_000_000

app = FastAPI(title='No Idea: interview, patent check and knowledge base')
app.include_router(elicitation.router)
# Stops websites open in your browser from reaching this service under another name.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1', 'localhost'])


class Guard:
    """Refuses requests that another website made through the user's browser, and huge ones.

    Browsers say where a request comes from. Programs such as curl don't, and are allowed.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        headers = {name.decode('latin-1'): value.decode('latin-1') for name, value in scope['headers']}
        origin, size = headers.get('origin'), headers.get('content-length', '0')
        # Following a link to the chat page itself is fine.
        elsewhere = headers.get('sec-fetch-site') in ('cross-site', 'same-site') and scope['path'] != '/'
        if elsewhere or origin and origin != f'http://{headers.get("host")}':
            refusal = JSONResponse({'detail': 'Requests from other websites are refused.'}, status_code=403)
            return await refusal(scope, receive, send)
        if not size.isdecimal() or int(size[:20]) > MAX_REQUEST_BYTES:
            return await JSONResponse({'detail': 'The request is too big.'}, status_code=413)(scope, receive, send)

        received = 0
        async def counted():   # the length may be missing
            nonlocal received
            message = await receive()
            received += len(message.get('body', b''))
            if received > MAX_REQUEST_BYTES:
                raise HTTPException(413, 'The request is too big.')
            return message
        await self.app(scope, counted, send)


app.add_middleware(Guard)

Text = Annotated[str, Field(min_length=1, max_length=2000, pattern=r'\S')]
Limit = Annotated[int, Field(ge=1, le=50)]


class Question(BaseModel):
    question: Text
    limit: Limit = 8
    kinds: list[str] | None = None


class Claim(BaseModel):
    claim: Text
    limit: Limit = 12
    kinds: list[str] | None = None


class Document(BaseModel):
    kind: Text
    source: Text
    title: Text
    text: str = Field(min_length=1, max_length=knowledge.MAX_TEXT_CHARS, pattern=r'\S')
    details: dict = {}


@app.exception_handler(ModelError)
def model_failed(request: Request, error: ModelError):
    return JSONResponse({'detail': f'The AI model failed: {error}'}, status_code=502)


@app.exception_handler(RequestValidationError)
def request_refused(request: Request, error: RequestValidationError):
    # The standard answer repeats the input, which fails when the input can't be sent as JSON.
    problems = '; '.join(f'{".".join(map(str, item["loc"][1:]))}: {item["msg"]}' for item in error.errors()[:5])
    return JSONResponse({'detail': without_surrogates(problems)[:1000]}, status_code=422)


@app.exception_handler(sqlite3.Error)
def database_failed(request: Request, error: sqlite3.Error):
    return JSONResponse({'detail': f'The database could not be used: {error}'}, status_code=503)


@app.get('/search')
def search(q: Annotated[str, Query(min_length=1, max_length=2000)],
           limit: Annotated[int, Query(ge=1, le=50)] = 8,
           kind: Annotated[list[str] | None, Query()] = None,
           max_age_days: Annotated[float | None, Query(ge=0, le=36500)] = None):
    """The stored passages that fit best. Fast: uses no AI model credits."""
    return knowledge.search(q, limit, kind, max_age_days)


@app.post('/ask')
def ask(body: Question):
    """Answer a question from the stored sources, with citations."""
    return knowledge.answer(body.question, body.limit, body.kinds)


@app.post('/verify')
def verify(body: Claim):
    """Check a claim against the stored sources, with checked quotes."""
    return knowledge.verify(body.claim, body.limit, body.kinds)


@app.post('/documents', status_code=201)
def add_document(body: Document):
    """Store a document of your own, or update it if kind and source are known."""
    try:
        return {'id': knowledge.save_documents([body.model_dump()])[0]}
    except ValueError as error:
        raise HTTPException(422, f'This document cannot be stored: {error}') from error


@app.get('/documents/{number}')
def document(number: Annotated[int, InPath(ge=1, lt=2**63)]):
    """One whole document."""
    found = knowledge.get_document(number)
    if not found:
        raise HTTPException(404, 'No such document')
    return found


@app.get('/searches')
def searches(limit: Annotated[int, Query(ge=1, le=1000)] = 50):
    """The latest searches the agent made."""
    return knowledge.recent_searches(limit)


@app.get('/stats')
def stats():
    """How much is stored."""
    return knowledge.stats()


@app.get('/export')
def export():
    """Download the whole knowledge base as a .sql file."""
    with tempfile.NamedTemporaryFile(suffix='.sql', delete=False) as file:
        path = Path(file.name)
    knowledge.export_sql(path)
    return FileResponse(path, filename='knowledge.sql', media_type='application/sql',
                        background=BackgroundTask(path.unlink, missing_ok=True))


if __name__ == '__main__':
    protect_window(sys.stdout, sys.stderr)
    knowledge.start_indexing()
    threading.Thread(target=knowledge.warm_up, daemon=True).start()
    try:
        uvicorn.run(app, host=HOST, port=PORT)
    finally:
        try:
            print(f'SAVED: {knowledge.export_sql()}')
        except (OSError, sqlite3.Error) as error:
            print(f'knowledge.sql could not be written ({error}). Everything is still in knowledge.db.')
        if ideas.DB_FILE.exists():
            ideas.write_sql_file()   # in case it could not be written when an idea was registered
