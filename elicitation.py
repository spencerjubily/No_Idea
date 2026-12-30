"""The idea interview: turns a rough idea into a specification and has it checked.

These are the endpoints behind the chat page in frontend/index.html; api.py serves both.

  1. The page sends the whole chat to POST /chat and gets the next question back.
     Nothing is remembered here, so chats can't mix and survive a restart.
  2. When the idea is clear, the reply is 'finished' and holds the 'specification'.
  3. The page sends that to POST /ideas/check. The check (see ideas.py) can take several
     minutes, so it runs in the background; GET /ideas/check/{id} tells how it is going.
  4. An existing idea is refused with a question, and the interview goes on from there.
     A new one gets a code; GET /ideas/{code} shows it.
"""

import base64
import hashlib
import re
import sqlite3
import threading
import traceback
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

import ideas
import sys_msgs
from models import ModelError, ask, helper_model
from patent_sources import SourceError

PAGE = Path(__file__).parent / 'frontend' / 'index.html'
MAX_RUNNING = 2     # checks that run at the same time; more would only wait for the same services
MAX_WAITING = 5     # checks that may be waiting or running at the same time
MAX_FINISHED = 200  # results that are kept for pages that come back later
TRANSCRIPT_START, TRANSCRIPT_END = 15_000, 45_000   # what the model reads of a very long interview

GREETING = 'Hey! Welcome to No Idea. Tell me your idea and we will shape it into an MVP.'
OFF_TOPIC = ('I am focused on turning your idea into an MVP requirements specification. '
             'Please share your idea or answer the current question.')
FALLBACK_QUESTION = 'What specific actions or features must users be able to use in the first version?'

# Messages that steer the chat and say nothing about the idea. The page has the same list.
CONTROL_MESSAGES = {
    'hello', 'hi', 'hey', 'hlo', 'helo', 'hii', 'done', 'finish', 'finished', 'complete', 'completed',
    'generate requirements', 'give me the requirements', 'create the requirements specification',
}

router = APIRouter()


# ---------------------------------------------------------------------------
# Interview
# ---------------------------------------------------------------------------

class Message(BaseModel):
    role: Literal['user', 'bot']
    text: str = Field(max_length=100_000)


class Chat(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=2000)


def is_control(text):
    return text.strip().lower().rstrip('.!?') in CONTROL_MESSAGES


def next_message(messages):
    """Continue the interview. Returns (reply, None), or (text, specification) when it is complete."""
    if not any(message.role == 'user' and message.text.strip() and not is_control(message.text)
               for message in messages):
        return GREETING, None

    reply = ask(helper_model, sys_msgs.interview_msg, f'INTERVIEW SO FAR:\n{transcript(messages)}').strip()
    kind, _, question = reply.partition(':')
    kind, question = kind.strip().upper(), question.strip()
    if kind == 'READY':
        specification = ideas.write_specification(transcript(messages))
        return f'Here is your specification:\n\n{ideas.describe(specification)}', specification
    if kind == 'OFF-TOPIC':
        return OFF_TOPIC, None
    if kind != 'ASK':
        question = reply   # the model forgot the label
    return (question if '?' in question else FALLBACK_QUESTION), None


def transcript(messages):
    """The chat as text. The questions stay in, because an answer like "yes" needs them."""
    text = '\n'.join(f'{"USER" if message.role == "user" else "INTERVIEWER"}: {message.text.strip()}'
                     for message in messages if message.text.strip())
    if len(text) > TRANSCRIPT_START + TRANSCRIPT_END:
        # The idea is at the start and the latest answers are at the end.
        text = f'{text[:TRANSCRIPT_START]}\n[...]\n{text[-TRANSCRIPT_END:]}'
    return text


@router.get('/', include_in_schema=False)
def page():
    text = PAGE.read_text(encoding='utf-8')
    # The browser runs only the script that is in the file, never one that got into a message.
    scripts = ' '.join(f"'sha256-{base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()}'"
                       for script in re.findall(r'<script>(.*?)</script>', text, re.DOTALL))
    return HTMLResponse(text, headers={
        'Content-Security-Policy': (
            f"default-src 'none'; script-src {scripts}; connect-src 'self'; img-src 'self' data:; "
            "style-src 'unsafe-inline' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
        'X-Content-Type-Options': 'nosniff', 'Referrer-Policy': 'no-referrer'})


@router.post('/chat')
def chat(body: Chat):
    """The next interview message. When 'finished', send 'specification' to POST /ideas/check."""
    message, specification = next_message(body.messages)
    return {'message': message, 'finished': bool(specification), 'specification': specification}


# ---------------------------------------------------------------------------
# Checking an idea, in the background
# ---------------------------------------------------------------------------

class Idea(BaseModel):
    specification: dict
    owner: str = Field(min_length=8, max_length=100, description='A secret id that stays the same for one user')


jobs = {}                            # id -> {status, result, error}
jobs_lock = threading.Lock()
turns = threading.Semaphore(MAX_RUNNING)


def run_check(job, specification, owner):
    with turns:
        job['status'] = 'running'
        try:
            job.update(result=ideas.check_idea(specification, owner), status='done')
        except (ModelError, SourceError) as error:
            job.update(error=str(error), status='failed')
        except sqlite3.Error as error:
            job.update(error=f'The database could not be used: {error}', status='failed')
        except Exception as error:   # the page must not wait forever
            traceback.print_exc()
            job.update(error=f'Unexpected problem ({type(error).__name__})', status='failed')


@router.post('/ideas/check', status_code=202)
def start_check(body: Idea):
    """Check whether an idea is new, and register it if so. Can take several minutes."""
    try:
        specification = ideas.tidy_specification(body.specification)
    except ModelError as error:
        raise HTTPException(422, 'The specification needs a title, a summary and features.') from error
    number = uuid4().hex
    with jobs_lock:
        finished = [key for key, job in jobs.items() if job['status'] in ('done', 'failed')]
        if len(jobs) - len(finished) >= MAX_WAITING:
            raise HTTPException(429, 'Too many ideas are waiting. Try again later.')
        for key in finished[:-MAX_FINISHED]:
            del jobs[key]
        jobs[number] = {'status': 'waiting', 'result': None, 'error': None}
    threading.Thread(target=run_check, args=(jobs[number], specification, body.owner), daemon=True).start()
    return {'id': number}


@router.get('/ideas/check/{number}')
def check_status(number: str):
    """How a check is going: waiting, running, done (with 'result') or failed (with 'error')."""
    job = jobs.get(number)
    if not job:
        raise HTTPException(404, 'No such check. The server may have been restarted.')
    return job


@router.get('/ideas/{code}')
def registered_idea(code: str):
    """A registered idea, for someone who knows its code."""
    found = ideas.read_ideas(code.strip().upper())
    if not found:
        raise HTTPException(404, 'No idea has this code.')
    return {name: found[0][name] for name in ('code', 'title', 'specification', 'whats_new', 'registered_at')}
