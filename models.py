"""The AI models, plus small helpers for asking them questions."""

import itertools
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA

# API keys are read from a .env file next to this script (git ignores it),
# or from environment variables. See .env.example for what it can contain.
ENV_FILE = Path(__file__).parent / '.env'
load_dotenv(ENV_FILE)

MODEL = os.environ.get('NVIDIA_MODEL') or 'nvidia/nemotron-3.5-super-vl-120b-a12b'
# A smaller model that answers while the main one refuses requests. It is less accurate, so
# reports say what it did. To do without it, give it the same name as the main model.
BACKUP_MODEL = os.environ.get('NVIDIA_BACKUP_MODEL') or 'nvidia/nemotron-3.5-lightning-30b-a3b'

MAX_PARALLEL_CALLS = 6    # model requests allowed to run at the same time
RETRY_WAITS = [3, 10, 25] # seconds to wait after each failed model request
# When the main model says we ask too often, it is left alone for a while, longer each time.
# The first waits are short: NVIDIA often refuses when it is busy, and accepts a second later.
RATE_LIMIT_WAITS = [1, 2, 3, 5, 10, 15]
# The backup takes over once the main model has refused everything for this many seconds.
# Plans and reports hold out longer, because they decide how good a search is.
PATIENCE, LONG_PATIENCE = 30, 180
GIVE_UP_AFTER = 600       # give up when no model has answered for this many seconds
MODEL_TIMEOUT = 150       # give up when the model sends nothing for this many seconds

# Check for the key before creating the models, so a missing key gives one clear message.
if not os.environ.get('NVIDIA_API_KEY'):
    sys.exit(
        f'NVIDIA_API_KEY is not set.\n'
        f'Create the file {ENV_FILE} containing this line:\n'
        f'    NVIDIA_API_KEY=nvapi-...\n'
        f'then start the program again.'
    )


class Model:
    """The main model and its backup, with the settings for one kind of task."""

    def __init__(self, thinking, patience=PATIENCE, **settings):
        def make(name, thinking):
            return ChatNVIDIA(model=name, timeout=MODEL_TIMEOUT, **settings).bind(
                chat_template_kwargs={'enable_thinking': thinking})

        self.patience = patience
        self.main = make(MODEL, thinking)
        # The backup never thinks first: that takes it many minutes for a report.
        self.backup = make(BACKUP_MODEL, False) if BACKUP_MODEL != MODEL else None


# Writes the answers and reports you see. Thinking is on: slower, but better.
assistant_model = Model(True, temperature=1, top_p=0.95, max_completion_tokens=16384)

# Short questions inside the web search steps (yes/no, pick a number). The backup is just
# as good at these, so there is no need to wait for the main model.
helper_model = Model(False, patience=0, temperature=0.1, max_completion_tokens=256)

# Structured research steps that reply with JSON (plans, scores, claim charts).
analyst_model = Model(False, temperature=0.2, max_completion_tokens=6000)

# Inventing ideas: a high temperature for variety. Thinking is off because it took
# minutes per call; the prompt makes the model work through the problem first instead.
creative_model = Model(False, temperature=1, top_p=0.95, max_completion_tokens=6000)

THINK_TAGS = re.compile(r'<think>.*?</think>', re.DOTALL)
# A wrong key, an unknown model or too long a message. Trying again won't fix these.
PERMANENT = re.compile(r'\[(400|401|402|403|404|413|422)\]')
call_slots = threading.Semaphore(MAX_PARALLEL_CALLS)
answers = Counter()       # model name -> number of replies it gave; reset for each report


class ModelError(Exception):
    """Raised when a model could not give a usable reply."""


def remove_thinking(text):
    """Drop any <think>...</think> reasoning the model included in its reply."""
    return THINK_TAGS.sub('', text or '').strip()


def without_surrogates(text):
    """Drop halves of characters, such as \\ud83d alone. They can't be saved or sent."""
    return text.encode('utf-8', 'ignore').decode('utf-8')


# Control codes in a text can retitle the window, clear it or write to the clipboard. Only colours stay.
CONTROL_CODES = re.compile(r'\x1b(?!\[[\d;]*m)|[\x00-\x08\x0b-\x1a\x1c-\x1f\x7f-\x9f]')


def protect_window(*streams):
    """Make it safe to print text from websites and the AI to these streams."""
    for stream in streams:
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(errors='replace')   # some windows can't show every alphabet
        stream.write = lambda text, write=stream.write: write(CONTROL_CODES.sub('', text))


class Reply(str):
    """The text of a reply. Its 'model' is the name of the model that wrote it."""

    def __new__(cls, pieces):
        pieces = list(pieces)
        reply = super().__new__(cls, without_surrogates(
            remove_thinking(''.join(text or '' for _, text in pieces))))
        reply.model = pieces[0][0] if pieces else MODEL
        return reply


class RateLimit:
    """What all requests together know about the main model refusing to answer."""

    def __init__(self):
        self.lock = threading.Lock()
        self.pauses = 0             # pauses since the main model last answered
        self.paused_until = 0.0     # the main model is left alone until this time
        self.refusing_since = None  # when the main model began to refuse everything
        self.silent_since = None    # when the last model stopped answering
        self.announced = set()      # what was shown on screen since the main model last answered

    def refused(self):
        """The main model refused, so leave it alone for a while."""
        with self.lock:
            now = time.time()
            self.refusing_since = self.refusing_since or now
            self.silent_since = self.silent_since or now
            # Another request may have started this pause already.
            if now >= self.paused_until and now - self.silent_since < GIVE_UP_AFTER:
                self.paused_until = now + pause_length(self.pauses)
                self.pauses += 1

    def answered(self, name):
        with self.lock:
            answers[name] += 1
            self.silent_since = None
            if name == MODEL:
                self.refusing_since, self.pauses = None, 0
                self.announced.clear()

    def announce(self, event, message):
        """Show a message once per event, not once for every request."""
        with self.lock:
            if event not in self.announced:
                self.announced.add(event)
                print(message)


rate_limit = RateLimit()


def pause_length(earlier_pauses):
    return RATE_LIMIT_WAITS[min(earlier_pauses, len(RATE_LIMIT_WAITS) - 1)]


def seconds_since(moment):
    return time.time() - moment if moment else 0


def stream_text(model, messages, patience=None):
    """Yield (model name, text) for every piece of a reply.

    When the main model says we ask too often, this waits and tries again. Once it has
    refused everything for 'patience' seconds, the backup answers instead.
    """
    patience = model.patience if patience is None else patience
    backup, backup_failures, refused, waiting_since = model.backup, 0, False, None
    while True:
        pause = rate_limit.paused_until - time.time()
        # The second test is for a request that is refused again and again while others pass.
        waited_enough = (seconds_since(rate_limit.refusing_since) >= patience
                         or seconds_since(waiting_since) >= LONG_PATIENCE)
        if backup and waited_enough and (refused or pause > 0):
            name, chosen = BACKUP_MODEL, backup
            rate_limit.announce('backup', f'  (NVIDIA limits the main model; the smaller '
                                          f'{BACKUP_MODEL} answers until it recovers)')
        else:
            name, chosen = MODEL, model.main
            if pause > 0:
                rate_limit.announce(rate_limit.paused_until,
                                    f'  (NVIDIA limits our requests; waiting {pause:.0f}s)')
                time.sleep(pause)

        started = False
        try:
            for chunk in chosen.stream(messages):
                started = True
                yield name, chunk.content
            rate_limit.answered(name)
            return
        except Exception as error:
            refused = name == MODEL and '[429]' in str(error)
            if started or (name == MODEL and not refused):
                raise
            if refused:
                rate_limit.refused()
                waiting_since = waiting_since or time.time()
                if backup:
                    continue
            elif PERMANENT.search(str(error)):
                backup = None   # it can't handle this request, so wait for the main model
            else:
                time.sleep(pause_length(backup_failures))   # it is busy as well
                backup_failures += 1
            # Give up when the models that could answer this have all been silent for too long.
            silent_since = rate_limit.silent_since if backup else rate_limit.refusing_since
            if seconds_since(silent_since) >= GIVE_UP_AFTER:
                raise


def wait_to_retry(error, attempt):
    """Wait before repeating a failed request. Returns False when repeating is no use."""
    # stream_text has already waited long enough for "too many requests" (429).
    if PERMANENT.search(str(error)) or '[429]' in str(error) or attempt >= len(RETRY_WAITS):
        return False
    time.sleep(RETRY_WAITS[attempt])
    return True


def ask(model, instructions, message, patience=None):
    """Send one message to a model and return its Reply, retrying failures."""
    messages = [
        {'role': 'system', 'content': instructions},
        {'role': 'user', 'content': message},
    ]
    for attempt in itertools.count():
        try:
            with call_slots:
                # Streaming keeps long replies from being mistaken for a hang.
                return Reply(stream_text(model, messages, patience))
        except Exception as error:
            if not wait_to_retry(error, attempt):
                raise ModelError(f'{MODEL}: {error}') from error


def ask_helper(instructions, message):
    return ask(helper_model, instructions, message)


def wrap_lists(text):
    """Add the outer brackets the model forgot: "a": ["b"], ["c"] should be [["b"], ["c"]].

    Sometimes it forgets only the first one, so a closing bracket that is there is kept.
    """
    return re.sub(r'(:\s*)(\[[^][]*\](?:\s*,\s*\[[^][]*\])+)(?:\s*\])?', r'\1[\2]', text)


def close_brackets(text):
    """Add closing brackets the model forgot, such as the } in [{"a": 1]."""
    fixed, waiting, in_string, escaped = [], [], False, False
    for character in text:
        if in_string:
            in_string = escaped or character != '"'
            escaped = character == '\\' and not escaped
        elif character == '"':
            in_string = True
        elif character in '{[':
            waiting.append('}' if character == '{' else ']')
        elif character in '}]' and character in waiting:
            while waiting.pop() != character:
                fixed.append('}' if character == ']' else ']')
        fixed.append(character)
    return ''.join(fixed + waiting[::-1])


def add_quotes(text):
    """Add the quotes the model forgot around a text value, such as "a": some words."""
    return re.sub(r'^(\s*"\w+":\s*)(?!(?:true|false|null)\b)([^\W\d].*?)"?(,?)[ \t]*$',
                  lambda match: match[1] + json.dumps(match[2]) + match[3], text, flags=re.MULTILINE)


def ask_json(instructions, message, model=analyst_model, patience=None):
    """Ask a question whose reply must be a JSON object, and return it as a dict.

    'answered_by' is added to it, with the name of the model that replied.
    """
    for _attempt in range(3):
        reply = ask(model, instructions, message, patience)
        text = reply[reply.find('{'):reply.rfind('}') + 1]
        wrapped = wrap_lists(text)
        for fixed in (text, wrapped, close_brackets(wrapped), close_brackets(add_quotes(wrapped))):
            try:
                data = json.loads(fixed, strict=False)
                if isinstance(data, dict):
                    data = json.loads(without_surrogates(json.dumps(data, ensure_ascii=False)))
                    return {**data, 'answered_by': reply.model}
            except (ValueError, RecursionError):
                pass
    raise ModelError('the model did not reply with valid JSON')


def stream_reply(messages, patience=None):
    """Print the assistant model's reply as it arrives, and return it as a Reply."""
    print('(thinking, this can take a minute or two)\n')
    for attempt in itertools.count():
        pieces = []
        try:
            for piece in stream_text(assistant_model, messages, patience):
                print(piece[1] or '', end='', flush=True)
                pieces.append(piece)
            break
        except Exception as error:
            # Once part of the answer is on screen, starting over would confuse.
            if any((text or '').strip() for _, text in pieces):
                raise ModelError(f'the reply was cut off: {error}') from error
            if not wait_to_retry(error, attempt):
                raise ModelError(f'{MODEL}: {error}') from error
    print('\n')
    # Reply leaves reasoning out, so it isn't re-sent with the conversation on every turn.
    return Reply(pieces)
