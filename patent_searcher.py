"""A terminal research assistant for patent search, ideation and web questions.

Each message you type goes one of three ways:
  - Patent search: a deep prior-art search that ends in a saved report.
  - Ideas: invents ideas, then checks the best ones against patents.
  - Anything else: a normal chat answer, with a quick web search if needed.

The program chooses by itself. To choose yourself, start the message with
/patent, /ideas, /web or /chat. Two more commands use what earlier searches
found: /recall answers a question from it, and /verify checks a claim.

The research itself is in research.py, patents and papers are fetched in
patent_sources.py, the models are set up in models.py, and all prompts are in
sys_msgs.py. Everything found is remembered by knowledge.py. This file has the chat loop and the quick web search:
  1. The helper model writes a short search query.
  2. The program searches the web and asks which result looks best.
  3. It downloads that page and asks whether it answers the question,
     trying the next-best page if it doesn't.
"""

import ipaddress
import json
import os
import re
import sqlite3
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import requests
import trafilatura
from ddgs import DDGS
from requests.adapters import HTTPAdapter
from urllib3 import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.connection import HTTPConnection, HTTPSConnection
from urllib3.exceptions import NewConnectionError

import knowledge
import sys_msgs
from models import ModelError, ask_helper, protect_window, stream_reply, without_surrogates
from patent_sources import SourceError
from research import research_ideas, research_patents


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

MAX_RESULTS = 10          # how many search results to collect
MAX_PAGES_TO_TRY = 3      # how many pages to check before giving up
MAX_PAGE_CHARS = 12_000   # longer page text is cut off at this length
HTTP_TIMEOUT = 10         # seconds to wait for a website to respond
MAX_PAGE_BYTES = 3_000_000   # of a bigger page, only the start is read
PAGE_SECONDS = 20         # and only what arrives within this time
MAX_PAGE_TAGS = 50_000    # and no more than this; finding the text in more takes minutes
REUSE_DAYS = 1            # stored web pages younger than this can answer without a new search

# Free search engines to try, in order, when no BRAVE_API_KEY is set, and how many
# times. Yahoo sometimes shows an empty page for a search that does have results.
# Engines that fail are skipped for ENGINE_COOLDOWN seconds, so one that is
# rate-limiting us gets a rest instead of being hit again straight away.
FREE_ENGINES = {'yahoo': 2, 'duckduckgo': 1, 'brave': 1, 'mojeek': 1}
ENGINE_COOLDOWN = 300

# Some sites block requests that don't look like they come from a browser.
BROWSER_USER_AGENT = (
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
    'AppleWebKit/537.36 (KHTML, like Gecko) '
    'Chrome/124.0.0.0 Safari/537.36'
)


def is_public(address):
    """False for addresses of this computer and the local network."""
    address = ipaddress.ip_address(address.partition('%')[0])
    return (getattr(address, 'ipv4_mapped', None) or address).is_global


class PublicOnly:
    """Refuses private addresses. Search results can link or redirect to anything, and a page
    on this computer or network must not end up in an answer or in the knowledge base.

    The address is checked once connected, before anything is sent, so a misleading name
    or a redirect makes no difference.
    """

    def _new_conn(self):
        connection = super()._new_conn()
        address = connection.getpeername()[0]
        if not is_public(address):
            connection.close()
            raise NewConnectionError(self, f'{address} is not a public address')
        return connection


class PublicHTTP(PublicOnly, HTTPConnection):
    pass


class PublicHTTPS(PublicOnly, HTTPSConnection):
    pass


class PublicAdapter(HTTPAdapter):
    def init_poolmanager(self, *arguments, **options):
        super().init_poolmanager(*arguments, **options)
        self.poolmanager.pool_classes_by_scheme = {
            'http': type('Pool', (HTTPConnectionPool,), {'ConnectionCls': PublicHTTP}),
            'https': type('Pool', (HTTPSConnectionPool,), {'ConnectionCls': PublicHTTPS})}


# One shared session reuses connections, which makes repeated requests faster.
http = requests.Session()
http.mount('http://', PublicAdapter())
http.mount('https://', PublicAdapter())
http.headers['User-Agent'] = BROWSER_USER_AGENT


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def means_yes(reply):
    """True if the reply starts with 'True' (ignoring quotes, dots and case)."""
    return reply.strip().strip('"\'.').lower().startswith('true')


def read_index(reply):
    """Get the number from a reply like {"best_index": 3, ...} or just "3".

    Returns None if the reply doesn't contain a usable number.
    """
    json_match = re.search(r'\{.*\}', reply, re.DOTALL)
    try:
        if json_match:
            return int(json.loads(json_match.group(0))['best_index'])
        return int(reply)
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
        return None


# ---------------------------------------------------------------------------
# Web search
# ---------------------------------------------------------------------------

# How searching works, most reliable first:
#   1. If BRAVE_API_KEY is set, use the official Brave Search API. It has a
#      real quota (free tier available) and doesn't get bot-blocked.
#   2. Otherwise, try the free engines in FREE_ENGINES one by one until one
#      returns results, skipping any that failed recently.
#   3. Either way, remember results so the same query is never searched twice.

class SearchError(Exception):
    """Raised when no search option could return results."""


search_cache = {}       # query -> results
engine_resting = {}     # engine name -> time it can be tried again


def search_web_results(query):
    """Return a list of {title, link, snippet} results for the query.

    Raises SearchError if every search option fails.
    """
    if query in search_cache:
        return search_cache[query]

    if os.environ.get('BRAVE_API_KEY'):
        results = search_brave_api(query)
    else:
        results = search_free_engines(query)

    search_cache[query] = results
    return results


def search_brave_api(query):
    """Search with the official Brave Search API (needs BRAVE_API_KEY)."""
    try:
        response = http.get(
            'https://api.search.brave.com/res/v1/web/search',
            params={'q': query, 'count': MAX_RESULTS},
            headers={'X-Subscription-Token': os.environ['BRAVE_API_KEY'],
                     'Accept': 'application/json'},
            timeout=HTTP_TIMEOUT,
        )
        response.raise_for_status()
        return [
            {'title': str(item.get('title') or ''),
             'link': item['url'],
             'snippet': str(item.get('description') or 'No description available')}
            for item in response.json().get('web', {}).get('results', [])
            if str(item['url']).startswith(('http://', 'https://'))
        ]
    except (requests.RequestException, AttributeError, KeyError, TypeError, ValueError) as error:
        raise SearchError(f'Brave Search API failed: {error}') from error


def search_free_engines(query):
    """Try each free engine in turn and return the first useful results."""
    awake = [engine for engine in FREE_ENGINES if time.time() >= engine_resting.get(engine, 0)]
    # If all of them failed recently, trying them again is better than giving up.
    for engine in awake or FREE_ENGINES:
        for _attempt in range(FREE_ENGINES[engine]):
            try:
                raw_results = DDGS(timeout=HTTP_TIMEOUT).text(
                    query, max_results=MAX_RESULTS, backend=engine)
                # Some engines return redirect links that can't be opened; drop them.
                results = [
                    {'title': str(item.get('title') or ''),
                     'link': item['href'],
                     'snippet': str(item.get('body') or 'No description available')}
                    for item in raw_results
                    if str(item.get('href')).startswith(('http://', 'https://'))
                ]
            except Exception:   # the library raises many kinds of errors
                results = []
            if results:
                print(f'SEARCHED WITH: {engine}')
                engine_resting.pop(engine, None)
                return results

        print(f'{engine} gave no usable results; resting it for {ENGINE_COOLDOWN}s')
        engine_resting[engine] = time.time() + ENGINE_COOLDOWN

    raise SearchError('every search engine failed or is resting')


# ---------------------------------------------------------------------------
# Reading web pages
# ---------------------------------------------------------------------------

def download_page_text(url):
    """Download a web page and return its main text, or None if that fails."""
    try:
        with http.get(url, timeout=HTTP_TIMEOUT, stream=True) as response:
            response.raise_for_status()
            page, deadline = b'', time.time() + PAGE_SECONDS
            while len(page) < MAX_PAGE_BYTES and time.time() < deadline:
                piece = response.raw.read1(65536, decode_content=True)
                if not piece:
                    break
                page += piece
        page = b'<'.join(page[:MAX_PAGE_BYTES].split(b'<', MAX_PAGE_TAGS)[:MAX_PAGE_TAGS])
        if 'charset' in response.headers.get('Content-Type', '').lower():
            page = page.decode(response.encoding, 'replace')   # otherwise trafilatura finds out
        text = trafilatura.extract(page, include_formatting=True, include_links=True)
    except Exception:
        return None

    if text and len(text) > MAX_PAGE_CHARS:
        text = text[:MAX_PAGE_CHARS] + '\n[...truncated]'
    return text


def format_results(results):
    """Turn search results into a numbered list (starting at 0) for the model."""
    return '\n'.join(
        f'{number}. {result["title"]}\n   URL: {result["link"]}\n   {result["snippet"]}'
        for number, result in enumerate(results)
    )


# ---------------------------------------------------------------------------
# Search steps (each one asks the helper model a single question)
# ---------------------------------------------------------------------------

def needs_search(question):
    """Ask whether the question needs a web search to be answered well."""
    reply = ask_helper(sys_msgs.search_or_not_agent, question)
    print(f'NEEDS SEARCH: {reply}')
    return means_yes(reply)


def write_search_query(question):
    """Ask for a short search query. Returns '' if the model gave nothing."""
    reply = ask_helper(sys_msgs.query_msg, f'CREATE A SEARCH QUERY FOR THIS PROMPT:\n{question}')
    first_line = reply.splitlines()[0] if reply else ''
    return first_line.strip().strip('"\'')


def pick_best_result(results, question, query):
    """Ask which search result to open first. Returns its position in the list."""
    message = (
        f'RESULTS:\n{format_results(results)}\n\n'
        f'USER_PROMPT: {question}\n'
        f'SEARCH_QUERY: {query}'
    )
    for _attempt in range(2):  # one retry if the reply can't be understood
        index = read_index(ask_helper(sys_msgs.best_search_msg, message))
        if index is not None and 0 <= index < len(results):
            return index
    return 0  # fall back to the top result


def page_answers_question(page_text, question, query):
    """Ask whether the page text contains what's needed to answer the question."""
    message = (
        f'PAGE_TEXT: {page_text}\n'
        f'USER_PROMPT: {question}\n'
        f'SEARCH_QUERY: {query}'
    )
    return means_yes(ask_helper(sys_msgs.contains_data_msg, message))


def recall_pages(question):
    """Recently stored web passages, if they answer the question. Otherwise None."""
    try:
        passages = knowledge.search(question, limit=6, kinds=['web'], max_age_days=REUSE_DAYS)
    except sqlite3.Error as error:
        print(f'(could not read the knowledge base: {error})')
        return None
    text = knowledge.list_passages(passages)
    if passages and page_answers_question(text, question, question):
        print('ANSWERED FROM THE KNOWLEDGE BASE (no new search needed)')
        return text
    return None


def search_web(question, use_stored=True):
    """Run every search step. Returns useful page text, or None if none was found."""
    stored = recall_pages(question) if use_stored else None
    if stored:
        return stored

    query = write_search_query(question)
    print(f'SEARCH QUERY: {query}')
    if not query:
        return None

    try:
        results = search_web_results(query)
    except SearchError as error:
        print(f'SEARCH FAILED: {error}')
        return None
    if not results:
        return None
    results = list(results)   # the loop below removes items; keep the cached list whole
    knowledge.remember([knowledge.web_document(result) for result in results],
                       ('web', query, 'web search'))

    # Start downloading every result page in the background now. By the time
    # the model has picked a result, its page is usually already downloaded.
    pool = ThreadPoolExecutor(max_workers=len(results))
    downloads = [pool.submit(download_page_text, result['link']) for result in results]
    pages = list(zip(results, downloads))
    try:
        for _ in range(min(MAX_PAGES_TO_TRY, len(results))):
            best = pick_best_result(results, question, query)
            # Take the chosen result out of both lists, so a retry picks a different one.
            result = results.pop(best)
            download = downloads.pop(best)

            print(f'CHECKING: {result["link"]}')
            page_text = download.result()
            if page_text and page_answers_question(page_text, question, query):
                return page_text
    finally:
        # Stop any downloads we no longer need instead of waiting for them.
        pool.shutdown(wait=False, cancel_futures=True)
        # Keep every page that has arrived, also those we didn't use.
        knowledge.remember([knowledge.web_document(result, download.result())
                            for result, download in pages
                            if download.done() and not download.cancelled() and download.result()])

    return None


# ---------------------------------------------------------------------------
# Chat loop
# ---------------------------------------------------------------------------

def add_search_results(question):
    """Search the web and return the message the assistant should receive."""
    page_text = search_web(question)
    if page_text:
        return f'SEARCH RESULT: {page_text}\n\nUSER PROMPT: {question}'
    return f'USER PROMPT:\n{question}\n\nFAILED SEARCH:\n{sys_msgs.search_failed_msg}'


def check_claim(claim):
    """Check a claim against stored sources, searching the web if they don't settle it."""
    result = knowledge.verify(claim)
    if result['verdict'] == 'not enough evidence':
        print('Stored sources do not settle this. Searching the web...')
        search_web(claim, use_stored=False)
        result = knowledge.verify(claim)
    return knowledge.describe_check(result)


COMMANDS = {'/patent': 'PATENT', '/ideas': 'IDEAS', '/web': 'WEB', '/chat': 'CHAT',
            '/recall': 'RECALL', '/verify': 'VERIFY'}


def choose_route(message, conversation):
    """Decide how to handle a message. Returns (route, message without its command)."""
    command, _, rest = message.partition(' ')
    if command.lower() in COMMANDS:
        return COMMANDS[command.lower()], rest.strip()

    recent = '\n'.join(f'{turn["role"]}: {turn["content"][:600]}' for turn in conversation[1:][-4:])
    reply = ask_helper(sys_msgs.route_msg, f'CONVERSATION:\n{recent}\n\nLAST MESSAGE:\n{message}')
    for route in ('PATENT', 'IDEAS'):
        if reply.upper().startswith(route):
            return route, message
    return ('WEB' if needs_search(message) else 'CHAT'), message


def respond(message, conversation):
    """Answer one message, adding it and the answer to the conversation."""
    route, message = choose_route(message, conversation)
    if not message:
        print('Type your request after the command, for example: /patent foldable bike helmet\n')
        return
    print(f'MODE: {route}')

    if route in ('PATENT', 'IDEAS'):
        research = research_patents if route == 'PATENT' else research_ideas
        answer = research(message)
        question = message
    elif route in ('RECALL', 'VERIFY'):
        answer = (check_claim(message) if route == 'VERIFY'
                  else knowledge.describe_answer(knowledge.answer(message)))
        question = message
        print(f'ASSISTANT:\n{answer}\n')
    else:
        question = add_search_results(message) if route == 'WEB' else message
        print('ASSISTANT:')
        answer = stream_reply([*conversation, {'role': 'user', 'content': question}])

    conversation.append({'role': 'user', 'content': question})
    conversation.append({'role': 'assistant', 'content': answer})


def main():
    protect_window(sys.stdout, sys.stderr)
    print('Ask anything, or start with /patent, /ideas, /web, /chat, /recall or /verify. Ctrl+C exits.\n')
    knowledge.start_indexing()   # finish anything left over from last time
    conversation = [sys_msgs.assistant_msg]
    while True:
        message = without_surrogates(input('USER\n')).strip()
        if not message:
            continue
        try:
            respond(message, conversation)
        except (ModelError, SourceError, sqlite3.Error) as error:
            print(f'\nCould not finish: {error}\n')
        except Exception as error:
            # One unexpected problem shouldn't end the session and lose the conversation.
            traceback.print_exc()
            print(f'\nUnexpected problem ({type(error).__name__}). You can keep going.\n')


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print('\n\nSaving the knowledge base...')
        try:
            print(f'SAVED: {knowledge.export_sql()}\nGoodbye.')
        except (OSError, sqlite3.Error) as error:
            print(f'knowledge.sql could not be written ({error}). Everything is still in knowledge.db.')
