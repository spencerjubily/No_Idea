"""Decides whether an idea is new, and keeps the register of accepted ideas.

check_idea() compares a specification, feature by feature, with:
  1. the ideas other users registered earlier (idea.sql);
  2. the knowledge base; if that shows the idea already exists, nothing is searched online;
  3. patents and existing products online.
Only an idea that adds something gets a code and is stored.

The register is a small SQLite database, idea.db. After every change it is also
written to idea.sql, and it is rebuilt from that file if idea.db is missing.

    python ideas.py list     show every registered idea
"""

import json
import re
import secrets
import sqlite3
import sys
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy

import knowledge
import sys_msgs
from models import LONG_PATIENCE, ModelError, ask_json, protect_window, without_surrogates
from patent_searcher import SearchError, download_page_text, search_web_results, write_search_query
from patent_sources import patent_url
from research import PatentSearch, as_list, as_number, background, first_round, in_parallel

DB_FILE = Path(__file__).parent / 'idea.db'
SQL_FILE = Path(__file__).parent / 'idea.sql'

SIMILAR_IDEAS = 8      # registered ideas the model compares closely with a new one
STORED_SOURCES = 6     # documents from the knowledge base to compare
PATENTS_TO_READ = 8    # patents found online to compare
WEB_PAGES = 5          # web pages about existing products to compare
SOURCES_TO_JUDGE = 5   # closest sources the final decision is based on

CODE_LETTERS = '23456789ABCDEFGHJKMNPQRSTUVWXYZ'   # without 0/O and 1/I/L, which look alike

SCHEMA = """
CREATE TABLE IF NOT EXISTS ideas (
    code TEXT PRIMARY KEY,
    owner TEXT NOT NULL,             -- random id of the user's browser
    title TEXT NOT NULL,
    specification TEXT NOT NULL,     -- JSON
    whats_new TEXT NOT NULL,         -- JSON list of the features that were not found elsewhere
    registered_at TEXT NOT NULL,
    vector BLOB NOT NULL,            -- the meaning of the idea, to find similar ones
    model TEXT NOT NULL              -- the embedding model that made the vector
);
"""


# ---------------------------------------------------------------------------
# Specification
# ---------------------------------------------------------------------------

LISTS = {'features': 'Key features', 'requirements': 'Requirements', 'limits': 'Limits and rules'}
TEXTS = {'problem': 'Problem', 'users': 'Users'}


def write_specification(interview):
    """Turn an interview into a specification: a dict with title, summary, features and more."""
    return tidy_specification(ask_json(sys_msgs.specification_msg, f'INTERVIEW:\n{interview}'))


def tidy(value):
    """Any value as one line of text that can be saved."""
    return ' '.join(without_surrogates(str(value or '')).replace('\0', '').split())


def tidy_specification(raw):
    """Keep the known parts, in the expected form. Raises ModelError if it can't be used."""
    specification = {name: tidy(raw.get(name))[:2000]
                     for name in ('title', 'summary', *TEXTS)}
    for name in LISTS:
        items = [tidy(item)[:500] for item in as_list(raw.get(name)) if tidy(item)]
        specification[name] = items[:7 if name == 'features' else 30]
    if not specification['title'] or not specification['summary'] or not specification['features']:
        raise ModelError('the model did not produce a usable specification')
    return specification


def describe(specification):
    """A specification as text, for the user and for the model."""
    parts = [f'**{specification["title"]}**\n{specification["summary"]}']
    parts += [f'**{label}:** {specification[name]}' for name, label in TEXTS.items() if specification[name]]
    parts += [f'**{label}**\n' + '\n'.join(f'- {item}' for item in specification[name])
              for name, label in LISTS.items() if specification[name]]
    return '\n\n'.join(parts)


def essence(specification):
    """What the idea is, without details such as price: used to find similar things."""
    return '\n'.join([f'{specification["title"]}. {specification["summary"]}', *specification['features']])


# ---------------------------------------------------------------------------
# Register
# ---------------------------------------------------------------------------

register_lock = threading.RLock()


def rebuild_if_missing():
    """Make idea.db from idea.sql if it is missing or empty.

    It is built under another name first. An interrupted or failed rebuild must never
    leave an empty register behind: every copied idea would then count as new.
    """
    if not SQL_FILE.exists() or DB_FILE.exists() and DB_FILE.stat().st_size:
        return
    unfinished = DB_FILE.with_name(f'{DB_FILE.name}.tmp')
    unfinished.unlink(missing_ok=True)
    db = sqlite3.connect(unfinished, isolation_level=None)
    try:
        knowledge.run_script(db, SQL_FILE.read_text(encoding='utf-8'))
        if db.in_transaction:   # the end of the file is missing
            raise sqlite3.DatabaseError('the file is incomplete')
    except (sqlite3.Error, ValueError) as error:
        raise sqlite3.DatabaseError(f'{SQL_FILE.name} is damaged ({error}). Repair it or put back a '
                                    'copy; until then no idea can be checked.') from error
    finally:
        db.close()
    knowledge.replace_file(unfinished, DB_FILE)


@contextmanager
def open_register(write=False):
    """A connection for one job. Changes are kept only if the whole job succeeds."""
    with register_lock:
        rebuild_if_missing()
    db = sqlite3.connect(DB_FILE, timeout=30, isolation_level=None)
    try:
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA)
        db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
        try:
            yield db
            db.execute('COMMIT')
        except BaseException:
            if db.in_transaction:
                db.execute('ROLLBACK')
            raise
    finally:
        db.close()


def write_sql_file():
    """Write the register to idea.sql. A problem with that file doesn't undo a registration."""
    try:
        with register_lock:
            with open_register() as db:
                columns = [row['name'] for row in db.execute('PRAGMA table_info(ideas)')]
                values = " || ', ' || ".join(f'quote({column})' for column in columns)
                rows = [f'INSERT INTO ideas ({", ".join(columns)}) VALUES ({row[0]});\n'
                        for row in db.execute(f'SELECT {values} FROM ideas ORDER BY registered_at')]
            unfinished = SQL_FILE.with_name(f'{SQL_FILE.name}.tmp')
            unfinished.write_text(f'-- Registered ideas, for SQLite.\n{SCHEMA}\nBEGIN;\n{"".join(rows)}COMMIT;\n',
                                  encoding='utf-8', newline='\n')
            knowledge.replace_file(unfinished, SQL_FILE)
    except (OSError, sqlite3.Error) as error:
        print(f'  ({SQL_FILE.name} could not be updated: {error}. The ideas are safe in {DB_FILE.name}.)')


def register(specification, owner, whats_new):
    """Store an accepted idea and return its new, unique code."""
    vector = knowledge.embed([essence(specification)])[0].tobytes()
    while True:
        code = 'IDEA-' + ''.join(secrets.choice(CODE_LETTERS) for _ in range(8))
        try:
            with open_register(write=True) as db:
                db.execute('INSERT INTO ideas VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                           (code, owner, specification['title'], json.dumps(specification),
                            json.dumps(whats_new), datetime.now().isoformat(timespec='seconds'),
                            vector, knowledge.EMBEDDING_MODEL))
            break
        except sqlite3.IntegrityError:
            continue   # the code is taken: draw another one
    write_sql_file()
    return code


def read_ideas(code=None):
    """Registered ideas, oldest first; only the one with this code if it is given."""
    with open_register() as db:
        rows = db.execute('SELECT * FROM ideas WHERE ? IS NULL OR code = ? ORDER BY registered_at',
                          (code, code)).fetchall()
    return [{**row, 'specification': json.loads(row['specification']),
             'whats_new': json.loads(row['whats_new'])} for row in rows]


def find_same_idea(specification, skip=()):
    """The registered idea that is the same as this one, or None. 'skip' holds codes to leave out."""
    ideas = [idea for idea in read_ideas() if idea['code'] not in skip]
    if not ideas:
        return None
    vectors = [numpy.frombuffer(idea['vector'], dtype='float32')
               if idea['model'] == knowledge.EMBEDDING_MODEL
               else knowledge.embed([essence(idea['specification'])])[0] for idea in ideas]
    scores = numpy.array(vectors) @ knowledge.embed([essence(specification)])[0]
    closest = [ideas[index] for index in numpy.argsort(-scores)[:SIMILAR_IDEAS]]
    listing = '\n\n'.join(f'[{number}] {essence(idea["specification"])}'
                          for number, idea in enumerate(closest, 1))
    reply = ask_json(sys_msgs.same_idea_msg,
                     f'REGISTERED IDEAS:\n{listing}\n\nNEW IDEA:\n{essence(specification)}', patience=LONG_PATIENCE)
    if 'same_as' not in reply:
        raise ModelError('the model did not compare the idea with the registered ones')
    number = as_number(reply['same_as'])
    return closest[number - 1] if number and 1 <= number <= len(closest) else None


# ---------------------------------------------------------------------------
# Comparing with what exists
# ---------------------------------------------------------------------------

def compare(search, documents):
    """Check which features each document describes. Every quote is verified."""
    def chart(document):
        try:
            return search.chart({'title': document['title'], 'abstract': '', 'independent_claims': [''],
                                 'description': document['text'], 'url': document['source']})
        except ModelError as error:
            print(f'  could not compare {document["title"][:60]}: {error}')
            return None

    return [result for result in in_parallel(chart, documents) if result]


def stored_documents(specification):
    """The documents in the knowledge base that are closest to the idea."""
    try:
        numbers = dict.fromkeys(passage['document_id'] for passage in knowledge.search(
            essence(specification), limit=STORED_SOURCES * knowledge.PER_DOCUMENT,
            exclude=knowledge.NOT_EVIDENCE))
        documents = [knowledge.get_document(number) for number in list(numbers)[:STORED_SOURCES]]
    except sqlite3.Error as error:   # the online search can still decide
        print(f'  (could not read the knowledge base: {error})')
        return []
    return [document for document in documents if document]


def product_pages(specification):
    """Web pages about existing products like the idea. None if web search failed."""
    query = write_search_query(f'Find existing products, apps or services like this: '
                               f'{specification["title"]}. {specification["summary"]}')
    try:
        results = search_web_results(query or specification['title'])
    except SearchError as error:
        print(f'  product search failed: {error}')
        return None
    pages = in_parallel(lambda result: download_page_text(result['link']), results)
    documents = [knowledge.web_document(result, page) for result, page in zip(results, pages)]
    knowledge.remember(documents, ('web', query, 'web search'))
    return [document for document in documents if document['is_full']][:WEB_PAGES]


def compare_products(search, specification):
    """Compare the idea with existing products. None if web search failed."""
    pages = product_pages(specification)
    return None if pages is None else compare(search, pages)


def name_numbers(text, charts, features):
    """Replace numbers that only the model sees, such as "Source [2]" and "F1", by names."""
    def title(match):
        number = int(match[1])
        return f'"{charts[number - 1]["title"]}"' if 1 <= number <= len(charts) else match[0]
    def feature(match):
        number = int(match[1])
        return f'"{features[number - 1]}"' if 1 <= number <= len(features) else match[0]
    text = re.sub(r'(?:\bsources? )?\[(\d+)\]', title, text, flags=re.IGNORECASE)
    return re.sub(r'\bF(\d)\b', feature, text)


def covered(chart, *statuses):
    return sum(row['status'] in statuses for row in chart['features'])


def judge(specification, charts, final=True):
    """Decide whether the idea exists already. Returns exists, explanation, whats_new, sources.

    When more searching follows (final=False), only 'exists' matters, so the model is not
    asked if the quotes already show that nothing here comes close.
    """
    features = specification['features']
    closest = sorted(charts, key=lambda chart: (-covered(chart, 'disclosed'), -covered(chart, 'partial'),
                                                -chart['relevance']))[:SOURCES_TO_JUDGE]
    if not closest:
        return {'exists': False, 'explanation': 'Nothing similar was found.',
                'whats_new': features, 'sources': []}
    # The model weighs how much a difference matters; the verified quotes set the limits.
    best = closest[0]
    complete = covered(best, 'disclosed') == len(features)
    too_different = covered(best, 'disclosed', 'partial') * 2 < len(features)
    if too_different and not final:
        return {'exists': False, 'explanation': '', 'whats_new': features, 'sources': []}

    listing = '\n\n'.join(
        f'[{number}] {chart["title"]}\n{chart["summary"]}\n' + '\n'.join(
            f'  F{position} {row["status"]}{": " + json.dumps(row["quote"]) if row["quote"] else ""}'
            for position, row in enumerate(chart['features'], 1))
        for number, chart in enumerate(closest, 1))
    reply = ask_json(sys_msgs.novelty_msg, 'IDEA:\n' + specification['summary'] + '\nFEATURES:\n' + '\n'.join(
        f'F{number}. {text}' for number, text in enumerate(features, 1)) + f'\n\nSOURCES:\n{listing}',
        # The best model must decide. If the quotes have decided, it only has to explain.
        patience=None if complete or too_different else LONG_PATIENCE)
    if not isinstance(reply.get('exists'), bool):
        raise ModelError('the model did not decide whether the idea exists')

    new = {as_number(str(number).strip('Ff')) for number in as_list(reply.get('new_features'))}
    whats_new = [text for number, (text, row) in enumerate(zip(features, best['features']), 1)
                 if number in new and row['status'] != 'disclosed']
    exists = complete or reply['exists'] and not too_different
    if not exists and not whats_new:
        whats_new = [text for text, row in zip(features, best['features']) if row['status'] != 'disclosed']
    return {'exists': exists, 'explanation': name_numbers(str(reply.get('explanation') or ''), closest, features),
            'whats_new': [] if exists else whats_new,
            'sources': [{'title': chart['title'], 'url': chart['url'] if 'url' in chart else patent_url(chart['number'])}
                        for chart in closest if covered(chart, 'disclosed', 'partial')][:3]}


# ---------------------------------------------------------------------------
# The whole check
# ---------------------------------------------------------------------------

registering = threading.Lock()   # so that two checks can't register the same idea at the same moment


def check_idea(specification, owner):
    """Decide about an idea, and register it if it is new.

    Returns {verdict, code, message, whats_new, sources, searched_online}. The verdict is
    'registered', 'exists' (found in stored or online sources), 'taken' (another user
    registered it) or 'yours' (you did). Raises ModelError or SourceError if the check
    could not be completed; then nothing is registered.
    """
    def result(verdict, message, code=None, found=None, online=False):
        return {'verdict': verdict, 'code': code, 'message': message, 'searched_online': online,
                'whats_new': found['whats_new'] if found else [], 'sources': found['sources'] if found else []}

    def refuse(same, online=False):
        if same['owner'] == owner:
            return result('yours', f'You already registered this idea. Its code is **{same["code"]}**.',
                          same['code'], online=online)
        # Say nothing about the other user's idea: it is theirs.
        return result('taken', 'This idea was rejected: another user has already registered the same idea. '
                               'What would yours do differently, or solve that others do not?', online=online)

    search = PatentSearch(essence(specification), specification['features'],
                          f'{specification["title"]}. {specification["summary"]}')
    compared = {idea['code'] for idea in read_ideas()}
    with background() as pool:
        print('\n[1/3] Comparing with registered ideas and the knowledge base...')
        # The online search is planned meanwhile, but nothing goes online unless it is needed.
        plan = pool.submit(search.make_plan)
        stored = pool.submit(lambda: compare(search, stored_documents(specification)))
        same = find_same_idea(specification)
        if same:
            return refuse(same)
        charts = stored.result()
        found = judge(specification, charts, final=False)
        if found['exists']:
            return result('exists', exists_message(found), found=found)

        print('[2/3] Not in the knowledge base. Searching online...')
        plan.result()
        products = pool.submit(compare_products, search, specification)
        first_round(search, read=PATENTS_TO_READ)
        if search.unread and not search.charts:
            raise ModelError('patents were found but none could be read')
        products = products.result()

    print('[3/3] Deciding...')
    found = judge(specification, charts + [*search.charts.values(), *(products or [])])
    if found['exists']:
        return result('exists', exists_message(found), found=found, online=True)

    with registering:
        # Someone else's check may have registered the same idea while this one was running.
        same = find_same_idea(specification, skip=compared)
        if same:
            return refuse(same, online=True)
        code = register(specification, owner, found['whats_new'])
    lines = [f'Your idea adds something new. It is registered with the code **{code}**.', found['explanation'],
             '**What is new**\n' + '\n'.join(f'- {item}' for item in found['whats_new']), list_sources(found)]
    if products is None:
        lines.append('Note: the search for existing products failed, so only patents and stored sources '
                     'were compared.')
    lines.append('This is an automated check, not legal advice. Very recent patents are not public yet.')
    return result('registered', '\n\n'.join(filter(None, lines)), code, found, True)


def exists_message(found):
    return '\n\n'.join(filter(None, [
        'This idea already exists.', found['explanation'], list_sources(found),
        'What would yours do differently, or solve that these do not?']))


def list_sources(found):
    return ('**Closest existing work**\n' + '\n'.join(
        f'- {source["title"]} {source["url"]}' for source in found['sources'])) if found['sources'] else ''


if __name__ == '__main__':
    protect_window(sys.stdout)
    if sys.argv[1:] == ['list']:
        for idea in read_ideas():
            print(f'{idea["code"]}  {idea["registered_at"]}  {idea["title"]}\n'
                  f'    new: {"; ".join(idea["whats_new"])}')
    else:
        print(__doc__)
