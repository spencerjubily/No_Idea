"""The knowledge base: remembers every search, and answers and checks claims from it.

Everything the agent finds (web pages, patents, papers, its own reports) is kept
in knowledge.db, a SQLite database. Texts are cut into passages, and each passage
gets a vector that captures its meaning, so passages can be found by meaning as
well as by exact words. The vectors are made on this computer; no key is needed.

Use it from any other Python file in this folder:

    import knowledge

    knowledge.search('helmet that folds flat')       # the best passages
    knowledge.answer('How do folding helmets lock?') # an answer with sources
    knowledge.verify('Folding helmets use origami')  # checks a claim
    knowledge.save_documents([{'kind': 'note', 'source': 'my-note-1',
                               'title': 'My note', 'text': '...'}])

Other programs can use the same functions over HTTP; see api.py. By hand:

    python knowledge.py stats                show what is stored
    python knowledge.py search <words>       find passages
    python knowledge.py export               write everything to knowledge.sql
    python knowledge.py restore              rebuild knowledge.db from knowledge.sql
    python knowledge.py import               add old reports and cached downloads
"""

import hashlib
import json
import os
import re
import sqlite3
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

import numpy

import sys_msgs

FOLDER = Path(__file__).parent
DB_FILE = FOLDER / 'knowledge.db'      # the live database
SQL_FILE = FOLDER / 'knowledge.sql'    # the same data as readable SQL statements
MODELS_DIR = FOLDER / '.models'        # the embedding model is downloaded here once (about 70 MB)

EMBEDDING_MODEL = 'BAAI/bge-small-en-v1.5'
EMBEDDING_THREADS = max(1, (os.cpu_count() or 2) // 2)   # leave room for other programs
EMBEDDING_BATCH = 32
PASSAGE_CHARS = 1200      # length of one passage
PASSAGE_OVERLAP = 150     # text repeated between neighbours, so no sentence is lost at a cut
MAX_TEXT_CHARS = 80_000   # longer documents are cut off
CANDIDATES = 60           # passages each kind of search puts forward
PER_DOCUMENT = 3          # most passages one document may contribute, to keep sources varied

# Reports are written by the model, so they must not count as evidence for a claim.
NOT_EVIDENCE = ('report',)

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,              -- web, patent, paper, report, or your own
    source TEXT NOT NULL,            -- URL or other unique name
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    is_full INTEGER NOT NULL,        -- 0 when only a snippet or abstract is known
    details TEXT NOT NULL,           -- JSON: number, priority date, owner, year...
    saved_at TEXT NOT NULL,
    UNIQUE (kind, source)
);
CREATE TABLE IF NOT EXISTS searches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    query TEXT NOT NULL,
    engine TEXT NOT NULL,
    searched_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS search_results (
    search_id INTEGER NOT NULL REFERENCES searches(id),
    document_id INTEGER NOT NULL REFERENCES documents(id),
    position INTEGER NOT NULL,
    PRIMARY KEY (search_id, document_id)
);
CREATE TABLE IF NOT EXISTS passages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER NOT NULL REFERENCES documents(id),
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    vector BLOB,                     -- 32-bit floats; empty until it has been calculated
    model TEXT NOT NULL DEFAULT ''   -- the embedding model that made the vector
);
CREATE INDEX IF NOT EXISTS passages_by_document ON passages(document_id);
CREATE INDEX IF NOT EXISTS passages_by_model ON passages(model);
CREATE VIRTUAL TABLE IF NOT EXISTS passage_words USING fts5(
    text, content='passages', content_rowid='id', tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS passage_added AFTER INSERT ON passages BEGIN
    INSERT INTO passage_words(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS passage_removed AFTER DELETE ON passages BEGIN
    INSERT INTO passage_words(passage_words, rowid, text) VALUES ('delete', old.id, old.text);
END;
"""
TABLES = ('documents', 'searches', 'search_results', 'passages')


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

ready_files = set()      # databases whose tables have been created
setup_lock = threading.Lock()


@contextmanager
def open_db(write=False):
    """A connection for one job. Changes are kept only if the whole job succeeds."""
    db = sqlite3.connect(DB_FILE, timeout=30, isolation_level=None)
    try:
        db.row_factory = sqlite3.Row
        with setup_lock:
            if DB_FILE not in ready_files or not has_tables(db):
                db.execute('PRAGMA journal_mode=WAL')   # lets others read during a write
                db.executescript(SCHEMA)
                ready_files.add(DB_FILE)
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


def has_tables(db):
    return db.execute("SELECT 1 FROM sqlite_master WHERE name = 'passage_removed'").fetchone()


def run_script(db, script):
    """Run the statements of a .sql file, which may only change this database, not other files."""
    db.set_authorizer(lambda action, *_: sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_ATTACH
                      else sqlite3.SQLITE_OK)
    try:
        db.executescript(script)
    finally:
        db.set_authorizer(None)


def tidy(text):
    """Remove characters that a database or a .sql file can't hold."""
    return str(text or '').replace('\0', '').encode('utf-8', 'ignore').decode('utf-8').strip()


def replace_file(new, old):
    """Put a finished file in place of an old one. On Windows this fails while another
    program, such as a virus scanner, has the old file open, so try for a few seconds."""
    for wait in (0.1, 0.3, 1, 2, None):
        try:
            new.replace(old)
            return
        except PermissionError:
            if wait is None:
                raise
        time.sleep(wait)


def letters_only(text):
    """Reduce text to letters and digits, so spacing can't break quote matching."""
    return ''.join(character for character in text.lower() if character.isalnum())


def split_text(text):
    """Cut a text into overlapping passages, at spaces where possible."""
    passages, start = [], 0
    while start < len(text):
        end = start + PASSAGE_CHARS
        if end < len(text):
            space = max(text.rfind(' ', start + PASSAGE_CHARS // 2, end),
                        text.rfind('\n', start + PASSAGE_CHARS // 2, end))
            end = space if space > 0 else end
        passages.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - PASSAGE_OVERLAP
    return [passage for passage in passages if passage]


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_documents(documents, search=None):
    """Store documents and return their ids. Known ones are updated, not repeated.

    Each document is a dict with kind, source, title and text, and optionally
    is_full (default True) and details (a dict). 'search' may be a tuple
    (kind, query, engine) describing the search that found them.
    """
    now, ids = datetime.now().isoformat(timespec='seconds'), []
    with open_db(write=True) as db:
        for document in documents:
            ids.append(save_document(db, document, now))
        if search:
            search_id = db.execute(
                'INSERT INTO searches (kind, query, engine, searched_at) VALUES (?, ?, ?, ?)',
                (*map(tidy, search), now)).lastrowid
            db.executemany('INSERT OR IGNORE INTO search_results VALUES (?, ?, ?)',
                           [(search_id, number, position) for position, number in enumerate(ids, 1)])
    start_indexing()
    return ids


def save_document(db, document, now):
    kind, source, title = (tidy(document[name]) for name in ('kind', 'source', 'title'))
    text = tidy(document.get('text'))[:MAX_TEXT_CHARS] or title
    is_full = bool(document.get('is_full', True))
    if not kind or not source or not text:
        raise ValueError('a document needs a kind, a source, and a title or text')
    # Strict JSON: one stored NaN would make every search that finds this document fail.
    details = tidy(json.dumps(document.get('details') or {}, ensure_ascii=False, allow_nan=False))

    old = db.execute('SELECT id, title, text, is_full FROM documents WHERE kind = ? AND source = ?',
                     (kind, source)).fetchone()
    if old:
        # A search snippet must never replace the full text, or a longer snippet.
        if not is_full and (old['is_full'] or len(text) <= len(old['text'])):
            return old['id']
        db.execute('UPDATE documents SET title = ?, text = ?, is_full = ?, details = ?, saved_at = ? '
                   'WHERE id = ?', (title, text, is_full, details, now, old['id']))
        if (old['title'], old['text']) == (title, text):
            return old['id']   # unchanged, so its vectors are still right
        db.execute('DELETE FROM passages WHERE document_id = ?', (old['id'],))
        number = old['id']
    else:
        number = db.execute(
            'INSERT INTO documents (kind, source, title, text, is_full, details, saved_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?)',
            (kind, source, title, text, is_full, details, now)).lastrowid
    db.executemany('INSERT INTO passages (document_id, position, text) VALUES (?, ?, ?)',
                   [(number, position, passage) for position, passage in enumerate(split_text(text))])
    return number


def remember(documents, search=None):
    """save_documents for use during research: a storage problem must not stop a search."""
    try:
        save_documents(documents, search)
    except (sqlite3.Error, OSError, KeyError, TypeError, ValueError) as error:
        print(f'  (could not save to the knowledge base: {error})')


def web_document(result, page_text=None):
    """A web search result, with the text of its page if that was downloaded."""
    return {'kind': 'web', 'source': result['link'], 'title': result['title'],
            'text': page_text or result['snippet'], 'is_full': bool(page_text)}


def patent_document(patent):
    """A patent, either as found by a search or as read in full."""
    from patent_sources import patent_url
    parts = [patent.get('abstract') or patent['snippet'], *patent.get('independent_claims', []),
             patent.get('description', '')]
    details = {name: patent[name] for name in ('number', 'priority', 'assignee', 'status', 'family', 'cpc')
               if patent.get(name)}
    return {'kind': 'patent', 'source': patent_url(patent['number']),
            'title': patent['title'] or patent['number'], 'text': '\n'.join(filter(None, parts)),
            'is_full': patent.get('basis') == 'full text',
            'details': {**details, 'snippet': patent['snippet'][:600]}}


def paper_document(paper):
    return {'kind': 'paper', 'source': paper['url'], 'title': paper['title'],
            'text': paper['abstract'], 'is_full': False, 'details': {'year': paper['year']}}


def report_document(path):
    text = path.read_text(encoding='utf-8')
    title = text.partition('\n')[0].lstrip('# ').strip()
    return {'kind': 'report', 'source': f'reports/{path.name}', 'title': title or path.stem, 'text': text}


# ---------------------------------------------------------------------------
# Vectors
# ---------------------------------------------------------------------------

embedder = None
embedder_lock = threading.Lock()


def embed(texts):
    """Turn texts into vectors of length 1, one row per text."""
    global embedder
    with embedder_lock:
        if embedder is None:
            os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')
            from fastembed import TextEmbedding   # slow to import, so only when needed
            embedder = TextEmbedding(EMBEDDING_MODEL, cache_dir=str(MODELS_DIR),
                                     threads=EMBEDDING_THREADS)
    vectors = numpy.array(list(embedder.embed(texts, batch_size=EMBEDDING_BATCH)), dtype='float32')
    return vectors / numpy.linalg.norm(vectors, axis=1, keepdims=True)


def warm_up():
    """Load the embedding model ahead of time, so the first search is as fast as the rest."""
    try:
        embed(['warm up'])
    except Exception as error:   # no internet for the first download, for example
        print(f'  (the embedding model is not ready, word search still works: {error})')


def index_pending():
    """Calculate the vectors that are still missing, newest first. Returns how many."""
    done = 0
    while True:
        with open_db() as db:
            rows = db.execute(
                'SELECT passages.id, title, passages.text FROM passages '
                'JOIN documents ON documents.id = document_id WHERE model != ? '
                'ORDER BY passages.id DESC LIMIT ?', (EMBEDDING_MODEL, EMBEDDING_BATCH)).fetchall()
        if not rows:
            return done
        vectors = embed([f'{row["title"]}\n{row["text"]}' for row in rows])
        with open_db(write=True) as db:
            db.executemany('UPDATE passages SET vector = ?, model = ? WHERE id = ?',
                           [(vector.tobytes(), EMBEDDING_MODEL, row['id'])
                            for vector, row in zip(vectors, rows)])
        done += len(rows)


index_wanted = threading.Event()
index_thread = None


def start_indexing():
    """Calculate missing vectors in the background, so that nobody has to wait for them.

    New passages can be found by their words straight away. If the program closes
    first, the rest is done the next time.
    """
    global index_thread
    with setup_lock:
        if index_thread is None:
            index_thread = threading.Thread(target=keep_indexing, daemon=True)
            index_thread.start()
    index_wanted.set()


def keep_indexing():
    while True:
        index_wanted.wait()
        index_wanted.clear()
        try:
            index_pending()
        except Exception as error:   # no internet for the first download, for example
            print(f'  (vectors postponed, word search still works: {error})')


vector_cache = {'key': None, 'passages': None, 'documents': None, 'vectors': None}
vector_lock = threading.Lock()


def all_vectors(db):
    """Every vector as one table, kept in memory until something changes."""
    count, newest = db.execute('SELECT COUNT(*), MAX(id) FROM passages WHERE model = ?',
                               (EMBEDDING_MODEL,)).fetchone()
    key = (DB_FILE, EMBEDDING_MODEL, count, newest)
    with vector_lock:
        if vector_cache['key'] != key:
            rows = db.execute('SELECT id, document_id, vector FROM passages WHERE model = ? ORDER BY id',
                              (EMBEDDING_MODEL,)).fetchall()
            vectors = numpy.frombuffer(b''.join(row['vector'] for row in rows), dtype='float32')
            vector_cache.update(
                key=key, passages=numpy.array([row['id'] for row in rows], dtype='int64'),
                documents=numpy.array([row['document_id'] for row in rows], dtype='int64'),
                vectors=vectors.reshape(len(rows), -1) if rows else vectors.reshape(0, 0))
        return dict(vector_cache)


# ---------------------------------------------------------------------------
# Searching
# ---------------------------------------------------------------------------

def search(question, limit=8, kinds=None, max_age_days=None, exclude=()):
    """Find the passages that fit a question best, by meaning and by words together.

    kinds limits the search to some kinds of document, such as ['patent'].
    Returns dicts with id, document_id, kind, source, title, text, is_full,
    details, saved_at and similarity (0 to 1; None if found by words only).
    """
    question, kinds = tidy(question), [tidy(kind) for kind in kinds or []]
    where, values = ['1'], []
    if kinds:
        where.append(f'kind IN ({", ".join("?" * len(kinds))})')
        values += kinds
    if exclude:
        where.append(f'kind NOT IN ({", ".join("?" * len(exclude))})')
        values += exclude
    if max_age_days is not None:
        where.append('saved_at >= ?')
        values.append((datetime.now() - timedelta(days=max_age_days)).isoformat(timespec='seconds'))
    allowed = f'SELECT id FROM documents WHERE {" AND ".join(where)}'

    with open_db() as db:
        if not question.strip() or not db.execute(f'{allowed} LIMIT 1', values).fetchone():
            return []
        points, similarity = dict.fromkeys(by_number(db, question, allowed, values), 1), {}
        for ranking in (by_meaning(db, question, allowed, values, similarity),
                        by_words(db, question, allowed, values)):
            for rank, number in enumerate(ranking):
                # Passages that do well in both rankings come out on top.
                points[number] = points.get(number, 0) + 1 / (60 + rank)

        found, used = [], {}
        for number in sorted(points, key=lambda number: -points[number]):
            row = db.execute(
                'SELECT passages.id, document_id, kind, source, title, passages.text, is_full, '
                'details, saved_at FROM passages JOIN documents ON documents.id = document_id '
                'WHERE passages.id = ?', (number,)).fetchone()
            if used.get(row['document_id'], 0) == PER_DOCUMENT:
                continue
            used[row['document_id']] = used.get(row['document_id'], 0) + 1
            found.append({**row, 'is_full': bool(row['is_full']), 'details': json.loads(row['details']),
                          'similarity': similarity.get(number)})
            if len(found) == limit:
                break
    return found


def by_number(db, question, allowed, values):
    """The first passages of patents whose number is in the question."""
    return [row['id'] for number in re.findall(r'\b[A-Z]{2}\d{5,15}[A-Z]?\d?\b', question.upper())
            for row in db.execute(
                'SELECT id FROM passages WHERE position < ? AND document_id IN '
                f"(SELECT id FROM documents WHERE source LIKE ? AND id IN ({allowed}))",
                (PER_DOCUMENT, f'%/patent/{number}%', *values))]


def by_meaning(db, question, allowed, values, similarity):
    """Passage ids with the most similar vectors. Also fills in 'similarity'."""
    try:
        table = all_vectors(db)
        if not len(table['passages']):
            return []
        target = embed([question])[0]
    except sqlite3.Error:
        raise
    except Exception as error:   # the model could not be downloaded, or a vector is damaged
        print(f'  (searching by words only: {error})')
        return []
    wanted = numpy.array([row['id'] for row in db.execute(allowed, values)], dtype='int64')
    rows = numpy.flatnonzero(numpy.isin(table['documents'], wanted))
    scores = table['vectors'][rows] @ target
    best = numpy.argsort(-scores)[:CANDIDATES]
    ids = [int(number) for number in table['passages'][rows[best]]]
    similarity.update(zip(ids, (round(float(score), 3) for score in scores[best])))
    return ids


def by_words(db, question, allowed, values):
    """Passage ids that share the most, and the rarest, words with the question."""
    words = list(dict.fromkeys(re.findall(r'\w+', question.lower())))[:40]
    if not words:
        return []
    return [row['rowid'] for row in db.execute(
        'SELECT passage_words.rowid FROM passage_words JOIN passages ON passages.id = passage_words.rowid '
        f'WHERE passage_words MATCH ? AND document_id IN ({allowed}) ORDER BY rank LIMIT ?',
        (' OR '.join(f'"{word}"' for word in words), *values, CANDIDATES))]


def recall_patents(concept, limit=25):
    """Patents from earlier searches that fit a concept, in the form search results have."""
    try:
        passages = search(concept, limit=limit * 2, kinds=['patent'])
    except sqlite3.Error as error:
        print(f'  (could not read the knowledge base: {error})')
        return []
    found = {}
    for passage in passages:
        details = passage['details']
        if details.get('number'):
            found.setdefault(details['number'], {
                'number': details['number'], 'title': passage['title'],
                'snippet': details.get('snippet', ''), 'priority': details.get('priority', ''),
                'assignee': details.get('assignee', ''),
                **({'family': details['family']} if details.get('family') else {})})
    return list(found.values())[:limit]


def list_passages(passages):
    """Passages as a numbered list for the model."""
    return '\n\n'.join(
        f'[{number}] {passage["title"]} ({passage["kind"]}, saved {passage["saved_at"][:10]})\n'
        f'{passage["source"]}\n{passage["text"]}' for number, passage in enumerate(passages, 1))


# ---------------------------------------------------------------------------
# Answering and checking (these use the AI model)
# ---------------------------------------------------------------------------

def source_of(number, passage):
    return {'number': number, **{name: passage[name] for name in
                                 ('document_id', 'kind', 'title', 'source', 'saved_at')}}


def answer(question, limit=8, kinds=None):
    """Answer a question using only what is stored. Returns {answer, sources}."""
    from models import analyst_model, ask
    passages = search(question, limit, kinds)
    if not passages:
        return {'answer': 'Nothing about this is stored yet.', 'sources': []}
    text = ask(analyst_model, sys_msgs.recall_msg,
               f'PASSAGES:\n{list_passages(passages)}\n\nQUESTION: {question}')
    cited = {int(number) for group in re.findall(r'\[([\d,\s]+)\]', text)
             for number in re.findall(r'\d+', group)}
    return {'answer': text, 'sources': [source_of(number, passage)
                                        for number, passage in enumerate(passages, 1) if number in cited]}


def verify(claim, limit=12, kinds=None):
    """Check a claim against the stored sources.

    Returns {claim, verdict, explanation, evidence, by_backup}. The model points out the
    evidence, but the program checks that each quote is really in the source, and
    derives the verdict from the quotes that are: 'supported', 'contradicted',
    'disputed' (sources disagree) or 'not enough evidence'.
    """
    from models import BACKUP_MODEL, MODEL, ask_json
    passages = search(claim, limit, kinds, exclude=NOT_EVIDENCE)
    first = reply = ask_json(sys_msgs.verify_msg, f'PASSAGES:\n{list_passages(passages)}\n\nCLAIM: {claim}') \
        if passages else {}
    items, helpers = reply.get('evidence'), {reply.get('answered_by')}

    evidence = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or item.get('stance') not in ('supports', 'contradicts'):
            continue
        number, quote = str(item.get('passage', '')).strip('[] '), str(item.get('quote') or '')
        if not number.isdecimal() or not 1 <= int(number) <= len(passages):
            continue
        passage, letters = passages[int(number) - 1], letters_only(quote)
        if len(letters) >= 12 and letters in letters_only(passage['text']):
            evidence.append({'stance': item['stance'], 'quote': quote, **source_of(int(number), passage)})

    if evidence:
        # Models, mostly the backup, confuse the labels for claims such as "no helmet folds".
        # So the label comes from a second, easier question: which statement does a quote fit?
        opposite = str(ask_json(sys_msgs.opposite_msg, claim).get('opposite') or f'It is false that: {claim}')
        quotes = '\n'.join(f'{number}. "{item["quote"]}"' for number, item in enumerate(evidence, 1))
        reply = ask_json(sys_msgs.stance_msg, f'A: {claim}\nB: {opposite}\n\nQUOTES:\n{quotes}')
        helpers.add(reply.get('answered_by'))
        labels = {'A': 'supports', 'B': 'contradicts'}
        evidence = [{**item, 'stance': labels[reply[str(number)]]} for number, item in enumerate(evidence, 1)
                    if reply.get(str(number)) in ('A', 'B')]

    stances = {item['stance'] for item in evidence}
    verdict = ('not enough evidence' if not stances else 'disputed' if len(stances) == 2
               else 'supported' if 'supports' in stances else 'contradicted')
    explanation = str(first.get('explanation') or '')
    if not evidence:
        explanation = 'No stored source clearly supports or contradicts this.'
    return {'claim': claim, 'verdict': verdict, 'explanation': explanation, 'evidence': evidence,
            'by_backup': BACKUP_MODEL != MODEL and BACKUP_MODEL in helpers}


def describe_answer(result):
    """The result of answer() as text."""
    lines = [f'[{item["number"]}] {item["title"]} - {item["source"]} (saved {item["saved_at"][:10]})'
             for item in result['sources']]
    return result['answer'] + ('\n\nSources:\n' + '\n'.join(lines) if lines else '')


def describe_check(result):
    """The result of verify() as text."""
    sources = {item['document_id'] for item in result['evidence']}
    lines = [f'{result["verdict"].upper()} ({len(sources)} stored sources quoted)', result['explanation']]
    if result.get('by_backup'):
        lines.append('Note: NVIDIA was limiting requests, so the smaller backup model did this check. It makes '
                     'more mistakes: read the quotes yourself, or check again later.')
    for item in result['evidence']:
        lines.append(f'- {item["stance"]}: "{item["quote"]}"\n  {item["title"]} - {item["source"]}')
    return '\n'.join(filter(None, lines))


# ---------------------------------------------------------------------------
# Looking after the database
# ---------------------------------------------------------------------------

def get_document(number):
    """One whole document, or None."""
    with open_db() as db:
        row = db.execute('SELECT * FROM documents WHERE id = ?', (number,)).fetchone()
    return row and {**row, 'is_full': bool(row['is_full']), 'details': json.loads(row['details'])}


def recent_searches(limit=50):
    """The latest searches, newest first, with the number of results of each."""
    with open_db() as db:
        return [dict(row) for row in db.execute(
            'SELECT searches.*, COUNT(document_id) AS results FROM searches '
            'LEFT JOIN search_results ON search_id = searches.id '
            'GROUP BY searches.id ORDER BY searches.id DESC LIMIT ?', (limit,))]


def stats():
    with open_db() as db:
        def count(query, *values):
            return db.execute(query, values).fetchone()[0]
        return {
            'documents': dict(db.execute('SELECT kind, COUNT(*) FROM documents GROUP BY kind').fetchall()),
            'searches': count('SELECT COUNT(*) FROM searches'),
            'passages': count('SELECT COUNT(*) FROM passages'),
            'passages_without_vector': count('SELECT COUNT(*) FROM passages WHERE model != ?',
                                             EMBEDDING_MODEL)}


def export_sql(path=None):
    """Write the whole database, vectors included, as SQL statements. Returns the path."""
    path = Path(path or SQL_FILE)
    unfinished = path.with_name(f'{path.name}.{os.getpid()}-{threading.get_ident()}.tmp')
    try:
        with open_db() as db, open(unfinished, 'w', encoding='utf-8', newline='\n') as file:
            file.write(f'-- Knowledge base of the research agent, for SQLite.\n{SCHEMA}\nBEGIN;\n')
            for table in TABLES:
                columns = [row['name'] for row in db.execute(f'PRAGMA table_info({table})')]
                values = " || ', ' || ".join(f'quote({column})' for column in columns)
                for row in db.execute(f'SELECT {values} FROM {table}'):
                    file.write(f'INSERT INTO {table} ({", ".join(columns)}) VALUES ({row[0]});\n')
            file.write('COMMIT;\n')
        replace_file(unfinished, path)   # a half-written file never takes the place of a good one
    finally:
        unfinished.unlink(missing_ok=True)
    return path


def restore_sql(path=None):
    """Fill an empty knowledge base from a file made by export_sql."""
    script = Path(path or SQL_FILE).read_text(encoding='utf-8')
    if stats()['documents'] or stats()['searches']:
        raise ValueError(f'{DB_FILE.name} already contains data; move it away first')
    db = sqlite3.connect(DB_FILE, timeout=30, isolation_level=None)
    try:
        run_script(db, script)
        if db.in_transaction:   # the end is missing
            raise ValueError('the .sql file is incomplete, so nothing was restored')
    finally:
        db.close()   # an unfinished script is rolled back here


def import_past():
    """Add reports and cached downloads from before the knowledge base existed."""
    import patent_sources
    entries, documents = {}, []
    for path in patent_sources.CACHE_DIR.glob('*.json'):
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        for item in data if isinstance(data, list) else []:
            if 'number' in item:
                entries.setdefault(item['number'], item)
            elif 'abstract' in item and item.get('url'):
                documents.append(paper_document(item))
    for number, entry in entries.items():
        for name in ('EPO text', 'SureChEMBL', 'Google page'):   # as read_patent names them
            key = hashlib.sha256(f'{name} {number}'.encode()).hexdigest()[:32]
            try:
                text = json.loads((patent_sources.CACHE_DIR / f'{key}.json').read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue
            if text:
                entry = {**entry, **{name: value for name, value in text.items() if value}}
                break
        documents.append(patent_document(entry))
    documents += [report_document(path) for path in (FOLDER / 'reports').glob('*.md')]
    save_documents(documents)
    return len(documents)


def main():
    from models import protect_window
    protect_window(sys.stdout, sys.stderr)
    command, words = (sys.argv[1:2] or ['help'])[0], ' '.join(sys.argv[2:])
    if command == 'stats':
        print(json.dumps(stats(), indent=2))
    elif command == 'search' and words:
        for passage in search(words):
            print(f'{passage["similarity"] or "words"}  [{passage["kind"]}] {passage["title"]}\n'
                  f'  {passage["source"]}\n  {" ".join(passage["text"].split())[:200]}\n')
    elif command == 'export':
        index_pending()
        print(f'SAVED: {export_sql()}')
    elif command == 'restore':
        restore_sql()
        print(json.dumps(stats(), indent=2))
    elif command == 'import':
        start = time.time()
        print(f'{import_past()} documents. Calculating vectors, this can take a few minutes...')
        while stats()['passages_without_vector'] and index_thread.is_alive():
            time.sleep(1)
        print(f'Done in {time.time() - start:.0f}s.')
    else:
        print(__doc__)


if __name__ == '__main__':
    main()
