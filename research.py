"""Deep patent search and ideation.

Patent search:
  1. Plan: split the request into features and write varied queries.
  2. Search, merge the results, and score them.
  3. Read the best patents in full and check each feature against the text.
  4. Second round: follow citations and search for poorly covered features.
  5. Write a report.

Ideation:
  1. Run steps 1-3 above, plus research papers, to learn what exists.
  2. Invent ideas with five different creative methods.
  3. Choose the strongest, and search patents for each one.
  4. Write a report.

Reports are saved in the reports folder.
"""

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import knowledge
import sys_msgs
from knowledge import letters_only
from models import (BACKUP_MODEL, LONG_PATIENCE, MODEL, ModelError, answers, ask_json,
                    creative_model, stream_reply)
from patent_sources import (PATENT_NUMBER, SourceError, cited_in_text, find_citing, make_query,
                            patent_url, query_text, read_patent, search_papers, search_patents,
                            tidy_limits, within_limits)

REPORTS_DIR = Path(__file__).parent / 'reports'

SCREEN_LIMIT = 100       # search results to score in each round
SCREEN_BATCH = 25        # results scored in one model request
MIN_SCORE = 4            # results scoring lower are never read in full
MIN_QUERIES = 6          # a plan with fewer queries than this gets some more
READ_FIRST_ROUND = 15    # patents read in full in round one
READ_SECOND_ROUND = 12   # patents read in full in round two
IDEAS_TO_CHECK = 5       # ideas that get their own patent search
QUERIES_PER_IDEA = 4
READ_PER_IDEA = 3
DESCRIPTION_CHARS = 60_000   # how much of a description the model reads
CLAIMS_CHARS = 10_000
MIN_REPORT_WORDS = 200    # a shorter report is written a second time


def in_parallel(function, items):
    """Run function on every item at once and return the results in order."""
    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(function, items))


@contextmanager
def background():
    """A pool for work that goes on meanwhile. What is left at the end is not waited for."""
    pool = ThreadPoolExecutor(max_workers=4)
    try:
        yield pool
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


# ---------------------------------------------------------------------------
# Patent search steps
# ---------------------------------------------------------------------------

class PatentSearch:
    """One patent investigation: its plan, everything found, and what was read.

    With features and a concept, documents can be compared straight away; make_plan() is
    then only needed before searching. Without them, the plan is made here and has them.
    """

    def __init__(self, request, features=None, concept=None):
        self.request, self.features, self.concept = request, features, concept
        self.plan, self.queries, self.filters = {}, [], {}
        self.found = {}      # patent number -> search result, plus 'points' and 'score'
        self.charts = {}     # patent number -> full patent, plus its feature chart
        self.unread = set()  # patents that should have been read, but couldn't be
        self.log = []        # (query text, source, number of results or 'failed')
        self.recalled = 0    # patents added from earlier searches
        if not features:
            self.make_plan()

    def make_plan(self):
        self.plan = ask_json(sys_msgs.patent_plan_msg, self.request, patience=LONG_PATIENCE)
        self.features = self.features or [str(feature) for feature in as_list(self.plan.get('features'))]
        self.concept = self.concept or str(self.plan.get('concept') or self.request)
        self.filters = tidy_limits(self.plan.get('filters'))
        self.queries = as_list(self.plan.get('queries'))
        if self.features and len(self.queries) < MIN_QUERIES:
            self.queries = self.queries + self.queries_from_words()
        if not self.features or not self.queries:
            raise ModelError('the model did not produce a usable search plan')

    def queries_from_words(self):
        """Build queries that pair the invention itself with one of its features at a time.

        The backup model plans too few queries, and extra ones it writes lose sight of the
        invention. It is good at listing words, though.
        """
        try:
            words = ask_json(sys_msgs.search_words_msg, self.describe_target())
        except ModelError as error:
            print(f'  no extra queries: {error}')
            return []
        name, features = as_list(words.get('object')), as_list(words.get('features'))
        queries = [{'groups': [name]}, *({'groups': [name, feature]} for feature in features)]
        return queries if name else []

    def run_queries(self, queries):
        """Search every query and merge the results, best-ranked first."""
        done = {text for text, _, _ in self.log}
        new = {}
        for raw in queries:
            query = make_query(raw, self.plan.get('filters'))
            if query and query_text(query) not in done:
                new[query_text(query)] = query

        def search(query):
            try:
                return search_patents(query)
            except SourceError as error:
                return str(error), None

        for text, (source, results) in zip(new, in_parallel(search, new.values())):
            count = 'failed' if results is None else len(results)
            self.log.append((text, source, count))
            print(f'  {count:>6}  {text}  [{source}]')
            if results is not None:
                knowledge.remember([knowledge.patent_document(result) for result in results],
                                   ('patent', text, source))
            for rank, result in enumerate(results or []):
                # Patents ranked high by several queries collect the most points.
                self.add(result, 1 / (20 + rank))

    def recall(self):
        """Add patents from earlier searches that fit this concept."""
        results = [patent for patent in knowledge.recall_patents(self.concept)
                   if patent['number'] not in self.found and within_limits(patent, self.filters)]
        for rank, result in enumerate(results):
            self.add(result, 1 / (20 + rank))
        if results:
            self.recalled = len(results)
            print(f'  {len(results):>6}  more from the knowledge base')

    def add(self, result, points):
        entry = self.found.setdefault(result['number'], {**result, 'points': 0, 'score': None})
        entry['points'] += points
        entry['snippet'] = entry['snippet'] or result['snippet']

    def screen(self):
        """Score the most promising results that haven't been scored yet."""
        waiting = [entry for entry in self.found.values() if entry['score'] is None]
        waiting = sorted(waiting, key=lambda entry: -entry['points'])[:SCREEN_LIMIT]
        batches = [waiting[i:i + SCREEN_BATCH] for i in range(0, len(waiting), SCREEN_BATCH)]

        def score(batch):
            listing = '\n'.join(f'{number}. {entry["title"]} - {entry["snippet"][:350]}'
                                for number, entry in enumerate(batch))
            try:
                reply = ask_json(sys_msgs.patent_screen_msg,
                                 f'{self.describe_target()}\n\nRESULTS:\n{listing}')
                scores = reply.get('scores')
                return scores if isinstance(scores, dict) else {}
            except ModelError as error:
                print(f'  scoring failed for {len(batch)} results: {error}')
                return {}

        for batch, scores in zip(batches, in_parallel(score, batches)):
            numbers = [as_number(scores.get(str(number))) for number in range(len(batch))]
            if not any(number is not None for number in numbers):
                # Scoring failed. Still read these, best search rank first, rather than
                # drop them and report that nothing relevant exists.
                numbers = [MIN_SCORE] * len(batch)
            for entry, number in zip(batch, numbers):
                entry['score'] = number

    def read_best(self, count):
        """Read the best unread patents, replacing any that turn out to be outside the limits."""
        for _ in range(4):
            count = self.read_batch(count)
            if not count:
                break

    def read_batch(self, count):
        """Read patents in full and chart them. Returns how many were outside the limits."""
        chosen, families = [], {family_key(patent) for patent in self.charts.values()}
        for entry in sorted(self.found.values(),
                            key=lambda entry: (-(entry['score'] or 0), -entry['points'])):
            # The same invention is often published several times; read it once.
            family = family_key(entry)
            if (entry['score'] or 0) >= MIN_SCORE and entry['number'] not in self.charts \
                    and family not in families:
                chosen.append(entry)
                families.add(family)
            if len(chosen) == count:
                break

        def chart(entry):
            number = entry['number']
            try:
                patent = read_patent(entry)
                knowledge.remember([knowledge.patent_document(patent)])
                if not within_limits(patent, self.filters):
                    entry['score'] = 0   # web results only show their date once read
                    print(f'  skipped {number}: outside the requested dates or country')
                    return None
                result = self.chart(patent)
                print(f'  {number} ({result["basis"]}): relevance {result["relevance"]}/10, '
                      f'{result["title"][:70]}')
                return result
            except (SourceError, ModelError) as error:
                print(f'  skipped {number}: {error}')
                self.unread.add(number)
                return None

        for result in in_parallel(chart, chosen):
            if result:
                self.charts[result['number']] = result
        return sum(entry['score'] == 0 for entry in chosen)

    def chart(self, patent):
        """Ask which features a patent discloses, and verify the quotes it gives."""
        claims = '\n'.join(patent['independent_claims'])[:CLAIMS_CHARS]
        text = (f'TITLE: {patent["title"]}\nABSTRACT: {patent["abstract"]}\n'
                f'INDEPENDENT CLAIMS: {claims}\n'
                f'DESCRIPTION: {patent["description"][:DESCRIPTION_CHARS]}')
        reply = ask_json(sys_msgs.patent_chart_msg, f'{self.describe_target()}\n\nDOCUMENT:\n{text}')

        numbers = range(1, len(self.features) + 1)
        rows = [row for row in as_list(reply.get('features')) if isinstance(row, dict)]
        by_number = {as_number(row.get('feature')): row for row in rows}
        if set(by_number) != set(numbers) and len(rows) == len(numbers):
            by_number = dict(zip(numbers, rows))   # names instead of numbers, but in order

        plain_text, features = letters_only(text), []
        for number in numbers:
            row = by_number.get(number, {})
            status, quote = str(row.get('status', '')).lower(), str(row.get('quote') or '')
            if status == 'absent':
                quote = ''
            elif status not in ('disclosed', 'partial') or len(letters_only(quote)) < 12 \
                    or letters_only(quote) not in plain_text:
                status, quote = 'unverified', ''   # no clear answer, or the quote is made up
            features.append({'status': status, 'quote': quote})
        return {**patent, 'summary': str(reply.get('summary') or ''), 'features': features,
                'relevance': as_number(reply.get('relevance')) or 0,
                'by_backup': used_backup(reply)}

    def second_round(self):
        """Follow citations from the best patents, and search for what's still missing."""
        best = self.ranked()[:6]
        links = Counter()

        def linked(patent):
            try:
                return (patent['related'] or find_citing(patent['number'])
                        or cited_in_text(patent))
            except SourceError as error:
                print(f'  no citations for {patent["number"]}: {error}')
                return []

        codes = Counter(code for patent in best for code in patent['cpc'])
        documents = '\n'.join(
            f'- {patent["title"]}: {patent["summary"]} Covers: {self.coverage(patent)}'
            for patent in best)
        question = (f'{self.describe_target()}\n\nBEST DOCUMENTS:\n{documents}\n\n'
                    f'THEIR CPC CODES: {", ".join(code for code, _ in codes.most_common(15))}\n\n'
                    f'EARLIER QUERIES:\n' + '\n'.join(text for text, _, _ in self.log))

        with background() as pool:
            gaps = pool.submit(ask_json, sys_msgs.patent_gap_msg, question)
            for results in in_parallel(linked, self.ranked()[:12]):
                for related in results:
                    links[related['number']] += 1
                    self.add(related, 0)
            # A patent linked to several of the best ones is probably important.
            for number, count in links.items():
                self.found[number]['points'] += 0.04 * count
            print(f'  {len(links)} patents linked by citation or similarity')
            try:
                self.run_queries(as_list(gaps.result().get('queries')))
            except ModelError as error:
                print(f'  no extra queries: {error}')

    # Views of the results, for prompts and reports

    def describe_target(self):
        listing = '\n'.join(f'{number}. {text}' for number, text in enumerate(self.features, 1))
        return f'CONCEPT: {self.concept}\nFEATURES:\n{listing}'

    def ranked(self):
        return sorted(self.charts.values(), key=lambda patent: -patent['relevance'])

    def coverage(self, patent):
        return ', '.join(f'F{number} {row["status"]}'
                         for number, row in enumerate(patent['features'], 1))

    def dossier(self, limit=20):
        """Everything the report writer needs to know about the patents read."""
        sections = []
        for patent in self.ranked()[:limit]:
            quotes = '\n'.join(f'  F{number} {row["status"]}: "{row["quote"]}"'
                               for number, row in enumerate(patent['features'], 1) if row['quote'])
            sections.append(
                f'### {patent["number"]} - {patent["title"]}\n'
                f'Owner: {patent["assignee"]} | Priority: {patent["priority"]} | '
                f'Status: {patent["status"]} | Relevance: {patent["relevance"]}/10 | '
                f'Text read: {patent["basis"]}'
                f'{" | Compared by the less accurate backup model" if patent["by_backup"] else ""}\n'
                f'{patent["summary"]}\nCoverage: {self.coverage(patent)}\n{quotes}\n'
                f'First independent claim: {patent["independent_claims"][0][:900]}')
        if not sections:
            sections = ['Patents were found but NONE could be examined, so nothing can be '
                        'concluded about novelty. Say this first.' if self.unread
                        else 'No relevant patents were found.']
        return '\n\n'.join([self.limits(), *sections])

    def limits(self):
        """What could have been missed because a source was unavailable."""
        failed = sum(count == 'failed' for _, _, count in self.log)
        web = sum('web search' in source and count != 'failed' for _, source, count in self.log)
        small = sum(source == 'Europe PMC' and count != 'failed' for _, source, count in self.log)
        unread = len(self.unread - set(self.charts))
        partial = sum(patent['basis'] != 'full text' for patent in self.charts.values())
        by_backup = sum(patent['by_backup'] for patent in self.charts.values())
        parts = [f'Search quality: {len(self.log)} queries, {failed} failed, {web} used ordinary web '
                 f'search and Europe PMC (weaker).']
        if small:
            parts.append(f'{small} could only search the small Europe PMC collection, because web '
                         f'search was refusing requests (much weaker: most patents are missing).')
        parts.append(f'{len(self.charts)} patents examined, {partial} of them from the abstract or '
                     f'a snippet only.')
        if by_backup:
            parts.append(f'The smaller backup model compared {by_backup} of them. It is less '
                         f'accurate and often credits a patent with too much.')
        if unread:
            parts.append(f'{unread} more looked relevant but could not be examined.')
        return ' '.join(parts)

    def appendix(self):
        """Feature table and source list, built by code so they can't be invented."""
        marks = {'disclosed': '●', 'partial': '◐', 'absent': '–', 'unverified': '?'}
        numbers = range(1, len(self.features) + 1)
        lines = ['## Feature table', '',
                 self.limits(), '',
                 '● disclosed, ◐ partly, – not found in the text read, '
                 '? not confirmed: no clear answer, or the quote was not in the patent', '']
        if any(patent['by_backup'] for patent in self.charts.values()):
            lines += ['(backup) compared by the smaller, less accurate backup model', '']
        lines += [f'- **F{number}** {text}' for number, text in enumerate(self.features, 1)]
        lines += ['', '| Patent | Owner | Priority | Status | Text read | '
                  + ' | '.join(f'F{number}' for number in numbers) + ' |',
                  '|' + '---|' * (5 + len(self.features))]
        for patent in self.ranked():
            mark = '(backup) ' if patent['by_backup'] else ''
            lines.append(
                f'| [{patent["number"]}]({patent_url(patent["number"])}) {mark}'
                f'| {table_text(patent["assignee"])} | {patent["priority"]} '
                f'| {table_text(patent["status"])} | {patent["basis"]} | '
                + ' | '.join(marks[row['status']] for row in patent['features']) + ' |')
        lines += ['', '## Evidence', '']
        for patent in self.ranked():
            lines.append(f'**{patent["number"]}** {patent["title"]}')
            lines += [f'- F{number} ({row["status"]}): "{row["quote"]}"'
                      for number, row in enumerate(patent['features'], 1) if row['quote']]
            lines.append('')
        return '\n'.join(lines)

    def search_log(self):
        lines = ['## Search log', '', f'{len(self.found)} patents found, '
                 f'{len(self.charts)} examined. {self.recalled} were added from earlier '
                 f'searches in the knowledge base.', '']
        return '\n'.join(lines + [f'- `{text}` → {count} ({source})'
                                  for text, source, count in self.log])


def as_list(value):
    """The value if it is a list, otherwise an empty one. Models sometimes send other things."""
    return value if isinstance(value, list) else []


def used_backup(reply):
    """True if the backup model gave this reply from ask_json."""
    return BACKUP_MODEL != MODEL and reply.get('answered_by') == BACKUP_MODEL


def as_number(value):
    try:
        return round(float(value))
    except (TypeError, ValueError, OverflowError):
        return None


def family_key(patent):
    if patent.get('family'):
        return patent['family']
    return letters_only(patent['title'])[:60], patent['priority']


def table_text(text):
    return ' '.join(text.replace('|', '/').split())[:50]


# ---------------------------------------------------------------------------
# The two kinds of research
# ---------------------------------------------------------------------------

def first_round(request, queries=None, read=READ_FIRST_ROUND):
    """Plan, search, score and read. Raises SourceError if every query failed.

    The request is a text, or a PatentSearch that has already been planned.
    """
    search = request if isinstance(request, PatentSearch) else PatentSearch(request)
    search.run_queries(search.queries[:queries])
    # Too many failures would make "nothing found" look like good news.
    failures = [source for _, source, count in search.log if count == 'failed']
    if len(failures) * 2 > len(search.log) or not search.log:
        raise SourceError(f'most patent searches failed ({(failures or ["no usable queries"])[0]}). '
                          'Try later, or set up a free EPO key (see README.md)')
    search.recall()
    search.screen()
    search.read_best(read)
    return search


def research_patents(request):
    """Run a deep patent search and return the finished report."""
    answers.clear()
    print('\n[1/4] Planning, searching and reading patents...')
    search = first_round(request)

    print('\n[2/4] Second round: citations and gaps...')
    search.second_round()

    print('\n[3/4] Scoring and reading the new patents...')
    search.screen()
    search.read_best(READ_SECOND_ROUND)

    print('\n[4/4] Writing the report...\n')
    material = (f'USER REQUEST: {request}\n\n{search.describe_target()}\n\n'
                f'PATENTS FOUND: {len(search.found)}\n\n'
                f'PATENTS READ:\n{search.dossier()}')
    return write_report(search.plan.get('title'), sys_msgs.patent_report_msg, material, [search])


def research_ideas(request):
    """Invent ideas, check them against patents, and return the finished report."""
    answers.clear()
    print('\n[1/4] Learning what already exists...')
    landscape = PatentSearch(request)
    with background() as pool:
        paper_search = pool.submit(search_papers, str(landscape.plan.get('paper_query') or landscape.concept))
        first_round(landscape)
        papers = paper_search.result()
    print(f'  {len(papers)} research papers')
    knowledge.remember([knowledge.paper_document(paper) for paper in papers],
                       ('paper', str(landscape.plan.get('paper_query') or landscape.concept),
                        'arXiv + Crossref'))
    paper_list = '\n'.join(f'- {paper["title"]} ({paper["year"]}) {paper["url"]} {paper["abstract"]}'
                           for paper in papers) or 'None found.'
    context = (f'CHALLENGE: {request}\n\nPATENTS:\n{landscape.dossier(10)}\n\n'
               f'PAPERS (matched by keyword; some may be irrelevant):\n{paper_list}')

    print('\n[2/4] Inventing with five different methods...')

    def invent(method):
        name, description = method
        try:
            reply = ask_json(sys_msgs.idea_msg.format(method=description), context, creative_model)
        except ModelError as error:
            print(f'  {name} failed: {error}')
            return []
        ideas = [{**idea, 'method': name} for idea in as_list(reply.get('ideas'))
                 if isinstance(idea, dict) and idea.get('name') and idea.get('mechanism')]
        print(f'  {name}: ' + '; '.join(str(idea['name']) for idea in ideas))
        return ideas

    ideas = sum(in_parallel(invent, sys_msgs.idea_methods.items()), [])
    if not ideas:
        raise ModelError('no ideas were produced')

    print('\n[3/4] Choosing the strongest and checking each against patents...')
    picks = choose_ideas(ideas, context)

    def check(idea):
        try:
            return first_round(f'Prior-art check for this invention: {idea["name"]}. '
                               f'{idea["mechanism"]} Key insight: {idea.get("insight", "")}',
                               QUERIES_PER_IDEA, READ_PER_IDEA)
        except (ModelError, SourceError) as error:
            print(f'  could not check {idea["name"]}: {error}')
            return None

    checks = in_parallel(check, picks)

    print('\n[4/4] Writing the report...\n')
    sections = []
    for idea, search in zip(picks, checks):
        prior_art = (f'{search.describe_target()}\n{search.dossier()}' if search
                     else 'THE CHECK FAILED. Say that this idea has not been checked.')
        sections.append(f'# IDEA: {describe_idea(idea)}\nPanel: {idea["panel"]}\n\n'
                        f'PRIOR ART CHECK:\n{prior_art}')
    others = '\n'.join(f'- {idea["name"]}: {idea["mechanism"]}' for idea in ideas
                       if all(idea['name'] != pick['name'] for pick in picks))
    material = f'{context}\n\n' + '\n\n'.join(sections) + f'\n\nOTHER IDEAS:\n{others}'
    return write_report(f'Ideas {landscape.plan.get("title")}', sys_msgs.idea_report_msg, material,
                        [landscape, *filter(None, checks)], papers)


def choose_ideas(ideas, context):
    """Have a sceptical panel pick the best ideas."""
    listing = '\n\n'.join(f'{number}. {describe_idea(idea)}' for number, idea in enumerate(ideas))
    picks = []
    try:
        reply = ask_json(sys_msgs.idea_judge_msg.format(count=IDEAS_TO_CHECK),
                         f'{context}\n\nIDEAS:\n{listing}')
        for pick in as_list(reply.get('picks')):
            index = as_number(pick.get('index')) if isinstance(pick, dict) else None
            if index is not None and 0 <= index < len(ideas) and 'panel' not in ideas[index]:
                ideas[index]['panel'] = ', '.join(
                    f'{key} {pick.get(key)}' for key in ('novelty', 'feasibility', 'impact', 'reason'))
                picks.append(ideas[index])
    except ModelError as error:
        print(f'  panel failed: {error}')
    if not picks:
        # Without a panel, take one idea from each method.
        picks = list({idea['method']: idea for idea in ideas}.values())
        for idea in picks:
            idea['panel'] = 'not scored'
    return picks[:IDEAS_TO_CHECK]


def describe_idea(idea):
    return (f'{idea["name"]} (method: {idea["method"]})\nMechanism: {idea["mechanism"]}\n'
            f'Insight: {idea.get("insight", "")}\nInstead of: {idea.get("difference", "")}\n'
            f'Risk: {idea.get("risk", "")}')


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def backup_note(searches, wrote_text):
    """Say what the backup model did, or '' if it wasn't needed."""
    steps = answers[BACKUP_MODEL] if BACKUP_MODEL != MODEL else 0
    if not steps:
        return ''
    charts = [patent for search in searches for patent in search.charts.values()]
    planned = sum(used_backup(search.plan) for search in searches)
    compared = sum(patent['by_backup'] for patent in charts)
    done = []
    if planned:
        done.append(f'planned {planned} of {len(searches)} searches')
    if compared:
        done.append(f'compared {compared} of {len(charts)} patents, marked (backup) in the tables')
    if wrote_text:
        done.append('wrote the text below')
    return (f'**Backup model used:** {MODEL} was refusing requests, so the smaller {BACKUP_MODEL} did '
            f'{steps} of {sum(answers.values())} AI steps'
            + (f'. It {"; it ".join(done)}' if done else '')
            + '. It is less accurate and can miss close patents, so run the search again later '
              'before you rely on those parts.')


def write_report(title, instructions, material, searches, papers=()):
    """Write the report, add the evidence tables, save it, and return the main text."""
    title = str(title or 'Patent research')
    text, problem = '', 'the model wrote almost nothing'
    for _attempt in range(2):
        try:
            latest = stream_reply([{'role': 'system', 'content': instructions},
                                   {'role': 'user', 'content': material}], LONG_PATIENCE)
        except ModelError as error:
            latest, problem = '', str(error)
        text = max(text, latest, key=len)
        if len(text.split()) >= MIN_REPORT_WORDS:
            break
        print(f'\n\nThe report is incomplete: {problem}\n')
    note = backup_note(searches, getattr(text, 'model', None) == BACKUP_MODEL)
    if not text:
        # Don't lose the research: the evidence below is still worth saving.
        text = (f'**The written analysis is missing** ({problem}). '
                'The patents and evidence that were found are saved in the report file.')
        print(f'\n{text}\n')

    # Warn about any patent number in the text that never appeared in the search.
    known = {match for match in PATENT_NUMBER.findall(material)}
    known |= {number for search in searches for number in search.found}
    unknown = sorted({number for number in PATENT_NUMBER.findall(text)
                      if not any(item.startswith(number) for item in known)})
    if unknown:
        warning = f'**Warning:** these numbers were not in the search results: {", ".join(unknown)}'
        print(warning)
        text = f'{warning}\n\n{text}'
    if note:
        print(f'{note}\n')
        text = f'{note}\n\n{text}'

    parts = [f'# {title}', f'{datetime.now():%Y-%m-%d %H:%M}', text]
    for search in searches:
        if len(searches) > 1:
            parts.append(f'---\n\n# Evidence: {search.plan.get("title")}')
        parts += [search.appendix(), search.search_log()]
    if papers:
        parts.append('## Papers\n\n' + '\n'.join(
            f'- [{paper["title"]}]({paper["url"]}) {paper["year"]}' for paper in papers))
    parts.append('---\n\nAutomated search, not legal advice. Applications are '
                 'normally published 18 months after filing, so recent ones cannot be found.')

    REPORTS_DIR.mkdir(exist_ok=True)
    slug = re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')[:60] or 'report'
    path = REPORTS_DIR / f'{datetime.now():%Y%m%d-%H%M%S}-{slug}.md'
    path.write_text('\n\n'.join(parts) + '\n', encoding='utf-8', errors='replace')
    print(f'SAVED: {path}\n')
    knowledge.remember([knowledge.report_document(path)])
    return text
