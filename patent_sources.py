"""Finds and reads patents and research papers.

Patents come from the first of these that works:
  1. The European Patent Office's official service (OPS), which covers about
     100 countries. Needs a free key; see README.md. Best for heavy searching.
  2. Google Patents. No key, but it has no official service and blocks heavy
     automated use, so requests are spaced far apart. If it refuses, the
     program leaves it alone for a while instead of trying to get around it.
  3. Ordinary web search for patent pages, using several wordings of each query,
     together with Europe PMC's open patent collection (mostly before 2012).

The full text of a patent comes from EPO, SureChEMBL (an open database from
EMBL-EBI, no key needed) or its Google Patents page, whichever has it.

Papers come from arXiv and Crossref. Downloads are kept in the .cache folder.
"""

import hashlib
import html
import json
import os
import re
import threading
import time
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from ddgs.engines.yahoo import Yahoo

CACHE_DIR = Path(__file__).parent / '.cache'
CACHE_DAYS = 7
TIMEOUT = 25
BLOCKED_PAUSE = 1800     # after Google refuses, leave it alone for this many seconds
SERVICE_PAUSE = 120      # after an official service keeps failing, skip it for this many seconds
BUSY_WAITS = [20, 60]    # pauses when an official service says we ask too often
WEB_PAUSES = [10, 60, 600]   # rests when web search refuses: the first time, the second...
WEB_WORDINGS = 2         # how many wordings of each query to try in ordinary web search
MAX_CITED = 5            # patents mentioned in a description that are looked up

PATENT_NUMBER = re.compile(r'\b[A-Z]{2}\d{5,}[A-Z]?\d?\b')
OPS = 'https://ops.epo.org/3.2'

http = requests.Session()
http.headers['User-Agent'] = (
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
    '(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'
)


def own_part(name):
    """XPath for the part of a search result with this class, never that of a later result."""
    return (f"(.//div[contains(@class, '{name}')] | .//*[contains(@class, 'algo-sr')])[1]"
            f"[contains(@class, '{name}')]")


# Yahoo sends its results in two page layouts. The ddgs library finds nothing in the second,
# which also leaves a tag open, so that every result contains all the results after it.
# These settings read both. The quick web search in patent_searcher.py uses them as well.
Yahoo.items_xpath = "//*[contains(@class, 'algo-sr')]"
Yahoo.elements_xpath = {
    'title': own_part('Title') + "//h3//text()[not(ancestor::*[contains(@class, 'title-url')])]",
    'href': f"({own_part('Title')}//a/@href)[1]",
    'body': own_part('Text') + '//text()',
}

# Official services don't need to be told that we are a browser.
open_http = requests.Session()


class SourceError(Exception):
    """Raised when a source could not be searched or read."""


class Pacer:
    """Keeps requests to one website spaced out, even when threads share it."""

    def __init__(self, seconds):
        self.seconds = seconds
        self.next_time = 0.0
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            now = time.time()
            start = max(now, self.next_time)
            self.next_time = start + self.seconds
        time.sleep(start - now)

    def pause(self, seconds):
        """Hold back everyone's next request, because the website asked for a break."""
        with self.lock:
            self.next_time = max(self.next_time, time.time() + seconds)


google_pacer, epo_pacer, web_pacer = Pacer(5), Pacer(2.5), Pacer(3)
surechembl_pacer, europe_pmc_pacer = Pacer(0.5), Pacer(0.5)
service_resting = {}     # official service -> time it can be tried again
web_rest = {'until': 0.0, 'refusals': 0}   # the same for web search
web_lock = threading.Lock()
google_blocked_until = 0.0


def clean(text):
    """Strip HTML tags and entities, and squeeze whitespace."""
    text = html.unescape(re.sub(r'<[^<>]+>', '', text or ''))
    return ' '.join(text.encode('utf-8', 'ignore').decode('utf-8').split())   # drops broken characters


def cached(key, fetch):
    """Return a saved result, or fetch it and save it (unless it is empty)."""
    name = hashlib.sha256(key.encode('utf-8', 'replace')).hexdigest()[:32]
    path = CACHE_DIR / f'{name}.json'
    try:
        if time.time() - path.stat().st_mtime < CACHE_DAYS * 86400:
            return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        pass
    try:
        result = fetch()
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as error:
        # It answered, but not in its usual form. One odd reply must not stop a long search.
        raise SourceError(f'unexpected reply to "{key[:40]}"') from error
    if not result:
        return result
    try:
        CACHE_DIR.mkdir(exist_ok=True)
        path.write_text(json.dumps(result), encoding='utf-8')
    except OSError:
        pass   # the cache only saves time; never lose a result because of it
    return result


def get_service(name, pacer, url, **options):
    """GET from an official service, retrying brief failures. None if it doesn't exist there."""
    if time.time() < service_resting.get(name, 0):
        raise SourceError(f'{name} is not responding')
    for brief_wait, busy_wait in zip([2, 6, None], [*BUSY_WAITS, None]):
        pacer.wait()
        try:
            response = open_http.get(url, timeout=TIMEOUT, **options)
            status = response.status_code
            if status < 400:
                return response
        except requests.RequestException as error:
            status = type(error).__name__
        if status == 404:
            return None
        if status in (400, 413, 414):
            raise SourceError(f'{name} did not accept the request ({status})')
        if brief_wait:
            pacer.pause(busy_wait if status in (403, 429) else brief_wait)
    service_resting[name] = time.time() + SERVICE_PAUSE
    raise SourceError(f'{name} failed ({status})')


def get_open_data(name, pacer, url, **params):
    """GET JSON from an official service. Returns None if it doesn't exist there."""
    response = get_service(name, pacer, url, params=params)
    return None if response is None else response.json()


# ---------------------------------------------------------------------------
# Patent search
# ---------------------------------------------------------------------------

def make_query(raw, filters):
    """Tidy a query written by the model. Returns None if it is unusable.

    'groups' is a list of synonym lists: a patent must match at least one term
    from every group. Example: [['separator', 'membrane'], ['dendrite']]
    """
    if not isinstance(raw, dict):
        return None
    groups = []
    for group in raw['groups'] if isinstance(raw.get('groups'), list) else []:
        terms = [' '.join(re.sub(r'[^\w\s-]', ' ', str(term)).split())
                 for term in (group if isinstance(group, list) else [group])]
        if any(terms):
            groups.append([term for term in terms if term])
    cpc = re.sub(r'\s', '', str(raw.get('cpc') or '')).upper()
    if not re.fullmatch(r'[A-HY]\d{2}[A-Z]\d+/\d+', cpc):
        cpc = ''

    groups = groups[:3]   # every extra group shrinks the results; four usually find nothing
    limits = tidy_limits(filters)
    return {'groups': groups, 'cpc': cpc, 'limits': limits} if groups or cpc else None


def tidy_limits(filters):
    """Keep only the usable limits on date, owner, inventor and country."""
    limits = {}
    for name, value in (filters if isinstance(filters, dict) else {}).items():
        value = ' '.join(re.sub(r'[&="]', ' ', str(value or '')).split())
        if name in ('before', 'after'):
            value = re.sub(r'\D', '', value)
            value = value + '0101' if len(value) == 4 else value
            value = value if len(value) == 8 else ''
        if value and name in ('before', 'after', 'assignee', 'inventor', 'country'):
            limits[name] = value
    return limits


def within_limits(patent, limits):
    """False if the patent's known date or country is outside the limits."""
    date = re.sub(r'\D', '', patent['priority'])
    if date and not limits.get('after', '0') <= date < limits.get('before', '99999999'):
        return False
    return patent['number'].startswith(limits.get('country', '').upper())


def quoted(term):
    return f'"{term}"' if re.search(r'\W', term) else term


def query_text(query):
    """The query in Google Patents form. Also used in the report's search log."""
    parts = [f'q=({" OR ".join(map(quoted, group))})' for group in query['groups']]
    if query['cpc']:
        parts.append(f'q={query["cpc"]}')
    for name, value in query['limits'].items():
        parts.append(f'{name}={"priority:" if name in ("before", "after") else ""}{value}')
    return '&'.join(parts)


def search_patents(query):
    """Return (source name, list of patents) for a query from make_query."""
    sources = [('Google Patents', search_google)]
    if epo_is_set_up():
        sources.insert(0, ('EPO', search_epo))
    problems = []
    for name, search in sources:
        try:
            return name, cached(f'{name} {query_text(query)}', lambda: search(query))
        except SourceError as error:
            problems.append(str(error))

    # Neither is available, so combine two weaker sources.
    found, worked = {}, []
    for name, search in (('web search', search_by_web), ('Europe PMC', search_europe_pmc)):
        try:
            for patent in cached(f'open {name} {query_text(query)}', lambda: search(query)):
                found.setdefault(patent['number'], patent)
            worked.append(name)
        except SourceError as error:
            problems.append(str(error))
    # Europe PMC is small: when web search failed, finding nothing there proves nothing.
    if not found and 'web search' not in worked:
        raise SourceError('; '.join(problems))
    return ' + '.join(worked), [patent for patent in found.values()
                                if within_limits(patent, query['limits'])]


def get_google(url, **options):
    """GET a Google Patents page, or raise SourceError if Google refuses."""
    global google_blocked_until
    for wait in (google_pacer.wait, None):   # check again after waiting for a turn
        if time.time() < google_blocked_until:
            raise SourceError('Google Patents is refusing automated requests')
        if wait:
            wait()
    try:
        response = http.get(url, timeout=TIMEOUT, **options)
        if response.status_code in (403, 429, 503):
            google_blocked_until = time.time() + BLOCKED_PAUSE
            raise SourceError('Google Patents is refusing automated requests')
        response.raise_for_status()
        return response
    except requests.RequestException as error:
        raise SourceError(f'Google Patents failed ({type(error).__name__})') from error


def search_google(query):
    response = get_google('https://patents.google.com/xhr/query',
                          params={'url': f'{query_text(query)}&num=25'})
    found = []
    for cluster in response.json()['results']['cluster'] or []:
        for item in cluster.get('result', []):
            patent = item.get('patent') or {}
            if re.fullmatch(r'[A-Z]{2}[A-Z0-9]{2,20}', clean(patent.get('publication_number'))):
                found.append({
                    'number': clean(patent['publication_number']),
                    'title': clean(patent.get('title')),
                    'snippet': clean(patent.get('snippet')),
                    'priority': clean(patent.get('priority_date')),
                    'assignee': clean(patent.get('assignee')),
                })
    return found


def web_wordings(groups):
    """Turn synonym groups into plain searches, using different synonyms in each."""
    count = min(WEB_WORDINGS, max(map(len, groups)))
    return list(dict.fromkeys(' '.join(group[i % len(group)] for group in groups)
                              for i in range(count)))


def search_by_web(query):
    """Ordinary web search limited to patent pages, with several wordings per query."""
    groups = query['groups'][:3] or [[query['cpc']]]
    owner = ' '.join(query['limits'].get(name, '') for name in ('assignee', 'inventor'))
    found = {}
    while groups and not found:
        wordings = web_wordings(groups)
        for words, page in [(words, 1) for words in wordings] + [(wordings[0], 2)]:
            if page == 2 and not found:
                break
            try:
                patents = web_patents(f'{words} {owner}'.strip(), page)
            except SourceError:
                if found:
                    break   # refused halfway: keep what we have
                raise
            for patent in patents:
                found.setdefault(patent['number'], patent)
        groups = groups[:-1]   # too specific: try again with one idea less
    # A search that always has results tells "no such patents" from "web search is broken".
    if not found and not web_patents('battery', 1):
        raise SourceError('web search returned nothing')
    return list(found.values())


def web_patents(words, page):
    """One page of patents from web search. Raises SourceError if it keeps refusing."""
    for _attempt in WEB_PAUSES:
        rest = web_rest['until'] - time.time()
        if rest > WEB_PAUSES[-2]:
            break   # it kept refusing after shorter breaks, so leave it alone
        time.sleep(max(0, rest))
        found = ask_yahoo(words, page)
        if found == []:
            # Yahoo sometimes shows an empty page for a search that does have results.
            found = ask_yahoo(words, page)
        if found is not None:
            web_rest['refusals'] = 0
            return found
        with web_lock:
            if time.time() >= web_rest['until']:   # otherwise another thread has noted it
                pause = WEB_PAUSES[min(web_rest['refusals'], len(WEB_PAUSES) - 1)]
                web_rest.update(until=time.time() + pause, refusals=web_rest['refusals'] + 1)
                print(f'  web search refused or did not answer; leaving it alone for {pause}s')
    raise SourceError('web search is refusing requests')


def ask_yahoo(words, page):
    """One page of patents from Yahoo, or None if it refused or didn't answer.

    Of the free search engines, only Yahoo can search patent pages reliably.
    """
    web_pacer.wait()
    try:
        results = Yahoo(timeout=10).search(f'site:patents.google.com {words}', page=page)
    except Exception:   # the library raises many kinds of errors
        return None
    if results is None:
        return None
    found = []
    for result in results:
        match = re.search(r'patents\.google\.com/patent/([A-Z]{2}\w+)', result.href)
        if match:
            number = match.group(1)
            # The title is '<number> - <title> - Google Patents', sometimes with more around it.
            title = clean(result.title).rpartition(f'{number} - ')[2].split(' - Google')[0]
            found.append({'number': number, 'title': title, 'snippet': clean(result.body),
                          'priority': '', 'assignee': ''})
    return found


def search_europe_pmc(query):
    """Search titles and abstracts in Europe PMC's patent collection."""
    if not query['groups']:
        return []
    words = ' AND '.join('(' + ' OR '.join(f'"{term}"' for term in group) + ')'
                         for group in query['groups'])
    data = get_open_data('Europe PMC', europe_pmc_pacer,
                         'https://www.ebi.ac.uk/europepmc/webservices/rest/search',
                         query=f'SRC:PAT AND {words}', format='json', resultType='core',
                         pageSize=25) or {}
    found = []
    for item in (data.get('resultList') or {}).get('result') or []:
        details = item.get('patentDetails') or {}
        match = re.match(r'([A-Z]{2})(\d+)', item.get('id', ''))
        if not match:
            continue
        country, digits = match.groups()
        kind = clean(details.get('typeCode'))
        if country == 'US' and kind.startswith('A') and len(digits) == 10:
            digits = f'{digits[:4]}0{digits[4:]}'   # Google writes these with 11 digits
        dates = [clean(claim.get('priorityDate'))
                 for claim in (details.get('priorityList') or {}).get('priority') or []]
        codes = [re.match(r'[A-HY]\d{2}[A-Z]\d+/\d+', code.get('classification') or '')
                 for code in (details.get('classifierList') or {}).get('classifier') or []]
        found.append({
            'number': f'{country}{digits}{kind}',
            'title': clean(item.get('title')),
            'snippet': clean(item.get('abstractText')),
            'priority': min(filter(None, dates), default=''),
            'assignee': '',
            'cpc': list(dict.fromkeys(code.group(0) for code in codes if code)),
        })
    return found


# ---------------------------------------------------------------------------
# European Patent Office (OPS)
# ---------------------------------------------------------------------------

epo_token = {'value': '', 'expires': 0.0}
epo_token_lock = threading.Lock()


def epo_is_set_up():
    return bool(os.environ.get('EPO_KEY') and os.environ.get('EPO_SECRET'))


def epo_access_token():
    """Log in to OPS, or return the token from an earlier login."""
    with epo_token_lock:
        if time.time() > epo_token['expires']:
            if time.time() < service_resting.get('EPO', 0):
                raise SourceError('EPO is not responding')
            try:
                reply = requests.post(f'{OPS}/auth/accesstoken', timeout=TIMEOUT,
                                      auth=(os.environ['EPO_KEY'], os.environ['EPO_SECRET']),
                                      data={'grant_type': 'client_credentials'})
                if reply.status_code in (400, 401):
                    raise SourceError('EPO rejected EPO_KEY / EPO_SECRET')
                reply.raise_for_status()
                epo_token.update(value=reply.json()['access_token'], expires=time.time() + 900)
            except (SourceError, requests.RequestException, KeyError, TypeError, ValueError) as error:
                service_resting['EPO'] = time.time() + SERVICE_PAUSE
                raise SourceError(f'EPO login failed ({error})') from error
        return epo_token['value']


def get_epo(path, **params):
    """GET something from OPS as parsed XML. Returns None if it doesn't exist."""
    response = get_service('EPO', epo_pacer, f'{OPS}/rest-services/{path}', params=params,
                           headers={'Authorization': f'Bearer {epo_access_token()}',
                                    'Accept': 'application/xml'})
    if response is None:
        return None
    try:
        root = ElementTree.fromstring(response.content)
    except ElementTree.ParseError as error:
        raise SourceError(f'EPO sent an unexpected reply ({error})') from error
    for element in root.iter():   # drop namespaces: {http://...}claim -> claim
        element.tag = element.tag.rsplit('}', 1)[-1]
    return root


def search_epo(query):
    """Search titles and abstracts. OPS allows about 10 terms, so groups are cut to 3."""
    parts = ['(' + ' or '.join(f'ta="{term}"' for term in group[:3]) + ')'
             for group in query['groups'][:3]]
    if query['cpc']:
        parts.append(f'cpc=/low {query["cpc"]}')
    limits = query['limits']
    for name, field in (('assignee', 'pa'), ('inventor', 'in'), ('country', 'pn')):
        if name in limits:
            parts.append(f'{field}="{limits[name]}"')
    # OPS filters by publication date, which comes up to 2-3 years after the
    # priority date. Search wide, then filter by the real priority date below.
    if 'after' in limits:
        parts.append(f'pd>={limits["after"]}')
    if 'before' in limits:
        parts.append(f'pd<={int(limits["before"]) + 30000}')

    found = run_epo_search(' and '.join(parts))
    return [patent for patent in found
            if limits.get('after', '0') <= patent['priority'].replace('-', '')
            < limits.get('before', '99999999')]


def run_epo_search(cql):
    root = get_epo('published-data/search/biblio', q=cql, Range='1-50')
    return [] if root is None else [
        read_epo_document(document) for document in root.iter('exchange-document')
        if document.get('country') and document.get('doc-number')]


def english(elements):
    """Text of the English element, or of the first one if none is English."""
    elements = sorted(elements, key=lambda element: element.get('lang') != 'en')
    return ' '.join(' '.join(elements[0].itertext()).split()) if elements else ''


def read_epo_document(document):
    country, digits, kind = (document.get(name, '') for name in ('country', 'doc-number', 'kind'))
    if country == 'US' and kind.startswith('A') and len(digits) == 10:
        digits = f'{digits[:4]}0{digits[4:]}'   # Google writes these with 11 digits
    dates = [date.text for claim in document.iter('priority-claim') for date in claim.iter('date')
             if date.text and len(date.text) == 8]
    dates = dates or [date.text for reference in document.iter('publication-reference')
                      for date in reference.iter('date') if date.text]
    first = min(dates, default='')
    owners = [name.text for name in document.findall('.//applicant/applicant-name/name') if name.text]
    return {
        'number': f'{country}{digits}{kind}',
        'title': english(document.findall('.//invention-title')),
        'snippet': english(document.findall('abstract')),
        'priority': f'{first[:4]}-{first[4:6]}-{first[6:8]}' if first else '',
        'assignee': clean(owners[0]) if owners else '',
        'family': document.get('family-id', ''),
    }


def find_citing(number):
    """Patents that cite this one, from EPO. Empty if no EPO key is set."""
    if not epo_is_set_up():
        return []
    match = re.match(r'([A-Z]{2})(\d+)', number)
    if not match:   # designs and plants have letters here
        return []
    country, digits = match.groups()
    if country == 'US' and len(digits) == 11:
        digits = digits[:4] + digits[5:]
    return cached(f'citing {number}', lambda: run_epo_search(f'ct={country}{digits}'))


def read_epo_text(number):
    """Full text from EPO, which has it mainly for EP and WO patents."""
    match = re.fullmatch(r'(EP|WO)(\d+)([A-Z]\d?)', number)
    if not match or not epo_is_set_up():
        return None
    parts = {}
    for part in ('claims', 'description'):
        root = get_epo(f'published-data/publication/docdb/{".".join(match.groups())}/{part}')
        blocks = [] if root is None else list(root.iter(part))
        blocks.sort(key=lambda block: (block.get('lang') or '').lower() != 'en')
        tag = 'claim-text' if part == 'claims' else 'p'
        parts[part] = [' '.join(' '.join(item.itertext()).split())
                       for item in blocks[0].iter(tag)] if blocks else []
    if not parts['claims'] and not parts['description']:
        return None
    return {'independent_claims': independent(parts['claims']),
            'description': '\n'.join(parts['description']), 'basis': 'full text'}


def independent(claims):
    """Leave out claims that refer to another claim, and cancelled ones."""
    dependent = r'\b(claims?|anspruch|revendications?)\s+\d|\bpreceding claims?\b|\(cancell?ed\)'
    return [claim for claim in claims
            if not re.search(dependent, claim, re.I)] or claims[:1] or ['']


# ---------------------------------------------------------------------------
# SureChEMBL
# ---------------------------------------------------------------------------

def read_surechembl(number):
    """Full text from SureChEMBL. Returns None if it has no text for this patent."""
    match = re.fullmatch(r'([A-Z]{2})(\d+)([A-Z]\d?)', number)
    if not match:
        return None
    country, digits, kind = match.groups()
    if country == 'WO' and len(digits) == 7:   # WO9637608 -> WO1996037608
        digits = f'{"19" if digits[0] in "789" else "20"}{digits[:2]}0{digits[2:]}'
    data = get_open_data('SureChEMBL', surechembl_pacer,
                         'https://www.surechembl.org/api/patent/get_patent/'
                         f'{country}-{digits}-{kind}')
    if not data:
        return None

    def section(name):
        """The English version of a section, or the first one if none is English."""
        versions = [part for part in data.get(name) or [] if part.get('text')]
        versions.sort(key=lambda part: part.get('language') != 'EN')
        return BeautifulSoup(versions[0]['text'] if versions else '', 'html.parser')

    def plain(element):
        return ' '.join(element.get_text(' ').split())

    claims = [plain(claim) for claim in section('claims').select('claim')]
    description = plain(section('description'))
    if not claims and not description:
        return None
    dates = re.findall(r'<date>(\d{8})</date>', ' '.join(data.get('priority_claims') or []))
    first = min(dates, default='')
    owner = re.search(r'<applicant\b.*?<(?:last-)?name>(.*?)</',
                      ' '.join(data.get('parties') or []), re.DOTALL)
    return {
        'title': plain(section('title')),
        'abstract': plain(section('abstract_text')),
        'priority': f'{first[:4]}-{first[4:6]}-{first[6:]}' if first else '',
        'assignee': clean(owner.group(1)) if owner else '',
        'independent_claims': independent(claims),
        'description': description,
        'basis': 'full text',
    }


def cited_in_text(patent):
    """Look up the US patents that a description mentions, as search results."""
    text, numbers = patent['description'], []
    for match in re.finditer(r'(?:Pat(?:ent)?s?\.?\s*(?:Nos?\.?|Numbers?)?\s*)(\d{1,2},\d{3},\d{3})\b'
                             r'|\b(20[0-2]\d)\s?/\s?(\d{7})\b', text):
        granted, year, serial = match.groups()
        if granted:
            digits = granted.replace(',', '')
            # Grants became B1/B2 instead of A in January 2001.
            numbers.append([f'US{digits}{kind}' for kind in
                            (('A',) if int(digits) < 6167569 else ('B2', 'B1'))])
        else:
            numbers.append([f'US{year}{serial}A1'])

    found = {}
    for options in numbers:
        if len(found) == MAX_CITED:
            break
        if patent['number'] in options or any(option in found for option in options):
            continue
        for number in options:
            details = cached(f'SureChEMBL {number}', lambda: read_surechembl(number))
            if details:
                found[number] = {'number': number, 'title': details['title'],
                                 'snippet': details['abstract'], 'priority': details['priority'],
                                 'assignee': details['assignee']}
                break
    return list(found.values())


# ---------------------------------------------------------------------------
# Reading one patent
# ---------------------------------------------------------------------------

def patent_url(number):
    return f'https://patents.google.com/patent/{number}/en'


def read_patent(entry):
    """Get the fullest text available for a search result.

    The result's 'basis' says what that is: 'full text' or 'abstract only'.
    """
    patent = {'status': 'unknown', 'abstract': entry['snippet'], 'independent_claims': [''],
              'description': '', 'cpc': [], 'related': [], **entry, 'basis': 'abstract only'}
    number, problem = entry['number'], ''
    for name, read in (('EPO text', read_epo_text), ('SureChEMBL', read_surechembl),
                       ('Google page', read_google_page)):
        try:
            text = cached(f'{name} {number}', lambda: read(number))
            if text:
                # Keep what the search already told us where the page has gaps.
                return {**patent, **{key: value for key, value in text.items() if value}}
        except SourceError as error:
            problem = str(error)
    if len(entry['snippet']) < 80:
        raise SourceError(problem or 'no readable text')
    return patent


def read_google_page(number):
    page = BeautifulSoup(get_google(patent_url(number)).content, 'html.parser')
    # Translated patents also include the original-language text; drop it.
    for original in page.select('.google-src-text'):
        original.decompose()

    def text_of(selector):
        element = page.select_one(selector)
        return ' '.join(element.get_text(' ').split()) if element else ''

    claims = [
        ' '.join(claim.get_text(' ').split())
        for claim in page.select('section[itemprop=claims] div.claim[id]')
        if not claim.find_parent(class_='claim-dependent')
    ]
    title = page.select_one('meta[name="DC.title"]')
    codes = [code.get_text(strip=True)
             for code in page.select('li[itemprop=classifications] span[itemprop=Code]')]

    patent = {
        'title': ' '.join(title['content'].split()) if title else '',
        'priority': text_of('time[itemprop=priorityDate]'),
        'assignee': text_of('[itemprop=assigneeCurrent]') or text_of('[itemprop=assigneeOriginal]'),
        'status': text_of('[itemprop=legalStatusIfi]') or 'unknown',
        'abstract': text_of('section[itemprop=abstract] [itemprop=content]'),
        'independent_claims': claims or [text_of('section[itemprop=claims] [itemprop=content]')],
        'description': text_of('section[itemprop=description] [itemprop=content]'),
        # Only full codes such as H01M50/449, not their parent headings.
        'cpc': list(dict.fromkeys(code for code in codes if '/' in code)),
        'related': read_related(page),
        'basis': 'full text',
    }
    if not (patent['description'] or any(patent['independent_claims'])):
        return None
    return patent


def read_related(page):
    """Collect the patents this one cites, is cited by, or resembles."""
    related = {}
    for row in page.select('tr[itemprop^=backwardReferences], tr[itemprop^=forwardReferences], '
                           'tr[itemprop=similarDocuments]'):
        number = row.select_one('[itemprop=publicationNumber]')
        title = row.select_one('[itemprop=title]')
        if number and title:
            number = number.get_text(strip=True)
            priority = row.select_one('[itemprop=priorityDate]')
            assignee = row.select_one('[itemprop=assigneeOriginal]')
            related[number] = {
                'number': number,
                'title': ' '.join(title.get_text(' ').split()),
                'snippet': '',
                'priority': priority.get_text(strip=True) if priority else '',
                'assignee': assignee.get_text(strip=True) if assignee else '',
            }
    return list(related.values())


# ---------------------------------------------------------------------------
# Research papers
# ---------------------------------------------------------------------------

def search_papers(words):
    """Search arXiv and Crossref. A source that fails is skipped with a notice."""
    papers = []
    for search in (search_arxiv, search_crossref):
        try:
            papers += cached(f'{search.__name__} {words}', lambda: search(words))
        except (requests.RequestException, ElementTree.ParseError, SourceError) as error:
            print(f'  {search.__name__} failed ({type(error).__name__}); skipping it')
    return papers


def search_arxiv(words):
    terms = re.findall(r'\w+', words)[:6]
    for wait in (4, 0):   # arXiv asks for at least 3 seconds between requests
        response = http.get('https://export.arxiv.org/api/query', timeout=TIMEOUT, params={
            'search_query': ' AND '.join(f'all:{term}' for term in terms),
            'max_results': 8, 'sortBy': 'relevance'})
        if response.ok:
            break
        time.sleep(wait)
    response.raise_for_status()
    atom = '{http://www.w3.org/2005/Atom}'
    return [
        {'title': clean(entry.findtext(f'{atom}title')),
         'year': (entry.findtext(f'{atom}published') or '')[:4],
         'url': entry.findtext(f'{atom}id'),
         'abstract': clean(entry.findtext(f'{atom}summary'))[:900]}
        for entry in ElementTree.fromstring(response.content).iter(f'{atom}entry')
    ]


def search_crossref(words):
    response = http.get('https://api.crossref.org/works', timeout=TIMEOUT, params={
        'query.bibliographic': words, 'rows': 8, 'filter': 'type:journal-article',
        'select': 'title,DOI,issued,abstract'})
    response.raise_for_status()
    return [
        {'title': clean(item['title'][0]),
         'year': str(((item.get('issued') or {}).get('date-parts') or [['']])[0][0] or ''),
         'url': f'https://doi.org/{item["DOI"]}',
         'abstract': clean(item.get('abstract'))[:900]}
        for item in response.json()['message']['items'] if item.get('title')
    ]
