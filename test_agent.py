"""Checks that the agent works.

    python test_agent.py          fast tests of the program's logic; no internet needed
    python test_agent.py --live   also checks the real model and search services
"""

import os
import socket
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / '.env')
os.environ.setdefault('NVIDIA_API_KEY', 'nvapi-not-set')   # lets the offline tests run without a key

import numpy
from fastapi.testclient import TestClient

import api
import elicitation
import ideas
import knowledge
import models
import patent_sources as sources
import research
import patent_searcher
import sys_msgs

LIVE = '--live' in sys.argv

PATENT_PAGE = b"""<html><head><meta name="DC.title" content="Folding helmet"></head><body>
<time itemprop="priorityDate">2019-01-02</time>
<dd itemprop="assigneeCurrent">Acme</dd>
<section itemprop="abstract"><div itemprop="content">A helmet that folds flat.</div></section>
<section itemprop="claims"><div itemprop="content">
  <div class="claim"><div class="claim" id="CLM-1">1. A helmet with origami creases.</div></div>
  <div class="claim-dependent"><div class="claim" id="CLM-2">2. The helmet of claim 1.</div></div>
</div></section>
<section itemprop="description"><div itemprop="content">The shell has origami creases
  <span class="google-src-text">ORIGINAL</span> so that it folds flat in one motion.</div></section>
<li itemprop="classifications"><span itemprop="Code">A42B</span></li>
<li itemprop="classifications"><span itemprop="Code">A42B3/32</span></li>
<table><tr itemprop="similarDocuments"><td><span itemprop="publicationNumber">US1111111B2</span></td>
<td itemprop="title">Other helmet</td></tr></table></body></html>"""

EPO_DOCUMENT = """<exchange-document family-id="{family}" country="{country}" doc-number="{number}" kind="{kind}">
<bibliographic-data><parties><applicants><applicant><applicant-name><name>ACME</name></applicant-name>
</applicant></applicants></parties><priority-claims><priority-claim><document-id><date>{date}</date>
</document-id></priority-claim></priority-claims><invention-title lang="de">Helm</invention-title>
<invention-title lang="en">Folding helmet</invention-title></bibliographic-data>
<abstract lang="en"><p>A helmet that folds.</p></abstract></exchange-document>"""

EPO_SEARCH = ('<r xmlns="http://www.epo.org/exchange">'
              + EPO_DOCUMENT.format(family=1, country='US', number='2020123456', kind='A1', date='20190102')
              + EPO_DOCUMENT.format(family=2, country='EP', number='3456789', kind='B1', date='20210102')
              + '</r>').encode()

ENTRY = {'number': 'US10000001B2', 'title': 'Helmet', 'snippet': 'short', 'priority': '', 'assignee': ''}


def reply(content=b'', status=200):
    return SimpleNamespace(status_code=status, content=content, raise_for_status=lambda: None)


HELMET = {'title': 'Folding helmet', 'summary': 'A helmet that folds flat and calls for help.',
          'problem': 'Bulky', 'users': 'Commuters', 'features': ['folds flat', 'calls for help'],
          'requirements': ['fits a bag'], 'limits': ['under 400 g']}


def fake_embed(texts):
    """Vectors that are similar when texts share words, without the real model."""
    vectors = numpy.full((len(texts), 256), 0.001, dtype='float32')
    for row, text in enumerate(texts):
        for word in text.lower().split():
            vectors[row, sum(map(ord, word)) % 256] += 1
    return vectors / numpy.linalg.norm(vectors, axis=1, keepdims=True)


def web_page(source, text, **options):
    return {'kind': 'web', 'source': source, 'title': 'Page', 'text': text, **options}


class FakeClock:
    """Waiting takes no time, but the program believes that it does."""

    def __init__(self):
        self.now = 1_000_000_000.0

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def fake_model(main, backup=None, patience=models.PATIENCE):
    """A models.Model that gets its replies from these functions, which take the messages."""
    return SimpleNamespace(patience=patience, main=SimpleNamespace(stream=Mock(side_effect=main)),
                           backup=backup and SimpleNamespace(stream=Mock(side_effect=backup)))


def says(text):
    return lambda messages: [SimpleNamespace(content=text)]


def fails(message):
    def stream(messages):
        raise Exception(message)
    return stream


class OfflineTests(unittest.TestCase):
    def setUp(self):
        # Work left in the background must end with its test. Later it would reach the real files.
        waiting = patch.object(ideas, 'background', lambda: ThreadPoolExecutor(4)), \
            patch.object(research, 'background', lambda: ThreadPoolExecutor(4))
        # Nothing here may use the internet, not even when the program hides the failure.
        contacted, look_up = [], socket.getaddrinfo
        def local_only(host, *arguments, **options):
            if host in ('127.0.0.1', 'localhost', '::1', None):
                return look_up(host, *arguments, **options)
            contacted.append(host)
            raise OSError('no internet in these tests')
        for change in (*waiting, patch.object(socket, 'getaddrinfo', local_only)):
            change.start()
            self.addCleanup(change.stop)
        self.addCleanup(lambda: self.assertEqual(contacted, []))
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        no_wait = SimpleNamespace(wait=lambda: None, pause=lambda seconds: None)
        # Every test gets an empty cache, no EPO key, no pauses and no refusal from Google.
        for change in (
            patch.object(sources, 'CACHE_DIR', Path(folder.name)),
            patch.object(knowledge, 'DB_FILE', Path(folder.name) / 'test.db'),
            patch.object(ideas, 'DB_FILE', Path(folder.name) / 'idea.db'),
            patch.object(ideas, 'SQL_FILE', Path(folder.name) / 'idea.sql'),
            patch.object(knowledge, 'start_indexing'),   # tests call index_pending themselves
            patch.object(knowledge, 'embed', side_effect=fake_embed),
            patch.object(sources, 'google_blocked_until', 0.0),
            patch.multiple(sources, google_pacer=no_wait, epo_pacer=no_wait, web_pacer=no_wait,
                           surechembl_pacer=no_wait, europe_pmc_pacer=no_wait, service_resting={},
                           web_rest={'until': 0.0, 'refusals': 0}),
            patch.object(models, 'rate_limit', models.RateLimit()),
            patch.object(models, 'print', create=True),   # keep simulated rate limits quiet
            patch.dict(os.environ, {'EPO_KEY': '', 'EPO_SECRET': ''}),
        ):
            change.start()
            self.addCleanup(change.stop)
        models.answers.clear()

    def test_query_is_tidied(self):
        query = sources.make_query(
            {'groups': [['fold flat', 'collapsible'], 'helmet'], 'cpc': 'a42b 3/32'},
            {'before': '2020', 'after': 'soon', 'junk': 'x'})
        self.assertEqual(sources.query_text(query),
                         'q=("fold flat" OR collapsible)&q=(helmet)&q=A42B3/32&before=priority:20200101')
        self.assertIsNone(sources.make_query({'groups': [], 'cpc': 'nonsense'}, None))

    def test_google_patent_page_is_read(self):
        with patch.object(sources, 'read_surechembl', return_value=None), \
                patch.object(sources, 'get_google', return_value=reply(PATENT_PAGE)):
            patent = sources.read_patent(ENTRY)
        self.assertEqual(patent['basis'], 'full text')
        self.assertEqual(patent['independent_claims'], ['1. A helmet with origami creases.'])
        self.assertEqual((patent['title'], patent['priority'], patent['assignee'], patent['cpc']),
                         ('Folding helmet', '2019-01-02', 'Acme', ['A42B3/32']))
        self.assertNotIn('ORIGINAL', patent['description'])
        self.assertEqual(patent['related'][0]['number'], 'US1111111B2')

    def test_google_is_left_alone_after_refusing(self):
        with patch.object(sources.http, 'get', return_value=reply(status=503)) as get:
            for _ in range(3):
                with self.assertRaises(sources.SourceError):
                    sources.get_google('https://example.com')
        self.assertEqual(get.call_count, 1)

    def test_unreadable_patent_uses_abstract_and_says_so(self):
        with patch.object(sources, 'get_open_data', side_effect=sources.SourceError('down')), \
                patch.object(sources, 'get_google', side_effect=sources.SourceError('refused')):
            patent = sources.read_patent({**ENTRY, 'snippet': 'A folding helmet. ' * 10})
            self.assertEqual(patent['basis'], 'abstract only')
            with self.assertRaises(sources.SourceError):
                sources.read_patent(ENTRY)

    def test_epo_search(self):
        token = SimpleNamespace(status_code=200, raise_for_status=lambda: None,
                                json=lambda: {'access_token': 'token'})
        query = sources.make_query({'groups': [['helmet']]}, {'before': '2020'})
        with patch.dict(os.environ, {'EPO_KEY': 'key', 'EPO_SECRET': 'secret'}), \
                patch.object(sources, 'epo_token', {'value': '', 'expires': 0.0}), \
                patch.object(sources.requests, 'post', return_value=token), \
                patch.object(sources.open_http, 'get', return_value=reply(EPO_SEARCH)):
            source, found = sources.search_patents(query)
        self.assertEqual(source, 'EPO')
        # The second document's priority date is after 2020, so it is dropped.
        self.assertEqual([patent['number'] for patent in found], ['US20200123456A1'])
        self.assertEqual(found[0]['title'], 'Folding helmet')

    def test_invented_quotes_are_caught(self):
        search = object.__new__(research.PatentSearch)
        search.concept, search.features = 'helmet', ['creases', 'sensor', 'lamp']
        patent = {**ENTRY, 'abstract': '', 'independent_claims': [''],
                  'description': 'The shell has origami creases so that it folds flat.'}
        answer = {'summary': '', 'relevance': 8, 'features': [
            {'feature': 1, 'status': 'disclosed', 'quote': 'shell has  origami creases so'},
            {'feature': 2, 'status': 'disclosed', 'quote': 'a crash sensor calls for help'},
            {'feature': 3, 'status': 'absent', 'quote': ''}]}
        with patch.object(research, 'ask_json', return_value=answer):
            chart = search.chart(patent)
        self.assertEqual([row['status'] for row in chart['features']],
                         ['disclosed', 'unverified', 'absent'])

    def test_only_a_clear_answer_counts_as_absent(self):
        search = object.__new__(research.PatentSearch)
        search.concept, search.features = 'helmet', ['it folds flat', 'a crash sensor', 'a solar cell']
        patent = {'title': '', 'abstract': '', 'independent_claims': [''],
                  'description': 'The helmet folds flat in one motion. A sensor detects a crash.'}
        folds = {'status': 'disclosed', 'quote': 'helmet folds flat in one motion'}
        sensor = {'status': 'partial', 'quote': 'A sensor detects a crash'}
        named = [{'feature': 'it folds flat', **folds}, {'feature': 'a crash sensor', **sensor},
                 {'feature': 'a solar cell', 'status': 'absent', 'quote': ''}]
        from_zero = [{**row, 'feature': number} for number, row in enumerate(named)]
        incomplete = [{'feature': 1, **folds}, {'feature': 2, 'status': 'maybe'}]
        for rows, expected in ((named, ['disclosed', 'partial', 'absent']),
                               (from_zero, ['disclosed', 'partial', 'absent']),
                               (incomplete, ['disclosed', 'unverified', 'unverified']),
                               (named[1:], ['unverified'] * 3), (None, ['unverified'] * 3)):
            with patch.object(research, 'ask_json', return_value={'features': rows}), self.subTest(rows):
                found = search.chart(patent)['features']
                self.assertEqual([row['status'] for row in found], expected)

    def test_failed_searches_are_not_reported_as_nothing_found(self):
        plan = {'concept': 'helmet', 'features': ['folds'], 'queries': [{'groups': [['helmet']]}]}
        with patch.object(research, 'ask_json', return_value=plan), \
                patch.object(research, 'search_patents', side_effect=sources.SourceError('down')):
            with self.assertRaises(sources.SourceError):
                research.first_round('folding helmet')

    def test_unknown_patent_numbers_are_flagged(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(research, 'REPORTS_DIR', Path(folder)), \
                patch.object(research, 'stream_reply', return_value='See US1234567B2 and US7654321B2.'):
            text = research.write_report('Test', '', 'PATENTS: US1234567B2', [])
            self.assertEqual(len(list(Path(folder).glob('*.md'))), 1)
        warning = text.splitlines()[0]
        self.assertIn('US7654321B2', warning)
        self.assertNotIn('US1234567B2', warning)

    def test_surechembl_patent_is_read(self):
        data = {
            'title': [{'language': 'DE', 'text': 'Helm'}, {'language': 'EN', 'text': 'Helmet'}],
            'claims': [{'language': 'EN', 'text': '<claim>1. A helmet.</claim>'
                                                  '<claim>2. The helmet of claim 1.</claim>'}],
            'description': [{'language': 'EN', 'text': '<p>Folds, see U.S. Pat. No. 7,000,001.</p>'}],
            'priority_claims': ['<date>20200102</date><date>20190102</date>'],
            'parties': ['<applicants><applicant id="1"><last-name>A &amp; B</last-name>']}
        with patch.object(sources, 'get_open_data', return_value=data) as get:
            patent = sources.read_patent({**ENTRY, 'number': 'WO9637608A1'})
            cited = sources.cited_in_text(patent)
        self.assertTrue(get.call_args_list[0].args[2].endswith('/WO-1996037608-A1'))
        self.assertEqual((patent['basis'], patent['title'], patent['priority'], patent['assignee'],
                          patent['independent_claims']),
                         ('full text', 'Helmet', '2019-01-02', 'A & B', ['1. A helmet.']))
        self.assertEqual([item['number'] for item in cited], ['US7000001B2'])

    def test_web_search_widens_when_nothing_is_found(self):
        query = sources.make_query({'groups': [['helmet', 'headgear'], ['foldable']]}, None)
        hit = {**ENTRY, 'number': 'US1111111B2'}
        with patch.object(sources, 'web_patents',
                          side_effect=lambda words, page: [hit] if words == 'headgear' else []):
            self.assertEqual(sources.search_by_web(query), [hit])

    def test_both_yahoo_layouts_are_read(self):
        old = ('<div class="dd algo algo-sr relsrch"><div class="compTitle"><a href="{link}"><h3>'
               '{number} - {title} - Google Patents</h3></a></div>{text}</div>')
        # Yahoo really leaves the second <div> open here, which must not mix up the results.
        new = ('<section class="dd algo algo-sr"><div class="compTitle"><h3><a href="{link}">'
               '<span class="title-url">Google Patents https://patents.google.com › {number}</span>'
               '{number} - {title} - Google Patents</a></h3><a href="{link}"></a></div><div class="ext">{text}</section>')
        expected = [('US1234567B2', 'Helmet', 'It folds.'), ('US2345678B2', 'Cap', ''),
                    ('US3456789B2', 'Hat', 'It is stiff.')]
        for layout in (old, new):
            page = ''.join(layout.format(
                number=number, title=title, text=text and f'<div class="compText">{text}</div>',
                link=f'https://r.search.yahoo.com/RU=https%3a%2f%2fpatents.google.com%2fpatent%2f{number}/RK=2/x')
                for number, title, text in expected)
            with patch.object(sources.Yahoo, 'request', return_value=f'<html><body>{page}</body></html>'):
                found = sources.ask_yahoo('helmet', 1)
            self.assertEqual([(item['number'], item['title'], item['snippet']) for item in found], expected)

    def test_quick_web_search_recovers(self):
        good = [{'title': 'T', 'href': 'https://example.com', 'body': 'B'}]
        with patch.object(patent_searcher, 'DDGS') as library, patch.object(patent_searcher, 'engine_resting', {}):
            search = library.return_value.text
            search.side_effect = [[], good]   # an empty page, then the results
            self.assertEqual(patent_searcher.search_free_engines('a')[0]['link'], 'https://example.com')
            search.side_effect = RuntimeError('down')
            with self.assertRaises(patent_searcher.SearchError):
                patent_searcher.search_free_engines('b')
            search.side_effect = [good]   # every engine is resting, but the next question still works
            self.assertTrue(patent_searcher.search_free_engines('c'))
            self.assertNotIn('yahoo', patent_searcher.engine_resting)

    def test_empty_web_page_is_tried_again(self):
        with patch.object(sources, 'ask_yahoo', side_effect=[[], [ENTRY], [], []]):
            self.assertEqual(sources.web_patents('helmet', 1), [ENTRY])
            self.assertEqual(sources.web_patents('zzqx', 1), [])   # really nothing

    def test_refused_web_search_stops_quickly_and_says_so(self):
        query = sources.make_query({'groups': [['helmet', 'headgear'], ['foldable']]}, None)
        old = {'resultList': {'result': [{'id': 'EP1000000', 'patentDetails': {'typeCode': 'A1'}}]}}
        with patch.object(sources, 'get_google', side_effect=sources.SourceError('refused')), \
                patch.object(sources, 'Yahoo') as engine, patch.object(sources, 'time', FakeClock()), \
                patch.object(sources, 'get_open_data', return_value=None) as get:
            engine.return_value.search.return_value = None   # any status but 200
            for _ in range(5):   # refused, and nothing elsewhere: an error, not "no patents"
                with self.assertRaises(sources.SourceError):
                    sources.search_patents(query)
            self.assertLessEqual(engine.return_value.search.call_count, 3)
            get.return_value = old
            source, found = sources.search_patents(query)
        self.assertEqual((source, [patent['number'] for patent in found]), ('Europe PMC', ['EP1000000A1']))

    def test_busy_service_is_given_time(self):
        answers = [reply(status=429), reply(status=503), reply(b'ok')]
        pacer = SimpleNamespace(wait=lambda: None, pause=Mock())
        with patch.object(sources.open_http, 'get', side_effect=answers):
            self.assertEqual(sources.get_service('X', pacer, 'https://example.com').content, b'ok')
        self.assertEqual([call.args[0] for call in pacer.pause.call_args_list], [20, 6])

    def test_odd_replies_from_websites_do_not_crash(self):
        query = sources.make_query({'groups': [['helmet']]}, None)
        def web(words, page):   # working, but it knows no helmets
            return [ENTRY] if words == 'battery' else []

        for odd in ([], 5, {'results': None}, {'resultList': 'x'}, {'title': 3}, {'claims': [[1]]}):
            answer = SimpleNamespace(status_code=200, content=b'?', json=lambda: odd)
            with patch.object(sources, 'get_google', return_value=answer), \
                    patch.object(sources.open_http, 'get', return_value=answer), \
                    patch.object(sources, 'web_patents', side_effect=web), self.subTest(odd):
                self.assertEqual(sources.search_patents(query)[1], [])
                with self.assertRaises(sources.SourceError):
                    sources.read_patent(ENTRY)

    def limited_model(self, clock, minutes, **options):
        """A main model that refuses every request for some minutes, then says 'main'."""
        opens = clock.now + minutes * 60

        def stream(messages):
            return (fails('[429] Too Many Requests') if clock.now < opens else says('main'))(messages)
        return fake_model(stream, **options)

    def test_rate_limit_is_waited_out_without_a_backup(self):
        clock = FakeClock()
        with patch.object(models, 'time', clock):
            model = self.limited_model(clock, minutes=5)
            self.assertEqual(models.ask(model, '', ''), 'main')
            model, start = self.limited_model(clock, minutes=600), clock.now
            with self.assertRaises(models.ModelError):
                models.ask(model, '', '')
            self.assertAlmostEqual(clock.now - start, models.GIVE_UP_AFTER, delta=60)
            # Later requests don't wait that long all over again.
            start = clock.now
            for _ in range(3):
                with self.assertRaises(models.ModelError):
                    models.ask(model, '', '')
            self.assertEqual(clock.now, start)

    def test_backup_answers_while_the_main_model_refuses(self):
        clock = FakeClock()
        with patch.object(models, 'time', clock):
            model, start = self.limited_model(clock, minutes=5, backup=says('backup')), clock.now
            reply = models.ask(model, '', '')
            self.assertEqual((reply, reply.model), ('backup', models.BACKUP_MODEL))
            self.assertLess(clock.now - start, 2 * models.PATIENCE)
            tries, start = model.main.stream.call_count, clock.now
            models.print.reset_mock()
            self.assertEqual(models.ask(model, '', ''), 'backup')   # without waiting or asking again
            self.assertEqual((model.main.stream.call_count, clock.now), (tries, start))
            models.print.assert_not_called()   # it was announced already
            clock.sleep(400)
            reply = models.ask(model, '', '')
            self.assertEqual((reply, reply.model), ('main', models.MODEL))   # back as soon as it can
            self.assertEqual(models.answers, {models.BACKUP_MODEL: 2, models.MODEL: 1})

    def test_plans_and_reports_hold_out_longer(self):
        clock = FakeClock()
        with patch.object(models, 'time', clock):
            for minutes, expected in ((1.5, 'main'), (60, 'backup')):
                models.rate_limit = models.RateLimit()
                model = self.limited_model(clock, minutes, backup=says('backup'))
                self.assertEqual(models.ask(model, '', '', models.LONG_PATIENCE), expected)
            models.rate_limit, start = models.RateLimit(), clock.now
            model = self.limited_model(clock, 60, backup=says('backup'), patience=0)
            self.assertEqual((models.ask(model, '', ''), clock.now), ('backup', start))

    def test_a_backup_that_fails_does_no_harm(self):
        for problem in ('[400] too long', '[404] Not Found', '[429] Too Many Requests', 'connection dropped'):
            clock = FakeClock()
            with patch.object(models, 'time', clock), self.subTest(problem), \
                    patch.object(models, 'rate_limit', models.RateLimit()):
                model = self.limited_model(clock, minutes=5, backup=fails(problem))
                self.assertEqual(models.ask(model, '', ''), 'main')
                start, model = clock.now, self.limited_model(clock, minutes=600, backup=fails(problem))
                with self.assertRaises(models.ModelError):
                    models.ask(model, '', '')
                self.assertLess(clock.now - start, models.GIVE_UP_AFTER + 120)
                # Other requests may still get answers, but this kind doesn't wait all over again.
                models.rate_limit.answered(models.BACKUP_MODEL)
                start = clock.now
                if problem.startswith('[40'):
                    with self.assertRaises(models.ModelError):
                        models.ask(model, '', '')
                    self.assertLess(clock.now - start, 61)

    def test_other_failures_are_tried_again(self):
        dropped, limit = fails('connection dropped'), fails('[429] Too Many Requests')
        replies = iter([limit] * 5 + [dropped, limit, dropped, dropped, says('main')])
        with patch.object(models, 'time', FakeClock()):
            self.assertEqual(models.ask(fake_model(lambda messages: next(replies)(messages)), '', ''), 'main')
            # Only being refused brings in the backup. A wrong key is not tried again at all.
            for problem, tries in (('connection dropped', len(models.RETRY_WAITS) + 1), ('[401] Unauthorized', 1)):
                model = fake_model(fails(problem), backup=says('backup'))
                with self.assertRaises(models.ModelError):
                    models.ask(model, '', '')
                self.assertEqual((model.main.stream.call_count, model.backup.stream.call_count), (tries, 0))

    def test_report_says_what_the_backup_did(self):
        def report(names, wrote):
            search = object.__new__(research.PatentSearch)
            search.plan, search.features, search.found = {'answered_by': models.MODEL}, ['it folds'], {}
            search.log, search.unread, search.recalled, search.charts = [], set(), 0, {}
            for number, name in enumerate(names):
                search.concept = 'helmet'
                with patch.object(research, 'ask_json', return_value={'relevance': 5, 'answered_by': name}):
                    patent = {**ENTRY, 'number': f'US{number}000000A1', 'abstract': '', 'description': '',
                              'independent_claims': [''], 'basis': 'full text', 'status': '', 'family': number}
                    search.charts[patent['number']] = search.chart(patent)
                models.answers[name] += 1
            models.answers[wrote] += 1
            with tempfile.TemporaryDirectory() as folder, \
                    patch.object(research, 'REPORTS_DIR', Path(folder)), \
                    patch.object(research, 'stream_reply', return_value=models.Reply([(wrote, 'word ' * 300)])):
                text = research.write_report('Test', '', '', [search])
                return text, next(Path(folder).glob('*.md')).read_text(encoding='utf-8'), search.dossier()

        text, saved, material = report([models.MODEL, models.BACKUP_MODEL], models.BACKUP_MODEL)
        for part in ('did 2 of 3 AI steps', 'compared 1 of 2 patents', 'wrote the text below'):
            self.assertIn(part, text)
            self.assertIn(part, saved)
        self.assertRegex(saved, r'\| \[US1000000A1\]\([^)]*\) \(backup\) \|')
        self.assertNotRegex(saved, r'\| \[US0000000A1\]\([^)]*\) \(backup\)')
        self.assertEqual(material.count('Compared by the less accurate backup model'), 1)
        models.answers.clear()
        for part in report([models.MODEL], models.MODEL):
            self.assertNotIn('backup', part.lower())

    def test_short_plans_get_more_queries(self):
        plan = {'features': ['it folds', 'a sensor'], 'queries': [{'groups': [['helmet']]}]}
        words = {'object': ['folding helmet', 'collapsible helmet'], 'features': [['crease'], ['crash sensor'], 'visor']}
        with patch.object(research, 'ask_json', side_effect=[plan, words]):
            queries = [sources.make_query(raw, None) for raw in research.PatentSearch('helmet').queries]
        self.assertEqual(len(queries), 5)
        for query in queries[1:]:   # each one is about the invention itself
            self.assertEqual(query['groups'][0], words['object'])
        for reply in (models.ModelError('down'), {}, {'object': 'helmet', 'features': 3}):
            with patch.object(research, 'ask_json', side_effect=[plan, reply]):
                self.assertEqual(len(research.PatentSearch('helmet').queries), 1)
        with patch.object(research, 'ask_json', side_effect=[{**plan, 'queries': [{'groups': [['a']]}] * 6}]):
            self.assertEqual(len(research.PatentSearch('helmet').queries), 6)   # enough already

    def test_a_very_short_report_is_written_again(self):
        short, full = models.Reply([('m', 'Too short.')]), models.Reply([('m', 'word ' * 300)])
        for replies, expected in (([short, full], full), ([full], full), ([short, short], short),
                                  ([short, models.ModelError('down')], short)):
            with tempfile.TemporaryDirectory() as folder, self.subTest(replies), \
                    patch.object(research, 'REPORTS_DIR', Path(folder)), \
                    patch.object(research, 'stream_reply', side_effect=replies):
                self.assertEqual(research.write_report('Test', '', '', []), expected)

    def test_values_of_the_wrong_kind_are_refused(self):
        query = sources.make_query({'groups': [['helmet']]}, None)
        for name, value in (('publication_number', {'id': 'US1'}), ('priority_date', ['2019-01-01'])):
            patent = {'publication_number': 'US1234567B2', 'priority_date': '2019-01-01', name: value}
            page = SimpleNamespace(json=lambda: {'results': {'cluster': [{'result': [{'patent': patent}]}]}})
            with patch.object(sources, 'get_google', return_value=page), self.subTest(name), \
                    patch.object(sources, 'search_by_web', return_value=[ENTRY]), \
                    patch.object(sources, 'search_europe_pmc', return_value=[]):
                self.assertEqual(sources.search_patents(query)[1], [ENTRY])   # used the next source

    def test_patents_are_still_read_when_scoring_fails(self):
        search = object.__new__(research.PatentSearch)
        search.concept, search.features = 'helmet', ['folds']
        search.found = {'US1A1': {**ENTRY, 'points': 1, 'score': None}}
        with patch.object(research, 'ask_json', side_effect=models.ModelError('down')):
            search.screen()
        self.assertGreaterEqual(search.found['US1A1']['score'], research.MIN_SCORE)

    def test_date_and_country_limits(self):
        limits = sources.tidy_limits({'before': '2015', 'country': 'us'})
        for number, date, expected in (('US1A', '2014-05-01', True), ('US1A', '2016-05-01', False),
                                       ('US1A', '', True), ('EP1A', '2014-05-01', False)):
            self.assertEqual(sources.within_limits({'number': number, 'priority': date}, limits),
                             expected)

    def test_evidence_is_saved_when_the_report_fails(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(research, 'REPORTS_DIR', Path(folder)), \
                patch.object(research, 'stream_reply', side_effect=models.ModelError('down')):
            self.assertIn('analysis is missing', research.write_report('Test', '', '', []))
            self.assertEqual(len(list(Path(folder).glob('*.md'))), 1)

    def test_odd_model_replies_do_not_crash(self):
        plan = {'features': ['folds'], 'queries': {'not': 'a list'}}
        with patch.object(research, 'ask_json', return_value=plan):
            with self.assertRaises(models.ModelError):
                research.PatentSearch('helmet')

    def test_forgotten_brackets_are_added(self):
        for broken, expected in (
            ('{"a": [{"b": "x ] \\" }"], "c": 3}', {'a': [{'b': 'x ] " }'}], 'c': 3}),
            ('{"a": [{"b": 1}', {'a': [{'b': 1}]}),
            ('{"a": {"b": [1, 2}, "c": 3}', {'a': {'b': [1, 2]}, 'c': 3}),
            ('{"a": [1, 2]}', {'a': [1, 2]}),
            ('{"q": [{"a": [["b"], ["c"]], "d": ""}, {"a": ["e", "f"], ["g"]], "d": ""}]}',
             {'q': [{'a': [['b'], ['c']], 'd': ''}, {'a': [['e', 'f'], ['g']], 'd': ''}]}),
            ('{"a": ["b"], ["c"]], "d": [1}', {'a': [['b'], ['c']], 'd': [1]}),
            ('{"q": [{"a": ["b"], ["c"], "d": ""}, {"a": ["e"], ["f"]}]}',
             {'q': [{'a': [['b'], ['c']], 'd': ''}, {'a': [['e'], ['f']]}]}),
            ('{"a": ["b", "c"], "d": ["e"]}', {'a': ['b', 'c'], 'd': ['e']}),
            ('{\n "a": [],\n "b": No "real" evidence, sadly.\n}', {'a': [], 'b': 'No "real" evidence, sadly.'}),
            ('{\n "a": null,\n "b": Words,\n "c": 2\n}', {'a': None, 'b': 'Words', 'c': 2}),
        ):
            with patch.object(models, 'ask', return_value=models.Reply([('some model', broken)])):
                self.assertEqual(models.ask_json('', ''), {**expected, 'answered_by': 'some model'})

    def test_patents_outside_the_limits_are_replaced(self):
        search = object.__new__(research.PatentSearch)
        search.filters, search.charts = {'before': '20150101'}, {}
        search.found = {
            f'US{i}A1': {**ENTRY, 'number': f'US{i}A1', 'title': f'Helmet {i}', 'points': 0,
                         'score': 9 - i, 'priority': '2020-01-01' if i < 3 else '2010-01-01'}
            for i in range(5)}
        with patch.object(research, 'read_patent', side_effect=lambda entry: {**entry, 'basis': ''}), \
                patch.object(search, 'chart', side_effect=lambda found: {**found, 'relevance': 5}):
            search.read_best(2)
        self.assertEqual(sorted(search.charts), ['US3A1', 'US4A1'])

    def test_commands_choose_the_mode(self):
        for message, expected in (('/patent folding helmet', ('PATENT', 'folding helmet')),
                                  ('/IDEAS dust', ('IDEAS', 'dust')), ('/web', ('WEB', ''))):
            self.assertEqual(patent_searcher.choose_route(message, []), expected)

    # The knowledge base

    def test_stored_text_is_found_before_and_after_indexing(self):
        long_text = 'filler words here. ' * 200 + 'The zirconium hinge locks. ' + 'more filler. ' * 200
        knowledge.save_documents([web_page('u1', long_text), web_page('u2', 'Bananas are yellow.')],
                                 ('web', 'hinges', 'test'))
        self.assertIsNone(knowledge.search('zirconium hinge')[0]['similarity'])
        self.assertGreater(knowledge.index_pending(), 2)
        self.assertEqual(knowledge.index_pending(), 0)
        best = knowledge.search('zirconium hinge')[0]
        self.assertIn('zirconium', best['text'])
        self.assertIsNotNone(best['similarity'])
        self.assertEqual(knowledge.recent_searches()[0]['results'], 2)
        for odd in ('', '"" OR (', 'NEAR( * ^', '???'):
            knowledge.search(odd)   # must not be read as search syntax

    def test_updates_replace_but_snippets_never_replace_full_text(self):
        first = knowledge.save_documents([web_page('u', 'The full old text about helmets.')])
        knowledge.save_documents([web_page('u', 'A snippet ' * 20, is_full=False)])
        self.assertIn('old text', knowledge.get_document(first[0])['text'])
        knowledge.index_pending()
        self.assertEqual(first, knowledge.save_documents([web_page('u', 'New words entirely.')]))
        knowledge.index_pending()
        self.assertEqual([item['text'] for item in knowledge.search('helmets')], ['New words entirely.'])
        self.assertEqual(knowledge.stats()['passages'], 1)

    def test_search_limits(self):
        knowledge.save_documents([web_page('w', 'helmet'), {**web_page('r', 'helmet'), 'kind': 'report'}])
        knowledge.index_pending()
        self.assertEqual([item['kind'] for item in knowledge.search('helmet', kinds=['web'])], ['web'])
        self.assertEqual([item['kind'] for item in knowledge.search('helmet', exclude=('report',))], ['web'])
        self.assertEqual(len(knowledge.search('helmet', max_age_days=1)), 2)
        with knowledge.open_db(write=True) as db:
            db.execute("UPDATE documents SET saved_at = '2001-01-01T00:00:00'")
        self.assertEqual(knowledge.search('helmet', max_age_days=1), [])

    def test_sql_file_rebuilds_the_database(self):
        knowledge.save_documents([web_page('u', "It's a helmet;\nINSERT 'x' \0 été 漢字")], ('web', 'q', 'e'))
        knowledge.index_pending()
        before = knowledge.search('helmet')
        path = knowledge.export_sql(knowledge.DB_FILE.with_name('copy.sql'))
        with self.assertRaises(ValueError):
            knowledge.restore_sql(path)   # never over existing data
        with patch.object(knowledge, 'DB_FILE', knowledge.DB_FILE.with_name('second.db')):
            knowledge.restore_sql(path)
            self.assertEqual(knowledge.search('helmet'), before)
            self.assertEqual(knowledge.recent_searches()[0]['query'], 'q')

    def test_verdict_counts_only_real_quotes(self):
        knowledge.save_documents([web_page('a', 'The helmet folds flat in one motion.'),
                                  web_page('b', 'The helmet does not fold flat at all.')])
        numbers = {item['source']: number for number, item in enumerate(knowledge.search('helmet folds flat'), 1)}
        yes = {'passage': numbers['a'], 'stance': 'supports', 'quote': 'helmet folds flat in one'}
        no = {'passage': f'[{numbers["b"]}]', 'stance': 'contradicts', 'quote': 'does not fold flat at all'}
        fake = {'passage': numbers['a'], 'stance': 'supports', 'quote': 'the helmet won many awards'}
        for evidence, verdict in (([yes], 'supported'), ([no], 'contradicted'), ([yes, no], 'disputed'),
                                  ([fake, {'passage': 99, **{'stance': 'supports'}}, 5], 'not enough evidence'),
                                  (None, 'not enough evidence')):
            labels = {str(number): 'A' if item['stance'] == 'supports' else 'B'
                      for number, item in enumerate(evidence or [], 1) if isinstance(item, dict)}
            with patch.object(models, 'ask_json', side_effect=[{'evidence': evidence}, {'opposite': 'x'}, labels]):
                self.assertEqual(knowledge.verify('helmet folds flat')['verdict'], verdict)
        backup = {'evidence': [no], 'answered_by': models.BACKUP_MODEL}
        with patch.object(models, 'ask_json', side_effect=[backup, {}, {'1': 'B'}]):
            self.assertIn('backup model', knowledge.describe_check(knowledge.verify('helmet folds flat')))
        # The second question decides about the label.
        for label, verdict in (('A', 'supported'), ('B', 'contradicted'), ('neither', 'not enough evidence'),
                               (['A'], 'not enough evidence')):
            with patch.object(models, 'ask_json', side_effect=[{'evidence': [no]}, {}, {'1': label}]):
                self.assertEqual(knowledge.verify('helmet folds flat')['verdict'], verdict)

    def test_web_search_is_stored_and_reused(self):
        result = {'title': 'Helmets', 'link': 'https://example.com', 'snippet': 'short'}
        page = 'Folding helmets cost 90 euros.'
        with patch.object(patent_searcher, 'write_search_query', return_value='helmet price'), \
                patch.object(patent_searcher, 'search_web_results', return_value=[result]) as web, \
                patch.object(patent_searcher, 'download_page_text', return_value=page), \
                patch.object(patent_searcher, 'pick_best_result', return_value=0), \
                patch.object(patent_searcher, 'page_answers_question', return_value=True):
            self.assertEqual(patent_searcher.search_web('helmets price?'), page)
            self.assertIn(page, patent_searcher.search_web('helmets price?'))
            self.assertEqual(web.call_count, 1)

    def test_patents_from_earlier_searches_are_recalled(self):
        patent = {**ENTRY, 'title': 'Folding helmet', 'abstract': 'Origami creases.', 'priority': '2010-01-01',
                  'independent_claims': ['1. A helmet.'], 'description': 'Long.', 'basis': 'full text'}
        knowledge.save_documents([knowledge.patent_document(patent)])
        search = object.__new__(research.PatentSearch)
        search.concept, search.filters, search.found = 'origami helmet', {}, {}
        search.recall()
        self.assertEqual(search.found[ENTRY['number']]['title'], 'Folding helmet')
        self.assertEqual(knowledge.search('what is in us10000001?')[0]['title'], 'Folding helmet')
        search.found, search.filters = {}, {'after': '20150101'}
        search.recall()
        self.assertEqual(search.found, {})

    def test_storage_problem_does_not_stop_research(self):
        with patch.object(knowledge, 'DB_FILE', knowledge.DB_FILE.parent / 'missing' / 'x.db'):
            knowledge.remember([web_page('u', 'text')])
            self.assertEqual(knowledge.recall_patents('helmet'), [])

    # The idea interview

    def test_interview(self):
        client = TestClient(api.app, base_url='http://localhost')
        def chat(*texts):
            roles = ['user', 'bot'] * len(texts)
            return client.post('/chat', json={'messages': [
                {'role': role, 'text': text} for role, text in zip(roles, texts)]}).json()

        self.assertIn('No Idea', client.get('/').text)
        with patch.object(elicitation, 'ask') as ask, \
                patch.object(ideas, 'ask_json', return_value={**HELMET, 'junk': 1, 'limits': 'text'}) as ask_json:
            self.assertEqual(chat('Hi!')['message'], elicitation.GREETING)
            ask.assert_not_called()
            for reply, expected in (('ASK: Who uses it?', 'Who uses it?'), ('Who uses it?', 'Who uses it?'),
                                    ('ASK: tell me', elicitation.FALLBACK_QUESTION), ('', elicitation.FALLBACK_QUESTION),
                                    ('OFF-TOPIC: weather', elicitation.OFF_TOPIC)):
                ask.return_value = reply
                self.assertEqual(chat('A folding helmet'),
                                 {'message': expected, 'finished': False, 'specification': None})
            ask.return_value = 'READY: requirements are covered'
            result = chat('A folding helmet', 'For adults?', 'yes')
            self.assertIn('INTERVIEWER: For adults?\nUSER: yes', ask_json.call_args.args[1])
            self.assertEqual(result['specification'], {**HELMET, 'limits': []})
            self.assertIn('- folds flat', result['message'])
            ask_json.return_value = {'title': 'x'}
            self.assertEqual(client.post('/chat', json={'messages': [{'role': 'user', 'text': 'x'}]}).status_code, 502)

    def test_check_runs_in_the_background(self):
        client = TestClient(api.app, base_url='http://localhost')
        body = {'specification': HELMET, 'owner': 'user-one'}
        def outcome(**behaviour):
            with patch.object(ideas, 'check_idea', **behaviour), patch.object(elicitation.traceback, 'print_exc'):
                number = client.post('/ideas/check', json=body).json()['id']
                for _ in range(200):
                    job = client.get(f'/ideas/check/{number}').json()
                    if job['status'] in ('done', 'failed'):
                        return job
                    time.sleep(0.01)

        self.assertEqual(outcome(return_value={'code': 'X'}), {'status': 'done', 'result': {'code': 'X'}, 'error': None})
        self.assertEqual(outcome(side_effect=models.ModelError('down'))['error'], 'down')
        self.assertIn('KeyError', outcome(side_effect=KeyError('x'))['error'])
        self.assertEqual(client.get('/ideas/check/unknown').status_code, 404)
        self.assertEqual(client.post('/ideas/check', json={**body, 'specification': {}}).status_code, 422)
        busy = {str(number): {'status': 'waiting'} for number in range(elicitation.MAX_WAITING)}
        with patch.object(elicitation, 'jobs', busy):
            self.assertEqual(client.post('/ideas/check', json=body).status_code, 429)

    # Problems found by stress tests

    def test_interrupted_rebuild_does_not_lose_ideas(self):
        code = self.check()['code']
        text = ideas.SQL_FILE.read_text(encoding='utf-8')
        ideas.DB_FILE.write_bytes(b'')   # as an interrupted start leaves it
        self.assertEqual([idea['code'] for idea in ideas.read_ideas()], [code])
        ideas.DB_FILE.unlink()
        ideas.SQL_FILE.write_text(text.replace('COMMIT;', ''), encoding='utf-8')   # its end is missing
        for _ in range(2):   # an error both times: "no ideas" would let copies in
            with self.assertRaises(sqlite3.DatabaseError):
                ideas.read_ideas()

    def test_locked_sql_file_does_not_undo_a_registration(self):
        with patch.object(knowledge, 'replace_file', side_effect=PermissionError('in use')):
            code = self.check()['code']
        self.assertEqual([idea['code'] for idea in ideas.read_ideas()], [code])

    def test_broken_characters_and_values(self):
        for reply, expected in (('{"a": "x\\ud800"}', 'x'), ('{"a": "\\ud83d\\ude00"}', '\U0001f600')):
            with patch.object(models, 'ask', return_value=models.Reply([('m', reply)])):
                self.assertEqual(models.ask_json('', '')['a'], expected)
        with patch.object(models, 'ask', return_value=models.Reply([('m', '{"a":' + '[' * 100_000 + '}')])), \
                self.assertRaises(models.ModelError):
            models.ask_json('', '')
        self.assertIsNone(patent_searcher.read_index('{"best_index": 1e999}'))
        self.assertEqual(sources.clean('a\ud800 b'), 'a b')
        self.assertEqual(ideas.tidy_specification({**HELMET, 'title': 'a\ud800\0b'})['title'], 'ab')

    def test_damaged_vector_leaves_word_search(self):
        knowledge.save_documents([web_page('u', 'helmet')])
        knowledge.index_pending()
        with knowledge.open_db(write=True) as db:
            db.execute("UPDATE passages SET vector = x'00'")
        self.assertEqual(len(knowledge.search('helmet')), 1)

    def test_bad_requests_get_a_clear_answer(self):
        client = TestClient(api.app, base_url='http://localhost', raise_server_exceptions=False)
        def post(path, body):
            return client.post(path, content=body, headers={'Content-Type': 'application/json'})

        note = '{"kind": "n", "source": "s", "title": "t", "text": "helmet", "details": {"x": %s}}'
        self.assertEqual(post('/documents', note % 'NaN').status_code, 422)
        self.assertEqual(post('/documents', note % '"\\ud800"').status_code, 201)
        self.assertEqual(client.get('/search', params={'q': 'helmet'}).status_code, 200)
        for path, body in (('/ask', '{"question": NaN}'), ('/chat', '{"messages": [{"role": "user", "text": "\\ud800"}]}'),
                           ('/ideas/check', '{"specification": "\\ud800", "owner": 1e999}')):
            answer = post(path, body)
            self.assertEqual((answer.status_code, type(answer.json()['detail'])), (422, str))
        self.assertEqual(client.get('/documents/' + '9' * 30).status_code, 422)
        self.assertEqual(post('/ask', '{"question": "helmet", "kinds": ["\\ud800"]}').status_code, 200)

    def test_very_long_interview_still_works(self):
        messages = [elicitation.Message(role='user', text='start ' + 'x' * 90_000 + ' end')] * 3
        with patch.object(elicitation, 'ask', return_value='ASK: And?') as ask:
            self.assertEqual(elicitation.next_message(messages)[0], 'And?')
        text = ask.call_args.args[2]
        self.assertLess(len(text), 61_000)
        self.assertTrue('start' in text and text.endswith('end'))

    def test_old_results_are_forgotten_but_waiting_checks_are_not(self):
        jobs = {str(number): {'status': 'done'} for number in range(elicitation.MAX_FINISHED + 5)}
        jobs = {'busy': {'status': 'running'}, **jobs}
        client = TestClient(api.app, base_url='http://localhost')
        with patch.object(elicitation, 'jobs', jobs), patch.object(elicitation, 'run_check'):
            client.post('/ideas/check', json={'specification': HELMET, 'owner': 'user-one'})
        self.assertIn('busy', jobs)
        self.assertNotIn('0', jobs)
        self.assertEqual(len(jobs), elicitation.MAX_FINISHED + 2)

    # Deciding about ideas

    def check(self, owner='user-one', same=None, stored=(), online=(), exists=False, new=(2,), pages=()):
        """Run check_idea with prepared sources. Lists hold the feature statuses of each source."""
        def chart(statuses):
            return {'title': 'Source', 'summary': '', 'relevance': 5, 'url': 'https://example.com',
                    'features': [{'status': status, 'quote': ''} for status in statuses]}

        def answer(instructions, message, patience=None):
            return ({'same_as': same} if instructions == sys_msgs.same_idea_msg
                    else {'exists': exists, 'new_features': list(new), 'explanation': 'Because.'})

        search = SimpleNamespace(charts={number: chart(item) for number, item in enumerate(online)}, unread=set(),
                                 make_plan=Mock())
        with patch.object(ideas, 'ask_json', side_effect=answer), \
                patch.object(ideas, 'PatentSearch', return_value=search), \
                patch.object(ideas, 'compare', side_effect=[[chart(item) for item in stored], []]), \
                patch.object(ideas, 'product_pages', return_value=pages), \
                patch.object(ideas, 'first_round') as self.searched:
            return ideas.check_idea(HELMET, owner)

    def test_new_idea_gets_a_code_and_others_are_rejected(self):
        first = self.check(online=[['disclosed', 'absent']])
        self.assertEqual((first['verdict'], first['whats_new'], first['searched_online']),
                         ('registered', ['calls for help'], True))
        self.assertRegex(first['code'], r'^IDEA-\w{8}$')
        self.assertIn(first['code'], ideas.SQL_FILE.read_text(encoding='utf-8'))
        other = self.check(owner='user-two', same=1)
        self.assertEqual((other['verdict'], other['code']), ('taken', None))
        self.assertNotIn(first['code'], other['message'])   # nothing about the other user's idea
        self.assertNotIn(HELMET['title'], other['message'])
        self.searched.assert_not_called()
        self.assertEqual(self.check(same=1)['code'], first['code'])   # their own idea
        self.assertNotEqual(self.check(owner='user-two')['code'], first['code'])
        self.assertEqual(len(ideas.read_ideas()), 2)
        ideas.DB_FILE.unlink()   # idea.sql alone is enough
        self.assertEqual(len(ideas.read_ideas()), 2)
        client = TestClient(api.app, base_url='http://localhost')
        self.assertEqual(client.get(f'/ideas/{first["code"].lower()}').json()['title'], HELMET['title'])
        self.assertNotIn('owner', client.get(f'/ideas/{first["code"]}').json())
        self.assertEqual(client.get('/ideas/IDEA-NOTTHERE').status_code, 404)

    def test_known_idea_is_not_searched_online(self):
        result = self.check(stored=[['disclosed', 'partial']], exists=True)
        self.assertEqual((result['verdict'], result['searched_online']), ('exists', False))
        self.searched.assert_not_called()
        self.assertIn('https://example.com', result['message'])
        self.assertEqual(self.check(stored=[['absent', 'absent']], online=[['disclosed', 'partial']],
                                    exists=True)['verdict'], 'exists')
        self.searched.assert_called_once()
        self.assertEqual(ideas.read_ideas(), [])

    def test_verified_quotes_limit_the_verdict(self):
        everything, nothing = [['disclosed', 'disclosed']], [['absent', 'absent']]
        self.assertEqual(self.check(online=everything, exists=False)['verdict'], 'exists')
        self.assertEqual(self.check(online=nothing, exists=True)['verdict'], 'registered')

    def test_model_is_not_asked_when_stored_sources_are_nothing_like_it(self):
        chart = {'title': 'S', 'summary': '', 'relevance': 5, 'url': 'u',
                 'features': [{'status': 'absent', 'quote': ''}] * 2}
        with patch.object(ideas, 'ask_json', return_value={'exists': True}) as ask_json:
            self.assertFalse(ideas.judge(HELMET, [chart], final=False)['exists'])
            ask_json.assert_not_called()
            ideas.judge(HELMET, [chart])
            chart['features'] = [{'status': 'partial', 'quote': 'x'}] * 2
            self.assertTrue(ideas.judge(HELMET, [chart], final=False)['exists'])   # close: the model decides
        self.assertEqual(ask_json.call_count, 2)

    def test_same_idea_checked_at_the_same_moment_is_registered_once(self):
        both = threading.Barrier(2, timeout=20)
        def answer(instructions, message, patience=None):
            return {'same_as': 1} if instructions == sys_msgs.same_idea_msg else {
                'exists': False, 'new_features': [2], 'explanation': ''}
        search = SimpleNamespace(charts={}, unread=set(), make_plan=Mock())
        with patch.object(ideas, 'ask_json', side_effect=answer), \
                patch.object(ideas, 'PatentSearch', return_value=search), \
                patch.object(ideas, 'product_pages', return_value=[]), \
                patch.object(ideas, 'first_round', side_effect=lambda *_, **__: both.wait()), \
                ThreadPoolExecutor(2) as pool:
            verdicts = pool.map(lambda owner: ideas.check_idea(HELMET, owner)['verdict'], ('user-one', 'user-two'))
            self.assertEqual(sorted(verdicts), ['registered', 'taken'])
        self.assertEqual(len(ideas.read_ideas()), 1)

    def test_explanation_names_the_sources(self):
        self.assertEqual(ideas.name_numbers('Sources [1] and [2] have F1; [9] F9.', [{'title': 'A'}, {'title': 'B'}],
                                            ['folds']), '"A" and "B" have "folds"; [9] F9.')

    def test_failed_check_registers_nothing(self):
        for name, error in (('first_round', sources.SourceError('down')), ('judge', models.ModelError('down'))):
            with patch.object(ideas, 'PatentSearch'), patch.object(ideas, 'compare', return_value=[]), \
                    patch.object(ideas, 'product_pages', return_value=[]), \
                    patch.object(ideas, name, side_effect=error), self.assertRaises(type(error)):
                ideas.check_idea(HELMET, 'user-one')
        self.assertEqual(ideas.read_ideas(), [])
        self.assertIn('failed', self.check(pages=None)['message'])   # says what was not searched

    def test_endpoints(self):
        client = TestClient(api.app, base_url='http://localhost')
        note = {'kind': 'note', 'source': 'n1', 'title': 'Note', 'text': 'The helmet weighs 300 grams.'}
        number = client.post('/documents', json=note).json()['id']
        self.assertEqual(client.get(f'/documents/{number}').json()['text'], note['text'])
        self.assertEqual(client.get('/documents/999').status_code, 404)
        self.assertEqual(client.get('/search', params={'q': 'helmet', 'kind': 'note'}).json()[0]['source'], 'n1')
        self.assertEqual(client.get('/search', params={'q': 'helmet', 'kind': 'web'}).json(), [])
        with patch.object(models, 'ask', return_value='300 grams [1].'):
            self.assertEqual(client.post('/ask', json={'question': 'helmet weight'}).json()['sources'][0]['source'], 'n1')
        with patch.object(models, 'ask_json', side_effect=models.ModelError('down')):
            self.assertEqual(client.post('/verify', json={'claim': 'helmet weight'}).status_code, 502)
        self.assertEqual(client.post('/verify', json={'claim': ' '}).status_code, 422)
        self.assertEqual(client.get('/stats').json()['documents'], {'note': 1})
        self.assertEqual(client.get('/searches').json(), [])
        self.assertIn('INSERT INTO documents', client.get('/export').text)
        self.assertEqual(client.get('/stats', headers={'host': 'evil.example'}).status_code, 400)


@unittest.skipUnless(LIVE, 'run with --live')
class LiveTests(unittest.TestCase):
    def setUp(self):
        # Results saved by an earlier search would hide a source that has stopped working.
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        change = patch.object(sources, 'CACHE_DIR', Path(folder.name))
        change.start()
        self.addCleanup(change.stop)

    def test_model_replies(self):
        self.assertTrue(models.ask_helper('Reply with one word.', 'Say hello.'))

    def test_model_chooses_the_mode(self):
        conversation = [sys_msgs.assistant_msg]
        for message, expected in (
            ('Has anyone patented a bike helmet that folds flat?', 'PATENT'),
            ('Invent new ways to cool data centers without water', 'IDEAS'),
            ('hi there', 'CHAT'),
        ):
            with self.subTest(message):
                self.assertEqual(patent_searcher.choose_route(message, conversation)[0], expected)

    def test_patent_search(self):
        query = sources.make_query({'groups': [['folding helmet']]}, None)
        source, found = sources.search_patents(query)
        print(f'\n  patents came from: {source} ({len(found)} results)')
        self.assertTrue(found)

    @unittest.skipUnless(sources.epo_is_set_up(), 'EPO_KEY and EPO_SECRET are not set')
    def test_epo_key(self):
        query = sources.make_query({'groups': [['helmet'], ['foldable', 'collapsible']]}, None)
        self.assertTrue(sources.search_epo(query))

    def test_interview_asks_until_the_idea_is_clear(self):
        def reply(*texts):
            with patch.object(ideas, 'write_specification', return_value=HELMET):
                return elicitation.next_message([
                    elicitation.Message(role=role, text=text)
                    for role, text in zip(['user', 'bot'] * len(texts), texts)])
        question, finished = reply('I want to build a bike helmet that folds')
        self.assertIn('?', question)
        self.assertFalse(finished)
        self.assertFalse(reply('What is the weather in Paris?')[1])
        self.assertTrue(reply(
            'A bike helmet for adult commuters who leave helmets at home because they are bulky. The shell has '
            'three rings that slide into each other. Workflow: press a button, push it flat, put it in a bag, pull '
            'it open and it clicks locked. Must have: one-hand folding, a lock with a green mark when safe, and '
            'three sizes. No electronics, app, accounts or data, so no inputs or outputs and no privacy issues. '
            'Limits: under 400 g, under 80 euros, must pass EN 1078. Success: folds in 5 seconds to under 6 cm and '
            'passes the test. Sold in bike shops in the EU, first 500 pieces within a year. If the lock is not '
            'closed, the mark stays red.', 'Is there anything else that matters?',
            'No, everything else is unknown or does not apply. I am done.')[1])

    def test_specification_and_same_idea(self):
        idea = ideas.write_specification(
            'USER: A bike helmet of three rings that slide into each other so it folds flat\n'
            'INTERVIEWER: What problem does it solve?\nUSER: helmets are too bulky for a commuter bag')
        self.assertTrue(any('ring' in item.lower() for item in idea['features']), idea)
        stored = [{'specification': idea, 'model': '', 'vector': b'', 'code': 'A'}]
        def same(**changes):
            with patch.object(ideas, 'read_ideas', return_value=stored):
                return ideas.find_same_idea({**idea, **changes})
        self.assertTrue(same(title='Collapsible cycling headgear', summary='Head protection for cyclists made '
                             'of nested rings that telescope so that it becomes flat for a bag.'))
        self.assertIsNone(same(title='Dish timer', summary='An app that reminds flatmates to do the dishes.',
                               features=['shared rota', 'phone reminders']))

    def test_meaning_search(self):
        vectors = knowledge.embed(['a bicycle helmet that collapses', 'headgear for cyclists that folds',
                                   'a recipe for tomato soup'])
        self.assertGreater(vectors[0] @ vectors[1], vectors[0] @ vectors[2] + 0.1)

    def test_paper_search(self):
        self.assertTrue(sources.search_papers('lithium dendrite separator'))

    def test_web_search(self):
        self.assertTrue(patent_searcher.search_web_results('python programming language'))


if __name__ == '__main__':
    unittest.main(argv=[argument for argument in sys.argv if argument != '--live'], verbosity=2)
