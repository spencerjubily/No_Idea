# Patent and Ideation Research Agent

**No Idea** is the web page of this project: it interviews you about an idea, checks whether the idea is new, and registers it if it is. Double-click `start.bat` to open it; the first time, it also installs what is needed. The research agent behind it can also be used on its own, in the terminal.

A terminal assistant that does deep patent searches, invents ideas and checks them against patents, and answers ordinary questions with a quick web search. It uses NVIDIA's hosted models.

## Setup

You need Python and an NVIDIA API key from [build.nvidia.com](https://build.nvidia.com/).

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Then edit `.env` and set your keys:

| Key | Needed? | What for |
|---|---|---|
| `NVIDIA_API_KEY` | Yes | The AI model |
| `EPO_KEY`, `EPO_SECRET` | Strongly recommended | Official patent data from the European Patent Office. Register for free at [developers.epo.org](https://developers.epo.org/), create an app under "My Apps", and copy its consumer key and secret. |
| `BRAVE_API_KEY` | Optional | More reliable web search |
| `NVIDIA_MODEL` | Optional | Use a different model |
| `NVIDIA_BACKUP_MODEL` | Optional | Use a different backup model, which answers while the main one is limited. Give it the same name as the main model to do without one. |

Without the EPO key the agent uses Google Patents, which blocks heavy automated searching. When that happens it combines ordinary web search with Europe PMC's open patent collection. These find less than EPO, but the patents are still read in full where SureChEMBL has the text.

## The idea page

Start `start.bat`, or run `python api.py` and open <http://127.0.0.1:8000>.

1. **Interview.** The AI asks one question at a time until your idea is clear, then writes a specification list.
2. **Registered ideas.** If another user registered the same idea in `idea.sql`, yours is rejected. You are told nothing about theirs.
3. **Knowledge base.** If stored sources show that the idea already exists, it stops here, without searching online.
4. **Online.** Otherwise it searches patents and existing products, which can take a few minutes. What it finds is stored for next time.
5. **Decision.** If the idea exists, you see the closest sources and are asked what yours does differently; the interview goes on from there. If it adds something new, it gets a unique code such as `IDEA-7K2MQ9XB` and is stored in `idea.sql`.

Two checks can run at the same time; the register is compared once more just before an idea is stored, so the same idea is never registered twice. If a check cannot be completed, nothing is registered. Users are told apart by a random id in their browser, not by a login. Your answers are sent to NVIDIA's AI service, and search terms made from them to the patent and web search services.

`idea.db` is the working copy of `idea.sql`; if it is missing it is rebuilt from that file. `python ideas.py list` shows every registered idea.

| Endpoint | What it does |
|---|---|
| `POST /chat` | The next interview question, or the finished specification |
| `POST /ideas/check` | Start checking a specification |
| `GET /ideas/check/{id}` | The result: `registered`, `exists`, `taken` or `yours` |
| `GET /ideas/{code}` | A registered idea |

## Use in the terminal

```powershell
python patent_searcher.py
```

Type a request. The agent chooses a mode by itself, or you can start with a command:

| Command | What it does |
|---|---|
| `/patent <invention or topic>` | Deep patent search with a report |
| `/ideas <problem or field>` | New ideas, with the best five checked against patents |
| `/web <question>` | Quick web search and answer |
| `/chat <message>` | Answer without searching, for example about the last report |
| `/recall <question>` | Answer from everything found earlier, with sources |
| `/verify <claim>` | Check a claim against stored sources; searches the web if they don't settle it |

Describe an invention by how it works, not only by its name. You can add limits in plain words, such as "owned by Bosch", "only US" or "before 2015".

Reports are saved in `reports` as markdown, with a feature table, quotes from each patent and a log of every search.

## Knowledge base

Every search is remembered in `knowledge.db`, a SQLite vector database: web pages, patents, papers and reports. `/web` reuses pages stored in the last day, and patent searches also look through patents found earlier. The vectors are calculated on your computer in the background; the small model for this (about 70 MB) is downloaded once.

When you close the agent, everything is also written to `knowledge.sql` as plain SQL statements. Use it as a backup or to move the data: `python knowledge.py restore` rebuilds the database from it.

From another Python file in this folder:

```python
import knowledge

knowledge.search('helmet that folds flat', limit=5, kinds=['patent'])
knowledge.answer('How do folding helmets lock?')      # {answer, sources}
knowledge.verify('Folding helmets use origami')       # {verdict, explanation, evidence}
knowledge.save_documents([{'kind': 'note', 'source': 'note-1', 'title': 'My note', 'text': '...'}])
```

From any other program, start `python api.py` and open <http://127.0.0.1:8000/docs>:

| Endpoint | What it does |
|---|---|
| `GET /search?q=...` | Find passages; optional `limit`, `kind`, `max_age_days` |
| `POST /ask` `{"question": "..."}` | Answer with sources |
| `POST /verify` `{"claim": "..."}` | Check a claim |
| `POST /documents`, `GET /documents/{id}` | Add or read a document |
| `GET /searches`, `GET /stats` | Search history and totals |
| `GET /export` | Download everything as `.sql` |

The API has no password and only accepts connections from this computer. `python knowledge.py` lists commands for looking after the database.

## Test

```powershell
python test_agent.py          # logic only: fast, no internet needed
python test_agent.py --live   # also the real model and search services
python test_security.py       # attacks every module, then the whole program; no internet needed
```

## How it works

**Patent search.** The model splits the invention into features and writes about 10 queries. Results are merged and scored, and the best are read. Each feature is compared with each patent, and the program checks that every quote really appears in the patent. A second round follows citations and searches for features that are still poorly covered.

**Ideas.** The agent first learns what patents and papers already do. It then invents about 20 ideas using five methods (contradiction, analogy, white space, first principles, inversion), picks the five strongest, and runs a patent search on each.

| File | Contents |
|---|---|
| `patent_searcher.py` | Chat loop, mode choice, quick web search |
| `research.py` | Patent search, ideation and reports; depth settings are at the top |
| `patent_sources.py` | Fetching patents and papers |
| `models.py` | Model setup, rate limits and the backup model |
| `sys_msgs.py` | All prompts |
| `knowledge.py` | The knowledge base: storing, searching, answering and checking |
| `ideas.py` | Specifications, the check for new ideas, and the register |
| `elicitation.py` | The interview and the endpoints of the idea page |
| `frontend/index.html` | The idea page |
| `api.py` | The web server, and HTTP endpoints for the knowledge base |

## Security

- The server only accepts connections from this computer, and refuses requests that other websites make through your browser.
- Pages from search results are opened only at public addresses, never on this computer or your network, and with limits on size and time.
- Instructions hidden in ideas, web pages or patents cannot supply evidence: every quote must really be in the source.
- There is no login. Do not make the server reachable for others without adding one: anyone who can reach it can read the knowledge base and the searches, and use your AI credits.

## Limits

- This is a research aid, not legal advice. Have a patent attorney check anything you plan to rely on.
- "Not found" does not mean "does not exist". Applications are normally published 18 months after filing, so recent ones cannot be found.
- EPO searches cover titles and abstracts. Its full text is mainly for European and international patents; for others the agent tries SureChEMBL, then Google Patents, and otherwise uses the abstract. The report's "Text read" column shows which was used.
- If a website limits requests, the agent pauses and tries again, so a search can take longer. If that does not help, it uses the other sources and says so in the report.
- If NVIDIA limits the main model, the agent keeps trying it for 30 seconds, or 3 minutes for search plans and reports. Then a smaller backup model answers until the main one is back. The backup is less accurate, can miss close patents and often credits a patent with features it lacks. The report says what it did and marks every patent it compared with "(backup)". If neither model answers for 10 minutes, the agent stops waiting.
- The idea check compares a few of the closest patents and products. "New" means that none of those describes it, not that nobody ever made it.
- If the backup model did a `/verify` check, the answer says so. It gets subtle claims wrong more often.
- `/verify` compares a claim with stored sources, which may themselves be wrong or copy each other. Every quote is checked against its source. The agent's own reports never count as evidence.
- Long descriptions are cut to 60,000 characters.
- Downloads are kept in `.cache` for 7 days. Delete that folder to start fresh.
- Conversations are not saved between runs, only reports.
