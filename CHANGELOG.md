# Changelog

All notable changes to this project are listed here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Report shows the causal graph as a Mermaid diagram.
- Report lists the top source links per edge, by which search (supporting or opposing) found them.
- Report methodology shows how many searches ran and how many failed.
- A second round on an UNCLEAR edge gets the judge's reasoning and the sources already found, and the judge weighs earlier rounds' evidence, with room kept for the new round's evidence.
- Search and judge prompts include the user's question, the research goal and the variables' descriptions.
- The writer gets each edge's claim, a short judge reasoning and a source per side, and lists untested edges apart from unclear ones.

### Changed
- `duckduckgo_search` replaced by its successor `ddgs`.
- Groq `auto` pool is now `openai/gpt-oss-120b` and `openai/gpt-oss-20b`; the old models were retired by Groq.
- Judge reads the five most relevant sources per side, one per URL, with titles and up to 600 characters, inside `<evidence>` tags marked as untrusted text, and is told about sources both searches found. Its minimum-evidence check counts distinct sources.
- Search snippets keep up to 1000 characters.
- DuckDuckGo calls run one at a time; academic search no longer falls back to keyword or Wikipedia results.
- LLM calls are not retried on 4xx errors other than 408/409/429, so a bad key fails at once and a retired model hands over to the next. Tavily and Exa raise their real error.
- Credibility scores match whole hosts (`nature.com.evil.xyz` no longer counts as nature.com); DuckDuckGo results use them.
- Planner sends the model a typed schema and accepts loose `node_type` values and `from`/`to` edge keys.
- CI uses actions/checkout and actions/setup-python v7.
- Findings are counted once per causal edge. The writer's key points stay in the section text instead of being counted as extra findings.
- DuckDuckGo raises after every retry fails, so a rate-limited search counts as failed instead of empty.

### Fixed
- Exa search works with exa-py 2.x.
- Model-pool fallback now switches models after one exhausts its retries.
- High `MAX_RECURSION_DEPTH` no longer hits LangGraph's recursion limit.
- Writer prompt includes falsified edges.
- A failed planner no longer produces an empty report; the CLI exits 1 when no report is made.
- Wikipedia fallback no longer blocks the event loop.
- A non-Groq `LLM_PROVIDER` without `LLM_BASE_URL` stops instead of sending its key to Groq's URL.
- Config mistakes print one line and exit 2 instead of a traceback.
- An edge stays UNCLEAR when every search on one side failed, instead of getting an uncontested verdict.
- ddgs's "No results found." counts as an empty search, so the keyword and Wikipedia fallbacks run.
- The supporter keeps its general results when the academic top-up search fails.
- Base URLs with a version in the path (`/v1beta/openai`, `/api/paas/v4`) are kept as given.


### Removed
- GitHub Models provider and its `auto` pool. GitHub retired GitHub Models on 2026-07-30 (https://github.blog/changelog/2026-07-30-github-models-is-now-retired/). `.env.example` now starts with Groq.

## [0.1.0] - 2026-11-06

### Added
- CI workflow: ruff lint and an end-to-end test of the whole graph on the mock LLM and mock search.
- Demo GIF, CONTRIBUTING.md, issue and pull request templates, this changelog.

### Changed
- README rewritten around a no-key mock run.
- `.gitignore` covers every `.env*` file except `.env.example`.

### Fixed
- Ruff errors: unused imports, a bare `except`, `==` type comparisons in the mock adapter.

### Removed
- AI assistant config files (`AGENTS.md`, `.github/copilot-instructions.md`).

## 2026-10-08

### Fixed
- `TEMPERATURE` setting now reaches the LLM calls.
- JSON extraction from LLM output handles braces inside strings.
- Exa search no longer crashes when a result has no score.
- Judge keeps evidence on an edge when confidence is below the threshold.
- Writer matches finding verdicts on node labels, not raw ids.
- Planner strips node ids and falls back to a generated id.
- Auditor visit cap follows `MAX_RECURSION_DEPTH`.
- A failed partial report is reported instead of swallowed.
- `LLM_MODEL=auto` without a model pool, and a missing search key, now fail with a clear error instead of silently using mock search.
- Landing page demo checks fetch errors, Mermaid diagrams parse, Pages workflow is valid YAML and deploys `docs/`.

### Removed
- Unused Ollama adapter and its settings.
- Jekyll Pages workflow.

## 2025-12-19

### Added
- GitHub Models as an LLM provider, with an `auto` model pool.
- GitHub Pages deployment workflow and a Live Demo link.

## 2025-12-18

### Added
- GitHub Pages landing page with an in-browser sample run.

## 2025-12-16

### Added
- DuckDuckGo search with a Wikipedia fallback.
- OpenAI-compatible LLM adapter and a fallback adapter that moves through a model pool.

### Fixed
- Workflow stability and report output.

## 2025-12-12

### Added
- First version: causal planner, adversary and supporter agents, judge, auditor and writer on LangGraph, with Tavily and Exa search, an Ollama adapter and mock adapters.
