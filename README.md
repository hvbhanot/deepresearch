# Deep Research for Open WebUI

A toggle filter for [Open WebUI](https://github.com/open-webui/open-webui) that adds a **Deep Research** button to the chat input. Turn it on and your question goes through several rounds of reasoning, searching, reading and reviewing before the model you have selected writes a cited report. Turn it off and chat behaves normally.

It uses the web search engine and model connections you have already set up in Open WebUI, so there are no extra API keys.

Current version: **3.18.0**. See [CHANGELOG.md](CHANGELOG.md) for the version-by-version history.

## How it works

1.  The model looks at what is known and what is missing, then picks the searches for this round. Its reasoning is shown in the chat status.
    
2.  Each query runs through Open WebUI's configured search engine.
    
3.  The full text of the top pages is fetched with Open WebUI's own page loader. If a page can't be loaded, its search snippet is used instead. Paywalled or near-empty pages are detected and dropped rather than injected as evidence. (Open WebUI citation-redirect links (`/go/v1/<token>`) are resolved back to their target URLs, so allow/deny lists work on the real destination).
    
4.  Optionally, parallel reviewer subagents check each source for reliability and contradictions (when the server's native subagent system is available). Their findings are aggregated into the research digest.
    
5.  This repeats until the model decides it has enough evidence or the round limit is reached.
    
6.  A final report is generated, summarizing the collected research findings.
    
7.  The numbered sources go into the research summary report and are attached as clickable citations. Your selected model writes the report, which closes with a bibliography and a Research Methods & Limitations section.
    

The current date is added to the prompts so that words like "latest" and "this year" are not read against the model's training cutoff. Pressing Stop or deleting the chat ends the research.

### Security and robustness

*   **URL policy in one place.** A single function checks all URLs against the allow/deny lists; it gates fetching, collection _and_ citation output, and is re-checked at every redirect hop.
    
*   **Prompt-injection fencing.** Engine-controlled text (search snippets, page content, subagent output) is fenced and marker-sanitized before it enters the prompt, to reduce the risk of injected misdirection.
    
*   **SSRF defense in depth.** Deny lists and private-address guards protect outbound fetches and redirect probes.
    
*   **Failure isolation.** Every lookup task's failure reason is logged in isolation, so one failing reviewer does not discard its siblings' findings, and errors the user cannot act on trigger silent fallbacks instead of polluting the report.
    
*   **Bounded everything.** Outbound timeouts (60 s fetch, 300 s completion, SSE stream deadline), a paywall/unusable-page content detector, and character budgets on every stage keep a run finite and its prompt bounded.
    

## Requirements

*   Open WebUI 0.6.0 or later
    
*   A web search engine configured under **Admin Panel > Settings > Web Search**
    

## Install

1.  In Open WebUI, go to **Admin Panel → Functions** and create a new function.
    
2.  Paste in the contents of `deep_research.py` and save.
    
3.  Enable the function, then either make it global or turn it on for specific models in the model settings.
    
4.  In a chat, switch on **Deep Research** and ask your question.
    

## Settings

Edit these from the function's Valves.

| Valve | Default | What it does |
| --- | --- | --- |
| `MODEL` | blank | Model used to plan the searches; when empty, uses the model selected in the chat. |
| `MAX_ITERATIONS` | 4   | Maximum research rounds. |
| `MIN_ITERATIONS` | 2   | Rounds to run even if the model thinks it has enough. |
| `QUERIES_PER_ITERATION` | 4   | Searches per round. |
| `RESULTS_PER_QUERY` | 5   | Results kept per search. |
| `FETCH_FULL_CONTENT` | true | Read full pages instead of only search snippets. |
| `MAX_PAGES_TO_FETCH` | 10  | Pages read per round. |
| `CONTENT_CHAR_LIMIT` | 4000 | Characters kept from each page. |
| `TEMPERATURE` | 0.3 | Temperature for the planning calls. |
| `BYPASS_INTERNAL_FILTERS` | false | Bypasses the configured Open WebUI search engine content filter. |
| `STRICT_MODEL` | false | Refuse to fall back to the chat model if the planning model cannot be reached. |
| `URL_ALLOW_LIST` | blank | Comma-separated URL/host list; when set, only these (and their subdomains) may be fetched or cited. |
| `URL_DENY_LIST` | blank | Comma-separated URL/host list; these hosts are _never_ fetched or cited. |
| `SUBAGENT_ENABLED` | true | Use the server's native subagent system for parallel source review when available. |
| `SUBAGENT_MAX` | 6   | Maximum reviewer subagents per run (clamped by the server's admin concurrency cap). |
| `SUBAGENT_CONCURRENCY` | 3   | Reviewers running in parallel (clamped by the server's admin cap). |
| `SUBAGENT_FAILURE_LIMIT` | 2   | Number of review failures tolerated before falling back to the main chat model for the rest of the run. |
| `SUBAGENT_MODEL` | blank | Model for reviewers; when empty, defaults to the chat model. |
| `SUMMARY_MODEL` | blank | Model used to generate the final summary report; when empty, defaults to the chat model. |
| `SUMMARY_PROMPT` | built-in | Prompt used to generate the final summary report. |
| `SUMMARY_CHAR_LIMIT` | 2500 | Character budget for the final summary report (minimum 200). |
| `EVIDENCE_CHAR_BUDGET` | 20000 | Caps the total evidence digest injected into the summary prompt. |

With default settings, a full Deep Research run can dump a large amount of collected text into the prompt. For local model with small context windows, lower `MAX_ITERATIONS`, `MAX_PAGES_TO_FETCH`, `CONTENT_CHAR_LIMIT` or `EVIDENCE_CHAR_BUDGET`.

## Troubleshooting

*   **"no web search engine configured"**: set a search engine in the **Admin Panel → Web Search** settings.
    
*   **"reasoning step returned nothing"**: the planning model failed or did not return valid JSON. The filter carries on with template queries, but results are usually better with a different `MODEL`.
    
*   **"Open WebUI internals not found"**: this version of Open WebUI has changed the internal functions the filter relies on.
    

## Development

*   `python3 smoke_test.py` — offline test suite.
    
*   `python3 build_bundle.py deep_research.py` — regenerates the importable `deep_research.json` bundle from the source. Rebuild the bundle after every change to `deep_research.py`. Use `--check` flag to verify the bundle is up to date.
