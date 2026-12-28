# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow the plugin's own numbering.

## [3.18.0]

### Added
- The report now closes with a cited-only bibliography and a Research Methods & Limitations section; sources in the bibliography are limited to pages actually cited.
- A short `summary` line in the module header YAML provides a one-line description for the importable bundle.

### Notes
- `build_bundle.py` (bundle generator) and `deep_research.json` (the generated bundle) are now local-only, generated artifacts; they are gitignored rather than committed. Rebuild the bundle with `python3 build_bundle.py deep_research.py` after any change to `deep_research.py`; use `--check` in CI.

## [3.17.7]

### Fixed
- The URL allow/deny policy is now pre-checked before any outbound redirect-probe request, so denied hosts are never contacted at all.

## [3.17.6]

### Added
- Open WebUI citation-redirect links (`/go/v1/<token>`) are resolved to their target URLs (bounded redirect probe) before the URL policy gate is applied, so allow/deny lists act on the real destination.

## [3.17.5]

### Fixed
- Each parallel task's `_complete_text` failure reason is isolated via a contextvar, so one task's error can no longer be attributed to its siblings.

### Fixed (review findings)
- `_parse_json` retries from the next `{` after an unparseable balanced object instead of returning `{}` immediately.
- The compact summary is normalised before the injection budget is applied, so dropped raw finding blocks no longer squeeze out the numbered sources that are shown.
- Shared `_summary_char_limit()` helper so `SUMMARY_CHAR_LIMIT` clamping cannot drift between the summary and subagent paths.
- `_clean_queries` dedups case-insensitively, matching the seen-set check in the planning step.
- Single URL-policy implementation: the deny/allow logic lives in exactly one place (`_url_block_reason`).

## [3.17.4]

### Added
- `EVIDENCE_CHAR_BUDGET` valve (default 20000) caps the total evidence digest injected into the prompt; the shown past-queries are capped as well.

## [3.17.3]

### Changed
- Skipped search-result URLs are surfaced individually (first 5, then a count) in the status instead of a bare count.

## [3.17.2]

### Changed
- The URL allow/deny lists now gate collection and citation output as well as fetching, not just the fetch stage.

## [3.17.1]

### Fixed
- The SSE stream timeout is labeled correctly; dead code removed; the fail-open stop watch is documented.

## [3.17.0]

### Added
- Outbound timeouts on every blocking path: 60 s fetch wait, 300 s completion wait, and an SSE stream deadline, so a run can no longer hang indefinitely.

### Changed
- Host filters became instance methods with a single URL-policy source; subagent breaker cleanup; corrected valve documentation; SSRF limits documented.

### Fixed
- Model fallback is no longer announced on the happy path; `MIN_ITERATIONS` off-by-one fixed.
- Security fixes from the audit: prompt-injection fencing (S1), opt-in internal-filter bypass (S2), SSRF URL guard (S4), model-fallback transparency (S3). Engine-controlled text in evidence headers is fenced and marker-sanitized.
- Correctness fixes: status emission, sanitized errors, JSON scanner, model-agnostic fallback query years, latest-user-text capping, fail-open `_stopped` watch.

## [3.16.0]

### Added
- Subagent errors bubble up to the coordinator via a circuit breaker with silent fallback, instead of vanishing.

## [3.15.0]

### Added
- Summary valves (`SUMMARY_MODEL`, `SUMMARY_PROMPT`, `SUMMARY_CHAR_LIMIT`) replace `SUBAGENT_CHAR_LIMIT`, giving the compact-summary pass its own model, prompt and character budget.

### Fixed
- Trailing-comma tuple defaults on the subagent/summary valve fields.
- Deduplicated the server-level `subagents.enable` check.

## [3.14.0]

### Added
- Source reviews are delegated to the server's native subagent system when available, with feature detection, an inlet re-entry guard for delegated subagent chats, and finding aggregation into the research injection.

## [3.13.0]

### Changed
- Hardened build: parallel subagent review stage wired into the inlet pipeline, per-source review runner, subagent valves (enable, max, concurrency, model, char cap), and status-string version drift fixed.

## [3.12.4]

### Fixed
- Fallback query years are computed from the current date; stale version strings dropped from error messages.

## [3.12.3]

### Added
- Initial release: the Deep Research toggle filter for Open WebUI.