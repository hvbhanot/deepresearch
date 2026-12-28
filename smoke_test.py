import asyncio, importlib.util, sys

spec = importlib.util.spec_from_file_location("dr", "deep_research.py")
dr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dr)
p = dr.Filter()

# --- valve defaults ---
V = dr.Filter.Valves
assert V.model_fields["SUMMARY_MODEL"].default == "", "SUMMARY_MODEL default"
assert V.model_fields["SUMMARY_CHAR_LIMIT"].default == 2500, "SUMMARY_CHAR_LIMIT default"
assert V.model_fields["SUBAGENT_MAX"].default == 6, "SUBAGENT_MAX default"
assert V.model_fields["SUBAGENT_CONCURRENCY"].default == 3, "SUBAGENT_CONCURRENCY default"
assert V.model_fields["SUBAGENT_ENABLED"].default is True, "SUBAGENT_ENABLED default"
assert "SUBAGENT_CHAR_LIMIT" not in V.model_fields, "SUBAGENT_CHAR_LIMIT should be gone"
print("valve defaults OK")

# --- server-enable gate helper ---
assert asyncio.run(dr._owui_subagents_server_enabled()) is True, "no config layer -> True"

class FakeCfg:
    def __init__(self, v): self._v = v
    def get(self, key, default=None): return self._v.get(key, default)

class FakeCfgAsync:
    _v = {}
    def get(self, key, default=None):
        fut = asyncio.new_event_loop()
        return fut  # unused; see below

orig_cfg = dr._OWUIConfig
try:
    dr._OWUIConfig = FakeCfg({"subagents.enable": False})
    assert asyncio.run(dr._owui_subagents_server_enabled()) is False, "explicit server disable -> False"
    dr._OWUIConfig = FakeCfg({"subagents.enable": True})
    assert asyncio.run(dr._owui_subagents_server_enabled()) is True, "explicit enable -> True"
    dr._OWUIConfig = FakeCfg({})
    assert asyncio.run(dr._owui_subagents_server_enabled()) is True, "unset -> True"
finally:
    dr._OWUIConfig = orig_cfg
print("server-enable gate OK")

# --- _summarize_findings ---
findings = [{"url": "https://a.example", "title": "A", "finding": "fact one about 42%"},
            {"url": "https://b.example", "title": "B", "finding": "fact two"},
            {"url": "https://c.example", "title": "C", "finding": "   "}]

calls = []
async def fake_complete(request, user, model, messages):
    calls.append((model, messages))
    return "S" * 9000

p._complete_text = fake_complete
p.valves.SUBAGENT_ENABLED = True
summary = asyncio.run(p._summarize_findings(None, None, "m1", findings))
assert len(summary) == 2500, f"truncated to 2500, got {len(summary)}"
assert calls[0][0] == "m1", "SUMMARY_MODEL empty -> main model"
sysmsg = calls[0][1][0]["content"]
assert "2500" in sysmsg and "UNTRUSTED" in sysmsg, "char_limit replaced, untrusted framing"
print("summarize basics OK")

assert "--- finding 1 | A | https://a.example ---" in calls[0][1][1]["content"], "finding section format"
assert "finding 3" not in calls[0][1][1]["content"], "blank finding dropped"

p.valves.SUMMARY_MODEL = "lmstudio/qwen4-35b-a3b"
calls.clear()
asyncio.run(p._summarize_findings(None, None, "m1", findings))
assert calls[0][0] == "lmstudio/qwen4-35b-a3b", "SUMMARY_MODEL override honored"

p.valves.SUMMARY_PROMPT = ""
p.valves.SUBAGENT_ENABLED = False
calls.clear()
s = asyncio.run(p._summarize_findings(None, None, "m1", findings))
assert s == "" and not calls, "disabled -> empty, no call"
p.valves.SUBAGENT_ENABLED = True
calls.clear()
s = asyncio.run(p._summarize_findings(None, None, "m1", findings))
assert calls, "empty prompt still summarizes via fallback"
p.valves.SUMMARY_PROMPT = V.model_fields["SUMMARY_PROMPT"].default
print("summarize variants OK")

# --- _run_subagents with empty sources ---
p.valves.SUBAGENT_ENABLED = True
assert asyncio.run(p._run_subagents(None, None, "m1", "q", "plan", [])) == [], "empty sources -> []"
print("_run_subagents empty OK")

# --- _inject_research: summary path and raw-findings path ---
p.valves.SUMMARY_PROMPT = V.model_fields["SUMMARY_PROMPT"].default
p.valves.SUBAGENT_ENABLED = True
body = {"messages": [{"role": "user", "content": "q"}]}
sources = [("https://a.example", {"url": "https://a.example", "title": "A", "content": "src text", "snippet": ""})]

sysc_sum = p._inject_research({"messages": [{"role": "user", "content": "q"}]}, "query", "plan", sources, findings=findings, summary="MY SUMMARY")["messages"][0]["content"]
assert "<<<SUBAGENT SUMMARY>>>" in sysc_sum, "summary frame present"
assert "MY SUMMARY" in sysc_sum, "summary content present"
assert not any(l.startswith("<<<SUBAGENT FINDING") for l in sysc_sum.split("\n")), "raw finding markers replaced by summary frame"

sysc_raw = p._inject_research({"messages": [{"role": "user", "content": "q"}]}, "query", "plan", sources, findings=findings, summary="")["messages"][0]["content"]
raw_markers = [l for l in sysc_raw.split("\n") if l.startswith("<<<SUBAGENT FINDING")]
sysc_sum = p._inject_research({"messages": [{"role": "user", "content": "q"}]}, "query", "plan", sources, findings=findings, summary="MY SUMMARY")["messages"][0]["content"]
sysc_raw = p._inject_research({"messages": [{"role": "user", "content": "q"}]}, "query", "plan", sources, findings=findings, summary="")["messages"][0]["content"]
sysc_raw = p._inject_research({"messages": [{"role": "user", "content": "q"}]}, "query", "plan", sources, findings=findings, summary="")["messages"][0]["content"]
assert "<<<SUBAGENT FINDING 1 | A | https://a.example>>>" in raw_markers, "raw finding 1 marker"
assert "<<<SUBAGENT FINDING 2 | B | https://b.example>>>" in raw_markers, "raw finding 2 marker"
assert not any(l.startswith("<<<SUBAGENT SUMMARY>>>") for l in sysc_raw.split("\n")), "no summary frame when summary empty"

# --- v3.18.0: report-closing sections -- cited-only bibliography and a
# methods/limitations section fed by the actual research problems. ---
sysc_clean = p._inject_research({"messages": [{"role": "user", "content": "q"}]}, "query", "plan", sources)["messages"][0]["content"]
assert "Research Methods & Limitations" in sysc_clean, "methods section instruction present"
assert "ONLY the sources you actually" in sysc_clean, "cited-only bibliography instruction present"
assert "Known problems" not in sysc_clean, "no problems block when there were no problems"
sysc_prob = p._inject_research({"messages": [{"role": "user", "content": "q"}]}, "query", "plan", sources, blocked=["https://blocked.example"], blocked_reasons={"https://blocked.example": "it is in URL_DENY_LIST"}, fetch_problems=[("https://pay.example", "page returned almost no readable text")])["messages"][0]["content"]
assert "Known problems" in sysc_prob, "problems block present when problems exist"
assert "it is in URL_DENY_LIST" in sysc_prob, "blocked reason named"
assert "page returned almost no readable text" in sysc_prob, "fetch problem named"
print("_inject_research OK")

# --- _url_allowed still guards internal hosts ---
assert p._url_allowed("http://127.0.0.1/x") is False, "loopback blocked"
assert p._url_allowed("http://169.254.169.254/latest/meta-data") is False, "metadata blocked"
assert p._url_allowed("ftp://example.com/x") is False, "non-http blocked"
assert p._url_allowed("http://example.com/x") is True, "public host allowed"
print("url guard OK")

# --- v3.16.0: SUBAGENT_FAILURE_LIMIT valve default ---
assert V.model_fields["SUBAGENT_FAILURE_LIMIT"].default == 2, "SUBAGENT_FAILURE_LIMIT default"
print("failure-limit valve OK")

# --- circuit breaker: all reviews fail -> COVERAGE NOTE set ---
p.valves.SUBAGENT_ENABLED = True
p.valves.SUBAGENT_FAILURE_LIMIT = 2
p._subagent_fail_note = ""
srcs = [(f"https://s{i}.example", {"url": f"https://s{i}.example", "title": f"S{i}", "content": "some source text", "snippet": ""}) for i in range(3)]
async def failing_complete(request, user, model, messages):
    return ""
p._complete_text = failing_complete
res = asyncio.run(p._run_subagents(None, None, "m1", "q", "plan", srcs))
assert len(res) == 3, "all findings still returned"
assert all(not (f.get("finding") or "").strip() for f in res), "all empty"
assert "COVERAGE NOTE" in p._subagent_fail_note, f"note set, got {p._subagent_fail_note!r}"
print("breaker opens OK")

# --- breaker stays closed when reviews succeed ---
p._subagent_fail_note = ""
async def ok_complete(request, user, model, messages):
    return "a usable finding"
p._complete_text = ok_complete
res = asyncio.run(p._run_subagents(None, None, "m1", "q", "plan", srcs))
assert all((f.get("finding") or "").strip() for f in res), "all usable"
assert p._subagent_fail_note == "", f"no note when healthy, got {p._subagent_fail_note!r}"
print("healthy path OK")

# --- fail-limit=0 disables the note ---
p.valves.SUBAGENT_FAILURE_LIMIT = 0
p._subagent_fail_note = ""
p._complete_text = failing_complete
res = asyncio.run(p._run_subagents(None, None, "m1", "q", "plan", srcs))
assert p._subagent_fail_note == "", "limit 0 -> silent"
p.valves.SUBAGENT_FAILURE_LIMIT = 2
print("fail-limit 0 OK")

# --- _inject_research passes the note through ---
sysc = p._inject_research({"messages": [{"role": "user", "content": "q"}]}, "query", "plan", sources, findings=findings, summary="", subagent_note="COVERAGE NOTE: test")["messages"][0]["content"]
assert "COVERAGE NOTE: test" in sysc, "note injected into system content"
print("note injection OK")

print("ALL SMOKE TESTS PASSED")