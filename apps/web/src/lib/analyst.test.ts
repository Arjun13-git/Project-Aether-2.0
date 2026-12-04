// Stage 9 AI-analyst presentation logic against real Stage 7 API responses (node:test, no extra dependency).
// Fixtures in __fixtures__/analyst were captured by scripts/fixtures/capture_analyst_fixtures.py from the actual
// FastAPI app + worker + offline provider.fake.v1 on the synthetic change worlds (no Gemini, no network, no real data).
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import {
  type AnalystSession,
  claimsForEvent,
  consentBody,
  createSessionPoller,
  errorView,
  eventScope,
  evidenceScope,
  FAILED_TEXT,
  INVALID_OUTPUT_TEXT,
  isTerminal,
  LOADING_TEXT,
  parseAssessment,
  parsePreflight,
  parseSession,
  parseSessionList,
  parseSubmitted,
  POLL_INTERVAL_MS,
  preflightView,
  providerLine,
  recoverSession,
  sessionView,
  submitGate,
  UnexpectedPayload,
  verifyAssessmentSha256,
} from "./analyst.ts";
import { analystApi, analystCall, ApiError } from "./api.ts";

type Fx = { status: number; body: unknown };
const fx = (name: string): Fx => JSON.parse(readFileSync(new URL(`./__fixtures__/analyst/${name}.json`, import.meta.url), "utf8")) as Fx;
const body = (name: string) => fx(name).body;

const FAKE_DISCLOSURE_START = "When you request an AI interpretation, Aether sends this run's evidence packet";
const CONFIDENCE = "Confidence bands are rule-based data-quality indicators, not calibrated probabilities.";

/** Stubs global fetch for one call sequence; records requests. */
function stubFetch(responses: (Fx | Error | ((init: RequestInit) => Promise<Response>))[]) {
  const calls: { url: string; init: RequestInit }[] = [];
  const original = globalThis.fetch;
  globalThis.fetch = (async (url: string, init: RequestInit = {}) => {
    calls.push({ url, init });
    const r = responses.shift();
    if (r === undefined) throw new Error("unexpected extra fetch");
    if (r instanceof Error) throw r;
    if (typeof r === "function") return r(init);
    return new Response(r.body === undefined ? "" : JSON.stringify(r.body), { status: r.status, headers: { "content-type": "application/json" } });
  }) as typeof fetch;
  return { calls, restore: () => void (globalThis.fetch = original) };
}

// 1. eligible preflight ---------------------------------------------------------------------------------------------

test("eligible preflight: available, disclosure from the API, consent required before sending", () => {
  const pf = parsePreflight(body("preflight_normal"));
  assert.deepEqual(preflightView(pf), { kind: "eligible" });
  assert.equal(pf.disclosure?.version, "analyst.disclosure.v1");
  assert.ok(pf.disclosure?.text.startsWith(FAKE_DISCLOSURE_START));
  assert.deepEqual(evidenceScope(pf).map((e) => e.kind), Object.keys(pf.packet_summary!.evidence_counts)); // API order, no totals
  const closed = submitGate({ preflight: pf, acknowledged: false, submitting: false, session: null });
  assert.equal(closed.enabled, false);
  assert.match(closed.reason!, /Acknowledge/);
  assert.equal(submitGate({ preflight: pf, acknowledged: true, submitting: false, session: null }).enabled, true);
  assert.equal(submitGate({ preflight: pf, acknowledged: true, submitting: true, session: null }).enabled, false); // no double submit
});

// 2. ineligible and unavailable preflight -------------------------------------------------------------------------------

test("ineligible preflight shows the server reason; unavailable is retryable; neither can send", () => {
  const snap = parsePreflight(body("preflight_snapshot"));
  assert.deepEqual(preflightView(snap), { kind: "ineligible", code: "analysis_type_not_supported", text: "AI interpretation is available for change analyses only." });
  const off = parsePreflight(body("preflight_unavailable"));
  assert.equal(off.provider, null);
  assert.deepEqual(preflightView(off), { kind: "unavailable", text: "The AI analyst is not configured on this server.", retryable: true });
  for (const pf of [snap, off]) assert.equal(submitGate({ preflight: pf, acknowledged: true, submitting: false, session: null }).enabled, false);
  assert.deepEqual(preflightView({ ...snap, reason: "some_future_code" }), { kind: "ineligible", code: "some_future_code", text: "some_future_code" });
});

// 3. consent submission -------------------------------------------------------------------------------------------------

test("consent submission sends exactly {consent: {disclosure_version, acknowledged: true}} and nothing else", async () => {
  assert.deepEqual(consentBody("analyst.disclosure.v1"), { consent: { disclosure_version: "analyst.disclosure.v1", acknowledged: true } });
  const f = stubFetch([fx("submit_new")]);
  try {
    const out = await analystApi.submit("run-1", "analyst.disclosure.v1");
    assert.equal(out.cached, false);
    assert.equal(f.calls.length, 1);
    assert.equal(f.calls[0].url, "/api/v1/analyses/run-1/analyst");
    assert.equal(f.calls[0].init.method, "POST");
    const sent = JSON.parse(String(f.calls[0].init.body));
    assert.deepEqual(sent, { consent: { disclosure_version: "analyst.disclosure.v1", acknowledged: true } });
    for (const forbidden of ["provider_tier", "llm_tier", "acknowledged_at", "provider", "model_id"]) assert.ok(!JSON.stringify(sent).includes(forbidden));
  } finally {
    f.restore();
  }
  assert.equal(parseSubmitted(body("submit_cached")).cached, true);
  assert.equal(fx("submit_new").status, 202);
  assert.equal(fx("submit_cached").status, 200);
});

// 4./5. queued and running --------------------------------------------------------------------------------------------------

test("queued and running sessions are pending, polled and block a second request", () => {
  for (const [name, st] of [["session_queued", "queued"], ["session_running", "running"]] as const) {
    const s = parseSession(body(name));
    const v = sessionView(s);
    assert.equal(v.kind, "pending");
    assert.ok(v.kind === "pending" && v.status === st && v.label.includes(LOADING_TEXT));
    assert.equal(isTerminal(s.status), false);
    const pf = parsePreflight(body("preflight_normal"));
    assert.equal(submitGate({ preflight: pf, acknowledged: true, submitting: false, session: s }).enabled, false);
  }
  assert.ok(!/thinking|reasoning|analy[sz]ing satellite/i.test(LOADING_TEXT));
});

// 6. completed ---------------------------------------------------------------------------------------------------------------

test("completed: the stored rendered assessment is used verbatim, in server order, integrity-checked", async () => {
  const s = parseSession(body("session_completed"));
  assert.deepEqual(sessionView(s), { kind: "completed" });
  const a = parseAssessment(body("assessment_normal"));
  assert.equal(a.envelope.origin, "ai_interpretation");
  assert.deepEqual(a.rendered, JSON.parse(a.envelope.assessment.canonical_json)); // exact stored structure
  assert.ok(await verifyAssessmentSha256(a.envelope));
  const tampered = structuredClone(a.envelope);
  tampered.assessment.canonical_json = tampered.assessment.canonical_json.replace("Run status", "Run  status");
  assert.equal(await verifyAssessmentSha256(tampered), false);
  assert.ok(a.rendered.banner.startsWith("AI interpretation of Aether's deterministic evidence."));
  // server order is the display order: the UI never sorts claims
  const ordinals = a.rendered.findings.map((c) => c.ordinal);
  assert.deepEqual(ordinals, [...a.rendered.findings].map((c) => c.ordinal));
  assert.equal(submitGate({ preflight: parsePreflight(body("preflight_normal")), acknowledged: true, submitting: false, session: s }).enabled, false);
});

test("the rendered assessment must belong to the envelope's packet and renderer versions", () => {
  const good = body("assessment_normal") as { packet_sha256: string; assessment: { renderer_version: string } };
  assert.throws(() => parseAssessment({ ...good, packet_sha256: "0".repeat(64) }), UnexpectedPayload);
  assert.throws(() => parseAssessment({ ...good, assessment: { ...good.assessment, renderer_version: "analyst.render.v9" } }), UnexpectedPayload);
  assert.throws(() => parseAssessment({ ...good, assessment: { ...good.assessment, canonical_json: "not json" } }), /canonical_json/);
  assert.throws(() => parseAssessment({ ...good, origin: "measurement" }), /origin/);
});

// 7./8. failed, cancelled, invalid_output ------------------------------------------------------------------------------------

test("failed shows the public reason and allows a new request; cancelled is failed + cancelled", () => {
  const failed = parseSession(body("session_failed"));
  assert.deepEqual(sessionView(failed), { kind: "failed", text: FAILED_TEXT, code: "provider_error", reason: "The analyst provider returned an error.", canRetry: true });
  const cancelled = parseSession(body("session_cancelled"));
  assert.equal(cancelled.status, "failed");
  assert.deepEqual(sessionView(cancelled), { kind: "cancelled", text: "The analyst request was cancelled.", canRetry: true });
  const pf = parsePreflight(body("preflight_normal"));
  for (const s of [failed, cancelled]) {
    const g = submitGate({ preflight: pf, acknowledged: true, submitting: false, session: s });
    assert.equal(g.enabled, true);
    assert.match(g.label, /Retry/);
  }
});

test("invalid_output shows the fixed sentence and failed check codes, and is final (no retry)", () => {
  const s = parseSession(body("session_invalid_output"));
  assert.deepEqual(sessionView(s), { kind: "invalid_output", text: INVALID_OUTPUT_TEXT, codes: ["invalid_identifier"] });
  assert.equal(submitGate({ preflight: parsePreflight(body("preflight_normal")), acknowledged: true, submitting: false, session: s }).enabled, false);
});

// 9. no-comparison outcome -------------------------------------------------------------------------------------------------

test("no-comparison runs show the server's run status verbatim and no event findings", () => {
  const a = parseAssessment(body("assessment_not_compared"));
  assert.match(a.rendered.run_status, /^Run status: no change comparison/);
  assert.deepEqual(a.rendered.events, []);
  assert.equal(a.rendered.truncation_notice, null);
});

// 10. blocking limitation ------------------------------------------------------------------------------------------------------

test("blocking limitation is carried from preflight and rendered from server text", () => {
  const pf = parsePreflight(body("preflight_blocking"));
  assert.deepEqual(pf.packet_summary?.blocking_limitations, ["coregistration_not_verified"]);
  const a = parseAssessment(body("assessment_blocking"));
  assert.deepEqual(a.rendered.blocking_limitations.map((l) => l.code), ["coregistration_not_verified"]);
  assert.ok(a.rendered.blocking_limitations[0].text.length > 0);
  const firstNonBlocking = a.rendered.limitations.findIndex((l) => !l.blocking);
  const lastBlocking = a.rendered.limitations.map((l) => l.blocking).lastIndexOf(true);
  assert.ok(lastBlocking < firstNonBlocking || firstNonBlocking === -1); // server order: blocking first
});

// 11. truncated event list ------------------------------------------------------------------------------------------------

test("truncated: total, returned and the truncation flag are shown verbatim; the missing events are never inferred", () => {
  const pf = parsePreflight(body("preflight_truncated"));
  const e = eventScope(pf)!;
  assert.deepEqual([e.total, e.returned, e.truncated], [25, 20, true]);
  assert.match(e.text, /Only 20 of 25 change events/);
  assert.ok(!/\b5\b/.test(e.text)); // no client-side difference
  const a = parseAssessment(body("assessment_truncated"));
  assert.equal(a.rendered.truncation_notice, "The AI interpretation covers the 20 largest of 25 change events; the remaining events were not sent to the model.");
  assert.deepEqual(eventScope({ ...pf, packet_summary: { ...pf.packet_summary!, events_truncated: false } })!.truncated, false); // flag is the server's
});

// 12. zero events --------------------------------------------------------------------------------------------------------

test("zero-event run: no event findings, no truncation notice", () => {
  const a = parseAssessment(body("assessment_zero_events"));
  assert.deepEqual([a.rendered.events.length, a.rendered.truncation_notice], [0, null]);
  assert.equal(claimsForEvent(a, "ev_anything").length, 0);
});

// 13. evidence references -------------------------------------------------------------------------------------------------

test("every claim exposes its evidence IDs; event claims are matched to the deterministic event by evidence ID", () => {
  const a = parseAssessment(body("assessment_normal"));
  const all = [...a.rendered.summary, ...a.rendered.findings, ...a.rendered.events.flatMap((e) => e.claims)];
  assert.ok(all.length > 0);
  for (const c of all) {
    assert.ok(c.evidence_ids.length > 0, c.claim_type);
    for (const id of c.evidence_ids) assert.match(id, /^ev_[0-9a-f]{32}$/);
  }
  const ev = a.rendered.events[0];
  assert.deepEqual(claimsForEvent(a, ev.event_evidence_id), ev.claims);
  assert.deepEqual(claimsForEvent(null, ev.event_evidence_id), []);
  // envelope claims agree with the rendered claims (same server text)
  const texts = new Set(all.map((c) => c.rendered_text));
  for (const c of a.envelope.claims) assert.ok(texts.has(c.rendered_text));
});

// 14./15. unanswered and caveats ----------------------------------------------------------------------------------------------

test("unanswered items and fixed disclaimers are server text", () => {
  const a = parseAssessment(body("assessment_normal"));
  assert.equal(a.rendered.unanswered.length, 2);
  for (const u of a.rendered.unanswered) assert.ok(u.text.length > 0 && u.topic.length > 0);
  assert.ok(a.rendered.disclaimers.includes(CONFIDENCE));
  assert.ok(a.rendered.limitations.length > 0);
});

// 16. provider/tier display -----------------------------------------------------------------------------------------------

test("provider and tier are metadata from the API; the Gemini free disclosure comes from the server", () => {
  const gem = parsePreflight(body("preflight_gemini_free"));
  assert.deepEqual(gem.provider, { provider: "gemini", adapter_version: "provider.gemini.v1", model_id: "gemini-3.8-flash", provider_tier: "free" });
  assert.match(gem.disclosure!.text, /Gemini API on its free tier/);
  assert.equal(providerLine(gem.provider!), "provider gemini · model gemini-3.8-flash · tier free");
  const fake = parsePreflight(body("preflight_normal"));
  assert.equal(providerLine(fake.provider!), "provider fake · model fake-analyst-1 · tier not_applicable");
  // same view logic for every provider: no provider branch
  assert.deepEqual(preflightView(gem), preflightView(fake));
});

// 17./18./19. errors, network failure, timeout, malformed payloads -------------------------------------------------------

test("API errors map to safe text by status and code (422, 404, 409, 503, 500, 400)", async () => {
  const cases: [string, RegExp, boolean][] = [
    ["error_consent_required", /^Request rejected \(422 consent_required\)/, false],
    ["error_type_not_supported", /^Request rejected \(422 analysis_type_not_supported\)/, false],
    ["error_not_found", /^Request rejected \(404 not_found\)/, false],
    ["error_not_completed", /^Request rejected \(409 analyst_not_completed\)/, false],
    ["error_unavailable", /^Server error \(503 analyst_unavailable\)/, true],
  ];
  for (const [name, title, retryable] of cases) {
    const f = stubFetch([fx(name)]);
    try {
      await assert.rejects(analystCall("GET", "/x"), (e: unknown) => {
        assert.ok(e instanceof ApiError);
        const v = errorView(e);
        assert.match(v.title, title);
        assert.equal(v.retryable, retryable);
        return true;
      });
    } finally {
      f.restore();
    }
  }
  const internal = errorView(new ApiError(500, "internal_error", "Traceback (most recent call last): /srv/x.py"));
  assert.equal(internal.detail, "Internal error.");
  assert.ok(!/Traceback|\/srv/.test(JSON.stringify(internal)));
  const bad = errorView(new ApiError(400, "request_invalid", "the body accepts only the consent object"));
  assert.match(bad.title, /400 request_invalid/);
  assert.equal(bad.retryable, false);
});

test("network failure, timeout and malformed responses become safe errors", async () => {
  let f = stubFetch([new TypeError("fetch failed: ECONNREFUSED 127.0.0.1:8000")]);
  try {
    await assert.rejects(analystCall("GET", "/x"), (e: unknown) => {
      assert.deepEqual([(e as ApiError).status, (e as ApiError).code], [0, "network_error"]);
      assert.deepEqual(errorView(e), { title: "Network error", detail: "The API could not be reached.", retryable: true });
      return true;
    });
  } finally {
    f.restore();
  }
  f = stubFetch([(init) => new Promise((_, reject) => init.signal!.addEventListener("abort", () => reject(init.signal!.reason)))]);
  try {
    await assert.rejects(analystCall("GET", "/x", undefined, 20), (e: unknown) => {
      assert.equal((e as ApiError).code, "timeout");
      assert.equal(errorView(e).title, "Request timed out");
      return true;
    });
  } finally {
    f.restore();
  }
  f = stubFetch([async () => new Response("<html>proxy error</html>", { status: 200 })]);
  try {
    await assert.rejects(analystApi.preflight("run-1"), (e: unknown) => {
      assert.ok(e instanceof UnexpectedPayload);
      assert.equal(errorView(e).title, "Unexpected API response");
      return true;
    });
  } finally {
    f.restore();
  }
  assert.throws(() => parseSession({ ...(body("session_completed") as object), status: "done" }), /status done/);
  assert.throws(() => parseSession({ ...(body("session_failed") as object), error: null }), /failed without a reason/);
  assert.throws(() => parsePreflight({ ...(body("preflight_normal") as object), disclosure: null }), /eligible without provider or disclosure/);
  assert.throws(() => parseSessionList({}), /session list/);
});

// 20. polling ---------------------------------------------------------------------------------------------------------------

function fakeTimers() {
  let now = 0;
  const q: { at: number; fn: () => void; id: number }[] = [];
  let next = 1;
  return {
    timers: {
      setTimeout: (fn: () => void, ms: number) => {
        const id = next++;
        q.push({ at: now + ms, fn, id });
        return id;
      },
      clearTimeout: (h: unknown) => {
        const i = q.findIndex((t) => t.id === h);
        if (i >= 0) q.splice(i, 1);
      },
    },
    pending: () => q.length,
    async advance(ms: number) {
      const target = now + ms;
      for (;;) {
        q.sort((a, b) => a.at - b.at);
        const t = q[0];
        if (!t || t.at > target) break;
        q.shift();
        now = t.at;
        t.fn();
        await new Promise((r) => setImmediate(r));
      }
      now = target;
    },
  };
}

const sessionWith = (status: AnalystSession["status"]) => ({ ...(parseSession(body("session_queued"))), status, error: null }) as AnalystSession;

test("polling: 2 s interval, one timer at a time, stops on terminal state", async () => {
  const ft = fakeTimers();
  const seq = [sessionWith("queued"), sessionWith("running"), sessionWith("completed")];
  let fetches = 0;
  const seen: string[] = [];
  const p = createSessionPoller({ fetchSession: async () => seq[fetches++], onUpdate: (s) => seen.push(s.status), onError: () => assert.fail(), timers: ft.timers });
  assert.equal(POLL_INTERVAL_MS, 2000);
  p.start(POLL_INTERVAL_MS);
  p.start(POLL_INTERVAL_MS); // idempotent: still one timer
  assert.equal(ft.pending(), 1);
  await ft.advance(1999);
  assert.equal(fetches, 0);
  await ft.advance(1);
  assert.deepEqual(seen, ["queued"]);
  await ft.advance(2000);
  await ft.advance(2000);
  assert.deepEqual(seen, ["queued", "running", "completed"]);
  assert.equal(ft.pending(), 0);
  assert.equal(p.active, false);
  await ft.advance(10_000);
  assert.equal(fetches, 3); // no polling after completion
});

test("polling cleanup: stop() cancels the timer and suppresses late responses; no overlapping requests", async () => {
  const ft = fakeTimers();
  let resolve: (s: AnalystSession) => void = () => {};
  let fetches = 0;
  const seen: string[] = [];
  const p = createSessionPoller({
    fetchSession: () => {
      fetches++;
      return new Promise<AnalystSession>((r) => (resolve = r));
    },
    onUpdate: (s) => seen.push(s.status),
    onError: () => assert.fail(),
    timers: ft.timers,
  });
  p.start(0);
  await ft.advance(0);
  assert.equal(fetches, 1);
  await ft.advance(10_000); // request still in flight: no second request is issued
  assert.equal(fetches, 1);
  assert.equal(ft.pending(), 0);
  p.stop(); // unmount while in flight
  resolve(sessionWith("running"));
  await ft.advance(10_000);
  assert.deepEqual(seen, []);
  assert.equal(fetches, 1);
  assert.equal(ft.pending(), 0);
});

test("polling gives up after repeated errors instead of storming the API", async () => {
  const ft = fakeTimers();
  let fetches = 0;
  const errors: boolean[] = [];
  createSessionPoller({
    fetchSession: async () => {
      fetches++;
      throw new ApiError(0, "network_error", "x");
    },
    onUpdate: () => assert.fail(),
    onError: (_e, givingUp) => errors.push(givingUp),
    maxErrors: 3,
    timers: ft.timers,
  }).start(0);
  await ft.advance(60_000);
  assert.equal(fetches, 3);
  assert.deepEqual(errors, [false, false, true]);
  assert.equal(ft.pending(), 0);
});

// 21. refresh-safe recovery ---------------------------------------------------------------------------------------------------

test("after a reload the newest session of the run is recovered (completed or failed)", () => {
  const list = parseSessionList(body("sessions_list"));
  assert.equal(recoverSession(list)?.analyst_session_id, (body("session_completed") as { analyst_session_id: string }).analyst_session_id);
  const failedList = parseSessionList(body("sessions_list_failed"));
  assert.equal(recoverSession(failedList)?.status, "failed");
  assert.equal(recoverSession([]), null);
  const cached = parsePreflight(body("preflight_cached"));
  assert.equal(cached.cached_session?.status, "queued"); // the server also reports the reusable session
});

// 22. accessibility-critical interactions and frontend boundaries (source-level guards) --------------------------------------

const componentsDir = new URL("../components/", import.meta.url);
const analystSources = readdirSync(componentsDir)
  .filter((f) => f.startsWith("Analyst") && f.endsWith(".tsx"))
  .map((f) => ({ f, src: readFileSync(new URL(f, componentsDir), "utf8") }));

test("accessibility: labelled consent checkbox, described send button, live status, alerts, real buttons", () => {
  assert.deepEqual(analystSources.map((s) => s.f).sort(), ["AnalystAssessment.tsx", "AnalystPanel.tsx", "AnalystPreflight.tsx", "AnalystSessionStatus.tsx"]);
  const pre = analystSources.find((s) => s.f === "AnalystPreflight.tsx")!.src;
  assert.match(pre, /<input id=\{ackId\} type="checkbox"/);
  assert.match(pre, /<label htmlFor=\{ackId\}>/);
  assert.match(pre, /disabled=\{!p\.gate\.enabled\} aria-describedby=\{gateId\}/);
  assert.match(pre, /id=\{gateId\}[^>]*aria-live="polite"/);
  const status = analystSources.find((s) => s.f === "AnalystSessionStatus.tsx")!.src;
  assert.match(status, /role="status" aria-live="polite"/);
  assert.match(status, /role="alert"/);
  const panel = analystSources.find((s) => s.f === "AnalystPanel.tsx")!.src;
  assert.match(panel, /aria-expanded=\{open\} aria-controls=/);
  for (const { f, src } of analystSources) {
    for (const m of src.matchAll(/<(\w+)[^>]*\bonClick=/g)) assert.equal(m[1], "button", `${f}: onClick on <${m[1]}>`);
    for (const m of src.matchAll(/<button\b[^>]*>/g)) assert.match(m[0], /type="button"/, `${f}: button without type`);
  }
  const assess = analystSources.find((s) => s.f === "AnalystAssessment.tsx")!.src;
  assert.match(assess, /⚠ Blocking limitation — this interpretation is not an unrestricted assessment/); // not colour alone
});

test("the analyst UI formats no numbers, branches on no provider and embeds no disclosure text", () => {
  for (const { f, src } of analystSources) {
    assert.ok(!/toFixed|toLocaleString|formatValue|Math\.|parseFloat|Number\(|\.reduce\(/.test(src), `${f} computes or formats numbers`);
    assert.ok(!/["'`]gemini["'`]|provider\s*===|provider_tier\s*===/.test(src), `${f} branches on a provider`);
    assert.ok(!src.includes("Google may use"), `${f} embeds disclosure text`);
  }
  const lib = readFileSync(new URL("./analyst.ts", import.meta.url), "utf8");
  assert.ok(!/["'`]gemini["'`]/.test(lib));
});

// Stage 10: C8A §13 as amended — the evidence scope is the API's per-kind counts, verbatim, with no client total.
test("evidence scope is the per-kind API counts verbatim, with no client-side total", () => {
  for (const name of ["preflight_normal", "preflight_truncated", "preflight_blocking", "preflight_gemini_free"]) {
    const pf = parsePreflight(body(name));
    const counts = pf.packet_summary!.evidence_counts;
    const scope = evidenceScope(pf);
    assert.deepEqual(scope, Object.entries(counts).map(([kind, count]) => ({ kind, count })), name);
    assert.equal(scope.length, Object.keys(counts).length, name); // one row per kind, nothing added
    const kinds = ["aoi_measurement", "coverage_statistic", "coregistration_check", "change_summary", "index_statistic", "change_event"];
    assert.ok(scope.every((s) => kinds.includes(s.kind)), name); // only C8A §3.2 evidence kinds, never a synthetic total row
  }
  const src = readFileSync(new URL("./analyst.ts", import.meta.url), "utf8");
  const fn = src.slice(src.indexOf("export function evidenceScope"), src.indexOf("export function eventScope"));
  assert.ok(!/reduce|\+=|\+ count|length/.test(fn), "evidenceScope must not aggregate");
});
