// AI analyst presentation logic (Phase 3, Stage 9; C8A §12, §12.1, §13). Pure functions and a polling controller over
// the Stage 7 API payloads. Nothing here computes, formats or infers a measurement: every analyst sentence is the
// server's rendered text (analyst.render.v2), every count is an API field shown verbatim, and claims are never rebuilt.
// Provider-neutral: the provider, tier and model are metadata returned by the API; no behaviour branches on them.

// --- API payload types (mirror aether/api/analyst.py; these routes have no response_model in OpenAPI) ------------------

export type AnalystProviderMeta = { provider: string; adapter_version: string; model_id: string; provider_tier: string };

export type AnalystPreflight = {
  analysis_run_id: string;
  eligible: boolean;
  reason: string | null;
  packet_sha256: string | null;
  packet_summary: {
    evidence_counts: Record<string, number>;
    events_total: number;
    events_returned: number;
    events_truncated: boolean;
    blocking_limitations: string[];
  } | null;
  provider: AnalystProviderMeta | null;
  disclosure: { version: string; text: string } | null;
  cached_session: { analyst_session_id: string; status: SessionStatus } | null;
};

export type SessionStatus = "queued" | "running" | "completed" | "invalid_output" | "failed";
export const SESSION_STATUSES: readonly SessionStatus[] = ["queued", "running", "completed", "invalid_output", "failed"];
export const TERMINAL: readonly SessionStatus[] = ["completed", "invalid_output", "failed"];

export type PublicError = { code: string; message: string } | null;

export type AnalystSubmitted = { analyst_session_id: string; job_id: string | null; cached: boolean };

export type AnalystSessionSummary = {
  analyst_session_id: string;
  status: SessionStatus;
  error: PublicError;
  job_id: string | null;
  packet_sha256: string;
  created_at: string | null;
  started_at: string | null;
  finished_at: string | null;
};

export type AnalystAttempt = {
  attempt: number;
  finish_state: string | null;
  passed: boolean | null;
  failure_class: string | null;
  codes: string[];
  transport_retries: number;
};

export type AnalystSession = {
  analyst_session_id: string;
  analysis_run_id: string;
  job_id: string | null;
  status: SessionStatus;
  error: PublicError;
  generation: number;
  versions: Record<string, string>;
  provider: AnalystProviderMeta & { model_config: Record<string, unknown>; model_version: string | null };
  consent: { disclosure_version: string; provider_tier: string; acknowledged_at: string };
  packet_sha256: string;
  response_schema_sha256: string;
  answer_sha256: string | null;
  attempts: AnalystAttempt[];
  created_at: string | null;
  started_at: string | null;
  finished_at: string | null;
};

export type RenderedClaim = {
  ordinal: number;
  claim_type: string;
  kind: string;
  section: string;
  template: string;
  rendered_text: string;
  evidence_ids: string[];
  measurement_ids: string[];
  event_evidence_id: string | null;
};
export type RenderedEvent = { event_evidence_id: string; event_label: number; claims: RenderedClaim[] };
export type RenderedLimitation = { code: string; blocking: boolean; text: string };
export type RenderedUnanswered = { topic: string; reason_code: string; text: string };
export type RenderedAssessment = {
  renderer_version: string;
  precision_version: string;
  packet_sha256: string;
  banner: string;
  run_status: string;
  blocking_limitations: RenderedLimitation[];
  truncation_notice: string | null;
  summary: RenderedClaim[];
  findings: RenderedClaim[];
  events: RenderedEvent[];
  limitations: RenderedLimitation[];
  unanswered: RenderedUnanswered[];
  disclaimers: string[];
};

export type AssessmentEnvelope = {
  origin: "ai_interpretation";
  analyst_session_id: string;
  packet_sha256: string;
  versions: Record<string, string>;
  model: { provider: string; model_id: string; model_version: string | null };
  generated_at: string | null;
  assessment: { renderer_version: string; precision_version: string; sha256: string; canonical_json: string };
  claims: { claim_id: string; ordinal: number; kind: string; claim_type: string; rendered_text: string; evidence_ids: string[]; measurement_ids: string[] }[];
};

/** A completed assessment: the envelope plus the stored rendered assessment parsed from its exact bytes. */
export type Assessment = { envelope: AssessmentEnvelope; rendered: RenderedAssessment };

// --- strict runtime parsing ---------------------------------------------------------------------------------------------

export class UnexpectedPayload extends Error {
  constructor(what: string) {
    super(`unexpected API payload: ${what}`);
  }
}

const fail = (what: string): never => {
  throw new UnexpectedPayload(what);
};
const isObj = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
const isStr = (v: unknown): v is string => typeof v === "string";
const isStrOrNull = (v: unknown): v is string | null => v === null || typeof v === "string";
const isStrArr = (v: unknown): v is string[] => Array.isArray(v) && v.every(isStr);
const isInt = (v: unknown): v is number => typeof v === "number" && Number.isInteger(v);

function publicError(v: unknown, what: string): PublicError {
  if (v === null) return null;
  if (!isObj(v) || !isStr(v.code) || !isStr(v.message)) fail(`${what}.error`);
  return v as PublicError;
}

function status(v: unknown, what: string): SessionStatus {
  if (!SESSION_STATUSES.includes(v as SessionStatus)) fail(`${what}.status ${String(v)}`);
  return v as SessionStatus;
}

export function parsePreflight(json: unknown): AnalystPreflight {
  if (!isObj(json) || typeof json.eligible !== "boolean" || !isStr(json.analysis_run_id)) fail("preflight");
  const pf = json as AnalystPreflight;
  if (!isStrOrNull(pf.reason) || !isStrOrNull(pf.packet_sha256)) fail("preflight.reason/packet_sha256");
  if (pf.eligible && pf.reason !== null) fail("preflight: eligible with a reason");
  if (!pf.eligible && !isStr(pf.reason)) fail("preflight: ineligible without a reason");
  const s = pf.packet_summary;
  if (s !== null) {
    if (!isObj(s) || !isObj(s.evidence_counts) || !isInt(s.events_total) || !isInt(s.events_returned)) fail("packet_summary");
    if (typeof s.events_truncated !== "boolean" || !isStrArr(s.blocking_limitations)) fail("packet_summary flags");
  }
  if (pf.provider !== null) {
    const p = pf.provider;
    if (!isObj(p) || !isStr(p.provider) || !isStr(p.provider_tier) || !isStr(p.model_id) || !isStr(p.adapter_version)) fail("preflight.provider");
  }
  if (pf.disclosure !== null && (!isObj(pf.disclosure) || !isStr(pf.disclosure.version) || !isStr(pf.disclosure.text))) fail("disclosure");
  if (pf.eligible && (pf.disclosure === null || pf.provider === null)) fail("preflight: eligible without provider or disclosure");
  if (pf.cached_session !== null) {
    if (!isObj(pf.cached_session) || !isStr(pf.cached_session.analyst_session_id)) fail("cached_session");
    status(pf.cached_session.status, "cached_session");
  }
  return pf;
}

export function parseSubmitted(json: unknown): AnalystSubmitted {
  if (!isObj(json) || !isStr(json.analyst_session_id) || typeof json.cached !== "boolean" || !isStrOrNull(json.job_id)) fail("submit");
  return json as AnalystSubmitted;
}

export function parseSessionList(json: unknown): AnalystSessionSummary[] {
  if (!Array.isArray(json)) fail("session list");
  for (const [i, s] of (json as unknown[]).entries()) {
    if (!isObj(s) || !isStr(s.analyst_session_id)) fail(`session list ${i}`);
    status((s as Record<string, unknown>).status, `session list ${i}`);
    publicError((s as Record<string, unknown>).error, `session list ${i}`);
  }
  return json as AnalystSessionSummary[];
}

export function parseSession(json: unknown): AnalystSession {
  if (!isObj(json) || !isStr(json.analyst_session_id) || !isStr(json.packet_sha256)) fail("session");
  const s = json as AnalystSession;
  status(s.status, "session");
  publicError(s.error, "session");
  if (!isObj(s.provider) || !isStr(s.provider.provider) || !isStr(s.provider.provider_tier) || !isStr(s.provider.model_id)) fail("session.provider");
  if (!Array.isArray(s.attempts) || s.attempts.some((a) => !isObj(a) || !isInt(a.attempt) || !isStrArr(a.codes))) fail("session.attempts");
  if (s.status === "completed" && s.error !== null) fail("session: completed with an error");
  if (s.status === "failed" && s.error === null) fail("session: failed without a reason");
  return s;
}

function claim(v: unknown, what: string): RenderedClaim {
  if (!isObj(v) || !isInt(v.ordinal) || !isStr(v.claim_type) || !isStr(v.rendered_text)) fail(what);
  const c = v as RenderedClaim;
  if (!isStrArr(c.evidence_ids) || !isStrArr(c.measurement_ids) || !isStrOrNull(c.event_evidence_id)) fail(`${what} ids`);
  return c;
}

function limitation(v: unknown, what: string): RenderedLimitation {
  if (!isObj(v) || !isStr(v.code) || typeof v.blocking !== "boolean" || !isStr(v.text)) fail(what);
  return v as RenderedLimitation;
}

/** Parses the §12.1 envelope and the stored rendered assessment it carries (exact bytes, never re-rendered). */
export function parseAssessment(json: unknown): Assessment {
  if (!isObj(json) || json.origin !== "ai_interpretation") fail("assessment origin");
  const env = json as AssessmentEnvelope;
  if (!isStr(env.packet_sha256) || !isObj(env.assessment) || !isStr(env.assessment.canonical_json) || !isStr(env.assessment.sha256)) fail("assessment envelope");
  if (!isObj(env.model) || !isStr(env.model.provider) || !isStr(env.model.model_id)) fail("assessment.model");
  let r: unknown;
  try {
    r = JSON.parse(env.assessment.canonical_json);
  } catch {
    fail("canonical_json is not JSON");
  }
  if (!isObj(r)) fail("rendered assessment");
  const a = r as RenderedAssessment;
  if (!isStr(a.banner) || !isStr(a.run_status) || !isStrOrNull(a.truncation_notice) || !isStrArr(a.disclaimers)) fail("rendered fixed lines");
  if (a.packet_sha256 !== env.packet_sha256) fail("rendered assessment belongs to another packet");
  if (a.renderer_version !== env.assessment.renderer_version || a.precision_version !== env.assessment.precision_version) fail("renderer versions differ");
  for (const k of ["summary", "findings"] as const) {
    if (!Array.isArray(a[k])) fail(k);
    a[k].forEach((c, i) => claim(c, `${k}[${i}]`));
  }
  if (!Array.isArray(a.events)) fail("events");
  a.events.forEach((e, i) => {
    if (!isObj(e) || !isStr(e.event_evidence_id) || !isInt(e.event_label) || !Array.isArray(e.claims)) fail(`events[${i}]`);
    e.claims.forEach((c, j) => claim(c, `events[${i}].claims[${j}]`));
  });
  for (const k of ["blocking_limitations", "limitations"] as const) {
    if (!Array.isArray(a[k])) fail(k);
    a[k].forEach((l, i) => limitation(l, `${k}[${i}]`));
  }
  if (!Array.isArray(a.unanswered) || a.unanswered.some((u) => !isObj(u) || !isStr(u.topic) || !isStr(u.text))) fail("unanswered");
  return { envelope: env, rendered: a };
}

/** Recomputes the sha256 of the stored assessment bytes (an integrity check, not a measurement). */
export async function verifyAssessmentSha256(env: AssessmentEnvelope, subtle: SubtleCrypto = globalThis.crypto.subtle): Promise<boolean> {
  const digest = await subtle.digest("SHA-256", new TextEncoder().encode(env.assessment.canonical_json));
  const hex = [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
  return hex === env.assessment.sha256;
}

// --- requests -------------------------------------------------------------------------------------------------------------

/** The exact consent body (C8A §12.1 B1). The server records provider_tier and acknowledged_at; the client never does. */
export function consentBody(disclosureVersion: string) {
  return { consent: { disclosure_version: disclosureVersion, acknowledged: true as const } };
}

// --- copy (wording only; no measurement) ------------------------------------------------------------------------------

export const PANEL_TITLE = "AI interpretation";
export const PANEL_SUBTITLE = "AI interpretation of Aether's deterministic evidence — not a measurement.";
export const LOADING_TEXT = "Preparing the evidence-based analyst assessment…";
export const INVALID_OUTPUT_TEXT = "The analyst could not produce an evidence-backed answer."; // C8A §13
export const FAILED_TEXT = "The analyst is unavailable"; // C8A §13
export const EVENT_CLAIMS_TITLE = "AI interpretation";

/** Preflight reasons (C8A §2/§12 codes). Unknown codes are shown verbatim, never reinterpreted. */
export const PREFLIGHT_REASON_TEXT: Record<string, string> = {
  analyst_unavailable: "The AI analyst is not configured on this server.",
  analysis_not_completed: "The analysis has not finished processing yet.",
  analysis_not_eligible: "This analysis is not eligible for an AI interpretation.",
  analysis_type_not_supported: "AI interpretation is available for change analyses only.",
  packet_too_large: "The evidence packet for this analysis exceeds the analyst size limit.",
  packet_build_rejected: "The stored evidence could not be packaged for the analyst (server defect; nothing was sent).",
};

/** Session failure reasons (C8A §11). Unknown codes are shown verbatim. */
export const FAILURE_REASON_TEXT: Record<string, string> = {
  provider_unavailable: "The analyst provider could not be reached.",
  rate_limited: "The analyst provider is rate-limited.",
  provider_error: "The analyst provider returned an error.",
  deadline_exceeded: "The analyst did not finish within its time limit.",
  interrupted: "The analyst job was interrupted.",
  cancelled: "The analyst request was cancelled.",
  internal_error: "Internal error.",
};

export const SECTION_TITLES = {
  summary: "Summary",
  findings: "Findings",
  events: "Event findings",
  limitations: "Limitations",
  unanswered: "Not answered",
} as const;

// --- views -------------------------------------------------------------------------------------------------------------------

export type PreflightView =
  | { kind: "eligible" }
  | { kind: "unavailable"; text: string; retryable: true }
  | { kind: "ineligible"; code: string; text: string };

export function preflightView(pf: AnalystPreflight): PreflightView {
  if (pf.eligible) return { kind: "eligible" };
  const code = pf.reason ?? "unknown";
  const text = PREFLIGHT_REASON_TEXT[code] ?? code;
  return code === "analyst_unavailable" ? { kind: "unavailable", text, retryable: true } : { kind: "ineligible", code, text };
}

/** Evidence scope as returned (per kind, API order; no totals are computed). */
export function evidenceScope(pf: AnalystPreflight): { kind: string; count: number }[] {
  return Object.entries(pf.packet_summary?.evidence_counts ?? {}).map(([kind, count]) => ({ kind, count }));
}

/** The event-cap fields, verbatim; the truncation flag is the server's, never derived from the counts. */
export function eventScope(pf: AnalystPreflight) {
  const s = pf.packet_summary;
  if (!s) return null;
  return {
    total: s.events_total,
    returned: s.events_returned,
    truncated: s.events_truncated,
    text: s.events_truncated
      ? `Only ${s.events_returned} of ${s.events_total} change events are included in the evidence packet (the frozen event cap). The others are not sent to the analyst.`
      : `${s.events_returned} of ${s.events_total} change events are included in the evidence packet.`,
  };
}

export type SessionView =
  | { kind: "pending"; status: "queued" | "running"; label: string }
  | { kind: "completed" }
  | { kind: "invalid_output"; text: string; codes: string[] }
  | { kind: "cancelled"; text: string; canRetry: true }
  | { kind: "failed"; text: string; code: string; reason: string; canRetry: true };

export function isTerminal(s: SessionStatus): boolean {
  return TERMINAL.includes(s);
}

export function sessionView(s: Pick<AnalystSession, "status" | "error" | "attempts">): SessionView {
  switch (s.status) {
    case "queued":
      return { kind: "pending", status: "queued", label: `Queued. ${LOADING_TEXT}` };
    case "running":
      return { kind: "pending", status: "running", label: LOADING_TEXT };
    case "completed":
      return { kind: "completed" };
    case "invalid_output": {
      const codes: string[] = [];
      for (const a of s.attempts) for (const c of a.codes) if (!codes.includes(c)) codes.push(c);
      return { kind: "invalid_output", text: INVALID_OUTPUT_TEXT, codes };
    }
    case "failed": {
      const code = s.error?.code ?? "internal_error";
      if (code === "cancelled") return { kind: "cancelled", text: FAILURE_REASON_TEXT.cancelled, canRetry: true };
      return { kind: "failed", text: FAILED_TEXT, code, reason: FAILURE_REASON_TEXT[code] ?? code, canRetry: true };
    }
  }
}

/** The session to show after a reload: the newest of the run (API order is newest first). */
export function recoverSession(list: AnalystSessionSummary[]): AnalystSessionSummary | null {
  return list[0] ?? null;
}

/** AI claims for one deterministic event (matched by the event's evidence ID; server order kept). */
export function claimsForEvent(a: Assessment | null, eventEvidenceId: string): RenderedClaim[] {
  return a?.rendered.events.find((e) => e.event_evidence_id === eventEvidenceId)?.claims ?? [];
}

/** Provider metadata line. Provider-neutral: whatever the API returns is shown as metadata. */
export function providerLine(p: { provider: string; model_id: string; provider_tier?: string | null; model_version?: string | null }): string {
  const parts = [`provider ${p.provider}`, `model ${p.model_id}`];
  if (p.provider_tier) parts.push(`tier ${p.provider_tier}`);
  if (p.model_version) parts.push(`model version ${p.model_version}`);
  return parts.join(" · ");
}

// --- errors -----------------------------------------------------------------------------------------------------------------

export type ErrorView = { title: string; detail: string; retryable: boolean };

/** Maps an API error (C8A §12 codes) or a transport failure to safe UI text. Never shows stack traces or raw bodies. */
export function errorView(e: unknown): ErrorView {
  const err = e as { status?: unknown; code?: unknown; message?: unknown };
  if (e instanceof UnexpectedPayload) return { title: "Unexpected API response", detail: "The server response did not match the analyst API contract.", retryable: true };
  const status = typeof err?.status === "number" ? err.status : null;
  const code = typeof err?.code === "string" ? err.code : null;
  if (status === null || status === 0) {
    if (code === "timeout") return { title: "Request timed out", detail: "The API did not answer in time.", retryable: true };
    return { title: "Network error", detail: "The API could not be reached.", retryable: true };
  }
  const known = code ? (PREFLIGHT_REASON_TEXT[code] ?? ERROR_TEXT[code]) : undefined;
  const msg = typeof err.message === "string" && status < 500 ? err.message : "";
  if (status >= 500) {
    return { title: `Server error (${status}${code ? ` ${code}` : ""})`, detail: known ?? "The server could not complete the request.", retryable: status === 503 };
  }
  return { title: `Request rejected (${status}${code ? ` ${code}` : ""})`, detail: known ?? msg, retryable: false };
}

const ERROR_TEXT: Record<string, string> = {
  consent_required: "The disclosure must be acknowledged before sending.",
  request_invalid: "The request was rejected as invalid.",
  not_found: "Not found.",
  analyst_not_completed: "The analyst session has not completed.",
  internal_error: "Internal error.",
};

// --- polling (C8A §13: 2 s, stops on terminal state) ---------------------------------------------------------------

export const POLL_INTERVAL_MS = 2000;
export const POLL_MAX_CONSECUTIVE_ERRORS = 5;

type Timers = { setTimeout: (fn: () => void, ms: number) => unknown; clearTimeout: (h: unknown) => void };

/**
 * Polls one session until it reaches a terminal status. One timer at a time (no overlap: the next poll is
 * scheduled only after the previous fetch settled), stops on terminal state, after too many consecutive errors,
 * or on stop(). Callbacks never fire after stop().
 */
export function createSessionPoller(opts: {
  fetchSession: () => Promise<AnalystSession>;
  onUpdate: (s: AnalystSession) => void;
  onError: (e: unknown, givingUp: boolean) => void;
  intervalMs?: number;
  maxErrors?: number;
  timers?: Timers;
}) {
  const t: Timers = opts.timers ?? { setTimeout: (fn, ms) => globalThis.setTimeout(fn, ms), clearTimeout: (h) => globalThis.clearTimeout(h as number) };
  const interval = opts.intervalMs ?? POLL_INTERVAL_MS;
  const maxErrors = opts.maxErrors ?? POLL_MAX_CONSECUTIVE_ERRORS;
  let handle: unknown = null;
  let stopped = false;
  let inFlight = false;
  let errors = 0;

  const schedule = (ms: number) => {
    if (stopped || handle !== null || inFlight) return;
    handle = t.setTimeout(tick, ms);
  };
  async function tick() {
    handle = null;
    if (stopped) return;
    inFlight = true;
    try {
      const s = await opts.fetchSession();
      inFlight = false;
      if (stopped) return;
      errors = 0;
      opts.onUpdate(s);
      if (!isTerminal(s.status)) schedule(interval);
      else stopped = true;
    } catch (e) {
      inFlight = false;
      if (stopped) return;
      errors += 1;
      const givingUp = errors >= maxErrors;
      opts.onError(e, givingUp);
      if (givingUp) stopped = true;
      else schedule(interval);
    }
  }
  return {
    /** Starts polling (first fetch after `delayMs`, default immediately). Idempotent while running. */
    start(delayMs = 0) {
      if (stopped) return;
      schedule(delayMs);
    },
    stop() {
      stopped = true;
      if (handle !== null) t.clearTimeout(handle);
      handle = null;
    },
    get active() {
      return !stopped;
    },
  };
}

// --- submit gate (C8A §13: the send button is disabled until the disclosure is acknowledged) --------------------------

export type SubmitGate = { enabled: boolean; reason: string | null; label: string };

/**
 * Whether a new analyst request may be sent. Never while a request is in flight or a session is queued/running
 * (no duplicate sessions); a completed or invalid-output session is final for this run (regeneration is reserved,
 * C8A §11), so only a failed or cancelled session can be retried, as a new request.
 */
export function submitGate(st: {
  preflight: AnalystPreflight | null;
  acknowledged: boolean;
  submitting: boolean;
  session: Pick<AnalystSession, "status"> | null;
}): SubmitGate {
  const retry = st.session?.status === "failed";
  const label = retry ? "Retry: send a new analyst request" : "Send evidence packet to the AI analyst";
  if (!st.preflight) return { enabled: false, reason: "Checking availability…", label };
  if (!st.preflight.eligible || !st.preflight.disclosure) return { enabled: false, reason: "The AI analyst is not available for this analysis.", label };
  if (st.session && !isTerminal(st.session.status)) return { enabled: false, reason: "An analyst request is already in progress.", label };
  if (st.session && st.session.status !== "failed") return { enabled: false, reason: "This analysis already has a final AI interpretation result.", label };
  if (st.submitting) return { enabled: false, reason: "Sending…", label };
  if (!st.acknowledged) return { enabled: false, reason: "Acknowledge the disclosure to continue.", label };
  return { enabled: true, reason: null, label };
}
