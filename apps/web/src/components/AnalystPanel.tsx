"use client";

// The "AI interpretation" panel (C8A §13). A separate, collapsible panel below the deterministic change panels.
// It shows only what the Stage 7 API returns: preflight, the frozen disclosure, session status, and the stored
// server-rendered assessment. It computes nothing and never talks to a model provider.

import { useCallback, useEffect, useRef, useState } from "react";
import { analystApi } from "@/lib/api";
import {
  type AnalystPreflight,
  type AnalystSession,
  type Assessment,
  createSessionPoller,
  errorView,
  type ErrorView,
  isTerminal,
  PANEL_SUBTITLE,
  PANEL_TITLE,
  recoverSession,
  submitGate,
} from "@/lib/analyst";
import AnalystPreflightView from "./AnalystPreflight";
import AnalystSessionStatus from "./AnalystSessionStatus";
import AnalystAssessmentView from "./AnalystAssessment";

type Props = { runId: string; onAssessment: (a: Assessment | null) => void };

export default function AnalystPanel({ runId, onAssessment }: Props) {
  const [open, setOpen] = useState(true);
  const [preflight, setPreflight] = useState<AnalystPreflight | null>(null);
  const [session, setSession] = useState<AnalystSession | null>(null);
  const [assessment, setAssessment] = useState<Assessment | null>(null);
  const [acknowledged, setAcknowledged] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<ErrorView | null>(null);
  const [loading, setLoading] = useState(true);
  const alive = useRef(true);

  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  const loadAssessment = useCallback(
    async (sid: string) => {
      const a = await analystApi.assessment(sid);
      if (!alive.current) return;
      setAssessment(a);
      onAssessment(a);
    },
    [onAssessment],
  );

  const showSession = useCallback(
    async (s: AnalystSession) => {
      setSession(s);
      if (s.status === "completed") await loadAssessment(s.analyst_session_id);
    },
    [loadAssessment],
  );

  // Initial load and refresh-safe recovery: preflight + the run's newest session (any status) and, when completed,
  // its stored assessment. `reload` re-runs it (retry buttons).
  const [reload, setReload] = useState(0);
  useEffect(() => {
    let active = true;
    fetchInitial(runId)
      .then((r) => {
        if (!active) return;
        setPreflight(r.preflight);
        setSession(r.session);
        setAssessment(r.assessment);
        onAssessment(r.assessment);
      })
      .catch((e) => active && setError(errorView(e)))
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
  }, [runId, reload, onAssessment]);

  const load = () => {
    setLoading(true);
    setError(null);
    setReload((n) => n + 1);
  };

  // Poll while the session is queued/running (2 s; one timer; stops on terminal state and on unmount).
  const sid = session?.analyst_session_id ?? null;
  const pending = session !== null && !isTerminal(session.status);
  useEffect(() => {
    if (!sid || !pending) return;
    const poller = createSessionPoller({
      fetchSession: () => analystApi.session(sid),
      onUpdate: (s) => {
        setSession(s);
        if (s.status === "completed") loadAssessment(s.analyst_session_id).catch((e) => alive.current && setError(errorView(e)));
      },
      onError: (e, givingUp) => {
        if (givingUp) setError(errorView(e));
      },
    });
    poller.start(2000);
    return () => poller.stop();
  }, [sid, pending, loadAssessment]);

  const gate = submitGate({ preflight, acknowledged, submitting, session });

  const send = async () => {
    if (!gate.enabled || !preflight?.disclosure) return;
    setSubmitting(true);
    setError(null);
    try {
      const sub = await analystApi.submit(runId, preflight.disclosure.version);
      const s = await analystApi.session(sub.analyst_session_id);
      if (!alive.current) return;
      setAssessment(null);
      onAssessment(null);
      setAcknowledged(false); // consent is per request
      await showSession(s);
    } catch (e) {
      if (alive.current) setError(errorView(e));
    } finally {
      if (alive.current) setSubmitting(false);
    }
  };

  const showConsent = preflight !== null && (session === null || session.status === "failed");

  return (
    <section aria-labelledby={`analyst-title-${runId}`} className="rounded border-2 border-dashed border-violet-300 bg-violet-50/40 p-2">
      <h2 id={`analyst-title-${runId}`} className="font-semibold">
        <button type="button" aria-expanded={open} aria-controls={`analyst-body-${runId}`} onClick={() => setOpen(!open)}
          className="flex w-full items-center justify-between rounded text-left focus-visible:outline-2 focus-visible:outline-violet-700">
          <span>{PANEL_TITLE}</span>
          <span aria-hidden="true">{open ? "▾" : "▸"}</span>
        </button>
      </h2>
      <p className="text-xs text-neutral-700">{PANEL_SUBTITLE}</p>
      <p className="text-[11px] text-neutral-600">Aether measurements → evidence → AI interpretation</p>
      {open && (
        <div id={`analyst-body-${runId}`} className="mt-2 space-y-2 text-sm">
          {loading && <p role="status" className="text-xs text-neutral-600">Checking analyst availability…</p>}
          {error && (
            <div role="alert" className="rounded border border-red-300 bg-red-50 px-2 py-1 text-xs text-red-900">
              <p className="font-semibold">{error.title}</p>
              {error.detail && <p>{error.detail}</p>}
              {error.retryable && (
                <button type="button" className="mt-1 rounded border border-red-400 px-2 py-0.5 focus-visible:outline-2" onClick={load}>
                  Try again
                </button>
              )}
            </div>
          )}
          {session && <AnalystSessionStatus session={session} />}
          {showConsent && preflight && (
            <AnalystPreflightView runId={runId} preflight={preflight} acknowledged={acknowledged} onAcknowledged={setAcknowledged}
              gate={gate} onSend={() => void send()} onRetryAvailability={load} />
          )}
          {assessment && session?.status === "completed" && <AnalystAssessmentView assessment={assessment} session={session} />}
        </div>
      )}
    </section>
  );
}

async function fetchInitial(runId: string): Promise<{ preflight: AnalystPreflight; session: AnalystSession | null; assessment: Assessment | null }> {
  const [preflight, list] = await Promise.all([analystApi.preflight(runId), analystApi.sessions(runId)]);
  const recovered = recoverSession(list);
  const session = recovered ? await analystApi.session(recovered.analyst_session_id) : null;
  const assessment = session?.status === "completed" ? await analystApi.assessment(session.analyst_session_id) : null;
  return { preflight, session, assessment };
}
