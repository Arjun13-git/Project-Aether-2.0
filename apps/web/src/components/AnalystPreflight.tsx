"use client";

// Preflight and consent (C8A §12.1, §13): availability, evidence scope, event cap, provider metadata and the frozen
// disclosure text exactly as returned by the API, with an explicit acknowledgement before anything is sent.

import { type AnalystPreflight, evidenceScope, eventScope, preflightView, providerLine, type SubmitGate } from "@/lib/analyst";

type Props = {
  runId: string;
  preflight: AnalystPreflight;
  acknowledged: boolean;
  onAcknowledged: (v: boolean) => void;
  gate: SubmitGate;
  onSend: () => void;
  onRetryAvailability: () => void;
};

export default function AnalystPreflightView(p: Props) {
  const view = preflightView(p.preflight);
  const scope = evidenceScope(p.preflight);
  const events = eventScope(p.preflight);
  const blocking = p.preflight.packet_summary?.blocking_limitations ?? [];
  const ackId = `analyst-ack-${p.runId}`;
  const gateId = `analyst-gate-${p.runId}`;

  if (view.kind === "unavailable") {
    return (
      <div role="status" className="space-y-1 rounded border border-neutral-300 bg-white p-2 text-xs">
        <p className="font-semibold">AI analyst unavailable</p>
        <p>{view.text}</p>
        <button type="button" className="rounded border px-2 py-0.5 focus-visible:outline-2" onClick={p.onRetryAvailability}>
          Check again
        </button>
      </div>
    );
  }
  if (view.kind === "ineligible") {
    return (
      <div role="status" className="rounded border border-neutral-300 bg-white p-2 text-xs">
        <p className="font-semibold">Not eligible for an AI interpretation</p>
        <p>{view.text}</p>
        <p className="font-mono text-[11px] text-neutral-600">{view.code}</p>
      </div>
    );
  }

  return (
    <div className="space-y-2 rounded border border-neutral-300 bg-white p-2 text-xs" aria-label="AI analyst request">
      <section aria-label="Evidence scope">
        <h3 className="font-semibold">What would be sent</h3>
        <p>This run&apos;s evidence packet (deterministic measurements, facts and limitations; no geometry, names or imagery):</p>
        <ul className="ml-4 list-disc">
          {scope.map((s) => (
            <li key={s.kind}>
              <span className="font-mono">{s.kind}</span>: {s.count}
            </li>
          ))}
        </ul>
        {events && (
          <p className={events.truncated ? "mt-1 rounded border border-amber-400 bg-amber-50 px-2 py-1 text-amber-950" : "mt-1"}>
            {events.truncated && <span className="font-semibold">Event cap applied: </span>}
            {events.text}
          </p>
        )}
        {blocking.length > 0 && (
          <p className="mt-1 rounded border border-amber-500 bg-amber-100 px-2 py-1 text-amber-950">
            <span className="font-semibold">⚠ Blocking limitation{blocking.length > 1 ? "s" : ""}: </span>
            {blocking.map((c) => <span key={c} className="mr-1 font-mono">{c}</span>)}
          </p>
        )}
        <p className="mt-1 font-mono text-[10px] break-all text-neutral-600">packet sha256 {p.preflight.packet_sha256}</p>
      </section>

      {p.preflight.provider && (
        <p className="text-neutral-700">
          <span className="font-semibold">Analyst provider: </span>
          {providerLine(p.preflight.provider)}
        </p>
      )}

      {p.preflight.disclosure && (
        <section aria-label="Data-use disclosure">
          <h3 className="font-semibold">Disclosure ({p.preflight.disclosure.version})</h3>
          <blockquote className="mt-1 whitespace-pre-line border-l-4 border-neutral-400 bg-neutral-50 px-2 py-1 text-neutral-900">
            {p.preflight.disclosure.text}
          </blockquote>
        </section>
      )}

      <div className="flex items-start gap-2">
        <input id={ackId} type="checkbox" className="mt-0.5 focus-visible:outline-2" checked={p.acknowledged}
          onChange={(e) => p.onAcknowledged(e.target.checked)} aria-describedby={gateId} />
        <label htmlFor={ackId}>I have read the disclosure above and want to send this run&apos;s evidence packet to the configured AI analyst.</label>
      </div>
      <button type="button" onClick={p.onSend} disabled={!p.gate.enabled} aria-describedby={gateId}
        className="w-full rounded bg-violet-800 px-2 py-1 text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-violet-900 disabled:bg-neutral-400">
        {p.gate.label}
      </button>
      <p id={gateId} className="text-[11px] text-neutral-700" aria-live="polite">
        {p.gate.reason ?? "Ready to send."}
      </p>
    </div>
  );
}
