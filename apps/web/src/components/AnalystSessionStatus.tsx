"use client";

// Session lifecycle (C8A §12.1 B5, §13): queued/running with a live status line; invalid_output with the failed check
// codes; failed with its reason (cancellation is failed + cancelled). No partial rendering of rejected outputs.

import { type AnalystSession, sessionView } from "@/lib/analyst";

export default function AnalystSessionStatus({ session }: { session: AnalystSession }) {
  const v = sessionView(session);
  switch (v.kind) {
    case "pending":
      return (
        <p role="status" aria-live="polite" className="flex items-center gap-2 rounded bg-neutral-100 px-2 py-1 text-xs">
          <span aria-hidden="true" className="inline-block h-2 w-2 animate-pulse rounded-full bg-violet-700" />
          <span>
            <span className="font-semibold">{v.status === "queued" ? "Queued" : "Running"}</span> · {v.label}
          </span>
        </p>
      );
    case "completed":
      return (
        <p role="status" aria-live="polite" className="sr-only">
          AI interpretation completed.
        </p>
      );
    case "invalid_output":
      return (
        <div role="alert" className="rounded border border-amber-400 bg-amber-50 px-2 py-1 text-xs text-amber-950">
          <p className="font-semibold">{v.text}</p>
          {v.codes.length > 0 && (
            <p>
              Failed checks: {v.codes.map((c) => <span key={c} className="mr-1 font-mono">{c}</span>)}
            </p>
          )}
          <p className="text-neutral-700">No AI interpretation is shown; the deterministic evidence above is unaffected.</p>
        </div>
      );
    case "cancelled":
      return (
        <div role="alert" className="rounded border border-neutral-400 bg-neutral-50 px-2 py-1 text-xs">
          <p className="font-semibold">Cancelled</p>
          <p>{v.text} You can send a new request below.</p>
        </div>
      );
    case "failed":
      return (
        <div role="alert" className="rounded border border-red-300 bg-red-50 px-2 py-1 text-xs text-red-900">
          <p className="font-semibold">{v.text}</p>
          <p>
            {v.reason} <span className="font-mono">({v.code})</span>
          </p>
          <p>You can send a new request below.</p>
        </div>
      );
  }
}
