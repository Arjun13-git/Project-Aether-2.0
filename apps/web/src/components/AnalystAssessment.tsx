"use client";

// The completed assessment (C8A §7.3, §7.4, §13): the stored server-rendered assessment, shown in server order.
// Every sentence is `rendered_text` or a fixed server line; nothing is reformatted, recomputed or rebuilt from claims.

import { useEffect, useState } from "react";
import EvidencePanel from "./EvidencePanel";
import { analystApi } from "@/lib/api";
import {
  type AnalystSession,
  type Assessment,
  providerLine,
  type RenderedClaim,
  SECTION_TITLES,
  verifyAssessmentSha256,
} from "@/lib/analyst";

export default function AnalystAssessmentView({ assessment, session }: { assessment: Assessment; session: AnalystSession }) {
  const { envelope: env, rendered: r } = assessment;
  const [integrity, setIntegrity] = useState<"checking" | "ok" | "mismatch">("checking");

  useEffect(() => {
    let alive = true;
    verifyAssessmentSha256(env).then((ok) => alive && setIntegrity(ok ? "ok" : "mismatch")).catch(() => alive && setIntegrity("mismatch"));
    return () => {
      alive = false;
    };
  }, [env]);

  if (integrity === "mismatch") {
    return (
      <p role="alert" className="rounded border border-red-300 bg-red-50 px-2 py-1 text-xs text-red-900">
        The stored assessment failed its integrity check in the browser; it is not shown.
      </p>
    );
  }

  return (
    <article aria-label="AI interpretation result" className="space-y-3 rounded border border-violet-300 bg-white p-2 text-sm">
      <p className="rounded bg-violet-100 px-2 py-1 text-xs font-semibold text-violet-950">{r.banner}</p>
      <p className="text-xs">{r.run_status}</p>

      {r.blocking_limitations.map((l) => (
        <div key={l.code} role="alert" className="rounded border-2 border-amber-600 bg-amber-100 px-2 py-1 text-xs text-amber-950">
          <p className="font-semibold">⚠ Blocking limitation — this interpretation is not an unrestricted assessment</p>
          <p>{l.text}</p>
          <p className="font-mono text-[11px]">{l.code}</p>
        </div>
      ))}

      {r.truncation_notice && (
        <p className="rounded border border-amber-400 bg-amber-50 px-2 py-1 text-xs text-amber-950">
          <span className="font-semibold">Partial event coverage: </span>
          {r.truncation_notice}
        </p>
      )}

      <ClaimSection title={SECTION_TITLES.summary} claims={r.summary} />
      <ClaimSection title={SECTION_TITLES.findings} claims={r.findings} />

      {r.events.length > 0 && (
        <section aria-label={SECTION_TITLES.events} className="space-y-1">
          <h3 className="font-semibold">{SECTION_TITLES.events}</h3>
          {r.events.map((e) => (
            <section key={e.event_evidence_id} aria-label={`Event ${e.event_label}`} className="rounded border border-neutral-200 p-1">
              <h4 className="text-xs font-semibold">Event #{e.event_label}</h4>
              <ClaimList claims={e.claims} />
            </section>
          ))}
        </section>
      )}

      {r.limitations.length > 0 && (
        <section aria-label={SECTION_TITLES.limitations}>
          <h3 className="font-semibold">{SECTION_TITLES.limitations}</h3>
          <ul className="ml-4 list-disc text-xs">
            {r.limitations.map((l) => (
              <li key={l.code} className={l.blocking ? "font-semibold text-amber-950" : ""}>
                {l.blocking && <span>Blocking: </span>}
                {l.text}
              </li>
            ))}
          </ul>
        </section>
      )}

      {r.unanswered.length > 0 && (
        <section aria-label={SECTION_TITLES.unanswered}>
          <h3 className="font-semibold">{SECTION_TITLES.unanswered}</h3>
          <ul className="ml-4 list-disc text-xs">
            {r.unanswered.map((u) => (
              <li key={`${u.topic}|${u.reason_code}`}>{u.text}</li>
            ))}
          </ul>
        </section>
      )}

      <ul className="space-y-0.5 text-[11px] text-neutral-700">
        {r.disclaimers.map((d) => (
          <li key={d}>{d}</li>
        ))}
      </ul>

      <details className="text-[11px] text-neutral-700">
        <summary className="cursor-pointer rounded focus-visible:outline-2">Provenance of this interpretation</summary>
        <dl className="mt-1 grid grid-cols-[auto_1fr] gap-x-2 gap-y-0.5 break-all">
          <dt className="font-semibold">Origin</dt>
          <dd>{env.origin}</dd>
          <dt className="font-semibold">Analyst</dt>
          <dd>{providerLine({ ...env.model, provider_tier: session.provider.provider_tier })}</dd>
          <dt className="font-semibold">Generated</dt>
          <dd>{env.generated_at ?? "—"}</dd>
          <dt className="font-semibold">Packet sha256</dt>
          <dd className="font-mono">{env.packet_sha256}</dd>
          <dt className="font-semibold">Assessment sha256</dt>
          <dd className="font-mono">
            {env.assessment.sha256} {integrity === "ok" ? "(verified in browser)" : "(checking…)"}
          </dd>
          <dt className="font-semibold">Renderer</dt>
          <dd>
            {env.assessment.renderer_version} · {env.assessment.precision_version}
          </dd>
          <dt className="font-semibold">Versions</dt>
          <dd>{Object.entries(env.versions).map(([k, v]) => `${k} ${v}`).join(" · ")}</dd>
          <dt className="font-semibold">Session</dt>
          <dd className="font-mono">{env.analyst_session_id}</dd>
        </dl>
        <p className="mt-1">
          <a className="text-blue-800 underline" href={analystApi.packetUrl(env.analyst_session_id)} target="_blank" rel="noreferrer">
            evidence packet JSON
          </a>
          {" · "}
          <a className="text-blue-800 underline" href={analystApi.auditUrl(env.analyst_session_id)} target="_blank" rel="noreferrer">
            validation audit JSON
          </a>
        </p>
      </details>
    </article>
  );
}

function ClaimSection({ title, claims }: { title: string; claims: RenderedClaim[] }) {
  if (claims.length === 0) return null;
  return (
    <section aria-label={title}>
      <h3 className="font-semibold">{title}</h3>
      <ClaimList claims={claims} />
    </section>
  );
}

export function ClaimList({ claims }: { claims: RenderedClaim[] }) {
  return (
    <ul className="space-y-1">
      {claims.map((c) => (
        <AnalystClaim key={`${c.ordinal}|${c.claim_type}`} claim={c} />
      ))}
    </ul>
  );
}

/** One server-rendered claim with its supporting evidence, openable in the existing EvidencePanel. */
function AnalystClaim({ claim }: { claim: RenderedClaim }) {
  const [openId, setOpenId] = useState<string | null>(null);
  return (
    <li className="text-xs">
      <p>{claim.rendered_text}</p>
      {claim.evidence_ids.length > 0 && (
        <p className="mt-0.5 flex flex-wrap items-center gap-1 text-[11px] text-neutral-700">
          <span>Evidence:</span>
          {claim.evidence_ids.map((id) => (
            <button key={id} type="button" aria-expanded={openId === id} onClick={() => setOpenId(openId === id ? null : id)}
              className="rounded border border-neutral-300 px-1 font-mono break-all hover:bg-neutral-100 focus-visible:outline-2"
              title={claim.measurement_ids.length > 0 ? `measurements: ${claim.measurement_ids.join(", ")}` : undefined}>
              {id}
            </button>
          ))}
        </p>
      )}
      {openId && <EvidencePanel key={openId} evidenceId={openId} title={`Evidence ${openId}`} />}
    </li>
  );
}
