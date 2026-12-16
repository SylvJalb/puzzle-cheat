import type { Ref } from "react";
import { Brand, LicenseLinks } from "./brand";
import { LanguageSelect, useLocale } from "./locale-provider";
import { PuzzleDemo } from "./puzzle-demo";

type LandingProps = {
  heading: Ref<HTMLHeadingElement>;
  loaded: boolean;
  canSave: boolean;
  saving: boolean;
  resume: boolean;
  error?: string;
  onStart: () => void;
};

export function Landing({ heading, loaded, canSave, saving, resume, error, onStart }: LandingProps) {
  const { messages: { landing, workbench } } = useLocale();
  return <div className="landing" aria-busy={!loaded}>
    <header>
      <Brand />
      <div className="landing-language">
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <circle cx="12" cy="12" r="9.5" />
          <ellipse cx="12" cy="12" rx="4" ry="9.5" />
          <path d="M2.5 12h19" />
        </svg>
        <LanguageSelect />
        <svg viewBox="0 0 16 16" aria-hidden="true"><path d="m3 6 5 5 5-5" /></svg>
      </div>
    </header>
    {!loaded && <p className="opening" role="status">{workbench.openingPuzzle}</p>}
    <main>
      <section className="intro">
        <h1 ref={heading} tabIndex={-1}>{landing.title} <em>{landing.emphasis}
          <svg viewBox="0 0 320 22" preserveAspectRatio="none" aria-hidden="true">
            <path fill="currentColor" d="M3 16C61 1 198-8 314 12Q325 16 314 17C210 7 83 11 8 21Q-3 21 3 16Z" />
          </svg>
        </em></h1>
        <p className="concept">{landing.concept}</p>
        <div className="start-row">
          <button type="button" className="start" onClick={onStart} disabled={!loaded || !canSave || saving}
            title={resume ? undefined : workbench.referenceInstructions}>
            {resume ? landing.resume : saving ? workbench.readingReference : landing.start}
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 12h17m-7-7 7 7-7 7" /></svg>
          </button>
          <span className="free">{landing.free}</span>
        </div>
        {error && <p role="alert" className="notice">{error}</p>}
        <p className="promise">
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <rect x="4" y="10" width="16" height="12" rx="3" />
            <path d="M7 10V7a5 5 0 0 1 10 0v3M12 15v2" />
          </svg>
          <span>{landing.local}<br />{landing.privacy}</span>
        </p>
      </section>
      {loaded && <PuzzleDemo />}
    </main>
    <footer><LicenseLinks /></footer>
  </div>;
}
