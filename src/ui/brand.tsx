import { useLocale } from "./locale-provider";

export function Brand() {
  return <span className="piece-brand">
    <svg viewBox="0 0 40 40" aria-hidden="true">
      <path fill="currentColor" d="M5 10Q5 7 8 7H15C17 7 15 5 16 3A5 5 0 0 1 25 3C26 5 24 7 26 7H32Q35 7 35 10V17C35 19 33 17 31 18A5 5 0 0 0 31 27C33 28 35 26 35 28V34Q35 37 32 37H25C23 37 25 35 24 33A5 5 0 0 0 15 33C14 35 16 37 14 37H8Q5 37 5 34V27C5 25 3 27 1 26A5 5 0 0 1 1 17C3 16 5 18 5 16Z" />
    </svg>
    PieceSpot
  </span>;
}

export function LicenseLinks() {
  const { messages: { workbench } } = useLocale();
  return <div className="license-links">
    <a href="/legal/LICENSE.txt">{workbench.license}</a>
    <a href="/legal/THIRD_PARTY_NOTICES.txt">{workbench.thirdPartyNotices}</a>
  </div>;
}
