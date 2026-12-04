import Link from "next/link";

export default function NotFound() {
  return <>
    <header className="masthead">
      <div className="wordmark"><span className="brand-mark" aria-hidden="true" />PieceSpot</div>
    </header>
    <main className="workbench">
      <section className="guide">
        <h1>Cette page est introuvable</h1>
        <p><Link className="text-button" href="/">Retour au puzzle</Link></p>
      </section>
    </main>
  </>;
}
