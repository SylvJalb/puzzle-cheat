"use client";

import { useEffect, useMemo, useRef, useState, type ChangeEvent } from "react";
import { SearchClient, SearchError } from "../flexglue/client";
import type { Failure, Progress } from "../flexglue/protocol";
import { cutoutCanvas, encodePhoto, PhotoError, readPhoto } from "../photos";
import { segmentPiece } from "../segmentation";
import { createPuzzleStore, PuzzleChanged, type Puzzle } from "../storage";
import type { Photo, Placement, Pose, Proposal, Reference } from "../types";
import { BlobImage, ReferenceImage } from "./images";
import { PoseFields } from "./pose-fields";

type Prepared = { raw: Photo; cutout: Photo & { id: string } };
type Attempt =
  | { stage: "idle" | "reading" }
  | { stage: "cutting"; raw: Photo }
  | { stage: "bad"; raw?: Photo; message: string }
  | ({ stage: "ready" } & Prepared);
type Draft = {
  proposals?: Proposal[];
  index?: number;
  view?: "proposal" | "manual";
  manual?: Pose;
  animate?: boolean;
  feedback?: { message: string; error: boolean };
};

const store = createPuzzleStore();
const emptyDraft: Draft = {};
const accept = "image/jpeg,image/png,image/webp,image/avif,image/heic,image/heif";
const readError = "Impossible d’ouvrir votre puzzle. Rechargez la page ou essayez un autre navigateur.";
const searchMessages: Record<Failure, string> = {
  assets: "La recherche est momentanément indisponible. Réessayez un peu plus tard.",
  runtime: "La recherche n’a pas abouti. Réessayez ou ouvrez PieceSpot dans un autre navigateur.",
  timeout: "La recherche prend trop de temps. Réessayez dans quelques instants.",
  cancelled: "Recherche arrêtée.",
};

function storageMessage(error: unknown) {
  if (error instanceof PuzzleChanged) return "Le puzzle a changé dans un autre onglet. Rechargez la page.";
  if (error instanceof DOMException && error.name === "QuotaExceededError") return "Il manque de place sur cet appareil pour enregistrer le puzzle.";
  return "Impossible d’enregistrer le puzzle sur cet appareil. Réessayez.";
}

function searchStatus(progress: Progress | undefined) {
  if (progress?.stage === "download") return "Chargement de la recherche…";
  if (progress?.stage === "match") return "Recherche de l’emplacement…";
  if (progress?.stage === "detail") return "Recherche dans les détails du puzzle…";
  return "Préparation de la recherche…";
}

function nextPaint() {
  return new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
}

export function Workbench() {
  const [puzzle, setPuzzle] = useState<Puzzle | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [canSave, setCanSave] = useState(true);
  const [saving, setSaving] = useState(false);
  const [notice, setNotice] = useState("");
  const [savedNotice, setSavedNotice] = useState("");
  const [attempt, setAttempt] = useState<Attempt>({ stage: "idle" });
  const [selectedId, setSelectedId] = useState<string>();
  const [drafts, setDrafts] = useState<Record<string, Draft>>({});
  const [lookup, setLookup] = useState<{ progress?: Progress }>();
  const [hasSearched, setHasSearched] = useState(false);
  const engine = useRef<SearchClient | null>(null);
  const operation = useRef(0);
  const referenceInput = useRef<HTMLInputElement>(null);
  const pieceInput = useRef<HTMLInputElement>(null);
  const cameraInput = useRef<HTMLInputElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const previewRef = useRef<HTMLImageElement>(null);
  const board = useRef<HTMLDivElement>(null);
  const placements = puzzle?.placements;
  const history = useMemo(() => [...placements ?? []]
    .sort((a, b) => (a.createdAt ?? 0) - (b.createdAt ?? 0) || a.id.localeCompare(b.id))
    .map((piece, index) => ({ piece, number: index + 1 })), [placements]);
  const selected = history.find(({ piece }) => piece.id === selectedId);
  const piece = selected?.piece ?? (attempt.stage === "ready" ? attempt.cutout : undefined);
  const raw = !selected && "raw" in attempt ? attempt.raw : undefined;
  const draft = (piece && drafts[piece.id]) || emptyDraft;
  const proposals = draft.proposals ?? selected?.piece.proposals;
  const index = draft.index ?? 0;
  const proposal = draft.view === "proposal" ? proposals?.[index] : undefined;
  const browsing = !!proposals?.length && draft.index !== undefined && !!draft.view;
  const pose = proposal?.pose ?? (draft.view === "manual" ? draft.manual : selected?.piece.pose);
  const busy = !!lookup || attempt.stage === "reading" || attempt.stage === "cutting";
  const locked = busy || saving;

  useEffect(() => {
    let active = true;
    store.restore().then((restored) => {
      if (active) setPuzzle(restored);
    }).catch((error: unknown) => {
      if (active) {
        console.error("[PieceSpot] Ouverture du puzzle", error);
        setCanSave(false);
        setNotice(readError);
      }
    }).finally(() => {
      if (active) setLoaded(true);
    });
    return () => {
      active = false;
      // This ref holds a generation counter that deliberately changes during the effect.
      // eslint-disable-next-line react-hooks/exhaustive-deps
      operation.current++;
      engine.current?.release();
    };
  }, []);

  async function importReference(file: File) {
    setNotice("");
    setSavedNotice("");
    setSaving(true);
    try {
      const photo = await readPhoto(file, "reference");
      const reference: Reference = { id: crypto.randomUUID(), ...await encodePhoto(photo) };
      await store.replace(reference, puzzle?.reference.id ?? null);
      operation.current++;
      engine.current?.release();
      setPuzzle({ reference, placements: [] });
      setAttempt({ stage: "idle" });
      setSelectedId(undefined);
      setDrafts({});
    } catch (error) {
      console.error("[PieceSpot] Import de l’image de référence", error);
      setNotice(error instanceof PhotoError ? error.message : storageMessage(error));
    } finally {
      setSaving(false);
    }
  }

  async function importPiece(file: File) {
    const id = ++operation.current;
    setNotice("");
    setSavedNotice("");
    setSelectedId(undefined);
    if (attempt.stage === "ready") clearDraft(attempt.cutout.id);
    setAttempt({ stage: "reading" });
    let raw: Photo | undefined;
    try {
      const canvas = await readPhoto(file, "piece");
      raw = await encodePhoto(canvas);
      if (operation.current !== id) return;
      setAttempt({ stage: "cutting", raw });
      await nextPaint();
      if (operation.current !== id) return;
      const ctx = canvas.getContext("2d")!;
      const segmented = segmentPiece(ctx.getImageData(0, 0, canvas.width, canvas.height));
      if (!segmented) throw new PhotoError("La pièce se distingue mal du fond. Reprenez la photo sur un fond uni qui contraste avec ses bords.");
      const cutout = { ...await encodePhoto(cutoutCanvas(segmented.cutout), "image/png"), id: crypto.randomUUID() };
      if (operation.current === id) setAttempt({ stage: "ready", raw, cutout });
    } catch (error) {
      if (operation.current !== id) return;
      console.error("[PieceSpot] Préparation de la photo", error);
      setAttempt({
        stage: "bad", raw,
        message: error instanceof PhotoError ? error.message : "Impossible de préparer cette photo.",
      });
    }
  }

  function updateDraft(id: string, update: (previous: Draft) => Draft) {
    setDrafts((previous) => ({ ...previous, [id]: update(previous[id] ?? emptyDraft) }));
  }

  function clearDraft(id: string) {
    setDrafts((previous) => {
      const next = { ...previous };
      delete next[id];
      return next;
    });
  }

  function revealBoard() {
    const rectangle = board.current?.getBoundingClientRect();
    if (rectangle && (rectangle.bottom < 96 || rectangle.top > window.innerHeight - 96)) {
      board.current?.scrollIntoView({
        block: "nearest", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
      });
    }
  }

  function selectPiece(id: string) {
    if (locked || id === selectedId) return;
    setNotice("");
    setSavedNotice("");
    setSelectedId(id);
    if (drafts[id]) updateDraft(id, (previous) => ({
      ...previous, view: previous.manual ? "manual" : undefined, animate: false,
    }));
    revealBoard();
  }

  async function search() {
    if (!puzzle || !piece || locked) return;
    const id = ++operation.current;
    setNotice("");
    setSavedNotice("");
    setLookup({});
    updateDraft(piece.id, (previous) => ({ ...previous, feedback: undefined }));
    try {
      const result = await (engine.current ??= new SearchClient()).run(puzzle.reference, piece, (progress) => {
        if (operation.current === id) setLookup({ progress });
      });
      if (operation.current !== id) return;
      setHasSearched(true);
      const found = result.candidates.length > 0;
      updateDraft(piece.id, (previous) => ({
        ...previous, proposals: result.candidates, index: 0, view: found ? "proposal" : previous.view, animate: found,
      }));
      if (found) revealBoard();
    } catch (error) {
      if (operation.current !== id) return;
      const reason = error instanceof SearchError ? error.reason : "runtime";
      if (reason !== "cancelled") console.error(`[PieceSpot] Recherche (${reason})`, error);
      updateDraft(piece.id, (previous) => ({
        ...previous, feedback: { message: searchMessages[reason], error: reason !== "cancelled" },
      }));
    } finally {
      if (operation.current === id) setLookup(undefined);
    }
  }

  function stop() {
    if (!lookup || !piece) return;
    operation.current++;
    engine.current?.release();
    setLookup(undefined);
    updateDraft(piece.id, (previous) => ({
      ...previous, feedback: { message: searchMessages.cancelled, error: false },
    }));
  }

  function showProposal(next: number) {
    if (!piece || !proposals?.[next] || locked) return;
    updateDraft(piece.id, (previous) => ({ ...previous, view: "proposal", index: next, animate: true }));
  }

  function showPose(view?: "manual") {
    if (!piece || locked) return;
    updateDraft(piece.id, (previous) => ({ ...previous, view, animate: false }));
  }

  function movePiece(next: Pose) {
    if (!puzzle || !piece || locked) return;
    const { width, height } = puzzle.reference;
    const longest = Math.max(piece.width, piece.height);
    const manual = {
      x: Math.max(0, Math.min(width, next.x)),
      y: Math.max(0, Math.min(height, next.y)),
      scale: Math.max(1, Math.min(Math.max(width, height), longest * next.scale)) / longest,
      angle: Math.atan2(Math.sin(next.angle), Math.cos(next.angle)),
    };
    updateDraft(piece.id, (previous) => ({ ...previous, manual, view: "manual", animate: false }));
  }

  function startManual() {
    if (!puzzle || !piece) return;
    const { width, height } = puzzle.reference;
    movePiece({
      x: width / 2, y: height / 2, angle: 0, scale: 0.1 * Math.min(width, height) / Math.max(piece.width, piece.height),
    });
    revealBoard();
  }

  async function confirm() {
    if (!puzzle || !piece || !pose || locked) return;
    setNotice("");
    setSavedNotice("");
    setSaving(true);
    try {
      if (selected) {
        await store.revise(puzzle.reference.id, piece.id, { pose, proposals: draft.proposals });
        const revised: Placement = { ...selected.piece, pose, proposals };
        setPuzzle({ ...puzzle, placements: puzzle.placements.map((entry) => entry.id === piece.id ? revised : entry) });
        setSelectedId(undefined);
      } else {
        const confirmed: Placement = { ...piece, pose, proposals: proposals ?? [], createdAt: Date.now() };
        await store.confirm(puzzle.reference.id, confirmed);
        setPuzzle({ ...puzzle, placements: [...puzzle.placements, confirmed] });
        setAttempt({ stage: "idle" });
      }
      clearDraft(piece.id);
      setSavedNotice("Pose enregistrée.");
    } catch (error) {
      console.error("[PieceSpot] Enregistrement de la pièce", error);
      setNotice(storageMessage(error));
    } finally {
      setSaving(false);
    }
  }

  function choose(event: ChangeEvent<HTMLInputElement>, action: (file: File) => Promise<void>) {
    const file = event.currentTarget.files?.[0];
    event.currentTarget.value = "";
    if (file) void action(file);
  }

  const count = history.length;

  return <>
    <header className="masthead">
      <div className="wordmark"><span className="brand-mark" aria-hidden="true" />PieceSpot</div>
      {puzzle && <button className="text-button" disabled={saving || busy} onClick={() => dialog.current?.showModal()}>
        Nouveau puzzle
      </button>}
    </header>

    <main className="workbench">
      <section className="reference">
        <div className="reference-heading">
          <h1>Image de référence</h1>
          {puzzle && <span role="status" className="piece-count">{count} {count > 1 ? "pièces confirmées" : "pièce confirmée"}</span>}
        </div>
        <div className="board" ref={board} data-filled={!!puzzle}>
          {puzzle ? <ReferenceImage key={puzzle.reference.id} reference={puzzle.reference} placements={history}
            active={piece && pose ? {
              id: piece.id, cutout: piece, pose, proposed: !!proposal, animate: !!draft.animate,
            } : undefined} previewRef={previewRef} disabled={locked} onSelect={selectPiece} onPose={movePiece} />
            : <div className="board-empty">
              <span className="image-mark" aria-hidden="true"><i /></span>
              <p>{loaded ? "Votre image apparaîtra ici" : "Ouverture du puzzle…"}</p>
            </div>}
        </div>

        {piece && pose && <section className="pose-controls" aria-label="Placement de la pièce">
          {browsing && proposals && <div className="proposal-controls">
            <p role="status">{proposal ? `Emplacement ${index + 1} sur ${proposals.length}` : "Ajustement manuel"}
              {proposal?.uncertain && <span className="uncertainty">Très incertain</span>}
            </p>
            <div className="button-pair">
              <button className="secondary" disabled={index === 0 || locked}
                onClick={() => showProposal(index - 1)}>Précédent</button>
              <button className="secondary" disabled={index + 1 >= proposals.length || locked}
                onClick={() => showProposal(index + 1)}>Suivant</button>
            </div>
          </div>}
          <div className="pose-adjustments">
            <PoseFields key={piece.id} pose={pose} onPose={movePiece} disabled={locked} />
            <button className="primary" disabled={locked} onClick={() => void confirm()}>
              {saving ? "Enregistrement…" : selected ? "Enregistrer la pose" : "Confirmer la pose"}
            </button>
          </div>
          <div className="pose-returns">
            {!proposal && !!proposals?.length && <button className="text-button" disabled={locked}
              onClick={() => showProposal(index)}>Voir les propositions</button>}
            {draft.manual && draft.view !== "manual" && <button className="text-button" disabled={locked}
              onClick={() => showPose("manual")}>Reprendre mon ajustement</button>}
            {selected && draft.view && <button className="text-button" disabled={locked}
              onClick={() => showPose()}>Revenir à la pose enregistrée</button>}
          </div>
        </section>}
      </section>

      <aside className="guide" aria-label="Actions du puzzle">
        {!puzzle ? <>
          <h2>Préparer le puzzle</h2>
          <p>Choisissez une image nette, recadrée aux bords du puzzle.</p>
          <button className="primary" disabled={!loaded || !canSave || saving} onClick={() => referenceInput.current?.click()}>
            {saving ? "Lecture de l’image…" : "Importer l’image"}
          </button>
        </> : <>
          <h2>{selected ? `Pièce ${selected.number}` : pose ? "Vérifier la pose" : "Photographier une pièce"}</h2>
          {!selected && attempt.stage === "idle" && <p>Une seule pièce, vue du dessus, sur un fond uni contrastant. Laissez de la marge autour.</p>}

          {(raw || piece) && <div className="samples">
            {raw && <figure>
              <div className="sample"><BlobImage photo={raw} alt="Photo de la pièce" /></div>
              <figcaption>Photo</figcaption>
            </figure>}
            {piece && <figure key={piece.id} className="sample-reveal">
              <div className="sample cutout"><BlobImage photo={piece} alt="Pièce détourée" imageRef={previewRef} /></div>
              <figcaption>Détourage</figcaption>
            </figure>}
          </div>}
          {pose && <p className="pose-tip" id="pose-tip">Glissez la pièce pour la déplacer. Les poignées servent à la tourner et à changer sa taille.</p>}

          {attempt.stage === "reading" && <p role="status">Lecture de la photo…</p>}
          {attempt.stage === "cutting" && <p role="status">Détourage de la pièce…</p>}
          {!selected && attempt.stage === "bad" && <p role="alert" className="notice">{attempt.message}</p>}

          {piece && !lookup && <>
            {!hasSearched && !draft.feedback && !proposals && <p className="connection-note">Pour la première recherche, prévoyez jusqu’à 85 Mo de données.</p>}
            {draft.feedback && <p className="notice" role={draft.feedback.error ? "alert" : "status"}>{draft.feedback.message}</p>}
            {draft.proposals?.length === 0 && <p role="status" className="notice">Aucun emplacement trouvé</p>}
            {!proposals?.length && <button className={pose ? "secondary" : "primary"} disabled={locked}
              onClick={() => void search()}>{selected ? "Rechercher des propositions" : "Rechercher sur le puzzle"}</button>}
            {!pose && <button className="secondary" disabled={locked} onClick={startManual}>Placer à la main</button>}
          </>}

          {lookup && <>
            <div className="progress">
              <p role="status">{searchStatus(lookup.progress)}</p>
              {lookup.progress?.stage === "download" && <progress aria-label="Chargement de la recherche"
                max={lookup.progress.total} value={lookup.progress.bytes} />}
            </div>
            <button className="secondary" onClick={stop}>Arrêter la recherche</button>
          </>}

          {selected ? <button className="text-button" disabled={locked} onClick={() => {
            setNotice("");
            setSelectedId(undefined);
          }}>{attempt.stage === "idle" ? "Ajouter une pièce" : "Reprendre la nouvelle pièce"}</button> :
          !busy && <div className="button-pair photo-actions">
            <button className={attempt.stage === "idle" ? "primary" : "secondary"} disabled={saving}
              onClick={() => cameraInput.current?.click()}>{attempt.stage === "idle" ? "Prendre une photo" : "Nouvelle photo"}</button>
            <button className="secondary" disabled={saving} onClick={() => pieceInput.current?.click()}>Importer une photo</button>
          </div>}
          {savedNotice && <p role="status" className="saved-notice">{savedNotice}</p>}

          {count > 0 && <section className="piece-history" aria-labelledby="history-title">
            <h3 id="history-title">Historique des pièces</h3>
            <ul>{[...history].reverse().map(({ piece: saved, number }) =>
              <li key={saved.id}>
                <button type="button" className="history-piece" disabled={locked} aria-pressed={selectedId === saved.id}
                  onClick={() => selectPiece(saved.id)}>
                  <span className="history-thumb"><BlobImage photo={saved} alt="" /></span>
                  Pièce {number}
                </button>
              </li>)}
            </ul>
          </section>}
        </>}
        {notice && <p role="alert" className="notice">{notice}</p>}
        <p className="privacy"><span className="local-mark" aria-hidden="true" />Vos images restent sur cet appareil.</p>
      </aside>
    </main>

    <input id="reference-input" type="file" accept={accept} hidden ref={referenceInput}
      onChange={(event) => choose(event, importReference)} />
    <input id="piece-input" type="file" accept={accept} hidden ref={pieceInput}
      onChange={(event) => choose(event, importPiece)} />
    <input id="camera-input" type="file" accept="image/*" capture="environment" hidden ref={cameraInput}
      onChange={(event) => choose(event, importPiece)} />

    <dialog ref={dialog} aria-labelledby="dialog-title">
      <form method="dialog">
        <h2 id="dialog-title">Remplacer le puzzle ?</h2>
        <p>La nouvelle image remplacera l’image actuelle et les pièces confirmées dès qu’elle aura été chargée.</p>
        <div className="button-pair">
          <button className="secondary" value="cancel">Annuler</button>
          <button className="primary" type="button" onClick={() => {
            dialog.current?.close();
            referenceInput.current?.click();
          }}>Choisir une image</button>
        </div>
      </form>
    </dialog>
  </>;
}
