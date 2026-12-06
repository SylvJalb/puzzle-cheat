"use client";

import { useEffect, useRef, useState, type ChangeEvent } from "react";
import { SearchClient, SearchError } from "../flexglue/client";
import type { Failure, Progress } from "../flexglue/protocol";
import { cutoutCanvas, encodePhoto, PhotoError, readPhoto } from "../photos";
import { segmentPiece } from "../segmentation";
import { createPuzzleStore, PuzzleChanged, type Puzzle } from "../storage";
import type { Candidate, Photo, Placement, Reference } from "../types";
import { BlobImage, ReferenceImage } from "./images";

type Prepared = { raw: Photo; cutout: Photo };
type Attempt =
  | { stage: "idle" | "reading" }
  | { stage: "cutting"; raw: Photo }
  | { stage: "bad"; raw?: Photo; message: string }
  | ({ stage: "ready"; feedback?: { message: string; error: boolean } } & Prepared)
  | ({ stage: "searching"; progress?: Progress } & Prepared)
  | ({ stage: "result"; candidates: Candidate[]; index: number } & Prepared);

const store = createPuzzleStore();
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
  const [attempt, setAttempt] = useState<Attempt>({ stage: "idle" });
  const [hasSearched, setHasSearched] = useState(false);
  const engine = useRef<SearchClient | null>(null);
  const operation = useRef(0);
  const referenceInput = useRef<HTMLInputElement>(null);
  const pieceInput = useRef<HTMLInputElement>(null);
  const cameraInput = useRef<HTMLInputElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const previewRef = useRef<HTMLImageElement>(null);
  const board = useRef<HTMLDivElement>(null);
  const placement = attempt.stage === "result" ? attempt.candidates[attempt.index] : undefined;
  const raw = "raw" in attempt ? attempt.raw : undefined;
  const cutout = "cutout" in attempt ? attempt.cutout : undefined;
  const busy = ["reading", "cutting", "searching"].includes(attempt.stage);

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
    setSaving(true);
    try {
      const photo = await readPhoto(file, "reference");
      const reference: Reference = { id: crypto.randomUUID(), ...await encodePhoto(photo) };
      await store.replace(reference, puzzle?.reference.id ?? null);
      operation.current++;
      engine.current?.release();
      setPuzzle({ reference, placements: [] });
      setAttempt({ stage: "idle" });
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
      const cutout = await encodePhoto(cutoutCanvas(segmented.cutout), "image/png");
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

  async function search() {
    if (!puzzle || attempt.stage !== "ready") return;
    const prepared = { raw: attempt.raw, cutout: attempt.cutout };
    const id = ++operation.current;
    setAttempt({ stage: "searching", ...prepared });
    try {
      const result = await (engine.current ??= new SearchClient()).run(puzzle.reference, prepared.cutout, (progress) => {
        if (operation.current === id) setAttempt({ stage: "searching", ...prepared, progress });
      });
      if (operation.current !== id) return;
      setHasSearched(true);
      setAttempt({ stage: "result", ...prepared, candidates: result.candidates, index: 0 });
      const rectangle = board.current?.getBoundingClientRect();
      if (result.candidates.length && rectangle && rectangle.bottom < 96) {
        board.current?.scrollIntoView({
          block: "nearest", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
        });
      }
    } catch (error) {
      if (operation.current !== id) return;
      const reason = error instanceof SearchError ? error.reason : "runtime";
      if (reason !== "cancelled") console.error(`[PieceSpot] Recherche (${reason})`, error);
      setAttempt({ stage: "ready", ...prepared, feedback: { message: searchMessages[reason], error: reason !== "cancelled" } });
    }
  }

  function stop() {
    if (attempt.stage !== "searching") return;
    operation.current++;
    engine.current?.release();
    setAttempt({
      stage: "ready", raw: attempt.raw, cutout: attempt.cutout, feedback: { message: searchMessages.cancelled, error: false },
    });
  }

  async function confirm() {
    if (!puzzle || !cutout || !placement || saving) return;
    setNotice("");
    setSaving(true);
    try {
      const confirmed: Placement = { ...cutout, id: crypto.randomUUID(), pose: placement.pose };
      await store.confirm(puzzle.reference.id, confirmed);
      setPuzzle({ ...puzzle, placements: [...puzzle.placements, confirmed] });
      setAttempt({ stage: "idle" });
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

  const count = puzzle?.placements.length ?? 0;
  const confirming = attempt.stage === "result" && !!placement;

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
          {puzzle ? <ReferenceImage key={puzzle.reference.id} reference={puzzle.reference} placements={puzzle.placements}
            active={cutout && placement ? { cutout, pose: placement.pose } : undefined} previewRef={previewRef} />
            : <div className="board-empty">
              <span className="image-mark" aria-hidden="true"><i /></span>
              <p>{loaded ? "Votre image apparaîtra ici" : "Ouverture du puzzle…"}</p>
            </div>}
        </div>
      </section>

      <aside className="guide" aria-label="Actions du puzzle">
        {!puzzle ? <>
          <h2>Préparer le puzzle</h2>
          <p>Choisissez une image nette, recadrée aux bords du puzzle.</p>
          <button className="primary" disabled={!loaded || !canSave || saving} onClick={() => referenceInput.current?.click()}>
            {saving ? "Lecture de l’image…" : "Importer l’image"}
          </button>
        </> : <>
          <h2>{confirming ? "Vérifier la pose" : "Photographier une pièce"}</h2>
          {attempt.stage === "idle" && <p>Une seule pièce, vue du dessus, sur un fond uni contrastant. Laissez de la marge autour.</p>}

          {raw && <div className="samples">
            <figure>
              <div className="sample"><BlobImage photo={raw} alt="Photo de la pièce" /></div>
              <figcaption>Photo</figcaption>
            </figure>
            {cutout && <figure className="sample-reveal">
              <div className="sample cutout"><BlobImage photo={cutout} alt="Pièce détourée" imageRef={previewRef} /></div>
              <figcaption>Détourage</figcaption>
            </figure>}
          </div>}

          {attempt.stage === "reading" && <p role="status">Lecture de la photo…</p>}
          {attempt.stage === "cutting" && <p role="status">Détourage de la pièce…</p>}
          {attempt.stage === "bad" && <p role="alert" className="notice">{attempt.message}</p>}

          {attempt.stage === "ready" && <>
            {!hasSearched && !attempt.feedback && <p className="connection-note">Pour la première recherche, prévoyez jusqu’à 85 Mo de données.</p>}
            {attempt.feedback && <p className="notice" role={attempt.feedback.error ? "alert" : "status"}>{attempt.feedback.message}</p>}
            <button className="primary" disabled={saving} onClick={() => void search()}>Rechercher sur le puzzle</button>
          </>}

          {attempt.stage === "searching" && <>
            <div className="progress">
              <p role="status">{searchStatus(attempt.progress)}</p>
              {attempt.progress?.stage === "download" && <progress aria-label="Chargement de la recherche"
                max={attempt.progress.total} value={attempt.progress.bytes} />}
            </div>
            <button className="secondary" onClick={stop}>Arrêter la recherche</button>
          </>}

          {attempt.stage === "result" && (placement ? <>
            <div className="pose-controls">
              <p role="status">{attempt.candidates.length > 1 ? `Emplacement ${attempt.index + 1} sur ${attempt.candidates.length}` : "Emplacement proposé"}</p>
              {attempt.candidates.length > 1 && <div className="button-pair">
                <button className="secondary" disabled={attempt.index === 0 || saving}
                  onClick={() => setAttempt({ ...attempt, index: attempt.index - 1 })}>Précédent</button>
                <button className="secondary" disabled={attempt.index + 1 === attempt.candidates.length || saving}
                  onClick={() => setAttempt({ ...attempt, index: attempt.index + 1 })}>Suivant</button>
              </div>}
              <button className="primary" disabled={saving} onClick={() => void confirm()}>
                {saving ? "Enregistrement…" : "Confirmer la pose"}
              </button>
            </div>
          </> : <div role="status" className="notice">
            <strong>Aucun emplacement trouvé</strong>
            <p>Reprenez la photo bien à plat, avec une lumière homogène.</p>
          </div>)}

          {!busy && <div className="button-pair photo-actions">
            <button className={attempt.stage === "idle" ? "primary" : "secondary"} disabled={saving}
              onClick={() => cameraInput.current?.click()}>{attempt.stage === "idle" ? "Prendre une photo" : "Nouvelle photo"}</button>
            <button className="secondary" disabled={saving} onClick={() => pieceInput.current?.click()}>Importer une photo</button>
          </div>}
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
