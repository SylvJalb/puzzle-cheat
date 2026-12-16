"use client";

import { useEffect, useMemo, useRef, useState, type ChangeEvent } from "react";
import { SearchClient, SearchError } from "../flexglue/client";
import type { Failure, Progress } from "../flexglue/protocol";
import type { Messages } from "../i18n/messages";
import { cutoutCanvas, encodePhoto, PhotoError, readPhoto, type PhotoFailure } from "../photos";
import { segmentPiece } from "../segmentation";
import { createPuzzleStore, PuzzleChanged, type Puzzle } from "../storage";
import type { Photo, Placement, Pose, Proposal, Reference } from "../types";
import { BlobImage, ReferenceImage } from "./images";
import { Brand, LicenseLinks } from "./brand";
import { Landing } from "./landing";
import { LanguageSelect, useLocale } from "./locale-provider";
import { PoseFields } from "./pose-fields";

type Notice = keyof Messages["notices"];
type Prepared = { raw: Photo; cutout: Photo & { id: string } };
type Attempt =
  | { stage: "idle" | "reading" }
  | { stage: "cutting"; raw: Photo }
  | { stage: "bad"; raw?: Photo; reason: PhotoFailure | "preparePhoto" }
  | ({ stage: "ready" } & Prepared);
type Draft = {
  proposals?: Proposal[];
  index?: number;
  view?: "proposal" | "manual";
  manual?: Pose;
  animate?: boolean;
  failure?: Failure;
};

const store = createPuzzleStore();
const emptyDraft: Draft = {};
const accept = "image/jpeg,image/png,image/webp,image/avif,image/heic,image/heif";

function storageNotice(error: unknown): Notice {
  if (error instanceof PuzzleChanged) return "puzzleChanged";
  if (error instanceof DOMException && error.name === "QuotaExceededError") return "storageFull";
  return "saveFailed";
}

function nextPaint() {
  return new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
}

export function Workbench() {
  const { messages, numbers, plurals } = useLocale();
  const { workbench, pose: poseText } = messages;
  const [puzzle, setPuzzle] = useState<Puzzle | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [canSave, setCanSave] = useState(true);
  const [showDemo, setShowDemo] = useState(false);
  const [saving, setSaving] = useState(false);
  const [notice, setNotice] = useState<Notice>();
  const [savedNotice, setSavedNotice] = useState(false);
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
  const heading = useRef<HTMLHeadingElement>(null);
  const landing = !puzzle || showDemo;
  const previousLanding = useRef<boolean | undefined>(undefined);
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
    if (!loaded) return;
    if (previousLanding.current !== undefined && previousLanding.current !== landing) heading.current?.focus();
    previousLanding.current = landing;
  }, [landing, loaded]);

  useEffect(() => {
    let active = true;
    store.restore().then((restored) => {
      if (active) setPuzzle(restored);
    }).catch((error: unknown) => {
      if (active) {
        console.error("[PieceSpot] Ouverture du puzzle", error);
        setCanSave(false);
        setNotice("restoreFailed");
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
    setNotice(undefined);
    setSavedNotice(false);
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
      setNotice(error instanceof PhotoError ? error.code : storageNotice(error));
    } finally {
      setSaving(false);
    }
  }

  async function importPiece(file: File) {
    const id = ++operation.current;
    setNotice(undefined);
    setSavedNotice(false);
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
      if (!segmented) throw new PhotoError("photoContrast");
      const cutout = { ...await encodePhoto(cutoutCanvas(segmented.cutout), "image/png"), id: crypto.randomUUID() };
      if (operation.current === id) setAttempt({ stage: "ready", raw, cutout });
    } catch (error) {
      if (operation.current !== id) return;
      console.error("[PieceSpot] Préparation de la photo", error);
      setAttempt({
        stage: "bad", raw,
        reason: error instanceof PhotoError ? error.code : "preparePhoto",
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
    setNotice(undefined);
    setSavedNotice(false);
    setSelectedId(id);
    if (drafts[id]) updateDraft(id, (previous) => ({
      ...previous, view: previous.manual ? "manual" : undefined, animate: false,
    }));
    revealBoard();
  }

  async function search() {
    if (!puzzle || !piece || locked) return;
    const id = ++operation.current;
    setNotice(undefined);
    setSavedNotice(false);
    setLookup({});
    updateDraft(piece.id, (previous) => ({ ...previous, failure: undefined }));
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
      updateDraft(piece.id, (previous) => ({ ...previous, failure: reason }));
    } finally {
      if (operation.current === id) setLookup(undefined);
    }
  }

  function stop() {
    if (!lookup || !piece) return;
    operation.current++;
    engine.current?.release();
    setLookup(undefined);
    updateDraft(piece.id, (previous) => ({ ...previous, failure: "cancelled" }));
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
    setNotice(undefined);
    setSavedNotice(false);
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
      setSavedNotice(true);
    } catch (error) {
      console.error("[PieceSpot] Enregistrement de la pièce", error);
      setNotice(storageNotice(error));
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
  const imagePicker = <input id="reference-input" type="file" accept={accept} hidden ref={referenceInput}
    onChange={(event) => choose(event, importReference)} />;

  if (landing) return <>
    <Landing heading={heading} loaded={loaded} canSave={canSave} saving={saving} resume={!!puzzle}
      error={!puzzle && notice ? messages.notices[notice] : undefined}
      onStart={() => puzzle ? setShowDemo(false) : referenceInput.current?.click()} />
    {imagePicker}
  </>;

  return <>
    <header className="masthead">
      <button className="brand-button" aria-label={messages.landing.showDemo} title={messages.landing.showDemo}
        disabled={locked} onClick={() => setShowDemo(true)}>
        <Brand />
      </button>
      <button className="text-button" disabled={locked} onClick={() => dialog.current?.showModal()}>
        {workbench.newPuzzle}
      </button>
    </header>

    <main className="workbench">
      <section className="reference">
        <div className="reference-heading">
          <h1 ref={heading} tabIndex={-1}>{workbench.referenceHeading}</h1>
          <span role="status" className="piece-count">
            {numbers.format(count)} {plurals.select(count) === "one" ? workbench.confirmedPiece : workbench.confirmedPieces}
          </span>
        </div>
        <div className="board" ref={board}>
          <ReferenceImage key={puzzle.reference.id} reference={puzzle.reference} placements={history}
            active={piece && pose ? {
              id: piece.id, cutout: piece, pose, proposed: !!proposal, animate: !!draft.animate,
            } : undefined} previewRef={previewRef} disabled={locked} onSelect={selectPiece} onPose={movePiece} />
        </div>

        {piece && pose && <section className="pose-controls" aria-label={poseText.controls}>
          {browsing && proposals && <div className="proposal-controls">
            <p role="status">{proposal ? poseText.proposalNumber(numbers.format(index + 1), numbers.format(proposals.length)) : poseText.manual}
              {proposal?.uncertain && <span className="uncertainty">{poseText.uncertain}</span>}
            </p>
            <div className="button-pair">
              <button className="secondary" disabled={index === 0 || locked}
                onClick={() => showProposal(index - 1)}>{poseText.previous}</button>
              <button className="secondary" disabled={index + 1 >= proposals.length || locked}
                onClick={() => showProposal(index + 1)}>{poseText.next}</button>
            </div>
          </div>}
          <div className="pose-adjustments">
            <PoseFields key={piece.id} pose={pose} onPose={movePiece} disabled={locked} />
            <button className="primary" disabled={locked} onClick={() => void confirm()}>
              {saving ? poseText.saving : selected ? poseText.save : poseText.confirm}
            </button>
          </div>
          <div className="pose-returns">
            {!proposal && !!proposals?.length && <button className="text-button" disabled={locked}
              onClick={() => showProposal(index)}>{poseText.showSuggestions}</button>}
            {draft.manual && draft.view !== "manual" && <button className="text-button" disabled={locked}
              onClick={() => showPose("manual")}>{poseText.resumeManual}</button>}
            {selected && draft.view && <button className="text-button" disabled={locked}
              onClick={() => showPose()}>{poseText.restoreSaved}</button>}
          </div>
        </section>}
      </section>

      <aside className="guide" aria-label={workbench.puzzleActions}>
        <h2>{selected ? workbench.pieceNumber(numbers.format(selected.number)) : pose ? workbench.checkPose : workbench.photographPiece}</h2>
        {!selected && attempt.stage === "idle" && <p>{workbench.photoInstructions}</p>}

        {(raw || piece) && <div className="samples">
          {raw && <figure>
            <div className="sample"><BlobImage photo={raw} alt={workbench.piecePhoto} /></div>
            <figcaption>{workbench.photo}</figcaption>
          </figure>}
          {piece && <figure key={piece.id} className="sample-reveal">
            <div className="sample cutout"><BlobImage photo={piece} alt={workbench.cutoutPiece} imageRef={previewRef} /></div>
            <figcaption>{workbench.cutout}</figcaption>
          </figure>}
        </div>}
        {pose && <p className="pose-tip" id="pose-tip">{poseText.tip}</p>}

        {attempt.stage === "reading" && <p role="status">{workbench.readingPhoto}</p>}
        {attempt.stage === "cutting" && <p role="status">{workbench.cuttingPiece}</p>}
        {!selected && attempt.stage === "bad" && <p role="alert" className="notice">{messages.notices[attempt.reason]}</p>}

        {piece && !lookup && <>
          {!hasSearched && !draft.failure && !proposals && <p className="connection-note">{workbench.firstSearchDownload}</p>}
          {draft.failure && <p className="notice" role={draft.failure === "cancelled" ? "status" : "alert"}>
            {messages.searchFailure[draft.failure]}
          </p>}
          {draft.proposals?.length === 0 && <p role="status" className="notice">{workbench.noPlacement}</p>}
          {!proposals?.length && <button className={pose ? "secondary" : "primary"} disabled={locked}
            onClick={() => void search()}>{selected ? workbench.searchSuggestions : workbench.searchPuzzle}</button>}
          {!pose && <button className="secondary" disabled={locked} onClick={startManual}>{workbench.placeManually}</button>}
        </>}

        {lookup && <>
          <div className="progress">
            <p role="status">{messages.progress[lookup.progress?.stage ?? "prepare"]}</p>
            {lookup.progress?.stage === "download" && <progress aria-label={messages.progress.downloadLabel}
              max={lookup.progress.total} value={lookup.progress.bytes} />}
          </div>
          <button className="secondary" onClick={stop}>{workbench.stopSearch}</button>
        </>}

        {selected ? <button className="text-button" disabled={locked} onClick={() => {
          setNotice(undefined);
          setSelectedId(undefined);
        }}>{attempt.stage === "idle" ? workbench.addPiece : workbench.resumePiece}</button> :
        !busy && <div className="button-pair photo-actions">
          <button className={attempt.stage === "idle" ? "primary" : "secondary"} disabled={saving}
            onClick={() => cameraInput.current?.click()}>{attempt.stage === "idle" ? workbench.takePhoto : workbench.newPhoto}</button>
          <button className="secondary" disabled={saving} onClick={() => pieceInput.current?.click()}>{workbench.importPhoto}</button>
        </div>}
        {savedNotice && <p role="status" className="saved-notice">{poseText.saved}</p>}

        {count > 0 && <section className="piece-history" aria-labelledby="history-title">
          <h3 id="history-title">{workbench.history}</h3>
          <ul>{[...history].reverse().map(({ piece: saved, number }) =>
            <li key={saved.id}>
              <button type="button" className="history-piece" disabled={locked} aria-pressed={selectedId === saved.id}
                onClick={() => selectPiece(saved.id)}>
                <span className="history-thumb"><BlobImage photo={saved} alt="" /></span>
                {workbench.pieceNumber(numbers.format(number))}
              </button>
            </li>)}
          </ul>
        </section>}
        {notice && <p role="alert" className="notice">{messages.notices[notice]}</p>}
        <footer>
          <p className="privacy"><span className="local-mark" aria-hidden="true" />{workbench.privacy}</p>
          <LicenseLinks />
        </footer>
      </aside>
    </main>

    {imagePicker}
    <input id="piece-input" type="file" accept={accept} hidden ref={pieceInput}
      onChange={(event) => choose(event, importPiece)} />
    <input id="camera-input" type="file" accept="image/*" capture="environment" hidden ref={cameraInput}
      onChange={(event) => choose(event, importPiece)} />

    <dialog ref={dialog} aria-labelledby="dialog-title">
      <form method="dialog">
        <h2 id="dialog-title">{workbench.replacePuzzle}</h2>
        <p>{workbench.replaceInstructions}</p>
        <div className="button-pair">
          <button className="secondary" value="cancel">{workbench.cancel}</button>
          <button className="primary" type="button" onClick={() => {
            dialog.current?.close();
            referenceInput.current?.click();
          }}>{workbench.chooseImage}</button>
        </div>
      </form>
    </dialog>
    <LanguageSelect />
  </>;
}
