/**
 * The application shell: the one stateful orchestrator.
 *
 * Every piece of data in the app lives here and is passed down. `Landing` and `Report`
 * are presentational — they receive values and callbacks and own no server state of
 * their own. That is deliberate: two components that each fetch and cache a protocol
 * will eventually disagree about which one is current, and the resulting bug looks
 * like "the score is from before my last edit", which is precisely the failure mode
 * this whole product exists to prevent.
 *
 * ## Why there is a URL but no router
 *
 * View switching is a `useState`, exactly as in the reference implementation — a
 * router for two screens would be more configuration than code. But the current
 * protocol id is *also* written into the address bar via `history.pushState`, and a
 * `popstate` listener reads it back. That costs about fifteen lines and buys three
 * things a bare `useState` cannot: a page refresh that stays on the protocol you were
 * editing, a back button that works, and a link you can paste to a colleague. The
 * alternative — intercepting the back button to keep it from leaving the app — is both
 * longer and worse.
 *
 * ## Why edits fan out to two hooks
 *
 * `useAutosave` persists and `useDebouncedAnalysis` re-checks, on independent debounce
 * clocks, because saving and analysing have different costs and different failure
 * modes. Navigating away from a protocol awaits `flushNow()` first: an autosave that is
 * still pending when the component unmounts is an edit the doctor will not find when
 * they come back.
 */

import { useCallback, useEffect, useRef, useState } from 'react';

import {
  ApiError,
  createProtocol,
  deleteProtocol,
  getBootstrap,
  getProtocol,
  importProtocol,
  isAbortError,
  listProtocols,
} from './api';
import { canRedo, canUndo, createHistory, pushHistory, redo, undo } from './lib/history';
import { useAutosave } from './lib/useAutosave';
import { useDebouncedAnalysis } from './lib/useDebouncedAnalysis';
import { Assist as AssistScreen } from './screens/Assist';
import { Landing } from './screens/Landing';
import { Report as ReportScreen } from './screens/Report';
import type {
  Dictionary,
  FormFieldValue,
  FormSchema,
  ProtocolCard,
  ProtocolDoc,
  Report,
} from './types';

import './App.css';

type Values = Record<string, FormFieldValue>;

/** The three screens. The protocol id is part of the route, not separate state, so the
 *  URL and the rendered screen can never disagree. `report` is the supervisor view (defect
 *  highlighting), `assist` is «Ассистент врача» (the clinical-path stepper) — two products
 *  over the same protocol, told apart by the URL prefix (`/p/` vs `/a/`). */
type Route =
  | { name: 'landing' }
  | { name: 'report'; id: string }
  | { name: 'assist'; id: string };

const LANDING: Route = { name: 'landing' };

function parseRoute(pathname: string): Route {
  const report = /^\/p\/([^/]+)\/?$/.exec(pathname);
  if (report) return { name: 'report', id: decodeURIComponent(report[1]) };
  const assist = /^\/a\/([^/]+)\/?$/.exec(pathname);
  if (assist) return { name: 'assist', id: decodeURIComponent(assist[1]) };
  return LANDING;
}

function routeToPath(route: Route): string {
  if (route.name === 'report') return `/p/${encodeURIComponent(route.id)}`;
  if (route.name === 'assist') return `/a/${encodeURIComponent(route.id)}`;
  return '/';
}

/**
 * True when the event landed inside something the user types into.
 *
 * Undo inside a textarea belongs to the browser: it restores characters, keeps the
 * caret where the user expects it, and is what every other application on the machine
 * does. Our document-level undo would instead replace the whole protocol, moving the
 * caret and discarding the in-progress word — so we stay out of the way and only take
 * over when focus is on chrome.
 */
function isTextEntry(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  return ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName);
}

export default function App() {
  // --- Reference data, loaded once ------------------------------------------
  const [dictionary, setDictionary] = useState<Dictionary | null>(null);
  const [formSchema, setFormSchema] = useState<FormSchema | null>(null);
  /** Which upload formats this backend actually parses. See BootstrapResponse. */
  const [uploadExtensions, setUploadExtensions] = useState<string[] | undefined>(undefined);
  const [protocols, setProtocols] = useState<ProtocolCard[]>([]);
  const [booting, setBooting] = useState(true);
  /** True while the history list is being re-fetched. Distinct from `booting`: the
   *  landing screen is already on screen by then, and it dims the list rather than
   *  replacing the whole page with a spinner. */
  const [protocolsLoading, setProtocolsLoading] = useState(false);

  // --- The current screen ----------------------------------------------------
  const [route, setRoute] = useState<Route>(() => parseRoute(window.location.pathname));
  // Both the supervisor and the assistant open a concrete protocol; only the landing has
  // none. Deriving the id from either screen keeps autosave, analysis and the loader
  // working identically in both modes.
  const protocolId = route.name === 'landing' ? null : route.id;

  // --- The open protocol -----------------------------------------------------
  const [protocol, setProtocol] = useState<ProtocolDoc | null>(null);
  const [values, setValues] = useState<Values>({});
  const [report, setReport] = useState<Report | null>(null);
  const [loadingProtocol, setLoadingProtocol] = useState(false);
  /** A title the user has typed but that the API has no channel to persist — see
   *  `handleTitleChange`. Kept apart from `protocol` so a save response cannot clobber
   *  what the user is in the middle of typing. */
  const [titleOverride, setTitleOverride] = useState<string | null>(null);

  const [error, setError] = useState<string | null>(null);
  /** Non-fatal: an import that succeeded but could not read everything. */
  const [notice, setNotice] = useState<string | null>(null);

  /**
   * `values` again, as a ref.
   *
   * The debounce callbacks and the keyboard listener need the *latest* document, not
   * the one captured when they were created. Reading a ref is what keeps those
   * callbacks stable instead of re-registering a window listener on every keystroke.
   */
  const valuesRef = useRef<Values>({});
  const historyRef = useRef(createHistory<Values>({}));

  const reportError = useCallback((err: unknown, fallback: string) => {
    if (isAbortError(err)) return;
    // The backend already phrases its refusals in Russian for a doctor to read, so its
    // message is better than anything we could substitute for it.
    setError(err instanceof ApiError ? err.message : fallback);
  }, []);

  const applyValues = useCallback((next: Values) => {
    valuesRef.current = next;
    setValues(next);
  }, []);

  // --- Hooks that own the two debounce clocks -------------------------------

  const autosave = useAutosave({
    protocolId,
    updatedAt: protocol?.updated_at ?? null,
    onSaved: (saved) => setProtocol(saved.protocol),
    onError: (err) => reportError(err, 'Не удалось сохранить протокол.'),
  });

  // Тумблер «реальное решение»: OFF (по умолчанию) — заглушки, как сейчас; ON — реальные
  // движки (light-plus + rag-heavy). Живёт в localStorage, чтобы переживать перезагрузку.
  const [realEngines, setRealEngines] = useState<boolean>(
    () => localStorage.getItem('begood.realEngines') === '1',
  );
  const toggleRealEngines = useCallback((on: boolean) => {
    setRealEngines(on);
    localStorage.setItem('begood.realEngines', on ? '1' : '0');
  }, []);

  const analysis = useDebouncedAnalysis({
    protocolId,
    realEngines,
    onReport: setReport,
    onError: (err) => reportError(err, 'Не удалось выполнить проверку.'),
  });

  // --- Bootstrap -------------------------------------------------------------

  useEffect(() => {
    const controller = new AbortController();
    let cancelled = false;

    getBootstrap(controller.signal)
      .then((data) => {
        if (cancelled) return;
        setDictionary(data.dictionary);
        setFormSchema(data.form_schema);
        setProtocols(data.protocols);
        setUploadExtensions(data.upload_extensions);
      })
      .catch((err) => {
        if (cancelled) return;
        reportError(err, 'Не удалось загрузить справочники. Проверьте, запущен ли сервер.');
      })
      .finally(() => {
        if (!cancelled) setBooting(false);
      });

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [reportError]);

  const refreshProtocols = useCallback(async () => {
    setProtocolsLoading(true);
    try {
      const data = await listProtocols();
      setProtocols(data.protocols);
    } catch (err) {
      reportError(err, 'Не удалось обновить список протоколов.');
    } finally {
      setProtocolsLoading(false);
    }
  }, [reportError]);

  // --- Routing ---------------------------------------------------------------

  const navigate = useCallback((next: Route, replace = false) => {
    const path = routeToPath(next);
    if (path !== window.location.pathname) {
      const history = window.history;
      if (replace) history.replaceState(null, '', path);
      else history.pushState(null, '', path);
    }
    setRoute(next);
  }, []);

  useEffect(() => {
    // Back and forward move the address bar without telling React; this puts the two
    // back in sync. The protocol-loading effect below reacts to the new route.
    const onPopState = () => setRoute(parseRoute(window.location.pathname));
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  // --- Loading the protocol the route points at ------------------------------

  useEffect(() => {
    if (protocolId === null) {
      setProtocol(null);
      setReport(null);
      setTitleOverride(null);
      applyValues({});
      historyRef.current = createHistory<Values>({});
      return;
    }

    const controller = new AbortController();
    let cancelled = false;
    setLoadingProtocol(true);

    getProtocol(protocolId, controller.signal)
      .then((detail) => {
        if (cancelled) return;
        setProtocol(detail.protocol);
        setReport(detail.report);
        setTitleOverride(null);
        applyValues(detail.protocol.values);
        // A fresh document starts a fresh undo stack: undoing past the moment a
        // protocol was opened would restore the *previous* protocol's text.
        historyRef.current = createHistory<Values>(detail.protocol.values);
      })
      .catch((err) => {
        if (cancelled) return;
        reportError(err, 'Не удалось открыть протокол.');
        // A URL pointing at a deleted protocol must not leave the app on a blank
        // screen with a back button that returns to the same blank screen.
        navigate(LANDING, true);
      })
      .finally(() => {
        if (!cancelled) setLoadingProtocol(false);
      });

    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [protocolId, applyValues, navigate, reportError]);

  // --- Editing ---------------------------------------------------------------

  const handleChange = useCallback(
    (next: Values) => {
      // `protocolModel` returns the same object for an edit that changed nothing, so
      // this identity check stops a no-op from starting a save-and-reanalyse cycle.
      if (next === valuesRef.current) return;

      valuesRef.current = next;
      historyRef.current = pushHistory(historyRef.current, next);
      setValues(next);
      autosave.schedule(next);
      analysis.schedule(next);
    },
    [autosave, analysis],
  );

  const restore = useCallback(
    (next: Values) => {
      applyValues(next);
      autosave.schedule(next);
      analysis.schedule(next);
    },
    [applyValues, autosave, analysis],
  );

  const handleUndo = useCallback(() => {
    if (!canUndo(historyRef.current)) return;
    historyRef.current = undo(historyRef.current);
    restore(historyRef.current.present);
  }, [restore]);

  const handleRedo = useCallback(() => {
    if (!canRedo(historyRef.current)) return;
    historyRef.current = redo(historyRef.current);
    restore(historyRef.current.present);
  }, [restore]);

  useEffect(() => {
    if (protocolId === null) return undefined;

    const onKeyDown = (event: KeyboardEvent) => {
      if (!event.metaKey && !event.ctrlKey) return;
      if (isTextEntry(event.target)) return;

      const key = event.key.toLowerCase();
      // Ctrl+Y is the Windows redo chord; Cmd/Ctrl+Shift+Z is everyone else's.
      const isRedo = (key === 'z' && event.shiftKey) || (key === 'y' && !event.metaKey);
      const isUndo = key === 'z' && !event.shiftKey;
      if (!isUndo && !isRedo) return;

      event.preventDefault();
      if (isRedo) handleRedo();
      else handleUndo();
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [protocolId, handleUndo, handleRedo]);

  // --- Leaving a protocol ----------------------------------------------------

  /** Flush anything the autosave debounce is still holding. Awaited before every
   *  navigation away from a protocol, so an edit is never lost to a route change. */
  const leaveProtocol = useCallback(async () => {
    analysis.cancel();
    try {
      await autosave.flushNow();
    } catch (err) {
      reportError(err, 'Не удалось сохранить изменения перед переходом.');
    }
  }, [analysis, autosave, reportError]);

  useEffect(() => {
    // The last line of defence: a browser close or reload cannot be awaited, so all we
    // can do is ask the browser to confirm while a save is still outstanding.
    const onBeforeUnload = (event: BeforeUnloadEvent) => {
      if (!autosave.hasPendingChanges) return;
      event.preventDefault();
      event.returnValue = '';
    };
    window.addEventListener('beforeunload', onBeforeUnload);
    return () => window.removeEventListener('beforeunload', onBeforeUnload);
  }, [autosave.hasPendingChanges]);

  // --- Handlers passed to the screens ---------------------------------------

  const handleOpen = useCallback(
    async (id: string) => {
      setError(null);
      await leaveProtocol();
      navigate({ name: 'report', id });
    },
    [leaveProtocol, navigate],
  );

  const handleBack = useCallback(async () => {
    setError(null);
    await leaveProtocol();
    navigate(LANDING);
    // Refreshed after navigating, so the score and defect count on the card the user
    // just came from reflect the save that flushed a moment ago.
    void refreshProtocols();
  }, [leaveProtocol, navigate, refreshProtocols]);

  const handleCreateBlank = useCallback(async () => {
    setError(null);
    try {
      const { id } = await createProtocol();
      await refreshProtocols();
      navigate({ name: 'report', id });
    } catch (err) {
      reportError(err, 'Не удалось создать протокол.');
    }
  }, [navigate, refreshProtocols, reportError]);

  const handleImport = useCallback(
    async (file: File) => {
      setError(null);
      setNotice(null);
      try {
        const { id, warnings } = await importProtocol(file);
        await refreshProtocols();
        // Surfaced, not swallowed: a partial import is a success the user still has to
        // be told about, or they meet a half-empty form with no explanation.
        if (warnings?.length) setNotice(warnings.join(' '));
        navigate({ name: 'report', id });
      } catch (err) {
        // The server's own message names the reason — unsupported extension, malformed
        // JSON, file too large — and it is already written for a specialist to read.
        reportError(err, 'Не удалось импортировать файл.');
      }
    },
    [navigate, refreshProtocols, reportError],
  );

  const handleDelete = useCallback(
    async (id: string) => {
      setError(null);
      try {
        await deleteProtocol(id);
        setProtocols((prev) => prev.filter((card) => card.id !== id));
        if (protocolId === id) navigate(LANDING);
      } catch (err) {
        reportError(err, 'Не удалось удалить протокол.');
      }
    },
    [navigate, protocolId, reportError],
  );

  /** The «Проверить» button, and field blur: both run the expensive tier. */
  const handleRunHeavy = useCallback(() => {
    setError(null);
    analysis.runFull(valuesRef.current);
  }, [analysis]);

  /** Switch between the two products over the same protocol. Both flush a pending save
   *  first (same protocol id, so the loader does not refetch and the on-screen values are
   *  carried across untouched) and swap only the view. */
  const handleOpenAssistant = useCallback(
    async (id: string) => {
      setError(null);
      await leaveProtocol();
      navigate({ name: 'assist', id });
    },
    [leaveProtocol, navigate],
  );

  const handleOpenReport = useCallback(
    async (id: string) => {
      setError(null);
      await leaveProtocol();
      navigate({ name: 'report', id });
    },
    [leaveProtocol, navigate],
  );

  /**
   * The title is editable but local-only.
   *
   * `PUT /api/protocols/{id}` carries `values` and `updated_at` and nothing else, so
   * there is no channel on the pinned API through which a renamed protocol could reach
   * the server. Rather than invent one unilaterally, the rename stays in this session
   * and the limitation is written down in the README as an open question for the
   * client. Silently discarding the new title on reload would be the same bug wearing a
   * disguise.
   */
  const handleTitleChange = useCallback((title: string) => setTitleOverride(title), []);

  const dismissError = useCallback(() => setError(null), []);

  // --- Render ----------------------------------------------------------------

  const banner =
    error !== null ? (
      <div className="app-banner" role="alert">
        <span className="app-banner-label caps">Ошибка</span>
        <span className="app-banner-text">{error}</span>
        <button type="button" className="app-banner-dismiss" onClick={dismissError}>
          Закрыть
        </button>
      </div>
    ) : notice !== null ? (
      // `status`, not `alert`: the import worked, this is context rather than a failure,
      // and a screen reader should not interrupt for it.
      <div className="app-banner app-banner--notice" role="status">
        <span className="app-banner-label caps">Импорт</span>
        <span className="app-banner-text">{notice}</span>
        <button
          type="button"
          className="app-banner-dismiss"
          onClick={() => setNotice(null)}
        >
          Закрыть
        </button>
      </div>
    ) : null;

  if (booting) {
    return (
      <div className="app app-centered">
        <p className="app-status caps">Загрузка…</p>
      </div>
    );
  }

  // Without the dictionary and the form schema there is no application — every screen
  // is driven by them. This is the one place a full-page error is the right answer.
  if (dictionary === null || formSchema === null) {
    return (
      <div className="app app-centered">
        <div className="app-fatal">
          <p className="app-fatal-title">Приложение не загрузилось</p>
          <p className="app-fatal-text">
            {error ?? 'Справочник критериев и схема формы недоступны.'}
          </p>
          <button
            type="button"
            className="app-button"
            onClick={() => window.location.reload()}
          >
            Повторить
          </button>
        </div>
      </div>
    );
  }

  if (route.name === 'landing') {
    return (
      <div className="app">
        {banner}
        <Landing
          protocols={protocols}
          isLoading={protocolsLoading}
          onOpen={handleOpen}
          onCreateBlank={handleCreateBlank}
          onImport={handleImport}
          onDelete={handleDelete}
          uploadExtensions={uploadExtensions}
        />
      </div>
    );
  }

  if (protocol === null) {
    return (
      <div className="app app-centered">
        {banner}
        <p className="app-status caps">
          {loadingProtocol ? 'Открываем протокол…' : 'Протокол не найден'}
        </p>
      </div>
    );
  }

  if (route.name === 'assist') {
    return (
      <div className="app">
        {banner}
        <AssistScreen
          dictionary={dictionary}
          formSchema={formSchema}
          protocol={protocol}
          title={titleOverride ?? protocol.title}
          values={values}
          onChange={handleChange}
          onTitleChange={handleTitleChange}
          onBack={handleBack}
          onOpenReport={() => handleOpenReport(protocol.id)}
          onError={(err) => reportError(err, 'Не удалось обновить клинический путь.')}
        />
      </div>
    );
  }

  return (
    <div className="app">
      {banner}
      <ReportScreen
        dictionary={dictionary}
        formSchema={formSchema}
        protocol={protocol}
        title={titleOverride ?? protocol.title}
        values={values}
        report={report}
        saveStatus={autosave.status}
        analyzing={analysis.running}
        realEngines={realEngines}
        onToggleRealEngines={toggleRealEngines}
        onChange={handleChange}
        onFieldBlur={handleRunHeavy}
        onRunHeavy={handleRunHeavy}
        onTitleChange={handleTitleChange}
        onBack={handleBack}
        onOpenAssistant={() => handleOpenAssistant(protocol.id)}
      />
    </div>
  );
}
