/**
 * The single door to the backend. Every network call in the app goes through here —
 * no inline `fetch` anywhere else, so retry/abort/error policy has one home.
 *
 * All URLs are relative (`/api/...`). The Vite dev proxy forwards `/api` to the
 * backend; in production the app is served from the same origin. Never hardcode a
 * host — a hardcoded `localhost:8000` is the classic way to ship a demo that only
 * works on the machine it was built on.
 */

import type {
  AnalyzeRequest,
  AnalyzeResponse,
  BootstrapResponse,
  CreateProtocolRequest,
  CreateProtocolResponse,
  DeleteResponse,
  ErrorResponse,
  FormFieldValue,
  ProtocolDetailResponse,
  ProtocolListResponse,
  Report,
  SaveProtocolRequest,
  SaveProtocolResponse,
  TierId,
} from './types';
import type { PathwayRequest, PathwayResponse, PathwayState } from './types/pathway';

/** Root of the API. Relative on purpose — see the module docstring. */
const API_ROOT = '/api';

/**
 * A failed API call.
 *
 * `status` is the HTTP status (0 for a transport failure that never reached the
 * server). `code` is the backend's machine-readable slug when it sent one — check it
 * rather than matching on message text. `isConflict` marks the 409 a stale save gets,
 * which callers handle specially rather than showing as a generic error.
 */
export class ApiError extends Error {
  readonly status: number;
  readonly code: string | null;
  readonly payload: unknown;

  constructor(status: number, message: string, code: string | null = null, payload: unknown = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.payload = payload;
    // Required for `instanceof` to work when targeting ES5-era output.
    Object.setPrototypeOf(this, ApiError.prototype);
  }

  /** True for the 409 returned when a save carries an out-of-date `updated_at`. */
  get isConflict(): boolean {
    return this.status === 409;
  }

  /** True when the request never reached the server (offline, DNS, connection reset). */
  get isNetworkError(): boolean {
    return this.status === 0;
  }
}

/** True if the rejection is an aborted request rather than a real failure. Callers
 *  that supersede in-flight work should swallow these instead of surfacing them. */
export function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === 'AbortError';
}

/**
 * Optional keys are written `?: T | undefined` throughout this file so the module
 * compiles under `exactOptionalPropertyTypes`. Passing an absent `signal` through as
 * `undefined` is normal here, and the strict flag would otherwise reject it.
 */
interface RequestOptions {
  method?: 'GET' | 'POST' | 'PUT' | 'DELETE' | undefined;
  /** Serialised as JSON. Mutually exclusive with `formData`. */
  body?: unknown;
  /** Sent as multipart. The browser sets the boundary, so we must not set the header. */
  formData?: FormData | undefined;
  signal?: AbortSignal | undefined;
}

/**
 * Shared transport: sends the request, throws `ApiError` on any non-2xx, and returns
 * the parsed JSON body on success.
 *
 * Abort is deliberately re-thrown untouched (as the original `AbortError`) rather
 * than wrapped, so callers can tell "I superseded this" apart from "this failed".
 */
async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method = 'GET', body, formData, signal } = options;

  // `RequestInit.signal` is `AbortSignal | null`, so normalise rather than passing
  // `undefined` straight through.
  const init: RequestInit = { method, signal: signal ?? null };

  if (formData !== undefined) {
    init.body = formData;
  } else if (body !== undefined) {
    init.headers = { 'Content-Type': 'application/json' };
    init.body = JSON.stringify(body);
  }

  let response: Response;
  try {
    response = await fetch(`${API_ROOT}${path}`, init);
  } catch (err) {
    if (isAbortError(err)) throw err;
    throw new ApiError(0, 'Сервер недоступен. Проверьте подключение.', 'network_error', err);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  const raw = await response.text();
  let parsed: unknown = null;
  if (raw) {
    try {
      parsed = JSON.parse(raw);
    } catch {
      // A non-JSON body (proxy HTML error page, stack trace) — keep the text for the
      // message below rather than throwing an opaque parse error.
      parsed = null;
    }
  }

  if (!response.ok) {
    const err = (parsed ?? {}) as Partial<ErrorResponse>;
    const detail =
      typeof err.detail === 'string' && err.detail
        ? err.detail
        : raw || `${response.status} ${response.statusText}`;
    throw new ApiError(response.status, detail, err.code ?? null, parsed);
  }

  return parsed as T;
}

/* --- Endpoints ------------------------------------------------------------ */

/** GET /api/bootstrap — dictionary, form schema and history in one round trip. */
export function getBootstrap(signal?: AbortSignal): Promise<BootstrapResponse> {
  return request<BootstrapResponse>('/bootstrap', { signal });
}

/** GET /api/protocols — the history list. */
export function listProtocols(signal?: AbortSignal): Promise<ProtocolListResponse> {
  return request<ProtocolListResponse>('/protocols', { signal });
}

/** POST /api/protocols — create a blank protocol ("создать с нуля"). */
export function createProtocol(
  title?: string,
  signal?: AbortSignal,
): Promise<CreateProtocolResponse> {
  const body: CreateProtocolRequest = title === undefined ? {} : { title };
  return request<CreateProtocolResponse>('/protocols', { method: 'POST', body, signal });
}

/**
 * POST /api/protocols/import — create a protocol from an uploaded .json or .csv.
 *
 * Content-Type is intentionally left unset: the browser must generate the multipart
 * boundary itself, and setting the header by hand produces a body the server cannot
 * parse.
 */
export function importProtocol(file: File, signal?: AbortSignal): Promise<CreateProtocolResponse> {
  const formData = new FormData();
  formData.append('file', file);
  return request<CreateProtocolResponse>('/protocols/import', {
    method: 'POST',
    formData,
    signal,
  });
}

/** GET /api/protocols/{id} — the document plus its last stored report. */
export function getProtocol(id: string, signal?: AbortSignal): Promise<ProtocolDetailResponse> {
  return request<ProtocolDetailResponse>(`/protocols/${encodeURIComponent(id)}`, { signal });
}

/**
 * PUT /api/protocols/{id} — persist edited values.
 *
 * `updatedAt` is the token last received from the server. If the stored protocol has
 * moved on, this rejects with an `ApiError` whose `isConflict` is true; the caller
 * decides whether to reload or overwrite rather than losing the other save silently.
 */
export function saveProtocol(
  id: string,
  values: Record<string, FormFieldValue>,
  updatedAt: string,
  signal?: AbortSignal,
): Promise<SaveProtocolResponse> {
  const body: SaveProtocolRequest = { values, updated_at: updatedAt };
  return request<SaveProtocolResponse>(`/protocols/${encodeURIComponent(id)}`, {
    method: 'PUT',
    body,
    signal,
  });
}

/** DELETE /api/protocols/{id} — remove a protocol. Idempotent. */
export function deleteProtocol(id: string, signal?: AbortSignal): Promise<DeleteResponse> {
  return request<DeleteResponse>(`/protocols/${encodeURIComponent(id)}`, {
    method: 'DELETE',
    signal,
  });
}

/**
 * POST /api/analyze — run the requested tiers over `values` and return the report.
 *
 * The `signal` is not optional decoration: the light tier fires on a ~500ms debounce
 * while the user is still typing, so a caller must be able to abort the in-flight
 * request when it issues the next one. Without that, responses can land out of order
 * and an older report overwrites a newer one.
 *
 * Pass `protocolId` to persist the report against a protocol; omit it to analyse
 * unsaved values without storing anything.
 */
export function analyze(
  params: {
    values: Record<string, FormFieldValue>;
    tiers: TierId[];
    protocolId?: string | undefined;
    realEngines?: boolean;
  },
  signal?: AbortSignal,
): Promise<AnalyzeResponse> {
  const body: AnalyzeRequest = {
    values: params.values,
    tiers: params.tiers,
    ...(params.protocolId !== undefined ? { protocol_id: params.protocolId } : {}),
    ...(params.realEngines ? { real_engines: true } : {}),
  };
  return request<AnalyzeResponse>('/analyze', { method: 'POST', body, signal });
}

/** Convenience: the debounced per-keystroke check (light tier only). */
export function analyzeLight(
  values: Record<string, FormFieldValue>,
  protocolId?: string,
  signal?: AbortSignal,
): Promise<Report> {
  return analyze({ values, tiers: ['light'], protocolId }, signal).then((r) => r.report);
}

/** Convenience: the full check behind blur and the «Проверить» button. */
export function analyzeFull(
  values: Record<string, FormFieldValue>,
  protocolId?: string,
  signal?: AbortSignal,
): Promise<Report> {
  return analyze({ values, tiers: ['light', 'heavy'], protocolId }, signal).then((r) => r.report);
}

/**
 * POST /api/pathway — lay the K29 clinical-path graph over `values` and return the
 * per-node statuses («Ассистент врача»).
 *
 * STATELESS and debounced, the pathway analogue of {@link analyzeLight}: send the live
 * form values (unsaved edits included, so the panel tracks the doctor's typing) and get
 * back the whole `PathwayState`. The `signal` lets a caller abort an in-flight recompute
 * when the next keystroke supersedes it, so responses cannot land out of order.
 */
export function analyzePathway(
  values: Record<string, FormFieldValue>,
  signal?: AbortSignal,
): Promise<PathwayState> {
  const body: PathwayRequest = { values };
  return request<PathwayResponse>('/pathway', { method: 'POST', body, signal }).then(
    (r) => r.pathway,
  );
}
