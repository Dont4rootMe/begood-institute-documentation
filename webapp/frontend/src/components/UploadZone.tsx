/**
 * The drop zone at the top of the landing screen: drag a protocol in, pick a local
 * file, or start a blank one.
 *
 * The <section> itself is the drop target — there is no inner dropzone element. A
 * smaller inner target is the classic bug where the user drops a file onto the padding
 * of the box they were aiming at and nothing happens.
 *
 * This component owns only its own interaction state (dragging / uploading / error).
 * It never fetches: `onImport` and `onCreateBlank` come from App, which owns the data.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import type { ChangeEvent, DragEvent } from 'react';
import './UploadZone.css';

/** Used only until /api/bootstrap answers, and as the fallback if it somehow omits the
 *  list. The server is the authority — see `extensions` below. */
const FALLBACK_EXTENSIONS = ['.csv', '.json', '.xlsx'];

export interface UploadZoneProps {
  /** Resolves when the import succeeded; rejects with the server's error otherwise. */
  onImport: (file: File) => void | Promise<void>;
  onCreateBlank: () => void | Promise<void>;
  /** What this build can actually parse, from `GET /api/bootstrap`. Server-supplied on
   *  purpose: registering a new parser is then a one-line backend change, and the file
   *  picker, the hint and the rejection message all follow it. Hardcoding the list here
   *  is how a client starts refusing a format the server already accepts. */
  extensions?: readonly string[] | undefined;
}

function hasAcceptedExtension(fileName: string, accepted: readonly string[]): boolean {
  const lower = fileName.toLowerCase();
  return accepted.some((ext) => lower.endsWith(ext));
}

/** ".csv", ".json", ".xlsx" -> ".csv, .json и .xlsx" */
function listRu(extensions: readonly string[]): string {
  if (extensions.length <= 1) return extensions.join('');
  return `${extensions.slice(0, -1).join(', ')} и ${extensions[extensions.length - 1]}`;
}

/** ApiError already carries the backend's `detail` as its message, so the server's own
 *  wording reaches the user without this component importing the API module. */
function messageOf(err: unknown): string {
  if (err instanceof Error && err.message) return err.message;
  return 'Не удалось загрузить файл. Попробуйте ещё раз.';
}

export function UploadZone({ onImport, onCreateBlank, extensions }: UploadZoneProps) {
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const accepted = extensions?.length ? extensions : FALLBACK_EXTENSIONS;
  const acceptAttr = accepted.join(',');

  /**
   * THE load-bearing detail. `dragleave` fires every time the pointer crosses into a
   * child element, so a naive boolean flickers the whole zone on and off while the user
   * moves across the buttons. Counting enter/leave pairs and only clearing at zero is
   * what makes the highlight hold steady. The counter is a ref, not state: it changes
   * many times per drag and must never schedule a render of its own.
   */
  const dragCounterRef = useRef(0);

  // Async callbacks resolve after the user may have navigated away from the landing
  // screen; writing state into an unmounted component is a React warning at best.
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const upload = useCallback(
    async (file: File | null | undefined) => {
      if (!file) return;

      if (!hasAcceptedExtension(file.name, accepted)) {
        setError(
          `Неподдерживаемый формат файла «${file.name}». Нужен ${listRu(accepted)}.`,
        );
        return;
      }

      setError(null);
      setIsUploading(true);
      try {
        await onImport(file);
      } catch (err) {
        if (mountedRef.current) setError(messageOf(err));
      } finally {
        if (mountedRef.current) setIsUploading(false);
      }
    },
    [onImport],
  );

  const handleDragEnter = useCallback(
    (event: DragEvent<HTMLElement>) => {
      // Dragging selected text or a link across the page must not arm the zone.
      if (!Array.from(event.dataTransfer.types).includes('Files')) return;
      event.preventDefault();
      dragCounterRef.current += 1;
      if (!isUploading) setIsDragging(true);
    },
    [isUploading],
  );

  const handleDragOver = useCallback((event: DragEvent<HTMLElement>) => {
    // Without preventDefault on dragover the browser refuses the drop and opens the
    // file in a new tab instead.
    event.preventDefault();
    event.dataTransfer.dropEffect = 'copy';
  }, []);

  const handleDragLeave = useCallback((event: DragEvent<HTMLElement>) => {
    event.preventDefault();
    dragCounterRef.current -= 1;
    if (dragCounterRef.current <= 0) {
      dragCounterRef.current = 0;
      setIsDragging(false);
    }
  }, []);

  const handleDrop = useCallback(
    (event: DragEvent<HTMLElement>) => {
      event.preventDefault();
      dragCounterRef.current = 0;
      setIsDragging(false);
      if (isUploading) return;
      void upload(event.dataTransfer.files?.[0]);
    },
    [isUploading, upload],
  );

  const handleInputChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      const file = event.target.files?.[0];
      // Clearing the input lets the user pick the SAME file again after a failure —
      // otherwise `change` never fires a second time for an identical selection.
      event.target.value = '';
      void upload(file);
    },
    [upload],
  );

  // Order matters: a live drag or upload describes what is happening RIGHT NOW and must
  // win over a lingering error from the previous attempt.
  const state = isUploading
    ? 'uploading'
    : isDragging
      ? 'dragging'
      : error !== null
        ? 'error'
        : 'idle';

  const headline = isUploading
    ? 'Загружаем протокол…'
    : isDragging
      ? 'Отпустите файл — начнём проверку'
      : 'Перетащите файл протокола сюда';

  return (
    <section
      className={`upload-zone${isDragging ? ' is-dragging' : ''}`}
      data-state={state}
      aria-busy={isUploading}
      onDragEnter={handleDragEnter}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      <p className="caps upload-zone__eyebrow">Новая проверка</p>

      <p className="upload-zone__headline">{headline}</p>
      <p className="upload-zone__hint">
        Форматы {listRu(accepted)} · или начните с пустого бланка
      </p>

      <div className="upload-zone__actions">
        {/* The label WRAPS the input, so clicking anywhere on the pill opens the file
            picker natively — no ref, no programmatic .click(). The input stays a real
            focusable control (just invisible), which is what makes the pill reachable
            by keyboard; the ring is drawn on the label via :focus-within. */}
        <label className="upload-zone__button upload-zone__button--primary">
          <input
            type="file"
            className="upload-zone__input"
            accept={acceptAttr}
            disabled={isUploading}
            onChange={handleInputChange}
          />
          Выбрать файл
        </label>

        <button
          type="button"
          className="upload-zone__button"
          disabled={isUploading}
          onClick={() => void onCreateBlank()}
        >
          Создать с нуля
        </button>
      </div>

      {error !== null && (
        <p className="upload-zone__error" role="alert">
          {error}
        </p>
      )}
    </section>
  );
}

export default UploadZone;
