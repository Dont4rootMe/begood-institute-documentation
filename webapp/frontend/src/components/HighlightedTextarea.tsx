/**
 * A textarea that paints defect highlights *underneath* the text the user is typing.
 *
 * This is the case's bonus goal — "подсветить проблемный фрагмент в тексте" — and the
 * only honest way to do it inside a real, editable control. A `<textarea>` cannot
 * contain markup, so the highlights live in a read-only "mirror" `<div>` stacked
 * exactly behind it: the mirror paints `<mark>` spans, the textarea sits on top with a
 * transparent background, and the two are kept byte-identical by the shared
 * `.mirror-typography` class from `design/tokens.css`.
 *
 * Everything fiddly in this file exists because of that stacking:
 *
 *   * **Metrics.** Both boxes take their font, size, line-height, spacing, padding and
 *     border width from `.mirror-typography`. Nothing here overrides them. A single
 *     divergent pixel makes the underline drift, and it drifts further with every line.
 *   * **Scrolling.** When the content passes the max height the textarea scrolls; the
 *     mirror has to follow on both axes, or the highlights slide off the glyphs.
 *   * **Scrollbar gutter.** A scrollbar on one box and not the other changes the wrap
 *     width, which re-breaks every line. Both reserve the gutter unconditionally.
 *   * **The trailing newline.** A `<div>` collapses a final `\n` and would be one line
 *     shorter than the textarea. A zero-width space after it forces the empty last line
 *     box back into existence.
 *
 * The imperative handle is what the sidebar drives: clicking a defect calls
 * `focusSpan`, which selects the fragment, scrolls it into the middle of the control
 * and flashes the mark.
 */

import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react';

import { segment, type HighlightSpan } from '../lib/anchors';
import type { Severity } from '../types';
import './HighlightedTextarea.css';

/** How long a jumped-to fragment pulses before settling back to its normal colour. */
const FLASH_MS = 1400;

/** Written as an escape on purpose: an invisible literal in the source is a character
 *  nobody can see to maintain. */
const ZERO_WIDTH_SPACE = '\u200B';

export interface HighlightedTextareaHandle {
  /**
   * Select `[start, end)`, scroll it into the middle of the control and flash it.
   *
   * Offsets are the ones already resolved against the *current* text by
   * `lib/anchors.locate` — this component never resolves an anchor itself.
   */
  focusSpan: (start: number, end: number) => void;
}

export interface HighlightedTextareaProps {
  id: string;
  value: string;
  /** Preferred initial height. The control auto-grows past it as the text grows. */
  rows?: number | undefined;
  /** Ranges to paint, already located in `value`. May overlap. */
  spans?: readonly HighlightSpan[] | undefined;
  /** The defect the sidebar is currently pointing at; its marks render emphasised. */
  activeDefectId?: string | null | undefined;
  /** Worst severity among the field's findings — colours the control's own edge. */
  severity?: Severity | null | undefined;
  placeholder?: string | undefined;
  ariaLabel?: string | undefined;
  ariaDescribedBy?: string | undefined;
  onChange: (next: string) => void;
  /** Blur runs the heavy tier, so it is a real event and not decoration. */
  onBlur?: (() => void) | undefined;
}

/** «красный» outranks «жёлтый»: a fragment carrying both is shown at its worst. */
function worstSeverity(spans: readonly HighlightSpan[]): Severity {
  return spans.some((s) => s.severity === 'красный') ? 'красный' : 'жёлтый';
}

export const HighlightedTextarea = forwardRef<HighlightedTextareaHandle, HighlightedTextareaProps>(
  function HighlightedTextarea(
    {
      id,
      value,
      rows,
      spans,
      activeDefectId,
      severity,
      placeholder,
      ariaLabel,
      ariaDescribedBy,
      onChange,
      onBlur,
    },
    ref,
  ) {
    const textareaRef = useRef<HTMLTextAreaElement | null>(null);
    const mirrorRef = useRef<HTMLDivElement | null>(null);
    /** `start` offset of the mark currently pulsing, or null. */
    const [flashStart, setFlashStart] = useState<number | null>(null);
    const flashTimerRef = useRef<number | null>(null);

    // Copied rather than passed through: `segment` takes a plain array, and this prop is
    // readonly so a caller cannot hand over a live array it goes on mutating.
    const pieces = useMemo(() => segment(value, [...(spans ?? [])]), [value, spans]);

    /** Mirror follows the textarea on BOTH axes. Vertical drift is the obvious bug;
     *  horizontal drift shows up on a long unbreakable token such as a drug name. */
    const syncScroll = useCallback(() => {
      const textarea = textareaRef.current;
      const mirror = mirrorRef.current;
      if (!textarea || !mirror) return;
      mirror.scrollTop = textarea.scrollTop;
      mirror.scrollLeft = textarea.scrollLeft;
    }, []);

    /**
     * Auto-grow, so long anamnesis prose does not hide its own highlights inside an
     * inner scroll area. `scrollHeight` measures the content box, so the border has to
     * be added back — `offsetHeight - clientHeight` is exactly that, whatever the
     * theme sets it to.
     *
     * Layout effect, not effect: doing this after paint makes the control visibly
     * jump on every keystroke that adds a line.
     */
    useLayoutEffect(() => {
      const textarea = textareaRef.current;
      if (!textarea) return;
      textarea.style.height = 'auto';
      const chrome = textarea.offsetHeight - textarea.clientHeight;
      textarea.style.height = `${textarea.scrollHeight + chrome}px`;
      syncScroll();
    }, [value, rows, syncScroll]);

    useEffect(
      () => () => {
        if (flashTimerRef.current !== null) window.clearTimeout(flashTimerRef.current);
      },
      [],
    );

    const startFlash = useCallback((start: number) => {
      if (flashTimerRef.current !== null) window.clearTimeout(flashTimerRef.current);
      // Clearing first, then re-setting on the next frame, restarts the CSS animation
      // when the same fragment is jumped to twice in a row. Writing the same value back
      // would change no attribute and therefore replay nothing.
      setFlashStart(null);
      window.requestAnimationFrame(() => setFlashStart(start));
      flashTimerRef.current = window.setTimeout(() => setFlashStart(null), FLASH_MS);
    }, []);

    useImperativeHandle(
      ref,
      () => ({
        focusSpan: (start: number, end: number) => {
          const textarea = textareaRef.current;
          if (!textarea) return;

          // `preventScroll` keeps the page still: scrolling the field into view is the
          // form's job, and letting focus do it too produces a double jump.
          textarea.focus({ preventScroll: true });
          textarea.setSelectionRange(start, end);

          // Selecting may make the browser scroll the textarea itself. Measure after
          // that has happened, or the centring is computed against a stale position.
          window.requestAnimationFrame(() => {
            syncScroll();
            const mirror = mirrorRef.current;
            const mark = mirror?.querySelector<HTMLElement>(`mark[data-start="${start}"]`);
            if (mark && textareaRef.current) {
              const live = textareaRef.current;
              const markRect = mark.getBoundingClientRect();
              const boxRect = live.getBoundingClientRect();
              // Rect arithmetic instead of offsetTop: the two boxes are already aligned,
              // so this needs no assumptions about padding or border.
              const delta =
                markRect.top - boxRect.top - (live.clientHeight - markRect.height) / 2;
              live.scrollTop += delta;
              syncScroll();
            }
            startFlash(start);
          });
        },
      }),
      [startFlash, syncScroll],
    );

    // A trailing newline produces an empty last line in the textarea but collapses in
    // the mirror, leaving the two one line apart. A zero-width space gives that line
    // something to be tall for.
    const trailingPad = value.endsWith('\n') ? ZERO_WIDTH_SPACE : '';

    return (
      <div className="hl-textarea" data-defect={severity ?? undefined}>
        <div
          ref={mirrorRef}
          className="hl-textarea__mirror mirror-typography mirror"
          aria-hidden="true"
        >
          {pieces.map((piece) =>
            piece.spans.length === 0 ? (
              <span key={piece.start}>{piece.text}</span>
            ) : (
              <mark
                key={piece.start}
                data-start={piece.start}
                data-severity={worstSeverity(piece.spans)}
                data-active={
                  activeDefectId != null && piece.spans.some((s) => s.defectId === activeDefectId)
                    ? 'true'
                    : undefined
                }
                data-flash={flashStart === piece.start ? 'true' : undefined}
              >
                {piece.text}
              </mark>
            ),
          )}
          {trailingPad}
        </div>

        <textarea
          ref={textareaRef}
          id={id}
          className="hl-textarea__control mirror-typography"
          value={value}
          rows={rows ?? 4}
          placeholder={placeholder}
          aria-label={ariaLabel}
          aria-describedby={ariaDescribedBy}
          spellCheck={false}
          onChange={(event) => onChange(event.target.value)}
          onScroll={syncScroll}
          onBlur={onBlur}
        />
      </div>
    );
  },
);

export default HighlightedTextarea;
