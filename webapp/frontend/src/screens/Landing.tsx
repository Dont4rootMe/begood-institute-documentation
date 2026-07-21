/**
 * The landing screen: what you see when you open the app.
 *
 * Layout, verbatim from the brief — the drop zone at the TOP, the history of previous
 * checks BELOW it. Import and "start from scratch" are the two ways in; everything the
 * user has already checked is one scroll away.
 *
 * This screen is presentational. App owns the data and every network call; Landing
 * receives values and callbacks and renders them. Keeping the fetch out of here is what
 * lets the same components be driven by fixtures in a demo without a backend.
 */

import type { ProtocolCard } from '../types';
import { UploadZone } from '../components/UploadZone';
import { HistoryList } from '../components/HistoryList';
import './Landing.css';

export interface LandingProps {
  /** The history list, already ordered by the server. */
  protocols: ProtocolCard[];
  /**
   * Optional because App resolves the bootstrap fetch before it renders any screen at
   * all — by the time Landing exists, `protocols` is already the real list. The prop
   * stays on the interface so a future caller that streams the history in can still
   * drive the skeleton, but requiring it would force every caller to pass a constant
   * `false`.
   */
  isLoading?: boolean | undefined;
  onOpen: (id: string) => void;
  onDelete: (id: string) => void | Promise<void>;
  /** Rejects with the server's error so UploadZone can show it in place. */
  onImport: (file: File) => void | Promise<void>;
  /** Importable extensions, straight from `GET /api/bootstrap`. */
  uploadExtensions?: readonly string[] | undefined;
  onCreateBlank: () => void | Promise<void>;
}

export function Landing({
  protocols,
  isLoading = false,
  onOpen,
  onDelete,
  onImport,
  onCreateBlank,
  uploadExtensions,
}: LandingProps) {
  return (
    <div className="landing">
      <div className="landing__container">
        <header className="landing__header">
          <p className="caps landing__eyebrow">Будь здоров · Ингосстрах</p>
          <h1 className="landing__title">Контроль качества медицинской документации</h1>
          <p className="landing__lede">
            ИИ проверяет протокол приёма по семи критериям, отмечает дефекты в тексте и
            считает итоговый балл. Окончательное решение остаётся за специалистом.
          </p>
        </header>

        <UploadZone
          onImport={onImport}
          onCreateBlank={onCreateBlank}
          extensions={uploadExtensions}
        />

        <HistoryList
          protocols={protocols}
          isLoading={isLoading}
          onOpen={onOpen}
          onDelete={onDelete}
        />
      </div>
    </div>
  );
}

export default Landing;
