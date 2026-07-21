/**
 * Entry point. Nothing but mounting happens here — every decision the application
 * makes lives in `App`.
 *
 * `StrictMode` stays on in development even though it double-invokes effects, because
 * that double invocation is exactly what catches the two bugs this app is most prone
 * to: an autosave timer that is scheduled and never cleared, and an in-flight analysis
 * request that is not aborted when its component remounts. Both hooks are written to
 * survive it.
 */

import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';

import App from './App';
import './index.css';

const container = document.getElementById('root');

if (container === null) {
  // Not a recoverable state: index.html and this file ship together, so a missing
  // #root means the HTML shell was replaced by something else entirely. Failing loudly
  // beats a blank page with a silent console.
  throw new Error('Не найден корневой элемент #root — проверьте index.html.');
}

createRoot(container).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
