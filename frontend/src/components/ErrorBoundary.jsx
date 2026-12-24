// ==========================================
// File: frontend/src/components/ErrorBoundary.jsx
// Role: React component for UI rendering.
// Input Data: Props (data and callbacks).
// Output Data: JSX markup.
// Dependencies: react, ./ErrorBoundary.css
// Notes: Presentation-focused component.
// ==========================================

import React, { Component } from 'react';
import './ErrorBoundary.css';

/**
 * ErrorBoundary.jsx
 * -----------------
 * Purpose: Catch runtime errors in descendants and show fallback UI.
 * Fixed: Ensured all JSX is properly closed and imports are valid to prevent 500 compilation errors.
 */

class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null, errorInfo: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error, errorInfo: null };
  }

  componentDidCatch(error, errorInfo) {
    this.setState({ error, errorInfo });
    console.error("ErrorBoundary caught an error", error, errorInfo);
    // Recover once per tab from a stale deployment chunk; never loop on failure.
    if (/MIME type|dynamically imported module|Importing a module script failed|ChunkLoadError|Loading chunk/i.test(String(error))) {
      try {
        const key = 'nfl-predict:chunk-recovery';
        if (!sessionStorage.getItem(key)) {
          sessionStorage.setItem(key, '1');
          window.location.reload();
        }
      } catch {
        // Manual retry remains available when storage is disabled.
      }
    }
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="error-boundary-container">
          <h2>Something went wrong.</h2>
          <button type="button" onClick={() => window.location.reload()}>Reload app</button>
          {this.state.error && (
            <div className="error-summary">
              <strong>Error:</strong> {this.state.error.toString()}
            </div>
          )}
          {this.state.errorInfo && (
            <details style={{ whiteSpace: 'pre-wrap' }}>
              {this.state.errorInfo.componentStack}
            </details>
          )}
        </div>
      );
    }
    return this.props.children;
  }
}

export default ErrorBoundary;
