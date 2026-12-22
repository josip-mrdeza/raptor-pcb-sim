use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use thiserror::Error;

/// Returned when a background task observes cooperative cancellation.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
#[error("operation cancelled by user")]
pub struct CancelledError;

/// Thread-safe cooperative cancellation flag shared across UI and worker threads.
#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    flag: Arc<AtomicBool>,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }

    pub fn check(&self) -> Result<(), CancelledError> {
        if self.is_cancelled() {
            Err(CancelledError)
        } else {
            Ok(())
        }
    }
}

/// Progress update emitted from background jobs to the UI status bar.
#[derive(Debug, Clone)]
pub struct JobProgress {
    pub stage: String,
    pub fraction: f32,
    pub detail: String,
    /// Optional estimated seconds remaining until completion (`None` while calibrating).
    pub eta_seconds: Option<f32>,
}

impl JobProgress {
    pub fn new(stage: impl Into<String>, fraction: f32, detail: impl Into<String>) -> Self {
        Self {
            stage: stage.into(),
            fraction: fraction.clamp(0.0, 1.0),
            detail: detail.into(),
            eta_seconds: None,
        }
    }

    pub fn with_eta(mut self, eta_seconds: Option<f32>) -> Self {
        self.eta_seconds = eta_seconds.filter(|s| s.is_finite() && *s >= 0.0);
        self
    }
}
