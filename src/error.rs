//! Shared error type for kalws.

use thiserror::Error;

/// Errors that can stop a kalws command.
#[derive(Debug, Error)]
pub enum KalwsError {
    #[error("{0}")]
    Message(String),

    #[error(transparent)]
    Candle(#[from] candle_core::Error),

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error(transparent)]
    Json(#[from] serde_json::Error),

    #[error(transparent)]
    Anyhow(#[from] anyhow::Error),
}

impl KalwsError {
    /// Build a simple message error.
    pub fn msg(text: impl Into<String>) -> Self {
        Self::Message(text.into())
    }
}

pub type Result<T> = std::result::Result<T, KalwsError>;
