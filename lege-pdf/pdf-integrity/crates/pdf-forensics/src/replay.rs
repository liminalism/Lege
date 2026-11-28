//! Opening the document as it stood at one revision's end (a prefix of the file). A revision whose
//! end was never established refuses to replay rather than opening a guessed prefix.

use std::fmt;
use std::sync::Arc;

use exprim::document::{DocumentLimits, DocumentSnapshot};
use exprim::source::{OwnedBytesSource, PdfSource, PrefixSource};

use crate::document::LogicalRevisionFacts;

/// Why a historical revision could not be replayed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplayError {
    /// The revision's end is not established — no valid `startxref` names its section — so there is no prefix known to hold exactly that save.
    NoEstablishedEnd {
        /// Chronological index of the revision that cannot be replayed.
        index: u32,
    },
    /// The prefix at the revision's end did not open.
    OpenFailed {
        /// The open error, rendered.
        error: String,
    },
}

impl fmt::Display for ReplayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReplayError::NoEstablishedEnd { index } => write!(
                f,
                "revision {index} has no established end and cannot be replayed"
            ),
            ReplayError::OpenFailed { error } => {
                write!(f, "revision prefix did not open: {error}")
            }
        }
    }
}

impl std::error::Error for ReplayError {}

/// Open the document as it stood at the end of `revision`.
pub fn open_revision(
    bytes: &[u8],
    revision: &LogicalRevisionFacts,
    password: Option<&str>,
) -> Result<DocumentSnapshot, ReplayError> {
    let Some(end) = revision.end else {
        return Err(ReplayError::NoEstablishedEnd {
            index: revision.index,
        });
    };
    let full: Arc<dyn PdfSource> = Arc::new(OwnedBytesSource::new(bytes.to_vec()));
    let prefix: Arc<dyn PdfSource> = Arc::new(PrefixSource::new(full, end));
    DocumentSnapshot::open_with_password(prefix, DocumentLimits::default(), password).map_err(
        |err| ReplayError::OpenFailed {
            error: err.to_string(),
        },
    )
}
