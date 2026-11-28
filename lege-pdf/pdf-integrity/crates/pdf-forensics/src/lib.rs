//! `pdf-forensics`: interprets `pdf-read` facts into the audit report, findings and evidence.
//! Two load-bearing rules: no numeric score (findings are categorical, the verdict is a named
//! [`Disposition`]); no silent gaps (an unreachable fact is [`Availability::Unavailable`] with a
//! reason, uncomputed sections go in [`DocumentFacts::pending`], and a finding may not rest on a
//! fact its [`AnalysisMode`] could not reach), so an encrypted or half-built audit never looks clean.

mod byterange;
mod changes;
pub mod corpus;
mod digest;
mod docmdp;
mod document;
mod evidence;
mod findings;
mod hashes;
mod intake;
mod occlusion;
mod overlays;
mod replay;
mod report;
mod representation;
mod revision_diff;
mod revisions;
mod roles;

pub use byterange::{SIGNATURE_BYTE_RANGE_INVALID, check_signature_byte_ranges};
pub use digest::{
    CertificateFacts, DigestValidity, IssuerChainFacts, IssuerLinkFacts, SIGNATURE_DIGEST_MISMATCH,
    SignatureDigestFacts, SignerDigestFacts, TimeValidity, TimestampStatus, TrustStatus,
    check_signature_digests, verify_signature_digest,
};
pub use docmdp::{
    DOCMDP_POLICY_VIOLATION, POST_SIGNATURE_REVISION, PostSignatureChange,
    check_post_signature_policies, post_signature_changes,
};
pub use document::{
    AnnotationFacts, AnnotationIdentityFacts, AuxiliarySectionFacts, BoundaryConfidence,
    ByteRangeSpan, ByteRangeValidity, CompileOutcome, DocMdpPermission, DocMdpPolicyFacts,
    DocumentFacts, EditMarkerFacts, EncryptionFacts, FeatureFacts, FieldMdpAction,
    FieldMdpPolicyFacts, FileIdentity, FontFacts, HeaderFacts, ImageFacts, LineageFacts,
    LinearizationFacts, LogicalRevisionFacts, MetadataFacts, ObjectChangeFacts, ObjectChangeKind,
    ObjectLocationFacts, ObjectRole, OpenState, PageEditMarkers, PageFacts, PageRepresentation,
    ParseAssessment, PendingSection, RevisionHistoryFacts, SignatureFacts, SignatureInventoryFacts,
    XmpHistoryEventFacts, XmpLineageFacts, XrefEntryCounts, XrefSectionKind,
};
pub use evidence::{
    AnnotationMode, ChangedRegion, EvidenceError, EvidenceOptions, EvidenceRender, RenderDiff,
    diff_renders, encode_png, highlight_changed_regions, render_bytes_evidence,
    render_page_evidence, write_png,
};
pub use findings::{AuditEvidence, collect_evidence, decide_disposition, write_evidence_pngs};
pub use intake::{audit_bytes, audit_bytes_with_evidence};
pub use occlusion::{
    OcclusionKind, OcclusionOptions, OcclusionOutcome, PAGE_CONTENT_COVERS_TEXT, PageOcclusion,
    RASTER_PATCH_ON_VECTOR_PAGE, SkippedOcclusionPage, detect_flattened_occlusion,
};
pub use overlays::{
    AnnotationOverlay, EXPLICIT_ANNOTATION_OVER_TEXT, OverlayOptions, OverlayOutcome,
    SkippedOverlayPage, detect_annotation_overlays,
};
pub use replay::{ReplayError, open_revision};
pub use report::{
    AnalysisMode, AuditReport, Availability, CAVEAT, Disposition, EvidenceStrength, Finding,
    FindingCode, SCHEMA_VERSION, SchemaViolation, UnavailableReason,
};
pub use revision_diff::{
    RevisionTextChange, RevisionTextDiffOptions, RevisionTextDiffOutcome, SkippedRevisionPair,
    TEXT_CHANGED_BETWEEN_REVISIONS, diff_revision_text,
};
pub use revisions::group_revisions;
