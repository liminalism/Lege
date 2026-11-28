//! Neutral document facts as they appear in a report; interpretation belongs in `crate::report`.
//! Sections this build cannot compute yet are listed in `DocumentFacts::pending`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::report::Availability;

/// The file as bytes, independent of anything it claims about itself.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileIdentity {
    /// Lowercase hex SHA-256 of the entire file.
    pub sha256: String,
    /// Size in bytes.
    pub size_bytes: u64,
}

/// Whether the document opened, and at what cost.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenState {
    /// Opened with no repair of any kind.
    Clean,
    /// Opened only after structural repair.
    Recovered,
    /// Did not open.
    Failed {
        /// The error, rendered.
        error: String,
    },
}

/// The parse assessment: how much of what follows can be trusted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParseAssessment {
    /// Whether the document opened, and how.
    pub state: OpenState,
    /// Every repair performed, in the order performed.
    pub recovery_events: Vec<String>,
    /// The xref was rebuilt by a full object scan — the heaviest repair, and the one that invalidates revision-history claims.
    pub xref_rebuilt: bool,
    /// Number of xref sections found.
    pub xref_section_count: usize,
}

impl ParseAssessment {
    /// Whether any claim resting on this parse is resting on repaired structure.
    #[must_use]
    pub fn rests_on_recovered_structure(&self) -> bool {
        !self.recovery_events.is_empty()
    }
}

/// How one xref section was encoded in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum XrefSectionKind {
    /// A classic `xref` table followed by a `trailer` dictionary.
    Classic,
    /// A `/Type /XRef` cross-reference stream (its own dictionary is the trailer).
    Stream,
}

/// How many entries of each location kind one xref section declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct XrefEntryCounts {
    /// Every entry the section declared.
    pub total: u32,
    /// Entries claiming an uncompressed object at a file offset.
    pub live: u32,
    /// Entries claiming an object-stream member.
    pub compressed: u32,
    /// Free entries.
    pub free: u32,
}

/// One auxiliary `/XRefStm` section grouped into a logical revision: part of the same user-visible save as its classic table, never a save of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuxiliarySectionFacts {
    /// Header-relative file offset of the auxiliary stream.
    pub offset: u64,
    /// How the section was encoded: always [`XrefSectionKind::Stream`] for `/XRefStm`, reported rather than assumed.
    pub kind: XrefSectionKind,
    /// How many entries the auxiliary section declared, by location kind.
    pub entry_counts: XrefEntryCounts,
}

/// How firmly a revision's byte range is anchored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryConfidence {
    /// Exactly one valid `startxref` names the section's offset and its `%%EOF` follows; the section parsed cleanly and its `/Prev` linkage reaches only walked sections.
    High,
    /// The range is anchored but something weakens it: the section parsed with repair, several `startxref`s name the same offset, or the section's `/Prev` names a section that was never walked.
    Reduced,
    /// No valid `startxref` names the section's offset, so the revision end is not established.
    Low,
}

/// One user-visible save of the document: the set of xref sections that together represent a single incremental update.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogicalRevisionFacts {
    /// Chronological index: 0 is the oldest save.
    pub index: u32,
    /// Header-relative file offset of the primary xref section (the `startxref`/`/Prev` value that led here).
    pub section_offset: u64,
    /// How the primary section was encoded.
    pub section_kind: XrefSectionKind,
    /// How many entries the primary section declared, by location kind.
    pub entry_counts: XrefEntryCounts,
    /// Auxiliary `/XRefStm` sections grouped into this save.
    pub auxiliary_sections: Vec<AuxiliarySectionFacts>,
    /// Absolute source offset where this save's bytes start: the previous revision's end, or zero for the oldest.
    pub start: Option<u64>,
    /// Absolute source offset one past the paired `%%EOF`'s final `F`.
    pub end: Option<u64>,
    /// How firmly [`Self::start`] and [`Self::end`] are anchored.
    pub boundary_confidence: BoundaryConfidence,
    /// Why confidence is not [`BoundaryConfidence::High`].
    pub boundary_note: Option<String>,
    /// Every object this save's member sections declared, classified against the previous save, in ascending object-number order.
    #[serde(default)]
    pub changes: Vec<ObjectChangeFacts>,
}

/// How one member object of a logical revision relates to the previous save's view of the same object number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectChangeKind {
    /// The number was never declared before, and this save declares it live.
    Added,
    /// The number was declared before, and this save declares it live at a different location, under a different generation, or — for an object-stream member whose container changed — with different stored bytes.
    Redefined,
    /// This save declares the number free: a deletion if it was live, otherwise a first free declaration.
    Freed,
    /// The number was declared before with the same generation and the same location, and — where the bytes could be compared — the same stored bytes.
    RepeatedIdentically,
}

/// Where one revision member claims its object lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectLocationFacts {
    /// An uncompressed object at this header-relative file offset.
    Offset(u64),
    /// A compressed member of an object stream.
    InObjectStream {
        /// Object number of the containing `/Type /ObjStm` stream.
        container: u32,
        /// Zero-based index within the container.
        index: u32,
    },
    /// A free entry: the save declares the number free.
    Free,
}

/// The role one object plays in the document, as seen through the latest revision's resolved structure: page tree, resources, annotations, form fields, and metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectRole {
    /// A page dictionary.
    Page,
    /// A page content stream.
    Contents,
    /// A font dictionary reached through page resources or a compiled page.
    Font,
    /// An image XObject reached through page resources or a compiled page.
    Image,
    /// An annotation dictionary.
    Annotation,
    /// A signature form field or its signature value dictionary.
    Signature,
    /// The `/Info` dictionary or the XMP `/Metadata` stream.
    Metadata,
    /// Resolved, and none of the above: catalog, page tree nodes, cross-reference streams, object-stream containers, form fields, and everything else structural.
    Other,
    /// Could not be determined: the role walk needs a resolved document, which a structure-only run does not have; or the declared identity has no live definition in the latest view (freed) or did not resolve.
    Unknown,
}

/// One member object of a logical revision, classified against the previous save.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObjectChangeFacts {
    /// The declared identity as `N G R`.
    pub object: String,
    /// How this save's declaration relates to the previous save's.
    pub change: ObjectChangeKind,
    /// Where this save claims the object lives.
    pub location: ObjectLocationFacts,
    /// Lowercase hex SHA-256 over the object's bytes as stored: the exact `N G obj … endobj` span for an uncompressed object, or the member's value bytes as stored in its (decoded) container stream.
    pub raw_sha256: Option<String>,
    /// Lowercase hex SHA-256 over the shallow canonical form of the value this save declares: dictionaries with keys sorted, references by identity, streams with framing keys (`/Length`, `/Filter`, `/DecodeParms`) excluded and bodies decoded.
    pub semantic_sha256: Option<String>,
    /// The role the object plays in the document's latest view.
    pub role: ObjectRole,
    /// Zero-based pages the object serves in the latest view, ascending: a page dictionary serves itself, content and annotation objects serve their page, fonts and images serve the pages whose resources reach them.
    pub pages: Vec<u32>,
}

/// The document's save history: logical revisions oldest first.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct RevisionHistoryFacts {
    /// One entry per user-visible save, oldest first.
    pub revisions: Vec<LogicalRevisionFacts>,
    /// Header-relative offsets of xref sections excluded as linearization first-page stubs.
    pub linearization_stubs: Vec<u64>,
    /// The reverse object-to-page map: every `N G R` classified in any revision, each with the union of the pages it serves in the latest view, ascending.
    #[serde(default)]
    pub object_pages: BTreeMap<String, Vec<u32>>,
}

/// What the `/Encrypt` dictionary declares.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncryptionFacts {
    /// `/V` — algorithm version.
    pub version: i64,
    /// `/R` — standard-handler revision.
    pub revision: i64,
    /// Human name of the method, e.g. "AES-256".
    pub method: String,
    /// Whether the empty user password genuinely validates against `/U`.
    pub user_password_empty: bool,
}

/// Document-level feature flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureFacts {
    /// An `/AcroForm` is present.
    pub has_acroform: bool,
    /// XFA form data is present.
    pub has_xfa: bool,
    /// Document-level JavaScript is present.
    pub has_javascript: bool,
    /// An outline tree is present.
    pub has_outlines: bool,
    /// Optional content (layers) is present.
    pub has_optional_content: bool,
    /// Objects are stored in object streams.
    pub uses_object_streams: bool,
    /// The name tree carries `/EmbeddedFiles` — there are file attachments.
    pub has_embedded_files: bool,
}

/// One annotation's declared identity: where it lives and what it says about itself.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AnnotationIdentityFacts {
    /// Zero-based page index carrying this annotation.
    pub page: u32,
    /// Backing annotation dictionary as `N G R`; `None` for a direct inline annotation dictionary.
    pub object: Option<String>,
    /// `/Subtype`, e.g. `Text`.
    pub subtype: Option<String>,
    /// `/Contents` text, decoded lossy.
    pub contents: Option<String>,
    /// `/NM` annotation name: the writer-assigned identifier meant to be unique within the document.
    pub name: Option<String>,
    /// `/M` last-modification date, verbatim and unparsed.
    pub modified: Option<String>,
    /// `/CreationDate`, verbatim and unparsed.
    pub creation_date: Option<String>,
    /// `/T` text label — for markup annotations, the author.
    pub author: Option<String>,
    /// `/Subj` subject: a short description of the annotation.
    pub subject: Option<String>,
    /// `/IT` intent name (e.g. `FreeTextTypewriter`), as authored.
    pub intent: Option<String>,
}

/// Annotation counts by `/Subtype`, plus the identity each annotation declares.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct AnnotationFacts {
    /// How many of each `/Subtype`.
    pub count_per_subtype: BTreeMap<String, u32>,
    /// Every annotation in page order, with the identity it declares.
    pub annotations: Vec<AnnotationIdentityFacts>,
}

impl AnnotationFacts {
    /// Total annotations across all subtypes.
    #[must_use]
    pub fn total(&self) -> u32 {
        self.count_per_subtype.values().sum()
    }
}

/// The `%PDF` header and where it was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeaderFacts {
    /// Major version, e.g. 1 in `%PDF-1.7`.
    pub major: u8,
    /// Minor version, e.g. 7 in `%PDF-1.7`.
    pub minor: u8,
    /// Bytes of leading garbage before `%PDF`; offsets in this report are header-relative.
    pub header_offset: u64,
}

/// Whether the file is linearized (fast-web-view).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinearizationFacts {
    /// The first object is a valid `/Linearized` parameter dictionary.
    pub linearized: bool,
}

/// One `xmpMM:History` entry: a save, print or conversion the writer recorded.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct XmpHistoryEventFacts {
    /// `stEvt:action`, e.g. `created`, `saved`, `converted`.
    pub action: Option<String>,
    /// `stEvt:when` — the claimed timestamp, verbatim and unparsed.
    pub when: Option<String>,
    /// `stEvt:softwareAgent` — the tool, as it named itself.
    pub software_agent: Option<String>,
    /// `stEvt:changed` — which parts the writer says changed.
    pub changed: Option<String>,
    /// `stEvt:instanceID` — the instance this event produced.
    pub instance_id: Option<String>,
}

/// The `xmpMM` media-management properties, when the packet carries any.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct XmpLineageFacts {
    /// `xmpMM:DocumentID` — stable across the edit history.
    pub document_id: Option<String>,
    /// `xmpMM:InstanceID` — changes on every save.
    pub instance_id: Option<String>,
    /// `xmpMM:OriginalDocumentID`.
    pub original_document_id: Option<String>,
    /// `stRef:documentID` inside `xmpMM:DerivedFrom`.
    pub derived_from_document_id: Option<String>,
    /// `stRef:instanceID` inside `xmpMM:DerivedFrom`.
    pub derived_from_instance_id: Option<String>,
    /// `xmpMM:History`, in document order.
    pub history: Vec<XmpHistoryEventFacts>,
}

/// `/Info` and XMP. Needs an open document: `/Info` strings and the XMP stream body are encrypted like anything else.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MetadataFacts {
    /// Every `/Info` entry with a string value, including non-standard keys.
    pub info: BTreeMap<String, String>,
    /// Whether the catalog carries an XMP `/Metadata` stream.
    pub has_xmp_metadata: bool,
    /// The media-management properties inside that stream.
    pub xmp: Option<XmpLineageFacts>,
}

/// What the document says about its own identity and descent.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LineageFacts {
    /// Lowercase hex of the permanent trailer `/ID[0]`, if present.
    pub id_permanent: Option<String>,
    /// Lowercase hex of the changing trailer `/ID[1]`, if present.
    pub id_changing: Option<String>,
    /// `/Info` and XMP presence, when the document opened.
    pub metadata: Availability<MetadataFacts>,
}

/// Strict classification of a signature's `/ByteRange` against the original file bytes, as assessed by the fact layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ByteRangeValidity {
    /// Well-formed and spanning the whole file.
    Valid,
    /// Well-formed but leaving file bytes uncovered.
    GapContaining,
    /// A pair reaches past the end of the file.
    Truncated,
    /// Pairs overlap or run out of order.
    Overlapping,
    /// Wrong shape: fewer than four numbers, an odd count, a negative value, or a non-integer entry.
    Malformed,
}

/// One claimed covered run of a `/ByteRange`, in absolute source positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteRangeSpan {
    /// Absolute source offset where the covered run starts.
    pub offset: u64,
    /// Length of the covered run in bytes.
    pub length: u64,
}

/// A DocMDP permission level: what later changes a certification signature allows (ISO 32000 Table 254).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DocMdpPermission {
    /// `/P 1`: no changes are permitted after signing.
    NoChanges,
    /// `/P 2`: only filling in forms, instantiating page templates, and signing are permitted.
    FormFillAndSign,
    /// `/P 3`: as [`Self::FormFillAndSign`], plus creating, deleting, and modifying annotations.
    FormFillSignAndAnnotate,
}

impl DocMdpPermission {
    /// The meaning of a verbatim `/P` value, or `None` when it is outside the specified 1–3.
    #[must_use]
    pub const fn from_p(p: i64) -> Option<Self> {
        match p {
            1 => Some(Self::NoChanges),
            2 => Some(Self::FormFillAndSign),
            3 => Some(Self::FormFillSignAndAnnotate),
            _ => None,
        }
    }
}

/// A DocMDP certification policy, exactly as the signature reference states it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocMdpPolicyFacts {
    /// Verbatim `/P` from the DocMDP transform parameters.
    pub p: Option<i64>,
    /// The meaning of [`Self::p`]; None when `/P` is absent or outside 1-3 (unestablished, not permissive).
    pub permission: Option<DocMdpPermission>,
}

/// Which form fields a FieldMDP lock applies to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldMdpAction {
    /// Every form field is locked.
    All,
    /// Exactly the listed fields are locked.
    Include,
    /// Every field except the listed ones is locked.
    Exclude,
}

impl FieldMdpAction {
    /// The meaning of a verbatim `/Action` name, or `None` when it is not one of the three specified names.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "All" => Some(Self::All),
            "Include" => Some(Self::Include),
            "Exclude" => Some(Self::Exclude),
            _ => None,
        }
    }
}

/// A FieldMDP lock policy, exactly as the signature reference states it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldMdpPolicyFacts {
    /// Verbatim `/P` from the FieldMDP transform parameters, when present.
    pub p: Option<i64>,
    /// Verbatim `/Action`; None when absent or unrecognized (the lock set is unestablished, not empty).
    pub action: Option<FieldMdpAction>,
    /// Verbatim `/Fields`: the qualified field names the action applies to.
    pub fields: Option<Vec<String>>,
}

/// One signature field and the bytes it covers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignatureFacts {
    /// The field's `/T` name.
    pub field_name: Option<String>,
    /// Backing field dictionary as `N G R`; `None` for a direct inline field.
    #[serde(default)]
    pub field_object: Option<String>,
    /// The `/V` signature value dictionary as `N G R`; `None` for a direct inline value.
    #[serde(default)]
    pub value_object: Option<String>,
    /// `/Filter` — the handler that produced the signature.
    pub filter: Option<String>,
    /// `/SubFilter` — the signature encoding.
    pub sub_filter: Option<String>,
    /// `/M`, the claimed signing time, verbatim and unparsed: a signer's claim, not an observation.
    pub signed_at: Option<String>,
    /// `/ByteRange`, verbatim.
    pub byte_range: Vec<i64>,
    /// Whether `/ByteRange` spans the entire file.
    pub covers_whole_file: bool,
    /// Strict classification of `/ByteRange` against the original file bytes: shape, ordering, and bounds.
    pub byte_range_validity: ByteRangeValidity,
    /// The claimed covered runs, in `/ByteRange` order.
    pub covered_ranges: Vec<ByteRangeSpan>,
    /// The M2 logical revision that introduced the signature: the oldest save whose member sections declare the `/V` value object (or the field, when the value object is direct or unknown).
    pub revision: Option<u32>,
    /// Whether the last covered byte ends exactly at the introducing revision's `%%EOF` — allowing whitespace (the trailing newline a writer emits after the marker) between the marker's end and the range's end.
    pub ends_at_revision_end: Option<bool>,
    /// The DocMDP certification policy from the signature's `/Reference` array.
    pub docmdp: Option<DocMdpPolicyFacts>,
    /// The FieldMDP lock policy from the signature's `/Reference` array.
    pub fieldmdp: Option<FieldMdpPolicyFacts>,
    /// M4 CMS digest report over [`Self::covered_ranges`].
    #[serde(default)]
    pub crypto: Option<crate::digest::SignatureDigestFacts>,
}

/// Signature fields found in the `/AcroForm`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SignatureInventoryFacts {
    /// Every signed `/FT /Sig` field.
    pub signatures: Vec<SignatureFacts>,
    /// Signature fields with no `/V` — ordinary in a blank form.
    pub unsigned_fields: u32,
}

/// How a page is painted, derived from the fact layer's metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PageRepresentation {
    /// Visible text and/or vector paths; images, if any, are decorative.
    Vector,
    /// One or more images dominate the page and nothing visible is drawn on top — the PDF-Verse / scan-without-OCR case.
    RasterOnly,
    /// A dominating image plus an invisible text layer (typically `Tr 3`).
    RasterWithTextLayer,
    /// Substantial image coverage and visible vector content together.
    Mixed,
    /// The content stream compiled and painted nothing.
    Blank,
    /// The content stream did not compile, so no label is honest.
    Unknown,
}

/// One font resource the document used.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FontFacts {
    /// Resource name it was reached through (`F1`).
    pub resource_name: String,
    /// Backing font dictionary as `N G R`, when the resource resolved.
    pub object: Option<String>,
    /// `/Subtype`.
    pub subtype: String,
    /// `/BaseFont`.
    pub base_font: String,
    /// An embedded outline program was present and usable.
    pub embedded: bool,
}

/// One image XObject or inline image the document used.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageFacts {
    /// Backing object as `N G R`; `None` for an inline image.
    pub object: Option<String>,
    /// Sample width in pixels.
    pub width: u32,
    /// Sample height in pixels.
    pub height: u32,
    /// `/BitsPerComponent`.
    pub bits_per_component: u8,
    /// `/ImageMask true`.
    pub is_mask: bool,
    /// Filter names in application order.
    pub filters: Vec<String>,
}

/// One interactive-edit marker: a marked-content span whose tag belongs to the `/TouchUp_*` family Acrobat's Edit Text tool leaves behind.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditMarkerFacts {
    /// Tag name as written, without the leading slash (e.g. `"TouchUp_TextEdit"`).
    pub tag: String,
    /// Byte offset of the opening `BMC`/`BDC` keyword in the page's concatenated decoded content stream.
    pub open_offset: usize,
    /// Byte offset of the closing `EMC` keyword in that same stream, or `None` when the stream ended with the span still open.
    pub close_offset: Option<usize>,
    /// Union of the enclosed text runs' boxes, in thousandths of a point (`[x0, y0, x1, y1]`, normalized), or `None` when the span enclosed no text runs.
    pub bbox: Option<[i64; 4]>,
}

/// The edit markers found on one page.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageEditMarkers {
    /// Zero-based page index.
    pub page: u32,
    /// Every `/TouchUp_*` span on the page, in document order.
    pub markers: Vec<EditMarkerFacts>,
}

/// Whether a page's content stream compiled.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompileOutcome {
    /// Compiled cleanly.
    Ok {
        /// Number of content-stream operators.
        op_count: usize,
    },
    /// Compiled, but only with repairs along the way.
    Degraded {
        /// Number of content-stream operators.
        op_count: usize,
        /// What had to be repaired.
        detail: String,
    },
    /// Did not compile.
    Failed {
        /// The error, rendered.
        error: String,
    },
}

/// One page's facts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageFacts {
    /// Zero-based page index.
    pub index: u32,
    /// Whether a `/MediaBox` is genuinely present rather than defaulted.
    pub media_box_present: bool,
    /// Whether the content stream compiled.
    pub compile: CompileOutcome,
    /// How the page is painted; Unknown when compile failed, so a failed page cannot read as blank.
    pub representation: PageRepresentation,
    /// Show-text runs interned on the page, visible or not.
    pub text_runs: u32,
    /// Runs that paint.
    pub visible_text_runs: u32,
    /// Distinct font resources referenced by those runs.
    pub fonts: u32,
    /// Image XObjects and inline images interned on the page.
    pub images: u32,
    /// `Fill` / `Stroke` / `FillStroke` operators.
    pub path_paints: u32,
    /// Sum of non-mask image placement areas, in basis points of the crop box (10_000 = painted area equals the page).
    pub image_coverage_bps: u16,
    /// Effective DPI of the largest-coverage non-mask placement.
    pub effective_dpi: Option<u32>,
}

/// A section M1 requires that this build cannot yet compute.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingSection {
    /// Stable name of the missing section.
    pub section: String,
    /// What has to happen before it can be computed.
    pub blocked_on: String,
}

impl PendingSection {
    /// Note a missing section.
    pub fn new(section: impl Into<String>, blocked_on: impl Into<String>) -> Self {
        Self {
            section: section.into(),
            blocked_on: blocked_on.into(),
        }
    }
}

/// Everything the audit determined about the document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocumentFacts {
    /// The file as bytes.
    pub identity: FileIdentity,
    /// How the document parsed.
    pub parse: ParseAssessment,
    /// The document's save history, oldest first.
    pub revisions: Availability<RevisionHistoryFacts>,
    /// The `%PDF` header.
    pub header: Availability<HeaderFacts>,
    /// Whether the file is linearized.
    pub linearization: Availability<LinearizationFacts>,
    /// What the document declares about its own identity and descent.
    pub lineage: LineageFacts,
    /// Signature fields and the byte ranges they cover.
    pub signatures: Availability<SignatureInventoryFacts>,
    /// The `/Encrypt` declaration, or `None` for an unencrypted document.
    pub encryption: Availability<Option<EncryptionFacts>>,
    /// Document-level feature flags.
    pub features: Availability<FeatureFacts>,
    /// Annotation counts by subtype.
    pub annotations: Availability<AnnotationFacts>,
    /// Per-page facts.
    pub pages: Availability<Vec<PageFacts>>,
    /// Distinct font resources referenced by any compiled page.
    pub fonts: Availability<Vec<FontFacts>>,
    /// Distinct image XObjects (plus every inline image) referenced by any compiled page.
    pub images: Availability<Vec<ImageFacts>>,
    /// Per-page interactive-edit markers (`/TouchUp_*` marked-content spans).
    pub edit_markers: Availability<Vec<PageEditMarkers>>,
    /// M1 sections this build cannot yet compute.
    pub pending: Vec<PendingSection>,
}
