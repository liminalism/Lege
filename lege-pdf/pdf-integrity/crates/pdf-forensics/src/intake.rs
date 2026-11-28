//! Turning a file into a report: translation of `pdf-read` facts, plus how much of the document
//! this run could see.

use std::sync::Arc;

use exprim::doctor::{CompileStatus, DocumentReport, OpenOutcome};
use exprim::document::{DocumentLimits, DocumentSnapshot};
use exprim::source::{OwnedBytesSource, PdfSource};

use crate::document::{
    AnnotationFacts, AnnotationIdentityFacts, ByteRangeSpan, ByteRangeValidity, CompileOutcome,
    DocMdpPermission, DocMdpPolicyFacts, DocumentFacts, EditMarkerFacts, EncryptionFacts,
    FeatureFacts, FieldMdpAction, FieldMdpPolicyFacts, FileIdentity, FontFacts, HeaderFacts,
    ImageFacts, LineageFacts, LinearizationFacts, MetadataFacts, OpenState, PageEditMarkers,
    PageFacts, PageRepresentation, ParseAssessment, PendingSection, RevisionHistoryFacts,
    SignatureFacts, SignatureInventoryFacts, XmpHistoryEventFacts, XmpLineageFacts,
};
use crate::findings::AuditEvidence;
use crate::report::{AnalysisMode, AuditReport, Availability, UnavailableReason};
use crate::representation;

/// Audit the bytes of a PDF; never fails or panics, even on non-PDFs, and audits encrypted input structurally without a password.
#[must_use]
pub fn audit_bytes(bytes: &[u8], password: Option<&str>) -> AuditReport {
    audit_bytes_with_evidence(bytes, password).0
}

/// Audit the bytes of a PDF, plus the evidence behind the findings.
#[must_use]
pub fn audit_bytes_with_evidence(
    bytes: &[u8],
    password: Option<&str>,
) -> (AuditReport, AuditEvidence) {
    let identity = FileIdentity {
        sha256: hex_sha256(bytes),
        size_bytes: bytes.len() as u64,
    };

    let source: Arc<dyn PdfSource> = Arc::new(OwnedBytesSource::new(bytes.to_vec()));
    let report = exprim::doctor::examine_with_password(
        Arc::clone(&source),
        DocumentLimits::default(),
        password,
    );

    let facts = translate(bytes, &report, &source, password, identity);
    let mode = analysis_mode(&facts);

    let evidence = crate::findings::collect_evidence(bytes, password, &facts, mode);
    let findings = evidence.findings();
    let disposition = crate::findings::decide_disposition(&findings, &facts.pending);
    (
        AuditReport::new_with_facts(mode, disposition, findings, facts),
        evidence,
    )
}

fn analysis_mode(facts: &DocumentFacts) -> AnalysisMode {
    match facts.parse.state {
        OpenState::Clean | OpenState::Recovered => AnalysisMode::Full,
        OpenState::Failed { .. } => AnalysisMode::StructureOnly,
    }
}

fn translate(
    bytes: &[u8],
    report: &DocumentReport,
    source: &Arc<dyn PdfSource>,
    password: Option<&str>,
    identity: FileIdentity,
) -> DocumentFacts {
    let (state, recovery_events) = match &report.open {
        OpenOutcome::Ok => (OpenState::Clean, Vec::new()),
        OpenOutcome::Recovered { how } => (OpenState::Recovered, how.clone()),
        OpenOutcome::Failed { error } => (
            OpenState::Failed {
                error: error.clone(),
            },
            Vec::new(),
        ),
    };

    let parse = ParseAssessment {
        state,
        recovery_events,
        xref_rebuilt: report.xref.rebuilt,
        xref_section_count: report.xref.revision_count,
    };

    let opened = !matches!(parse.state, OpenState::Failed { .. });

    let encryption = report.encryption.as_ref().map(|e| EncryptionFacts {
        version: e.version,
        revision: e.revision,
        method: e.method.clone(),
        user_password_empty: e.user_password_empty,
    });

    let blocked_by = if encryption.is_some() {
        UnavailableReason::Encrypted
    } else {
        UnavailableReason::Unparseable
    };
    let blocked_detail = match &parse.state {
        OpenState::Failed { error } => error.clone(),
        _ => String::new(),
    };

    // Unopened with no /Encrypt read means unreadable structure: "not encrypted" would be a claim this run cannot make.
    let encryption = if opened || encryption.is_some() {
        Availability::available(encryption)
    } else {
        Availability::unavailable(UnavailableReason::Unparseable, blocked_detail.clone())
    };

    let (features, annotations, pages, fonts, images, edit_markers) = if opened {
        (
            Availability::available(FeatureFacts {
                has_acroform: report.features.has_acroform,
                has_xfa: report.features.has_xfa,
                has_javascript: report.features.has_javascript,
                has_outlines: report.features.has_outlines,
                has_optional_content: report.features.has_optional_content,
                uses_object_streams: report.features.uses_object_streams,
                has_embedded_files: report.features.has_embedded_files,
            }),
            Availability::available(AnnotationFacts {
                count_per_subtype: report.annotations.count_per_subtype.clone(),
                annotations: report
                    .annotations
                    .annotations
                    .iter()
                    .map(translate_annotation)
                    .collect(),
            }),
            Availability::available(report.pages.iter().map(translate_page).collect()),
            Availability::available(report.fonts.iter().map(translate_font).collect()),
            Availability::available(report.images.iter().map(translate_image).collect()),
            Availability::available(translate_edit_markers(&report.pages)),
        )
    } else {
        (
            Availability::unavailable(blocked_by.clone(), blocked_detail.clone()),
            Availability::unavailable(blocked_by.clone(), blocked_detail.clone()),
            Availability::unavailable(blocked_by.clone(), blocked_detail.clone()),
            Availability::unavailable(blocked_by.clone(), blocked_detail.clone()),
            Availability::unavailable(blocked_by.clone(), blocked_detail.clone()),
            Availability::unavailable(blocked_by.clone(), blocked_detail.clone()),
        )
    };

    let header = match &report.header {
        Some(h) => Availability::available(HeaderFacts {
            major: h.major,
            minor: h.minor,
            header_offset: h.header_offset,
        }),
        None => Availability::unavailable(
            UnavailableReason::Unparseable,
            "no %PDF header found in the file",
        ),
    };

    let linearization = if report.header.is_some() {
        Availability::available(LinearizationFacts {
            linearized: report.linearized,
        })
    } else {
        Availability::unavailable(UnavailableReason::Unparseable, blocked_detail.clone())
    };

    let revisions = if report.xref.sections.is_empty() {
        Availability::unavailable(blocked_by.clone(), blocked_detail.clone())
    // A rebuilt xref has no section structure: a revision claim would be a fabrication, so report a gap.
    } else if report.xref.rebuilt {
        Availability::unavailable(
            UnavailableReason::Ambiguous,
            "cross-reference table rebuilt by full object scan; original revision \
             membership cannot be established",
        )
    } else {
        let mut history =
            crate::revisions::group_revisions(&report.xref.sections, bytes, report.linearized);
        let snapshot = if opened {
            DocumentSnapshot::open_with_password(
                Arc::clone(source),
                DocumentLimits::default(),
                password,
            )
            .ok()
        } else {
            None
        };
        crate::changes::attach_changes(
            &mut history,
            crate::changes::ChangeInputs {
                sections: &report.xref.sections,
                bytes,
                header_offset: report.header.as_ref().map(|header| header.header_offset),
                linearized: report.linearized,
                fonts: &report.fonts,
                images: &report.images,
                snapshot: snapshot.as_ref(),
            },
        );
        Availability::available(history)
    };

    let lineage = LineageFacts {
        id_permanent: report.identity.id_permanent.clone(),
        id_changing: report.identity.id_changing.clone(),
        metadata: if opened {
            Availability::available(MetadataFacts {
                info: report.identity.info.clone(),
                has_xmp_metadata: report.identity.has_xmp_metadata,
                xmp: report.identity.xmp.as_ref().map(translate_xmp),
            })
        } else {
            Availability::unavailable(blocked_by.clone(), blocked_detail.clone())
        },
    };

    let mut signatures = if opened {
        let history = revisions.value();
        Availability::available(SignatureInventoryFacts {
            signatures: report
                .signatures
                .signatures
                .iter()
                .map(|signature| translate_signature(signature, history, bytes))
                .collect(),
            unsigned_fields: report.signatures.unsigned_fields,
        })
    } else {
        Availability::unavailable(blocked_by, blocked_detail)
    };
    if let Availability::Available { value } = &mut signatures {
        crate::digest::attach_crypto(bytes, password, value.signatures.as_mut_slice());
    }

    DocumentFacts {
        identity,
        parse,
        revisions,
        header,
        linearization,
        lineage,
        encryption,
        features,
        annotations,
        pages,
        fonts,
        images,
        edit_markers,
        signatures,
        pending: pending_sections(),
    }
}

fn translate_xmp(xmp: &exprim::doctor::XmpLineage) -> XmpLineageFacts {
    XmpLineageFacts {
        document_id: xmp.document_id.clone(),
        instance_id: xmp.instance_id.clone(),
        original_document_id: xmp.original_document_id.clone(),
        derived_from_document_id: xmp.derived_from_document_id.clone(),
        derived_from_instance_id: xmp.derived_from_instance_id.clone(),
        history: xmp
            .history
            .iter()
            .map(|e| XmpHistoryEventFacts {
                action: e.action.clone(),
                when: e.when.clone(),
                software_agent: e.software_agent.clone(),
                changed: e.changed.clone(),
                instance_id: e.instance_id.clone(),
            })
            .collect(),
    }
}

fn translate_annotation(annot: &exprim::doctor::AnnotationRecord) -> AnnotationIdentityFacts {
    AnnotationIdentityFacts {
        page: annot.page,
        object: annot.object.map(|id| id.to_string()),
        subtype: annot.subtype.clone(),
        contents: annot.contents.clone(),
        name: annot.name.clone(),
        modified: annot.modified.clone(),
        creation_date: annot.creation_date.clone(),
        author: annot.author.clone(),
        subject: annot.subject.clone(),
        intent: annot.intent.clone(),
    }
}

fn translate_signature(
    sig: &exprim::doctor::SignatureInfo,
    history: Option<&RevisionHistoryFacts>,
    bytes: &[u8],
) -> SignatureFacts {
    let covered_ranges: Vec<ByteRangeSpan> = sig
        .covered_ranges
        .iter()
        .map(|span| ByteRangeSpan {
            offset: span.offset,
            length: span.length,
        })
        .collect();
    let revision = history.and_then(|history| {
        crate::byterange::introducing_revision(
            sig.field_object.map(|id| id.number),
            sig.value_object.map(|id| id.number),
            history,
        )
    });
    let revision_end = revision.and_then(|index| {
        history.and_then(|history| {
            history
                .revisions
                .iter()
                .find(|revision| revision.index == index)
                .and_then(|revision| revision.end)
        })
    });
    SignatureFacts {
        field_name: sig.field_name.clone(),
        field_object: sig.field_object.map(|id| id.to_string()),
        value_object: sig.value_object.map(|id| id.to_string()),
        filter: sig.filter.clone(),
        sub_filter: sig.sub_filter.clone(),
        signed_at: sig.signed_at.clone(),
        byte_range: sig.byte_range.clone(),
        covers_whole_file: sig.covers_whole_file,
        byte_range_validity: match sig.byte_range_validity {
            exprim::doctor::ByteRangeValidity::Valid => ByteRangeValidity::Valid,
            exprim::doctor::ByteRangeValidity::GapContaining => ByteRangeValidity::GapContaining,
            exprim::doctor::ByteRangeValidity::Truncated => ByteRangeValidity::Truncated,
            exprim::doctor::ByteRangeValidity::Overlapping => ByteRangeValidity::Overlapping,
            exprim::doctor::ByteRangeValidity::Malformed => ByteRangeValidity::Malformed,
        },
        ends_at_revision_end: crate::byterange::ends_at_revision_end(
            &covered_ranges,
            revision_end,
            bytes,
        ),
        covered_ranges,
        revision,
        docmdp: sig.docmdp.as_ref().map(|policy| DocMdpPolicyFacts {
            p: policy.p,
            permission: policy.p.and_then(DocMdpPermission::from_p),
        }),
        fieldmdp: sig.fieldmdp.as_ref().map(|policy| FieldMdpPolicyFacts {
            p: policy.p,
            action: policy.action.as_deref().and_then(FieldMdpAction::from_name),
            fields: policy.fields.clone(),
        }),
        crypto: None,
    }
}

fn translate_page(page: &exprim::doctor::PageStatus) -> PageFacts {
    let compile = match &page.compile {
        CompileStatus::Ok { op_count } => CompileOutcome::Ok {
            op_count: *op_count,
        },
        CompileStatus::Degraded { op_count, detail } => CompileOutcome::Degraded {
            op_count: *op_count,
            detail: detail.clone(),
        },
        CompileStatus::Failed { error } => CompileOutcome::Failed {
            error: error.clone(),
        },
    };
    match &page.metrics {
        Some(metrics) => PageFacts {
            index: page.index,
            media_box_present: page.media_box_present,
            compile,
            representation: representation::classify(metrics),
            text_runs: metrics.text_runs,
            visible_text_runs: metrics.visible_text_runs,
            fonts: metrics.fonts,
            images: metrics.images,
            path_paints: metrics.path_paints,
            image_coverage_bps: metrics.image_coverage_bps,
            effective_dpi: metrics.effective_dpi,
        },
        None => PageFacts {
            index: page.index,
            media_box_present: page.media_box_present,
            compile,
            representation: PageRepresentation::Unknown,
            text_runs: 0,
            visible_text_runs: 0,
            fonts: 0,
            images: 0,
            path_paints: 0,
            image_coverage_bps: 0,
            effective_dpi: None,
        },
    }
}

fn translate_font(font: &exprim::doctor::FontRecord) -> FontFacts {
    FontFacts {
        resource_name: font.resource_name.clone(),
        object: font.object.map(|id| id.to_string()),
        subtype: font.subtype.clone(),
        base_font: font.base_font.clone(),
        embedded: font.embedded,
    }
}

fn translate_image(image: &exprim::doctor::ImageRecord) -> ImageFacts {
    ImageFacts {
        object: image.object.map(|id| id.to_string()),
        width: image.width,
        height: image.height,
        bits_per_component: image.bits_per_component,
        is_mask: image.is_mask,
        filters: image.filters.clone(),
    }
}

fn translate_edit_markers(pages: &[exprim::doctor::PageStatus]) -> Vec<PageEditMarkers> {
    pages
        .iter()
        .filter_map(|page| {
            let markers: Vec<EditMarkerFacts> = page
                .marked_content
                .iter()
                .filter(|span| span.tag.starts_with("TouchUp_"))
                .map(|span| EditMarkerFacts {
                    tag: span.tag.clone(),
                    open_offset: span.open_offset,
                    close_offset: span.close_offset,
                    bbox: span.bbox.and_then(millipoints),
                })
                .collect();
            if markers.is_empty() {
                None
            } else {
                Some(PageEditMarkers {
                    page: page.index,
                    markers,
                })
            }
        })
        .collect()
}

fn millipoints(bbox: [f64; 4]) -> Option<[i64; 4]> {
    if !bbox.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some([
        (bbox[0] * 1000.0).round() as i64,
        (bbox[1] * 1000.0).round() as i64,
        (bbox[2] * 1000.0).round() as i64,
        (bbox[3] * 1000.0).round() as i64,
    ])
}

// Listed in the report so a partial audit never reads as complete: shorten the list, never drop it.
fn pending_sections() -> Vec<PendingSection> {
    vec![PendingSection::new(
        "signature_cryptography",
        "CMS digest verification is reported per signature, but certificate trust \
         and timestamp-token verification are explicitly unevaluated follow-up work \
         per the crypto-crate decision",
    )]
}

pub(crate) fn hex_sha256(bytes: &[u8]) -> String {
    crate::hashes::hex_sha256(bytes)
}
