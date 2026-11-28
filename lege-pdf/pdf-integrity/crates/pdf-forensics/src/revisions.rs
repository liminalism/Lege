//! Grouping xref sections into logical revisions: a hybrid save's two sections count once, a
//! linearization stub is not a save, and a rebuilt xref has no structure. Boundaries are anchored on a
//! valid `startxref` plus its `%%EOF`, never a raw `%%EOF` search (which can hit stream data).

use std::collections::{BTreeMap, BTreeSet};

use exprim::doctor::{XrefSectionFacts, XrefSectionKind as ReadKind};

use crate::document::{
    AuxiliarySectionFacts, BoundaryConfidence, LogicalRevisionFacts, RevisionHistoryFacts,
    XrefEntryCounts, XrefSectionKind,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RevisionMembership {
    pub primary: usize,
    pub auxiliaries: Vec<usize>,
}

pub(crate) fn membership(
    sections: &[XrefSectionFacts],
    linearized: bool,
) -> (Vec<RevisionMembership>, Vec<u64>) {
    let mut primaries: Vec<usize> = Vec::new();
    let mut auxiliaries: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (index, section) in sections.iter().enumerate() {
        let target = section
            .auxiliary_of
            .and_then(|named| usize::try_from(named).ok())
            .filter(|&named| {
                named < sections.len() && named != index && sections[named].auxiliary_of.is_none()
            });
        match target {
            Some(named) => auxiliaries.entry(named).or_default().push(index),
            None => primaries.push(index),
        }
    }

    let mut stubs = Vec::new();
    if linearized && primaries.len() > 1 {
        let oldest = primaries
            .iter()
            .min_by_key(|&&index| sections[index].offset);
        if let Some(&stub) = oldest {
            stubs.push(sections[stub].offset);
            primaries.retain(|&index| index != stub);
        }
    }
    primaries.reverse();

    let members = primaries
        .into_iter()
        .map(|primary| RevisionMembership {
            primary,
            auxiliaries: auxiliaries.remove(&primary).unwrap_or_default(),
        })
        .collect();
    (members, stubs)
}

/// Group newest-first section facts into oldest-to-newest logical revisions.
// Caller keeps rebuilt xrefs out: grouping them would invent history.
#[must_use]
pub fn group_revisions(
    sections: &[XrefSectionFacts],
    bytes: &[u8],
    linearized: bool,
) -> RevisionHistoryFacts {
    let (members, stubs) = membership(sections, linearized);

    let known: BTreeSet<u64> = sections.iter().map(|s| s.offset).collect();
    let pairs = startxref_eof_pairs(bytes);

    let mut revisions = Vec::with_capacity(members.len());
    let mut previous_end: Option<u64> = None;
    for (rank, member) in members.iter().enumerate() {
        let section = &sections[member.primary];
        let floor = previous_end.unwrap_or(0);
        let mut ends: Vec<u64> = pairs
            .iter()
            .filter(|&&(value, _)| value == section.offset)
            .map(|&(_, end)| end)
            .filter(|&end| end > floor)
            .collect();
        ends.sort_unstable();
        let end = ends.first().copied();

        let mut weaknesses = Vec::new();
        if !section.recovery.is_empty() {
            weaknesses.push(format!(
                "section parsed with repair: {}",
                section.recovery.join("; ")
            ));
        }
        if ends.len() > 1 {
            weaknesses.push(format!(
                "{} valid startxref values name offset {}; earliest in-range boundary used",
                ends.len(),
                section.offset
            ));
        }
        if let Some(prev) = section.prev
            && !known.contains(&prev)
        {
            weaknesses.push(format!(
                "/Prev {prev} names no walked section; older history may exist beyond this revision"
            ));
        }

        let (boundary_confidence, boundary_note, end) = match (end, weaknesses.is_empty()) {
            (Some(end), true) => (BoundaryConfidence::High, None, Some(end)),
            (Some(end), false) => (
                BoundaryConfidence::Reduced,
                Some(weaknesses.join("; ")),
                Some(end),
            ),
            (None, _) => {
                let mut note = format!(
                    "no syntactically valid startxref names section offset {}; \
                     the revision end is not established",
                    section.offset
                );
                if !weaknesses.is_empty() {
                    note.push_str("; ");
                    note.push_str(&weaknesses.join("; "));
                }
                (BoundaryConfidence::Low, Some(note), None)
            }
        };

        let mut auxiliary_sections: Vec<AuxiliarySectionFacts> = member
            .auxiliaries
            .iter()
            .map(|&auxiliary| AuxiliarySectionFacts {
                offset: sections[auxiliary].offset,
                kind: translate_kind(sections[auxiliary].kind),
                entry_counts: translate_counts(&sections[auxiliary].entry_counts),
            })
            .collect();
        auxiliary_sections.sort_by_key(|auxiliary| auxiliary.offset);

        let start = if rank == 0 { Some(0) } else { previous_end };
        revisions.push(LogicalRevisionFacts {
            index: rank as u32,
            section_offset: section.offset,
            section_kind: translate_kind(section.kind),
            entry_counts: translate_counts(&section.entry_counts),
            auxiliary_sections,
            start,
            end,
            boundary_confidence,
            boundary_note,
            changes: Vec::new(),
        });
        previous_end = end;
    }

    RevisionHistoryFacts {
        revisions,
        linearization_stubs: stubs,
        object_pages: BTreeMap::new(),
    }
}

fn translate_kind(kind: ReadKind) -> XrefSectionKind {
    match kind {
        ReadKind::Classic => XrefSectionKind::Classic,
        ReadKind::Stream => XrefSectionKind::Stream,
    }
}

fn translate_counts(counts: &exprim::doctor::XrefEntryCounts) -> XrefEntryCounts {
    XrefEntryCounts {
        total: counts.total,
        live: counts.live,
        compressed: counts.compressed,
        free: counts.free,
    }
}

// A %%EOF with no valid startxref before it is never collected: those bytes occur inside stream data.
fn startxref_eof_pairs(bytes: &[u8]) -> Vec<(u64, u64)> {
    const KEYWORD: &[u8] = b"startxref";
    let mut pairs = Vec::new();
    let mut at = 0;
    while at + KEYWORD.len() <= bytes.len() {
        if bytes[at..].starts_with(KEYWORD)
            && let Some(pair) = pair_at(bytes, at)
        {
            pairs.push(pair);
        }
        at += 1;
    }
    pairs
}

fn pair_at(bytes: &[u8], keyword_at: usize) -> Option<(u64, u64)> {
    if keyword_at > 0 {
        let before = bytes[keyword_at - 1];
        if !is_pdf_whitespace(before) && !is_pdf_delimiter(before) {
            return None;
        }
    }
    let mut pos = keyword_at + b"startxref".len();
    if !bytes.get(pos).is_some_and(|&b| is_pdf_whitespace(b)) {
        return None;
    }
    while bytes.get(pos).is_some_and(|&b| is_pdf_whitespace(b)) {
        pos += 1;
    }
    let digits_start = pos;
    let mut value: u64 = 0;
    while let Some(&b) = bytes.get(pos) {
        if !b.is_ascii_digit() {
            break;
        }
        value = value.checked_mul(10)?.checked_add(u64::from(b - b'0'))?;
        pos += 1;
    }
    if pos == digits_start {
        return None;
    }
    while bytes.get(pos).is_some_and(|&b| is_pdf_whitespace(b)) {
        pos += 1;
    }
    if !bytes[pos..].starts_with(b"%%EOF") {
        return None;
    }
    let end = pos + b"%%EOF".len();
    if let Some(&after) = bytes.get(end)
        && !is_pdf_whitespace(after)
    {
        return None;
    }
    Some((value, end as u64))
}

fn is_pdf_whitespace(byte: u8) -> bool {
    matches!(byte, 0x00 | 0x09 | 0x0A | 0x0C | 0x0D | 0x20)
}

fn is_pdf_delimiter(byte: u8) -> bool {
    matches!(
        byte,
        b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
    )
}
