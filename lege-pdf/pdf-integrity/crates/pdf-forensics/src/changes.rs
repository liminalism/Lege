//! Per-revision object-change classification against the previous save's view of each number.
//! Classification is structural and runs in every mode; roles and pages come from the latest view
//! and degrade to `ObjectRole::Unknown` when the document did not open.

use std::collections::{BTreeMap, BTreeSet};

use exprim::doctor::{
    FontRecord, ImageRecord, XrefEntryFacts, XrefEntryLocation, XrefSectionFacts,
};
use exprim::document::DocumentSnapshot;

use crate::document::{
    ObjectChangeFacts, ObjectChangeKind, ObjectLocationFacts, ObjectRole, RevisionHistoryFacts,
};
use crate::hashes::{ByteHashes, HashSources, LocationKey};
use crate::revisions::membership;
use crate::roles::{self, RoleMap};

pub(crate) struct ChangeInputs<'a> {
    pub sections: &'a [XrefSectionFacts],
    pub bytes: &'a [u8],
    pub header_offset: Option<u64>,
    pub linearized: bool,
    pub fonts: &'a [FontRecord],
    pub images: &'a [ImageRecord],
    pub snapshot: Option<&'a DocumentSnapshot>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PriorEntry {
    generation: u16,
    location: LocationKey,
    raw: Option<String>,
}

pub(crate) fn attach_changes(history: &mut RevisionHistoryFacts, inputs: ChangeInputs<'_>) {
    let (members, _) = membership(inputs.sections, inputs.linearized);
    let resolved = inputs.snapshot.map(|snapshot| {
        (
            snapshot,
            roles::build_role_map(snapshot, inputs.fonts, inputs.images),
        )
    });
    let mut hashes = HashSources::new(inputs.bytes, inputs.header_offset);
    let mut prior: BTreeMap<u32, PriorEntry> = BTreeMap::new();
    let mut object_pages: BTreeMap<String, BTreeSet<u32>> = BTreeMap::new();

    for (member, revision) in members.iter().zip(history.revisions.iter_mut()) {
        let mut declared: BTreeMap<u32, &XrefEntryFacts> = BTreeMap::new();
        let mut sections = Vec::with_capacity(1 + member.auxiliaries.len());
        sections.push(member.primary);
        sections.extend(member.auxiliaries.iter().copied());
        for index in sections {
            let Some(section) = inputs.sections.get(index) else {
                continue;
            };
            for entry in &section.entries {
                declared.entry(entry.id.number).or_insert(entry);
            }
        }
        let mut live: BTreeMap<u32, LocationKey> = prior
            .iter()
            .map(|(&number, entry)| (number, entry.location))
            .collect();
        for (&number, entry) in &declared {
            live.insert(number, translate_location(entry.location).0);
        }

        let mut changes = Vec::with_capacity(declared.len());
        for (&number, entry) in &declared {
            let (location, reported) = translate_location(entry.location);
            let ByteHashes { raw, semantic } = match location {
                LocationKey::Free => ByteHashes {
                    raw: None,
                    semantic: None,
                },
                LocationKey::Offset(offset) => hashes.hash_offset(offset, number),
                LocationKey::InStream { container, index } => {
                    hashes.hash_member(container, index, number, &live)
                }
            };
            let change = classify(prior.get(&number), entry, location, raw.as_ref());
            let (role, pages) = role_and_pages(&resolved, number, entry);
            object_pages
                .entry(entry.id.to_string())
                .or_default()
                .extend(pages.iter().copied());
            changes.push(ObjectChangeFacts {
                object: entry.id.to_string(),
                change,
                location: reported,
                raw_sha256: raw.clone(),
                semantic_sha256: semantic,
                role,
                pages,
            });
            prior.insert(
                number,
                PriorEntry {
                    generation: entry.id.generation,
                    location,
                    raw,
                },
            );
        }
        revision.changes = changes;
    }

    history.object_pages = object_pages
        .into_iter()
        .map(|(object, pages)| (object, pages.into_iter().collect()))
        .collect();
}

fn translate_location(location: XrefEntryLocation) -> (LocationKey, ObjectLocationFacts) {
    match location {
        XrefEntryLocation::Offset(offset) => (
            LocationKey::Offset(offset),
            ObjectLocationFacts::Offset(offset),
        ),
        XrefEntryLocation::InObjectStream { container, index } => (
            LocationKey::InStream { container, index },
            ObjectLocationFacts::InObjectStream { container, index },
        ),
        XrefEntryLocation::Free => (LocationKey::Free, ObjectLocationFacts::Free),
    }
}

fn classify(
    previous: Option<&PriorEntry>,
    entry: &XrefEntryFacts,
    location: LocationKey,
    raw: Option<&String>,
) -> ObjectChangeKind {
    let Some(previous) = previous else {
        return match location {
            LocationKey::Free => ObjectChangeKind::Freed,
            LocationKey::Offset(_) | LocationKey::InStream { .. } => ObjectChangeKind::Added,
        };
    };
    if matches!(location, LocationKey::Free) {
        return match previous.location {
            LocationKey::Free => ObjectChangeKind::RepeatedIdentically,
            LocationKey::Offset(_) | LocationKey::InStream { .. } => ObjectChangeKind::Freed,
        };
    }
    if matches!(previous.location, LocationKey::Free) {
        return ObjectChangeKind::Redefined;
    }
    let same_declaration =
        previous.generation == entry.id.generation && previous.location == location;
    // Same offset means same bytes (updates append); an object-stream member's container may be redefined, so only equal stored hashes prove identity.
    let same_bytes = match location {
        LocationKey::Offset(_) => true,
        LocationKey::InStream { .. } => previous.raw.is_some() && previous.raw.as_ref() == raw,
        LocationKey::Free => false,
    };
    if same_declaration && same_bytes {
        ObjectChangeKind::RepeatedIdentically
    } else {
        ObjectChangeKind::Redefined
    }
}

fn role_and_pages(
    resolved: &Option<(&DocumentSnapshot, RoleMap)>,
    number: u32,
    entry: &XrefEntryFacts,
) -> (ObjectRole, Vec<u32>) {
    let Some((snapshot, map)) = resolved else {
        return (ObjectRole::Unknown, Vec::new());
    };
    let role = map
        .roles
        .get(&number)
        .copied()
        .unwrap_or_else(|| roles::default_role(snapshot, entry.id));
    let pages = map.pages.get(&number).cloned().unwrap_or_default();
    (role, pages)
}
