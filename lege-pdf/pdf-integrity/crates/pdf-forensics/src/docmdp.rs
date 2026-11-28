//! Post-signature change policy: DocMDP (`/P` 1-3, ISO 32000 Table 254) and FieldMDP compliance.
//! Approval signatures and permitted changes stay silent; only forbidden changes or an unevaluable
//! policy become findings. Form fill = the `/AcroForm` field tree (plus one level of widget
//! appearances) and dictionary; new signature objects are permitted under `/P` 2-3 and FieldMDP.
//! Known gaps (stated on the finding): page-dictionary `/Annots` bookkeeping reads as a content
//! change; FieldMDP `/P` is recorded, not evaluated; catalog `/Perms` is out of scope. No crypto here.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use exprim::document::{DocumentLimits, DocumentSnapshot, ParseContext};
use exprim::object::{Dictionary, ObjectId, PdfObject, decode_text_string_lossy};
use exprim::source::{OwnedBytesSource, PdfSource};

use crate::document::{
    DocMdpPermission, DocumentFacts, FieldMdpAction, FieldMdpPolicyFacts, ObjectChangeKind,
    ObjectLocationFacts, ObjectRole, SignatureFacts,
};
use crate::report::{AnalysisMode, EvidenceStrength, Finding, FindingCode};

/// Later revisions changed objects under a signature carrying a DocMDP or FieldMDP lock — either beyond what the policy permits, or under a policy too malformed to evaluate.
pub const POST_SIGNATURE_REVISION: FindingCode = FindingCode::new("POST_SIGNATURE_REVISION");

/// Post-signature object changes exceed the DocMDP or FieldMDP policy the signature declares.
pub const DOCMDP_POLICY_VIOLATION: FindingCode = FindingCode::new("DOCMDP_POLICY_VIOLATION");

const VIOLATION_LIMITATION: &str = "Permission is evaluated from the M2 object-change records \
    and latest-revision object roles: page-dictionary bookkeeping for an otherwise permitted \
    annotation or signature addition is not specially recognized, FieldMDP /P is recorded but \
    not evaluated, catalog /Perms locks are out of scope, and document-security-store and \
    timestamp updates are not specially recognized. This finding says nothing about whether \
    the signature's cryptographic digest verifies.";

const MAX_FORM_FIELDS: usize = 65_536;

/// One object change from a revision later than a signature's introducing revision: the M2 change record plus which later save introduced it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PostSignatureChange {
    /// Chronological index of the later revision that introduced the change.
    pub revision: u32,
    /// The changed object as `N G R`.
    pub object: String,
    /// How the later save's declaration relates to the previous save's.
    pub change: ObjectChangeKind,
    /// The role the object plays in the latest view.
    pub role: ObjectRole,
    /// Zero-based pages the object serves in the latest view.
    pub pages: Vec<u32>,
}

/// List the exact post-signature object changes for one signature: the M2 change records of every revision later than its introducing revision.
#[must_use]
pub fn post_signature_changes(
    facts: &DocumentFacts,
    signature: &SignatureFacts,
) -> Vec<PostSignatureChange> {
    let Some(history) = facts.revisions.value() else {
        return Vec::new();
    };
    let Some(signed) = signature.revision else {
        return Vec::new();
    };
    let mut live: BTreeMap<u32, bool> = BTreeMap::new();
    let mut post = Vec::new();
    for revision in &history.revisions {
        let later = revision.index > signed;
        for change in &revision.changes {
            let number = change_number(change.object.as_str());
            let first_free = change.change == ObjectChangeKind::Freed
                && number.is_some_and(|n| !live.get(&n).copied().unwrap_or(false));
            if later && change.change != ObjectChangeKind::RepeatedIdentically && !first_free {
                post.push(PostSignatureChange {
                    revision: revision.index,
                    object: change.object.clone(),
                    change: change.change,
                    role: change.role,
                    pages: change.pages.clone(),
                });
            }
            if let Some(number) = number {
                live.insert(
                    number,
                    !matches!(change.location, ObjectLocationFacts::Free),
                );
            }
        }
    }
    post
}

/// Check every signed signature's later revisions against the DocMDP and FieldMDP policies it declares.
#[must_use]
pub fn check_post_signature_policies(
    bytes: &[u8],
    password: Option<&str>,
    facts: &DocumentFacts,
) -> Vec<Finding> {
    let Some(signatures) = facts.signatures.value() else {
        return Vec::new();
    };
    if facts.revisions.value().is_none() {
        return Vec::new();
    }
    let snapshot = open_snapshot(bytes, password);
    let form = snapshot.as_ref().map(form_inventory);
    let form = form.as_ref();
    let rests_on_recovered = facts.parse.rests_on_recovered_structure();
    let mut findings = Vec::new();
    for signature in &signatures.signatures {
        let changes = post_signature_changes(facts, signature);
        if changes.is_empty() {
            continue;
        }
        if signature.docmdp.is_none() && signature.fieldmdp.is_none() {
            continue;
        }
        let Some(signed) = signature.revision else {
            continue;
        };
        let mut forbidden: Vec<(PostSignatureChange, String)> = Vec::new();
        let mut unestablished: Vec<String> = Vec::new();
        if let Some(policy) = &signature.docmdp {
            match policy.permission {
                Some(permission) => sort_verdicts(
                    &changes,
                    |change| evaluate_docmdp(change, permission, form),
                    &mut forbidden,
                    &mut unestablished,
                ),
                None => unestablished.push(
                    "DocMDP permission is unestablished (/P is missing or outside 1-3)".to_owned(),
                ),
            }
        }
        if let Some(policy) = &signature.fieldmdp {
            match lock_set(policy) {
                Some(lock) => sort_verdicts(
                    &changes,
                    |change| evaluate_fieldmdp(change, &lock, form),
                    &mut forbidden,
                    &mut unestablished,
                ),
                None => unestablished.push(fieldmdp_unestablished_reason(policy)),
            }
        }
        if forbidden.is_empty() && unestablished.is_empty() {
            continue;
        }
        let name = signature.field_name.as_deref().unwrap_or("(unnamed)");
        findings.push(Finding {
            code: POST_SIGNATURE_REVISION,
            strength: EvidenceStrength::StructuralFact,
            explanation: explain_post(signature, name, signed, &changes, &unestablished),
            limitation: None,
            requires_mode: AnalysisMode::Full,
            rests_on_recovered_structure: rests_on_recovered,
        });
        if !forbidden.is_empty() {
            findings.push(Finding {
                code: DOCMDP_POLICY_VIOLATION,
                strength: EvidenceStrength::StrongDerived,
                explanation: explain_violation(signature, name, signed, &forbidden),
                limitation: Some(VIOLATION_LIMITATION.to_owned()),
                requires_mode: AnalysisMode::Full,
                rests_on_recovered_structure: rests_on_recovered,
            });
        }
    }
    findings
}

enum ChangeVerdict {
    Permitted,
    Forbidden(String),
    Unestablished(String),
}

fn evaluate_docmdp(
    change: &PostSignatureChange,
    permission: DocMdpPermission,
    form: Option<&FormInventory>,
) -> ChangeVerdict {
    use ChangeVerdict::{Forbidden, Permitted, Unestablished};
    use ObjectRole::{
        Annotation, Contents, Font, Image, Metadata, Other, Page, Signature, Unknown,
    };
    if permission == DocMdpPermission::NoChanges {
        return Forbidden("no changes are permitted under DocMDP P=1".to_owned());
    }
    let p = permission_p(permission);
    if change.change == ObjectChangeKind::Freed {
        return Forbidden(format!(
            "object deletions are not permitted under DocMDP P={p}"
        ));
    }
    match change.role {
        Signature => Permitted,
        Contents | Page | Font | Image => Forbidden(format!(
            "page content changes are not permitted under DocMDP P={p}"
        )),
        Metadata => Forbidden(format!(
            "document metadata changes are not permitted under DocMDP P={p}"
        )),
        Unknown => Forbidden(format!(
            "changes that cannot be classified are not permitted under DocMDP P={p}"
        )),
        Annotation if permission == DocMdpPermission::FormFillSignAndAnnotate => Permitted,
        Annotation | Other => {
            let membership = form_membership(form, change.object.as_str());
            match membership {
                Some(true) => Permitted,
                Some(false) if change.role == Annotation => Forbidden(
                    "annotation changes are not permitted under DocMDP P=2 (they require P=3)"
                        .to_owned(),
                ),
                Some(false) => Forbidden(format!(
                    "non-form changes are not permitted under DocMDP P={p}"
                )),
                None => Unestablished(membership_unknown_reason(form, change.object.as_str())),
            }
        }
    }
}

fn form_membership(form: Option<&FormInventory>, object: &str) -> Option<bool> {
    let inventory = form?;
    let number = change_number(object)?;
    Some(
        inventory.fields.contains(&number)
            || inventory.acroform == Some(number)
            || inventory.appearances.contains(&number),
    )
}

fn membership_unknown_reason(form: Option<&FormInventory>, object: &str) -> String {
    if form.is_none() {
        "form-field membership could not be established (the document could not be reopened \
         for the field walk)"
            .to_owned()
    } else {
        format!(
            "form-field membership of {object} could not be established (its object identity \
             is unreadable)"
        )
    }
}

struct LockSet {
    action: FieldMdpAction,
    fields: Option<Vec<String>>,
}

fn lock_set(policy: &FieldMdpPolicyFacts) -> Option<LockSet> {
    let action = policy.action?;
    match action {
        FieldMdpAction::All => Some(LockSet {
            action,
            fields: None,
        }),
        FieldMdpAction::Include | FieldMdpAction::Exclude => Some(LockSet {
            action,
            fields: Some(policy.fields.clone()?),
        }),
    }
}

fn fieldmdp_unestablished_reason(policy: &FieldMdpPolicyFacts) -> String {
    if policy.action.is_none() {
        "FieldMDP lock set is unestablished (/Action is missing or unrecognized)".to_owned()
    } else {
        "FieldMDP lock set is unestablished (/Fields is missing for /Action /Include or \
         /Exclude)"
            .to_owned()
    }
}

fn locked(lock: &LockSet, name: &str) -> bool {
    let fields: &[String] = lock.fields.as_deref().unwrap_or(&[]);
    match lock.action {
        FieldMdpAction::All => true,
        FieldMdpAction::Include => fields.iter().any(|field| field == name),
        FieldMdpAction::Exclude => !fields.iter().any(|field| field == name),
    }
}

fn evaluate_fieldmdp(
    change: &PostSignatureChange,
    lock: &LockSet,
    form: Option<&FormInventory>,
) -> ChangeVerdict {
    use ChangeVerdict::{Forbidden, Permitted, Unestablished};
    use ObjectRole::{
        Annotation, Contents, Font, Image, Metadata, Other, Page, Signature, Unknown,
    };
    if change.change == ObjectChangeKind::Freed {
        return Forbidden("object deletions are not permitted under the FieldMDP lock".to_owned());
    }
    match change.role {
        Signature => Permitted,
        Contents | Page | Font | Image => {
            Forbidden("page content changes are not permitted under the FieldMDP lock".to_owned())
        }
        Metadata => Forbidden(
            "document metadata changes are not permitted under the FieldMDP lock".to_owned(),
        ),
        Unknown => Forbidden(
            "changes that cannot be classified are not permitted under the FieldMDP lock"
                .to_owned(),
        ),
        Annotation | Other => {
            let Some(inventory) = form else {
                return Unestablished(membership_unknown_reason(form, change.object.as_str()));
            };
            let Some(number) = change_number(change.object.as_str()) else {
                return Unestablished(membership_unknown_reason(form, change.object.as_str()));
            };
            if inventory.acroform == Some(number) || inventory.appearances.contains(&number) {
                return Permitted;
            }
            if !inventory.fields.contains(&number) {
                let what = if change.role == Annotation {
                    "annotation"
                } else {
                    "non-form"
                };
                return Forbidden(format!(
                    "{what} changes are not permitted under the FieldMDP lock"
                ));
            }
            let Some(name) = inventory.names.get(&number) else {
                return Unestablished(format!(
                    "the lock status of changed object {} could not be established (its field \
                     name is unreadable)",
                    change.object
                ));
            };
            if locked(lock, name) {
                Forbidden(format!(
                    "form field '{name}' is locked by the FieldMDP policy"
                ))
            } else {
                Permitted
            }
        }
    }
}

fn sort_verdicts(
    changes: &[PostSignatureChange],
    verdict: impl Fn(&PostSignatureChange) -> ChangeVerdict,
    forbidden: &mut Vec<(PostSignatureChange, String)>,
    unestablished: &mut Vec<String>,
) {
    for change in changes {
        match verdict(change) {
            ChangeVerdict::Permitted => {}
            ChangeVerdict::Forbidden(reason) => push_forbidden(forbidden, change, reason),
            ChangeVerdict::Unestablished(reason) => push_unique(unestablished, reason),
        }
    }
}

fn push_forbidden(
    forbidden: &mut Vec<(PostSignatureChange, String)>,
    change: &PostSignatureChange,
    reason: String,
) {
    if !forbidden
        .iter()
        .any(|(known, _)| known.revision == change.revision && known.object == change.object)
    {
        forbidden.push((change.clone(), reason));
    }
}

fn push_unique(reasons: &mut Vec<String>, reason: String) {
    if !reasons.iter().any(|known| known == &reason) {
        reasons.push(reason);
    }
}

#[derive(Debug, Default)]
struct FormInventory {
    fields: BTreeSet<u32>,
    names: BTreeMap<u32, String>,
    acroform: Option<u32>,
    appearances: BTreeSet<u32>,
}

fn open_snapshot(bytes: &[u8], password: Option<&str>) -> Option<DocumentSnapshot> {
    let source: Arc<dyn PdfSource> = Arc::new(OwnedBytesSource::new(bytes.to_vec()));
    DocumentSnapshot::open_with_password(source, DocumentLimits::default(), password).ok()
}

fn form_inventory(snapshot: &DocumentSnapshot) -> FormInventory {
    let mut walk = FieldWalk {
        snapshot,
        ctx: ParseContext::new(),
        inventory: FormInventory::default(),
        visited: HashSet::new(),
        seen: 0,
    };
    let root = snapshot.structure().trailer.root;
    let Ok(catalog_object) = snapshot.objects().resolve(snapshot, root, &mut walk.ctx) else {
        return walk.inventory;
    };
    let Some(catalog) = catalog_object.as_dict() else {
        return walk.inventory;
    };
    let Some(acroform_key) = snapshot.names().lookup(b"AcroForm") else {
        return walk.inventory;
    };
    let Some(form_ref) = catalog.get(acroform_key) else {
        return walk.inventory;
    };
    if let Some(id) = form_ref.as_reference() {
        walk.inventory.acroform = Some(id.number);
    }
    let Some(form_object) = walk.resolve(form_ref) else {
        return walk.inventory;
    };
    let Some(form) = form_object.as_dict() else {
        return walk.inventory;
    };
    let Some(fields_key) = snapshot.names().lookup(b"Fields") else {
        return walk.inventory;
    };
    let Some(fields_ref) = form.get(fields_key) else {
        return walk.inventory;
    };
    let Some(fields) = walk.resolve(fields_ref) else {
        return walk.inventory;
    };
    walk.node(&fields, None, String::new());
    walk.inventory
}

struct FieldWalk<'a> {
    snapshot: &'a DocumentSnapshot,
    ctx: ParseContext,
    inventory: FormInventory,
    visited: HashSet<ObjectId>,
    seen: usize,
}

impl FieldWalk<'_> {
    fn resolve(&mut self, value: &PdfObject) -> Option<Arc<PdfObject>> {
        match value {
            PdfObject::Reference(id) => self
                .snapshot
                .objects()
                .resolve(self.snapshot, *id, &mut self.ctx)
                .ok(),
            other => Some(Arc::new(other.clone())),
        }
    }

    fn node(&mut self, node: &PdfObject, id: Option<ObjectId>, prefix: String) {
        if self.seen >= MAX_FORM_FIELDS {
            return;
        }
        self.seen += 1;
        if let PdfObject::Array(entries) = node {
            for entry in entries.iter() {
                let reference = entry.as_reference();
                let Some(field) = self.resolve(entry) else {
                    continue;
                };
                self.node(&field, reference, prefix.clone());
            }
            return;
        }
        let Some(dict) = node.as_dict() else {
            return;
        };
        if let Some(id) = id {
            if !self.visited.insert(id) {
                return;
            }
            self.inventory.fields.insert(id.number);
        }
        let partial = self.partial_name(dict);
        let qualified = match (prefix.is_empty(), partial) {
            (true, partial) => partial,
            (false, Some(partial)) => Some(format!("{prefix}.{partial}")),
            (false, None) => Some(prefix.clone()),
        };
        let child_prefix = qualified.clone().unwrap_or_else(|| prefix.clone());
        if let (Some(id), Some(qualified)) = (id, qualified) {
            self.inventory.names.insert(id.number, qualified);
        }
        if let Some(appearance) = self.named(dict, b"AP") {
            self.appearances(&appearance);
        }
        if let Some(kids_key) = self.snapshot.names().lookup(b"Kids")
            && let Some(kids_ref) = dict.get(kids_key)
        {
            let reference = kids_ref.as_reference();
            if let Some(kids) = self.resolve(kids_ref) {
                self.node(&kids, reference, child_prefix);
            }
        }
    }

    fn named(&mut self, dict: &Dictionary, key: &[u8]) -> Option<Arc<PdfObject>> {
        let key = self.snapshot.names().lookup(key)?;
        let value = dict.get(key)?;
        self.resolve(value)
    }

    fn partial_name(&mut self, dict: &Dictionary) -> Option<String> {
        let resolved = self.named(dict, b"T")?;
        match resolved.as_ref() {
            PdfObject::String(text) => Some(decode_text_string_lossy(text.as_bytes())),
            _ => None,
        }
    }

    fn appearances(&mut self, appearance: &PdfObject) {
        let Some(dict) = appearance.as_dict() else {
            return;
        };
        for (_, value) in dict.iter() {
            if let Some(id) = value.as_reference() {
                self.inventory.appearances.insert(id.number);
                continue;
            }
            let Some(resolved) = self.resolve(value) else {
                continue;
            };
            let Some(states) = resolved.as_dict() else {
                continue;
            };
            for (_, state) in states.iter() {
                if let Some(id) = state.as_reference() {
                    self.inventory.appearances.insert(id.number);
                }
            }
        }
    }
}

fn change_number(identity: &str) -> Option<u32> {
    identity.split_whitespace().next()?.parse().ok()
}

fn permission_p(permission: DocMdpPermission) -> i64 {
    match permission {
        DocMdpPermission::NoChanges => 1,
        DocMdpPermission::FormFillAndSign => 2,
        DocMdpPermission::FormFillSignAndAnnotate => 3,
    }
}

fn docmdp_allows(permission: DocMdpPermission) -> &'static str {
    match permission {
        DocMdpPermission::NoChanges => "no changes",
        DocMdpPermission::FormFillAndSign => "only form filling and signing",
        DocMdpPermission::FormFillSignAndAnnotate => {
            "only form filling, signing, and annotation changes"
        }
    }
}

fn role_name(role: ObjectRole) -> &'static str {
    match role {
        ObjectRole::Page => "page",
        ObjectRole::Contents => "contents",
        ObjectRole::Font => "font",
        ObjectRole::Image => "image",
        ObjectRole::Annotation => "annotation",
        ObjectRole::Signature => "signature",
        ObjectRole::Metadata => "metadata",
        ObjectRole::Other => "other",
        ObjectRole::Unknown => "unknown",
    }
}

fn kind_name(kind: ObjectChangeKind) -> &'static str {
    match kind {
        ObjectChangeKind::Added => "added",
        ObjectChangeKind::Redefined => "redefined",
        ObjectChangeKind::Freed => "freed",
        ObjectChangeKind::RepeatedIdentically => "repeated identically",
    }
}

fn policy_summary(signature: &SignatureFacts) -> String {
    let mut parts = Vec::new();
    if let Some(policy) = &signature.docmdp {
        match policy.permission {
            Some(permission) => parts.push(format!(
                "DocMDP P={} ({})",
                permission_p(permission),
                docmdp_allows(permission)
            )),
            None => parts.push("DocMDP with unestablished permission".to_owned()),
        }
    }
    if let Some(policy) = &signature.fieldmdp {
        parts.push(fieldmdp_summary(policy));
    }
    parts.join(" and ")
}

fn fieldmdp_summary(policy: &FieldMdpPolicyFacts) -> String {
    match (policy.action, policy.fields.as_deref()) {
        (Some(FieldMdpAction::All), _) => "FieldMDP (all fields locked)".to_owned(),
        (Some(FieldMdpAction::Include), Some(fields)) => {
            format!("FieldMDP (fields {fields:?} locked)")
        }
        (Some(FieldMdpAction::Exclude), Some(fields)) => {
            format!("FieldMDP (all fields except {fields:?} locked)")
        }
        _ => "FieldMDP with unestablished lock set".to_owned(),
    }
}

fn describe_changes(changes: &[PostSignatureChange]) -> String {
    describe_grouped(changes, |change| {
        format!(
            "{} {} ({})",
            change.object,
            kind_name(change.change),
            role_name(change.role)
        )
    })
}

fn describe_forbidden(forbidden: &[(PostSignatureChange, String)]) -> String {
    let changes: Vec<PostSignatureChange> =
        forbidden.iter().map(|(change, _)| change.clone()).collect();
    let mut reasons: BTreeMap<(u32, String), &str> = BTreeMap::new();
    for (change, reason) in forbidden {
        reasons
            .entry((change.revision, change.object.clone()))
            .or_insert(reason.as_str());
    }
    describe_grouped(changes.as_slice(), |change| {
        let reason = reasons
            .get(&(change.revision, change.object.clone()))
            .copied()
            .unwrap_or("not permitted");
        format!(
            "{} {} ({}): {reason}",
            change.object,
            kind_name(change.change),
            role_name(change.role)
        )
    })
}

fn describe_grouped(
    changes: &[PostSignatureChange],
    mut item: impl FnMut(&PostSignatureChange) -> String,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut current: Option<u32> = None;
    let mut items: Vec<String> = Vec::new();
    for change in changes {
        if current != Some(change.revision) {
            if let Some(revision) = current {
                parts.push(format!("rev {revision}: {}", items.join(", ")));
                items.clear();
            }
            current = Some(change.revision);
        }
        items.push(item(change));
    }
    if let Some(revision) = current {
        parts.push(format!("rev {revision}: {}", items.join(", ")));
    }
    parts.join("; ")
}

fn explain_post(
    signature: &SignatureFacts,
    name: &str,
    signed: u32,
    changes: &[PostSignatureChange],
    unestablished: &[String],
) -> String {
    let mut out = format!(
        "signature '{name}' (revision {signed}) declaring {} has later revisions with object \
         changes: {}",
        policy_summary(signature),
        describe_changes(changes)
    );
    if !unestablished.is_empty() {
        out.push_str("; permission could not be fully established: ");
        out.push_str(unestablished.join("; ").as_str());
    }
    out
}

fn explain_violation(
    signature: &SignatureFacts,
    name: &str,
    signed: u32,
    forbidden: &[(PostSignatureChange, String)],
) -> String {
    format!(
        "signature '{name}' (revision {signed}) declares {}, but later revisions changed: {}",
        policy_summary(signature),
        describe_forbidden(forbidden)
    )
}
