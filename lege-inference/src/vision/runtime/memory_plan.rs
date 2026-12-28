#[cfg(feature = "debug-logging")]
use std::collections::BTreeMap;
use std::collections::{BTreeSet, HashMap};

use anyhow::{Context, Result, bail};

use crate::vision::onnx::attrs::shape_i64_to_usize;
use crate::vision::onnx::graph::PreparedGraph;
use crate::vision::onnx::types::{PlannedOp, PlannedOpKind, UnaryKind};

pub(crate) fn resolve_alias(name: &str, aliases: &HashMap<String, String>) -> String {
    let mut cur = name.to_owned();
    while let Some(next) = aliases.get(&cur) {
        if *next == cur {
            break;
        }
        cur = next.clone();
    }
    cur
}

// The planner and compiled.rs must use this same map, or liveness misses aliased consumers.
pub(crate) fn build_alias_map(ops: &[PlannedOp]) -> HashMap<String, String> {
    let mut aliases: HashMap<String, String> = HashMap::new();
    for op in ops {
        if matches!(
            &op.kind,
            PlannedOpKind::Unary(UnaryKind::Identity)
                | PlannedOpKind::Reshape { .. }
                | PlannedOpKind::Unsqueeze { .. }
                | PlannedOpKind::Squeeze { .. }
        ) {
            if let (Some(inp), Some(out)) = (op.inputs.first(), op.outputs.first()) {
                let canonical = resolve_alias(inp, &aliases);
                aliases.insert(out.clone(), canonical);
            }
        }
    }
    aliases
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum BufferRole {
    Input,
    Initializer,
    Intermediate,
    Output,
}

#[derive(Debug)]
pub(crate) struct BufferPlanEntry {
    pub(crate) id: usize,
    pub(crate) name: String,
    pub(crate) role: BufferRole,
    pub(crate) reuse_slot: Option<usize>,
    pub(crate) activation_slot: Option<usize>,
    #[cfg(feature = "debug-logging")]
    pub(crate) shape: Vec<usize>,
    #[cfg(feature = "debug-logging")]
    pub(crate) elements: usize,
    pub(crate) bytes: u64,
    pub(crate) first_use: Option<usize>,
    pub(crate) last_use: Option<usize>,
}

#[derive(Debug)]
pub(crate) struct ResidentMemoryPlan {
    entries: Vec<BufferPlanEntry>,
    #[cfg(feature = "debug-logging")]
    total_bytes: u64,
    #[cfg(feature = "debug-logging")]
    peak_live_bytes: u64,
    activation_slot_count: usize,
    reuse_slot_count: usize,
    #[cfg(feature = "debug-logging")]
    reuse_total_bytes: u64,
    #[cfg(feature = "debug-logging")]
    input_count: usize,
    #[cfg(feature = "debug-logging")]
    initializer_count: usize,
    #[cfg(feature = "debug-logging")]
    intermediate_count: usize,
    #[cfg(feature = "debug-logging")]
    output_count: usize,
}

impl ResidentMemoryPlan {
    pub(crate) fn from_graph(graph: &PreparedGraph) -> Result<Self> {
        let aliases = build_alias_map(&graph.planned_ops);
        let canon = |name: &str| resolve_alias(name, &aliases);

        let mut op_referenced = BTreeSet::<String>::new();
        for op in &graph.planned_ops {
            for name in op.inputs.iter().chain(op.outputs.iter()) {
                op_referenced.insert(canon(name));
            }
        }
        let output_names = graph
            .outputs
            .iter()
            .map(|n| canon(n))
            .collect::<BTreeSet<_>>();
        // Graph inputs consumed exclusively by host_gathers do not need a GPU storage buffer.
        let input_names = graph
            .inputs
            .iter()
            .map(|n| canon(n))
            .filter(|name| op_referenced.contains(name) || output_names.contains(name))
            .collect::<BTreeSet<_>>();
        let host_gather_output_names = graph
            .host_gathers
            .iter()
            .map(|g| canon(&g.output_buf_name))
            .collect::<BTreeSet<_>>();
        let mut initializer_names = graph.constants.keys().cloned().collect::<BTreeSet<_>>();
        initializer_names.extend(graph.constants_f16.keys().cloned());
        initializer_names.extend(graph.constants_quant.keys().cloned());

        let mut buffer_names = BTreeSet::<String>::new();
        buffer_names.extend(input_names.iter().cloned());
        buffer_names.extend(host_gather_output_names.iter().cloned());
        buffer_names.extend(output_names.iter().cloned());
        buffer_names.extend(initializer_names.iter().cloned());
        buffer_names.extend(op_referenced.iter().cloned());

        let mut first_use = HashMap::<String, usize>::new();
        let mut last_use = HashMap::<String, usize>::new();
        for (index, op) in graph.planned_ops.iter().enumerate() {
            for name in op.inputs.iter().chain(op.outputs.iter()) {
                let name = canon(name);
                first_use.entry(name.clone()).or_insert(index);
                last_use.insert(name, index);
            }
        }

        let mut entries = Vec::with_capacity(buffer_names.len());
        #[cfg(feature = "debug-logging")]
        let mut total_bytes = 0u64;
        #[cfg(feature = "debug-logging")]
        let mut input_count = 0usize;
        #[cfg(feature = "debug-logging")]
        let mut initializer_count = 0usize;
        #[cfg(feature = "debug-logging")]
        let mut intermediate_count = 0usize;
        #[cfg(feature = "debug-logging")]
        let mut output_count = 0usize;

        for name in buffer_names {
            let shape_i64 = graph
                .known_shapes
                .get(&name)
                .with_context(|| format!("missing known shape for resident buffer `{name}`"))?;
            let shape = shape_i64_to_usize(shape_i64)?;
            let elements = shape.iter().try_fold(1usize, |elements, &dim| {
                elements.checked_mul(dim).with_context(|| {
                    format!("resident buffer `{name}` element count overflows usize")
                })
            })?;
            let bytes = if graph.constants_f16.contains_key(&name) {
                (elements as u64)
                    .checked_mul(2)
                    .and_then(|b| b.checked_add(3))
                    .map(|b| (b / 4) * 4)
                    .with_context(|| format!("resident F16 buffer `{name}` byte size overflow"))?
            } else if let Some(q) = graph.constants_quant.get(&name) {
                q.byte_len()
            } else {
                (elements as u64)
                    .checked_mul(std::mem::size_of::<f32>() as u64)
                    .with_context(|| format!("resident buffer `{name}` byte size overflow"))?
            };
            if bytes == 0 {
                if initializer_names.contains(&name) {
                    continue;
                }
                bail!("resident runtime buffer `{name}` has zero bytes");
            }

            let role = if input_names.contains(&name) {
                #[cfg(feature = "debug-logging")]
                {
                    input_count += 1;
                }
                BufferRole::Input
            } else if output_names.contains(&name) {
                #[cfg(feature = "debug-logging")]
                {
                    output_count += 1;
                }
                BufferRole::Output
            } else if initializer_names.contains(&name) {
                #[cfg(feature = "debug-logging")]
                {
                    initializer_count += 1;
                }
                BufferRole::Initializer
            } else {
                #[cfg(feature = "debug-logging")]
                {
                    intermediate_count += 1;
                }
                BufferRole::Intermediate
            };

            #[cfg(feature = "debug-logging")]
            {
                total_bytes = total_bytes
                    .checked_add(bytes)
                    .context("resident memory total byte size overflow")?;
            }
            entries.push(BufferPlanEntry {
                id: entries.len(),
                name,
                role,
                reuse_slot: None,
                activation_slot: None,
                #[cfg(feature = "debug-logging")]
                shape,
                #[cfg(feature = "debug-logging")]
                elements,
                bytes,
                first_use: None,
                last_use: None,
            });
        }

        for entry in &mut entries {
            entry.first_use = if initializer_names.contains(&entry.name)
                || input_names.contains(&entry.name)
                || host_gather_output_names.contains(&entry.name)
            {
                Some(0)
            } else {
                first_use.get(&entry.name).copied()
            };
            entry.last_use =
                if initializer_names.contains(&entry.name) || output_names.contains(&entry.name) {
                    graph.planned_ops.len().checked_sub(1)
                } else {
                    last_use.get(&entry.name).copied().or_else(|| {
                        (input_names.contains(&entry.name)
                            || host_gather_output_names.contains(&entry.name))
                        .then_some(0)
                    })
                };
        }

        #[cfg(feature = "debug-logging")]
        let peak_live_bytes = peak_live_bytes(&entries, graph.planned_ops.len());
        let (activation_slot_count, reuse_slots) = partition_and_assign_slots(&mut entries);
        #[cfg(feature = "debug-logging")]
        let reuse_total_bytes = reuse_slots.iter().map(|slot| slot.bytes).sum::<u64>();

        Ok(Self {
            entries,
            #[cfg(feature = "debug-logging")]
            total_bytes,
            #[cfg(feature = "debug-logging")]
            peak_live_bytes,
            activation_slot_count,
            reuse_slot_count: reuse_slots.len(),
            #[cfg(feature = "debug-logging")]
            reuse_total_bytes,
            #[cfg(feature = "debug-logging")]
            input_count,
            #[cfg(feature = "debug-logging")]
            initializer_count,
            #[cfg(feature = "debug-logging")]
            intermediate_count,
            #[cfg(feature = "debug-logging")]
            output_count,
        })
    }

    #[cfg(feature = "debug-logging")]
    pub(crate) fn print(&self, verbose: bool) {
        println!("resident GPU memory plan (v1 one-buffer-per-tensor)");
        println!("  buffers: {}", self.entries.len());
        println!(
            "    inputs={} initializers={} intermediates={} outputs={}",
            self.input_count, self.initializer_count, self.intermediate_count, self.output_count
        );
        println!(
            "  total storage: {} bytes ({:.2} MiB)",
            self.total_bytes,
            self.total_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "  peak live storage from first/last-use metadata: {} bytes ({:.2} MiB)",
            self.peak_live_bytes,
            self.peak_live_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "  reusable slot plan: {} physical buffers, {} bytes ({:.2} MiB)",
            self.reuse_slot_count,
            self.reuse_total_bytes,
            self.reuse_total_bytes as f64 / (1024.0 * 1024.0)
        );

        if let Some(entry) = self.entries.iter().max_by_key(|entry| entry.bytes) {
            println!(
                "  largest buffer: #{} {} {:?} {} bytes ({:.2} MiB) shape={:?}",
                entry.id,
                entry.name,
                entry.role,
                entry.bytes,
                entry.bytes as f64 / (1024.0 * 1024.0),
                entry.shape
            );
        }

        let mut by_role = BTreeMap::<BufferRole, (usize, u64)>::new();
        for entry in &self.entries {
            let totals = by_role.entry(entry.role).or_default();
            totals.0 += 1;
            totals.1 += entry.bytes;
        }
        println!("  storage by role:");
        for (role, (count, bytes)) in by_role {
            println!(
                "    {role:?}: {count} buffers, {bytes} bytes ({:.2} MiB)",
                bytes as f64 / (1024.0 * 1024.0)
            );
        }

        println!("  inputs:");
        for entry in self.input_entries() {
            println!("    {} shape={:?}", entry.name, entry.shape);
        }
        println!("  outputs:");
        for entry in self.output_entries() {
            println!("    {} shape={:?}", entry.name, entry.shape);
        }

        if verbose {
            println!("  buffers:");
            for entry in &self.entries {
                println!(
                    "    #{:04} slot={} {:?} bytes={} elems={} shape={:?} first_use={} last_use={} name={}",
                    entry.id,
                    format_optional_index(entry.reuse_slot),
                    entry.role,
                    entry.bytes,
                    entry.elements,
                    entry.shape,
                    format_optional_index(entry.first_use),
                    format_optional_index(entry.last_use),
                    entry.name
                );
            }
        }
    }

    pub(crate) fn activation_slot_count(&self) -> usize {
        self.activation_slot_count
    }

    pub(crate) fn slot_sizes(&self) -> Vec<u64> {
        let mut sizes = vec![0u64; self.reuse_slot_count];
        for entry in &self.entries {
            if let Some(slot) = entry.reuse_slot {
                sizes[slot] = sizes[slot].max(entry.bytes);
            }
        }
        sizes
    }

    pub(crate) fn entries(&self) -> impl Iterator<Item = &BufferPlanEntry> {
        self.entries.iter()
    }

    #[cfg(feature = "debug-logging")]
    pub(crate) fn input_entries(&self) -> impl Iterator<Item = &BufferPlanEntry> {
        self.entries
            .iter()
            .filter(|entry| entry.role == BufferRole::Input)
    }

    pub(crate) fn initializer_entries(&self) -> impl Iterator<Item = &BufferPlanEntry> {
        self.entries
            .iter()
            .filter(|entry| entry.role == BufferRole::Initializer)
    }

    #[cfg(feature = "debug-logging")]
    pub(crate) fn output_entries(&self) -> impl Iterator<Item = &BufferPlanEntry> {
        self.entries
            .iter()
            .filter(|entry| entry.role == BufferRole::Output)
    }
}

#[cfg(feature = "debug-logging")]
fn format_optional_index(index: Option<usize>) -> String {
    index
        .map(|index| index.to_string())
        .unwrap_or_else(|| "-".to_owned())
}

#[cfg(feature = "debug-logging")]
fn peak_live_bytes(entries: &[BufferPlanEntry], step_count: usize) -> u64 {
    let mut peak = 0u64;
    for step in 0..step_count {
        let live = entries
            .iter()
            .filter(|entry| {
                let first = entry.first_use.unwrap_or(usize::MAX);
                let last = entry.last_use.unwrap_or(0);
                first <= step && step <= last
            })
            .map(|entry| entry.bytes)
            .sum::<u64>();
        peak = peak.max(live);
    }
    peak
}

#[derive(Debug)]
struct ReuseSlot {
    bytes: u64,
    intervals: Vec<(usize, usize)>,
}

// Partition activation slots (`0..activation_slot_count`) from initializer slots
// (`activation_slot_count..total_slots`) so SharedActivationPool indices never shift or
// collide with Initializer buffers across buckets.
fn partition_and_assign_slots(entries: &mut [BufferPlanEntry]) -> (usize, Vec<ReuseSlot>) {
    let mut act_indices = Vec::new();
    let mut init_indices = Vec::new();
    for (index, entry) in entries.iter().enumerate() {
        if entry.role == BufferRole::Initializer {
            init_indices.push(index);
        } else {
            act_indices.push(index);
        }
    }

    let mut slots = assign_reuse_slots_for_indices(entries, &act_indices, 0);
    let activation_slot_count = slots.len();
    for &idx in &act_indices {
        entries[idx].activation_slot = entries[idx].reuse_slot;
    }

    init_indices.sort_by_key(|&index| (entries[index].bytes, entries[index].id));
    for idx in init_indices {
        if entries[idx].first_use.is_none() {
            continue;
        }
        let first_use = entries[idx].first_use.unwrap();
        let last_use = entries[idx].last_use.unwrap_or(first_use);
        let slot_index = slots.len();
        slots.push(ReuseSlot {
            bytes: entries[idx].bytes,
            intervals: vec![(first_use, last_use)],
        });
        entries[idx].reuse_slot = Some(slot_index);
        entries[idx].activation_slot = None;
    }

    (activation_slot_count, slots)
}

#[cfg(test)]
fn assign_reuse_slots(entries: &mut [BufferPlanEntry]) -> Vec<ReuseSlot> {
    let indices: Vec<usize> = (0..entries.len()).collect();
    assign_reuse_slots_for_indices(entries, &indices, 0)
}

fn assign_reuse_slots_for_indices(
    entries: &mut [BufferPlanEntry],
    indices: &[usize],
    slot_offset: usize,
) -> Vec<ReuseSlot> {
    let mut sorted = indices.to_vec();
    sorted.sort_by_key(|&index| {
        let entry = &entries[index];
        (
            std::cmp::Reverse(entry.bytes),
            entry.first_use.unwrap_or(usize::MAX),
            entry.last_use.unwrap_or(0),
            entry.id,
        )
    });

    let mut slots = Vec::<ReuseSlot>::new();
    for entry_index in sorted {
        let entry = &entries[entry_index];
        let Some(first_use) = entry.first_use else {
            continue;
        };
        let last_use = entry.last_use.unwrap_or(first_use);
        let bytes = entry.bytes;

        let best_slot = slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| {
                slot.intervals
                    .iter()
                    .all(|&(a, b)| last_use < a || b < first_use)
            })
            .min_by_key(|(_, slot)| {
                let growth = bytes.saturating_sub(slot.bytes);
                let waste = slot.bytes.saturating_sub(bytes);
                (growth, waste, slot.intervals.len())
            })
            .map(|(index, _)| index);

        let local_slot = if let Some(slot_index) = best_slot {
            slots[slot_index].intervals.push((first_use, last_use));
            slots[slot_index].bytes = slots[slot_index].bytes.max(bytes);
            slot_index
        } else {
            slots.push(ReuseSlot {
                bytes,
                intervals: vec![(first_use, last_use)],
            });
            slots.len() - 1
        };
        entries[entry_index].reuse_slot = Some(slot_offset + local_slot);
    }
    slots
}

#[cfg(test)]
mod tests {
    use super::*;

    fn intermediate(id: usize, first_use: usize, last_use: usize, bytes: u64) -> BufferPlanEntry {
        BufferPlanEntry {
            id,
            name: format!("tensor_{id}"),
            role: BufferRole::Intermediate,
            reuse_slot: None,
            activation_slot: None,
            #[cfg(feature = "debug-logging")]
            shape: vec![bytes as usize / std::mem::size_of::<f32>()],
            #[cfg(feature = "debug-logging")]
            elements: bytes as usize / std::mem::size_of::<f32>(),
            bytes,
            first_use: Some(first_use),
            last_use: Some(last_use),
        }
    }

    #[test]
    fn adjacent_non_overlapping_lifetimes_reuse_a_slot() {
        let mut entries = vec![intermediate(0, 0, 2, 16), intermediate(1, 3, 4, 32)];
        let slots = assign_reuse_slots(&mut entries);

        assert_eq!(slots.len(), 1);
        assert_eq!(slots[0].bytes, 32);
        assert_eq!(entries[0].reuse_slot, entries[1].reuse_slot);
    }

    #[test]
    fn lifetimes_used_by_the_same_step_do_not_alias() {
        let mut entries = vec![intermediate(0, 0, 2, 16), intermediate(1, 2, 4, 32)];
        let slots = assign_reuse_slots(&mut entries);

        assert_eq!(slots.len(), 2);
        assert_ne!(entries[0].reuse_slot, entries[1].reuse_slot);
    }

    #[test]
    fn f16_initializer_buffer_bytes_aligns_odd_element_counts_to_4_bytes() {
        use std::collections::BTreeMap;

        use crate::vision::onnx::types::PlannedOp;

        let graph = PreparedGraph {
            inputs: vec!["x".to_owned()],
            outputs: vec!["y".to_owned()],
            known_shapes: BTreeMap::from([
                ("x".to_owned(), vec![1, 3]),
                ("w1".to_owned(), vec![1, 1]),
                ("w2".to_owned(), vec![1, 2]),
                ("w3".to_owned(), vec![3, 1]),
                ("w768".to_owned(), vec![768, 1]),
                ("y".to_owned(), vec![1, 1]),
            ]),
            planned_ops: vec![PlannedOp {
                name: "mm".to_owned(),
                inputs: vec!["x".to_owned(), "w3".to_owned()],
                outputs: vec!["y".to_owned()],
                input_shapes: vec![vec![1, 3], vec![3, 1]],
                output_shapes: vec![vec![1, 1]],
                kind: PlannedOpKind::MatMul,
            }],
            constants: HashMap::new(),
            constants_f16: HashMap::from([
                ("w1".to_owned(), (vec![1, 1], vec![0x3c00])),
                ("w2".to_owned(), (vec![1, 2], vec![0x3c00, 0x4000])),
                ("w3".to_owned(), (vec![3, 1], vec![0x3c00; 3])),
                ("w768".to_owned(), (vec![768, 1], vec![0x3c00; 768])),
            ]),
            constants_quant: HashMap::new(),
            host_gathers: Vec::new(),
        };

        let plan = ResidentMemoryPlan::from_graph(&graph).expect("memory plan");
        let bytes_for = |name: &str| {
            plan.entries()
                .find(|e| e.name == name)
                .unwrap_or_else(|| panic!("missing entry {name}"))
                .bytes
        };
        assert_eq!(bytes_for("w1"), 4);
        assert_eq!(bytes_for("w2"), 4);
        assert_eq!(bytes_for("w3"), 8);
        assert_eq!(bytes_for("w768"), 1536);
    }

    #[test]
    fn largest_first_interval_coloring_uses_two_large_slots_instead_of_three() {
        // Models ModernBERT attention: a small long-lived tensor [0, 100] starts before
        // three large [B,12,L,L] attention matrices [10, 12], [11, 14], [13, 15].
        // Chronological placement let the small tensor steal an idle large slot; largest-first
        // keeps the three large buffers in strictly 2 large slots.
        let small_long_lived = intermediate(0, 0, 100, 1024);
        let large_a = intermediate(1, 10, 12, 48 * 1024 * 1024);
        let large_b = intermediate(2, 11, 14, 48 * 1024 * 1024);
        let large_c = intermediate(3, 13, 15, 48 * 1024 * 1024);
        let mut entries = vec![small_long_lived, large_a, large_b, large_c];

        let slots = assign_reuse_slots(&mut entries);
        let large_slot_count = slots.iter().filter(|s| s.bytes >= 48 * 1024 * 1024).count();
        assert_eq!(large_slot_count, 2, "expected 2 large slots, got {slots:?}");
        assert_eq!(entries[1].reuse_slot, entries[3].reuse_slot);
        assert_ne!(entries[1].reuse_slot, entries[2].reuse_slot);
        assert_ne!(entries[0].reuse_slot, entries[1].reuse_slot);
        assert_ne!(entries[0].reuse_slot, entries[2].reuse_slot);
    }

    #[test]
    fn initializer_and_activation_slots_are_strictly_partitioned() {
        let mut entries = vec![
            BufferPlanEntry {
                id: 0,
                name: "weight_big".to_owned(),
                role: BufferRole::Initializer,
                reuse_slot: None,
                activation_slot: None,
                #[cfg(feature = "debug-logging")]
                shape: vec![1024],
                #[cfg(feature = "debug-logging")]
                elements: 1024,
                bytes: 4096,
                first_use: Some(0),
                last_use: Some(4),
            },
            intermediate(1, 0, 2, 128),
            intermediate(2, 3, 4, 256),
        ];

        let (act_slots, slots) = partition_and_assign_slots(&mut entries);
        assert_eq!(act_slots, 1);
        assert_eq!(slots.len(), 2);
        assert_eq!(entries[1].activation_slot, Some(0));
        assert_eq!(entries[2].activation_slot, Some(0));
        assert_eq!(entries[1].reuse_slot, Some(0));
        assert_eq!(entries[2].reuse_slot, Some(0));
        assert_eq!(entries[0].activation_slot, None);
        assert_eq!(entries[0].reuse_slot, Some(1));
    }
}
