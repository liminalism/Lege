//! CTC greedy decoding for PP-OCR recognition. Class layout: 0 blank, `1..=n` dictionary lines, last a space.

#[cfg(test)]
use crate::vision::reference::Tensor;
use crate::vision::runtime::compiled::CompactTop2;
use std::ops::Range;

pub(crate) struct CtcDict {
    text: String,
    entries: Vec<Range<usize>>,
}

impl CtcDict {
    pub(crate) fn from_dict_text(text: &str) -> Self {
        let text = text.to_owned();
        let base = text.as_ptr() as usize;
        let entries = text
            .lines()
            .map(|line| {
                let start = line.as_ptr() as usize - base;
                start..start + line.len()
            })
            .collect();
        Self { text, entries }
    }

    pub(crate) fn num_classes(&self) -> usize {
        self.entries.len() + 2
    }

    pub(crate) fn char_at(&self, index: usize) -> &str {
        if index == 0 {
            ""
        } else if let Some(range) = self.entries.get(index - 1) {
            &self.text[range.clone()]
        } else if index == self.entries.len() + 1 {
            " "
        } else {
            ""
        }
    }
}

pub(crate) struct CharSpan {
    pub(crate) class_index: usize,
    pub(crate) timestep: usize,
    pub(crate) confidence: f32,
}

#[cfg(test)]
fn for_each_emission(
    logits: &Tensor,
    dict: &CtcDict,
    mut emit: impl FnMut(usize, usize, f32),
) -> usize {
    let (timesteps, classes) = match logits.shape.as_slice() {
        [1, t, c] => (*t, *c),
        [t, c] => (*t, *c),
        _ => return 0,
    };
    if classes != dict.num_classes() || timesteps.checked_mul(classes) != Some(logits.data.len()) {
        return 0;
    }

    let mut prev = usize::MAX;
    for t in 0..timesteps {
        let base = t * classes;
        let mut best = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let mut second_val = f32::NEG_INFINITY;
        for c in 0..classes {
            let value = logits.data[base + c];
            if value > best_val {
                second_val = best_val;
                best_val = value;
                best = c;
            } else if value > second_val {
                second_val = value;
            }
        }
        if best != prev && best != 0 {
            let confidence = top2_confidence(best_val, second_val);
            emit(best, t, confidence.clamp(0.0, 1.0));
        }
        prev = best;
    }
    timesteps
}

fn top2_confidence(best: f32, second: f32) -> f32 {
    if (0.0..=1.0).contains(&best) {
        best
    } else {
        1.0 / (1.0 + (second - best).exp())
    }
}

pub(crate) fn ctc_greedy_decode_compact_spans(
    rows: &[CompactTop2],
    dict: &CtcDict,
) -> Vec<CharSpan> {
    let mut spans = Vec::new();
    let mut previous = usize::MAX;
    for (timestep, row) in rows.iter().enumerate() {
        let class_index = row.class_index;
        if class_index >= dict.num_classes() {
            return Vec::new();
        }
        if class_index != previous && class_index != 0 {
            spans.push(CharSpan {
                class_index,
                timestep,
                confidence: top2_confidence(row.best, row.second).clamp(0.0, 1.0),
            });
        }
        previous = class_index;
    }
    spans
}

#[cfg(test)]
pub(crate) fn ctc_greedy_decode_spans(logits: &Tensor, dict: &CtcDict) -> (Vec<CharSpan>, usize) {
    let mut spans = Vec::new();
    let timesteps = for_each_emission(logits, dict, |class_index, timestep, confidence| {
        spans.push(CharSpan {
            class_index,
            timestep,
            confidence,
        });
    });
    (spans, timesteps)
}

#[cfg(test)]
pub(crate) fn ctc_greedy_decode(logits: &Tensor, dict: &CtcDict) -> String {
    let mut out = String::new();
    for_each_emission(logits, dict, |class_index, _, _| {
        out.push_str(dict.char_at(class_index));
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits(indices: &[usize], classes: usize) -> Tensor {
        let mut data = vec![-1.0; indices.len() * classes];
        for (timestep, &class) in indices.iter().enumerate() {
            data[timestep * classes + class] = 1.0;
        }
        Tensor::new(vec![1, indices.len(), classes], data).unwrap()
    }

    #[test]
    fn greedy_decode_collapses_repeats_but_not_across_blank() {
        let dict = CtcDict::from_dict_text("a\nb\n");
        let output = logits(&[1, 1, 0, 1, 3, 2], dict.num_classes());
        assert_eq!(ctc_greedy_decode(&output, &dict), "aa b");

        let (spans, timesteps) = ctc_greedy_decode_spans(&output, &dict);
        assert_eq!(timesteps, 6);
        assert_eq!(
            spans
                .iter()
                .map(|span| (dict.char_at(span.class_index), span.timestep))
                .collect::<Vec<_>>(),
            vec![("a", 0), ("a", 3), (" ", 4), ("b", 5)]
        );
    }

    #[test]
    fn mismatched_dictionary_is_rejected_without_indexing_past_logits() {
        let dict = CtcDict::from_dict_text("a\n");
        let output = logits(&[1], 4);
        assert!(ctc_greedy_decode(&output, &dict).is_empty());
    }

    #[test]
    fn compact_decode_matches_full_logits() {
        let dict = CtcDict::from_dict_text("a\nb\n");
        let output = logits(&[1, 1, 0, 1, 3, 2], dict.num_classes());
        let rows = output
            .data
            .chunks_exact(dict.num_classes())
            .map(|row| {
                let mut ranked = row.iter().copied().enumerate().collect::<Vec<_>>();
                ranked.sort_by(|left, right| right.1.total_cmp(&left.1));
                CompactTop2 {
                    class_index: ranked[0].0,
                    best: ranked[0].1,
                    second: ranked[1].1,
                }
            })
            .collect::<Vec<_>>();
        let compact = ctc_greedy_decode_compact_spans(&rows, &dict);
        let (full, _) = ctc_greedy_decode_spans(&output, &dict);
        assert_eq!(
            compact
                .iter()
                .map(|span| (span.class_index, span.timestep))
                .collect::<Vec<_>>(),
            full.iter()
                .map(|span| (span.class_index, span.timestep))
                .collect::<Vec<_>>()
        );
    }
}
