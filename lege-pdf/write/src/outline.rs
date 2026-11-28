//! Items carry output page indices (Lege resolves reflow mappings first). An item whose page was not
//! written is skipped with its subtree, as the old writer did.

use std::io::Write;

use crate::pages::WrittenPageSlots;
use crate::serialize::{write_i64, write_name, write_real, write_ref, write_text_string};
use crate::sink::PdfSink;
use crate::types::{ObjectId, Result};

#[derive(Clone, Debug, PartialEq)]
pub struct OutlineItem {
    pub title: String,
    pub page_index: u32,
    pub top: Option<f32>,
    pub children: Vec<OutlineItem>,
}

struct Node {
    id: ObjectId,
    title: String,
    page: ObjectId,
    top: Option<f32>,
    children: Vec<Node>,
}

pub fn write_outline<W: Write>(
    sink: &mut PdfSink<W>,
    slots: &WrittenPageSlots,
    items: &[OutlineItem],
) -> Result<Option<ObjectId>> {
    let root_id = sink.alloc_id();
    let nodes = build_nodes(sink, slots, items);
    if nodes.is_empty() {
        return Ok(None);
    }

    write_nodes(sink, &nodes, root_id)?;

    let total: i64 = nodes.iter().map(|n| 1 + descendants(n)).sum();
    let mut d = Vec::new();
    d.extend_from_slice(b"<<");
    key(&mut d, b"Type");
    write_name(&mut d, b"Outlines");
    key(&mut d, b"First");
    write_ref(&mut d, nodes.first().unwrap().id);
    key(&mut d, b"Last");
    write_ref(&mut d, nodes.last().unwrap().id);
    key(&mut d, b"Count");
    write_i64(&mut d, total);
    d.extend_from_slice(b">>");
    sink.write_indirect(root_id, &d)?;

    Ok(Some(root_id))
}

fn build_nodes<W: Write>(
    sink: &mut PdfSink<W>,
    slots: &WrittenPageSlots,
    items: &[OutlineItem],
) -> Vec<Node> {
    let mut out = Vec::new();
    for item in items {
        let Some(page) = slots.page_id(item.page_index) else {
            continue;
        };
        let id = sink.alloc_id();
        let children = build_nodes(sink, slots, &item.children);
        out.push(Node {
            id,
            title: item.title.clone(),
            page,
            top: item.top,
            children,
        });
    }
    out
}

fn write_nodes<W: Write>(sink: &mut PdfSink<W>, nodes: &[Node], parent: ObjectId) -> Result<()> {
    for (i, node) in nodes.iter().enumerate() {
        let prev = if i > 0 { Some(nodes[i - 1].id) } else { None };
        let next = nodes.get(i + 1).map(|n| n.id);

        let mut d = Vec::new();
        d.extend_from_slice(b"<<");
        key(&mut d, b"Title");
        write_text_string(&mut d, &node.title);
        key(&mut d, b"Parent");
        write_ref(&mut d, parent);
        if let Some(p) = prev {
            key(&mut d, b"Prev");
            write_ref(&mut d, p);
        }
        if let Some(n) = next {
            key(&mut d, b"Next");
            write_ref(&mut d, n);
        }
        if !node.children.is_empty() {
            key(&mut d, b"First");
            write_ref(&mut d, node.children.first().unwrap().id);
            key(&mut d, b"Last");
            write_ref(&mut d, node.children.last().unwrap().id);
            key(&mut d, b"Count");
            write_i64(&mut d, descendants(node));
        }
        key(&mut d, b"Dest");
        d.push(b'[');
        write_ref(&mut d, node.page);
        match node.top {
            Some(top) if top.is_finite() => {
                d.extend_from_slice(b" /XYZ null ");
                write_real(&mut d, top as f64);
                d.extend_from_slice(b" null]");
            }
            _ => d.extend_from_slice(b" /Fit]"),
        }
        d.extend_from_slice(b">>");
        sink.write_indirect(node.id, &d)?;

        write_nodes(sink, &node.children, node.id)?;
    }
    Ok(())
}

fn descendants(node: &Node) -> i64 {
    node.children.iter().map(|c| 1 + descendants(c)).sum()
}

fn key(d: &mut Vec<u8>, k: &[u8]) {
    write_name(d, k);
    d.push(b' ');
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slots_with(n: usize) -> WrittenPageSlots {
        let mut s = WrittenPageSlots::new(n);
        for i in 0..n {
            s.set(i as u32, ObjectId::new(100 + i as u32)).unwrap();
        }
        s
    }

    #[test]
    fn empty_or_unresolved_yields_none() {
        let mut sink = PdfSink::new(Vec::new(), "1.7").unwrap();
        let slots = slots_with(1);
        assert!(write_outline(&mut sink, &slots, &[]).unwrap().is_none());

        let items = vec![OutlineItem {
            title: "x".into(),
            page_index: 9,
            top: None,
            children: vec![],
        }];
        assert!(write_outline(&mut sink, &slots, &items).unwrap().is_none());
    }

    #[test]
    fn nested_tree_links_correctly() {
        let mut sink = PdfSink::new(Vec::new(), "1.7").unwrap();
        let slots = slots_with(3);
        let items = vec![
            OutlineItem {
                title: "Chapter 1".into(),
                page_index: 0,
                top: None,
                children: vec![OutlineItem {
                    title: "Section 1.1".into(),
                    page_index: 1,
                    top: None,
                    children: vec![],
                }],
            },
            OutlineItem {
                title: "Chapter 2".into(),
                page_index: 2,
                top: Some(742.5),
                children: vec![],
            },
        ];
        let root = write_outline(&mut sink, &slots, &items).unwrap().unwrap();
        let t = String::from_utf8_lossy(&sink.finish().unwrap()).into_owned();

        assert!(t.contains("/Type /Outlines"));
        assert!(t.contains("/Count 3"), "{t}");
        assert!(t.contains("(Chapter 1)"));
        assert!(t.contains("(Section 1.1)"));
        assert!(t.contains("/Dest [100 0 R /Fit]"));
        assert!(t.contains("/Dest [101 0 R /Fit]"));
        assert!(
            t.contains("/Dest [102 0 R /XYZ null 742.5 null]"),
            "a node with a title position gets an /XYZ destination: {t}"
        );
        assert!(t.contains("/Count 1"), "{t}");
        assert!(root.num >= 1);
    }

    #[test]
    fn unicode_title_is_utf16_bom_hex() {
        let mut sink = PdfSink::new(Vec::new(), "1.7").unwrap();
        let slots = slots_with(1);
        let items = vec![OutlineItem {
            title: "Café".into(),
            page_index: 0,
            top: None,
            children: vec![],
        }];
        write_outline(&mut sink, &slots, &items).unwrap();
        let t = String::from_utf8_lossy(&sink.finish().unwrap()).into_owned();
        assert!(t.contains("<FEFF00430061006600E9>"), "{t}");
    }
}
