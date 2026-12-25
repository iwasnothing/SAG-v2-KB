use crate::theme;
use gpui::*;
use sag_core::corpus_views::{AliasGraph, CorpusTreeDocument};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorpusSubView {
    Treemap,
    AliasNetwork,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreemapColorMode {
    IngestionStatus,
    GuardrailHealth,
}

pub struct CorpusExplorerState {
    pub sub_view: CorpusSubView,
    pub color_mode: TreemapColorMode,
    pub min_idf: f64,
    pub ego_doc_id: Option<String>,
}

impl Default for CorpusExplorerState {
    fn default() -> Self {
        Self {
            sub_view: CorpusSubView::Treemap,
            color_mode: TreemapColorMode::IngestionStatus,
            min_idf: 1.0,
            ego_doc_id: None,
        }
    }
}

pub enum CorpusAction {
    SwitchSubView(CorpusSubView),
    SetColorMode(TreemapColorMode),
    StepMinIdf(f64),
    SetEgoDoc(Option<String>),
    SelectPassage(i64),
    Refresh,
}

/// Render Mode 2: Corpus Explorer (Hierarchical `heading_lineage` Treemap & Projected Lexical Alias Network).
pub fn render_corpus_explorer<V: 'static>(
    tree: &[CorpusTreeDocument],
    graph: &AliasGraph,
    state: &CorpusExplorerState,
    on_action: impl Fn(&mut V, CorpusAction, &mut Context<V>) + Clone + 'static,
    cx: &mut Context<V>,
) -> impl IntoElement {
    let cb_tm = on_action.clone();
    let cb_net = on_action.clone();
    let cb_ref = on_action.clone();

    let mut toolbar = div()
        .flex()
        .items_center()
        .justify_between()
        .p_2()
        .rounded_md()
        .bg(theme::bg_panel())
        .border_1()
        .border_color(theme::border_subtle())
        .child(
            div()
                .flex()
                .gap_2()
                .child(tab_btn(
                    "subview-treemap",
                    "View A: Heading Lineage Treemap",
                    state.sub_view == CorpusSubView::Treemap,
                    move |this, _, _, cx| cb_tm(this, CorpusAction::SwitchSubView(CorpusSubView::Treemap), cx),
                    cx,
                ))
                .child(tab_btn(
                    "subview-alias",
                    "View B: Projected Lexical Alias Network",
                    state.sub_view == CorpusSubView::AliasNetwork,
                    move |this, _, _, cx| cb_net(this, CorpusAction::SwitchSubView(CorpusSubView::AliasNetwork), cx),
                    cx,
                )),
        );

    let mut right_bar = div().flex().items_center().gap_2();
    match state.sub_view {
        CorpusSubView::Treemap => {
            let cb_st = on_action.clone();
            let cb_gr = on_action.clone();
            right_bar = right_bar
                .child(tab_btn(
                    "color-status",
                    "Color: Ingestion Status",
                    state.color_mode == TreemapColorMode::IngestionStatus,
                    move |this, _, _, cx| cb_st(this, CorpusAction::SetColorMode(TreemapColorMode::IngestionStatus), cx),
                    cx,
                ))
                .child(tab_btn(
                    "color-guard",
                    "Color: Guardrail Health",
                    state.color_mode == TreemapColorMode::GuardrailHealth,
                    move |this, _, _, cx| cb_gr(this, CorpusAction::SetColorMode(TreemapColorMode::GuardrailHealth), cx),
                    cx,
                ));
        }
        CorpusSubView::AliasNetwork => {
            let cb_m = on_action.clone();
            let cb_p = on_action.clone();
            let cb_clr = on_action.clone();
            right_bar = right_bar
                .child(tab_btn(
                    "idf-minus",
                    &format!("IDF >= {:.1} -", state.min_idf),
                    false,
                    move |this, _, _, cx| cb_m(this, CorpusAction::StepMinIdf(-0.5), cx),
                    cx,
                ))
                .child(tab_btn(
                    "idf-plus",
                    "+",
                    false,
                    move |this, _, _, cx| cb_p(this, CorpusAction::StepMinIdf(0.5), cx),
                    cx,
                ));
            if state.ego_doc_id.is_some() {
                right_bar = right_bar.child(tab_btn(
                    "ego-clear",
                    "Clear Ego Focus",
                    true,
                    move |this, _, _, cx| cb_clr(this, CorpusAction::SetEgoDoc(None), cx),
                    cx,
                ));
            }
        }
    }
    right_bar = right_bar.child(tab_btn(
        "corpus-refresh",
        "Refresh",
        false,
        move |this, _, _, cx| cb_ref(this, CorpusAction::Refresh, cx),
        cx,
    ));
    toolbar = toolbar.child(right_bar);

    let mut content = div()
        .id("corpus-scroll")
        .flex_1()
        .flex()
        .flex_col()
        .gap_3()
        .overflow_y_scroll();

    match state.sub_view {
        CorpusSubView::Treemap => {
            if tree.is_empty() {
                content = content.child(
                    div()
                        .p_4()
                        .text_xs()
                        .text_color(theme::text_muted())
                        .child("No documents indexed yet. Enter a folder path in the Left Rail and click Ingest Folder."),
                );
            } else {
                for doc in tree {
                    let mut tiles = div().flex().flex_wrap().gap_2();
                    for p in &doc.passages {
                        let width = ((p.char_len as f32 / 12.0).clamp(130.0, 320.0)).round();
                        let tile_border = match state.color_mode {
                            TreemapColorMode::IngestionStatus => {
                                if p.status == "final" {
                                    theme::accent_green()
                                } else {
                                    theme::accent_amber()
                                }
                            }
                            TreemapColorMode::GuardrailHealth => {
                                if p.guardrail_ok {
                                    theme::accent_blue()
                                } else {
                                    theme::accent_red()
                                }
                            }
                        };
                        let pid = p.passage_id;
                        let cb = on_action.clone();
                        tiles = tiles.child(
                            div()
                                .id(SharedString::from(format!("tm-tile-{}", pid)))
                                .cursor_pointer()
                                .w(px(width))
                                .p_2()
                                .rounded_md()
                                .bg(theme::bg_card())
                                .border_2()
                                .border_color(tile_border)
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    cb(this, CorpusAction::SelectPassage(pid), cx);
                                }))
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(theme::text_primary())
                                        .child(format!("#{} {}", p.passage_id, p.heading)),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(theme::accent_teal())
                                        .child(p.heading_lineage.clone()),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(theme::text_muted())
                                        .child(format!("{} chars • {}", p.char_len, p.status)),
                                ),
                        );
                    }

                    content = content.child(
                        div()
                            .flex()
                            .flex_col()
                            .gap_2()
                            .p_3()
                            .rounded_md()
                            .bg(theme::bg_panel())
                            .border_1()
                            .border_color(theme::border_subtle())
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(theme::text_primary())
                                            .child(doc.title.clone()),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme::text_muted())
                                            .child(format!(
                                                "{} passages • {} chars",
                                                doc.passages.len(),
                                                doc.total_chars
                                            )),
                                    ),
                            )
                            .child(tiles),
                    );
                }
            }
        }
        CorpusSubView::AliasNetwork => {
            let mut nodes_wrap = div().flex().flex_wrap().gap_2();
            for n in &graph.nodes {
                let did = n.id.clone();
                let is_ego = state.ego_doc_id.as_deref() == Some(n.id.as_str());
                let cb = on_action.clone();
                nodes_wrap = nodes_wrap.child(
                    div()
                        .id(SharedString::from(format!("alias-node-{}", n.id)))
                        .cursor_pointer()
                        .p_2()
                        .rounded_md()
                        .bg(theme::bg_card())
                        .border_2()
                        .border_color(if is_ego {
                            theme::accent_amber()
                        } else {
                            theme::accent_blue()
                        })
                        .on_click(cx.listener(move |this, _, _, cx| {
                            cb(this, CorpusAction::SetEgoDoc(Some(did.clone())), cx);
                        }))
                        .child(
                            div()
                                .text_xs()
                                .font_weight(FontWeight::BOLD)
                                .text_color(theme::text_primary())
                                .child(n.label.clone()),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme::text_muted())
                                .child(format!("{} passages • click for Ego-Net", n.passage_count)),
                        ),
                );
            }

            let mut edges_col = div().flex().flex_col().gap_1();
            for e in &graph.edges {
                edges_col = edges_col.child(
                    div()
                        .p_2()
                        .rounded_sm()
                        .bg(theme::bg_card())
                        .border_1()
                        .border_color(theme::border_subtle())
                        .text_xs()
                        .text_color(theme::text_secondary())
                        .child(format!(
                            "{} ⟷ {}  (shared {}: {})",
                            e.source,
                            e.target,
                            e.weight as usize,
                            e.shared_terms.join(", ")
                        )),
                );
            }

            content = content
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::BOLD)
                        .text_color(theme::text_secondary())
                        .child(format!("Document Nodes ({})", graph.nodes.len())),
                )
                .child(nodes_wrap)
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::BOLD)
                        .text_color(theme::text_secondary())
                        .child(format!("Projected Lexical Alias Bridges ({})", graph.edges.len())),
                )
                .child(edges_col);
        }
    }

    div()
        .flex_1()
        .h_full()
        .flex()
        .flex_col()
        .gap_3()
        .p_3()
        .bg(theme::bg_root())
        .overflow_hidden()
        .child(toolbar)
        .child(content)
}

fn tab_btn<V: 'static>(
    id: &'static str,
    label: &str,
    active: bool,
    handler: impl Fn(&mut V, &ClickEvent, &mut Window, &mut Context<V>) + 'static,
    cx: &mut Context<V>,
) -> impl IntoElement {
    div()
        .id(id)
        .cursor_pointer()
        .px_2()
        .py_1()
        .rounded_sm()
        .bg(if active {
            theme::accent_blue()
        } else {
            theme::bg_card()
        })
        .text_xs()
        .text_color(if active {
            theme::bg_root()
        } else {
            theme::text_primary()
        })
        .on_click(cx.listener(handler))
        .child(label.to_string())
}
