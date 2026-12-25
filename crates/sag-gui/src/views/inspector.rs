use crate::theme;
use gpui::*;
use sag_core::corpus_views::PassageContextResponse;
use std::collections::HashSet;

pub struct InspectorProps<'a> {
    pub context: Option<&'a PassageContextResponse>,
    pub selected_jev_score: Option<f64>,
    pub selected_bm25_score: Option<f64>,
    pub selected_protected: bool,
    pub selected_hop_type: Option<&'a str>,
    pub query_terms: &'a [String],
    pub bridging_terms: &'a [String],
    pub expand_neighbors: bool,
}

/// Render the Right Inspector Drawer (Source Verifier) with:
/// - Full `heading_lineage` breadcrumb & leaf `heading`
/// - Tri-color highlighted body (Blue=query terms, Amber=bridging terms, Underline=lexical aliases)
/// - Expand Neighbors (`passage_id - 1` / `+ 1`)
/// - Inline Phase B Boundary Probability Strip (`p >= 0.70` cut line)
pub fn render_inspector<V: 'static>(
    props: InspectorProps<'_>,
    on_toggle_neighbors: impl Fn(&mut V, &ClickEvent, &mut Window, &mut Context<V>) + 'static,
    on_select_passage: impl Fn(&mut V, i64, &mut Context<V>) + Clone + 'static,
    cx: &mut Context<V>,
) -> impl IntoElement {
    let mut root = div()
        .w(px(380.0))
        .h_full()
        .flex()
        .flex_col()
        .gap_3()
        .p_3()
        .bg(theme::bg_panel())
        .border_l_1()
        .border_color(theme::border_subtle())
        .overflow_hidden();

    root = root.child(
        div()
            .flex()
            .items_center()
            .justify_between()
            .child(
                div()
                    .text_sm()
                    .font_weight(FontWeight::BOLD)
                    .text_color(theme::text_primary())
                    .child("Source Verifier Inspector"),
            )
            .child(
                div()
                    .id("toggle-neighbors-btn")
                    .cursor_pointer()
                    .px_2()
                    .py_1()
                    .rounded_sm()
                    .bg(if props.expand_neighbors {
                        theme::accent_teal()
                    } else {
                        theme::bg_card()
                    })
                    .text_xs()
                    .text_color(if props.expand_neighbors {
                        theme::bg_root()
                    } else {
                        theme::text_secondary()
                    })
                    .on_click(cx.listener(on_toggle_neighbors))
                    .child(if props.expand_neighbors {
                        "Neighbors: ON"
                    } else {
                        "Expand Neighbors"
                    }),
            ),
    );

    let Some(ctx) = props.context else {
        return root.child(
            div()
                .flex_1()
                .flex()
                .items_center()
                .justify_center()
                .text_xs()
                .text_color(theme::text_muted())
                .child("Click any passage node or treemap tile to verify raw SQLite source."),
        );
    };

    let p = &ctx.passage;

    // Metadata card with heading_lineage breadcrumb
    let mut badges = div().flex().flex_wrap().gap_1();
    badges = badges.child(pill(
        format!("#{}", p.passage_id),
        theme::bg_card_hover(),
        theme::text_primary(),
    ));
    badges = badges.child(pill(
        p.status.clone(),
        if p.status == "final" {
            theme::accent_green()
        } else {
            theme::accent_amber()
        },
        theme::bg_root(),
    ));
    badges = badges.child(pill(
        format!("{} chars", p.char_len),
        theme::bg_card_hover(),
        theme::text_secondary(),
    ));
    if let Some(jev) = props.selected_jev_score {
        badges = badges.child(pill(
            format!("JEV {:.2}", jev),
            theme::score_border_color(jev),
            theme::bg_root(),
        ));
    }
    if let Some(bm25) = props.selected_bm25_score {
        badges = badges.child(pill(
            format!("BM25 {:.2}", bm25),
            theme::bg_card_hover(),
            theme::accent_blue(),
        ));
    }
    if props.selected_protected {
        badges = badges.child(pill(
            "PROTECTED".to_string(),
            theme::gold_shield(),
            theme::bg_root(),
        ));
    }
    if let Some(hop) = props.selected_hop_type {
        badges = badges.child(pill(
            hop.to_string(),
            theme::accent_teal(),
            theme::bg_root(),
        ));
    }

    root = root.child(
        div()
            .flex()
            .flex_col()
            .gap_1()
            .p_2()
            .rounded_md()
            .bg(theme::bg_card())
            .border_1()
            .border_color(theme::border_subtle())
            .child(
                div()
                    .text_xs()
                    .text_color(theme::accent_teal())
                    .child(if p.heading_lineage.is_empty() {
                        "(root lineage)".to_string()
                    } else {
                        p.heading_lineage.clone()
                    }),
            )
            .child(
                div()
                    .text_sm()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme::text_primary())
                    .child(if p.heading.is_empty() {
                        p.title.clone()
                    } else {
                        p.heading.clone()
                    }),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(theme::text_muted())
                    .child(ctx.source_uri.clone()),
            )
            .child(badges),
    );

    // Legend for Tri-Color Highlighting
    root = root.child(
        div()
            .flex()
            .gap_2()
            .text_xs()
            .child(div().text_color(theme::accent_blue()).child("■ Query"))
            .child(div().text_color(theme::accent_amber()).child("■ Bridging"))
            .child(
                div()
                    .text_color(theme::text_secondary())
                    .child("_ Alias"),
            ),
    );

    // Tri-color highlighted body
    let body_el = render_tricolor_body(
        &p.body,
        props.query_terms,
        props.bridging_terms,
        &ctx.lexical_aliases,
    );

    let mut scroll_col = div()
        .id("inspector-scroll")
        .flex_1()
        .flex()
        .flex_col()
        .gap_2()
        .overflow_y_scroll();

    if props.expand_neighbors {
        if let Some(prev) = &ctx.prev_neighbor {
            let pid = prev.passage_id;
            let cb = on_select_passage.clone();
            scroll_col = scroll_col.child(
                div()
                    .id("prev-neighbor-card")
                    .cursor_pointer()
                    .p_2()
                    .rounded_md()
                    .bg(theme::bg_input())
                    .border_1()
                    .border_color(theme::border_subtle())
                    .on_click(cx.listener(move |this, _, _, cx| cb(this, pid, cx)))
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::text_muted())
                            .child(format!("↑ Prev Neighbor #{} ({})", prev.passage_id, prev.heading)),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::text_secondary())
                            .child(prev.body.chars().take(240).collect::<String>()),
                    ),
            );
        }
    }

    scroll_col = scroll_col.child(
        div()
            .p_2()
            .rounded_md()
            .bg(theme::bg_input())
            .border_1()
            .border_color(theme::border_subtle())
            .child(body_el),
    );

    if props.expand_neighbors {
        if let Some(next) = &ctx.next_neighbor {
            let pid = next.passage_id;
            let cb = on_select_passage;
            scroll_col = scroll_col.child(
                div()
                    .id("next-neighbor-card")
                    .cursor_pointer()
                    .p_2()
                    .rounded_md()
                    .bg(theme::bg_input())
                    .border_1()
                    .border_color(theme::border_subtle())
                    .on_click(cx.listener(move |this, _, _, cx| cb(this, pid, cx)))
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::text_muted())
                            .child(format!("↓ Next Neighbor #{} ({})", next.passage_id, next.heading)),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::text_secondary())
                            .child(next.body.chars().take(240).collect::<String>()),
                    ),
            );
        }
    }

    // Inline Phase B Boundary Probability Strip
    if !ctx.boundary_audits.is_empty() {
        let mut strip = div()
            .flex()
            .flex_col()
            .gap_1()
            .p_2()
            .rounded_md()
            .bg(theme::bg_card())
            .border_1()
            .border_color(theme::border_subtle())
            .child(
                div()
                    .text_xs()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(theme::text_primary())
                    .child("Phase B Boundary Probability Strip (cut line p >= 0.70)"),
            );

        for a in ctx.boundary_audits.iter().take(12) {
            let bar_w = (a.prob_p * 180.0).clamp(4.0, 180.0) as f32;
            strip = strip.child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .text_xs()
                    .child(
                        div()
                            .w(px(32.0))
                            .text_color(theme::text_muted())
                            .child(a.marker_id.clone()),
                    )
                    .child(
                        div()
                            .h(px(8.0))
                            .w(px(bar_w))
                            .rounded_sm()
                            .bg(if a.cut_applied {
                                theme::accent_green()
                            } else if a.prob_p >= 0.70 {
                                theme::accent_amber()
                            } else {
                                theme::border_subtle()
                            }),
                    )
                    .child(
                        div()
                            .text_color(theme::text_secondary())
                            .child(format!("{:.2} {}", a.prob_p, a.cut_reason)),
                    ),
            );
        }
        scroll_col = scroll_col.child(strip);
    }

    root.child(scroll_col)
}

fn render_tricolor_body(
    body: &str,
    query_terms: &[String],
    bridging_terms: &[String],
    aliases: &[String],
) -> impl IntoElement {
    let q_set: HashSet<String> = query_terms.iter().map(|s| s.to_lowercase()).collect();
    let b_set: HashSet<String> = bridging_terms.iter().map(|s| s.to_lowercase()).collect();
    let alias_tokens: HashSet<String> = aliases
        .iter()
        .flat_map(|a| a.split_whitespace().map(|w| w.to_lowercase()))
        .collect();

    let mut container = div().flex().flex_wrap().gap_x(px(4.0)).gap_y(px(2.0)).text_xs();
    for word in body.split_whitespace().take(320) {
        let clean: String = word
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '-')
            .collect::<String>()
            .to_lowercase();
        let is_q = !clean.is_empty() && q_set.contains(&clean);
        let is_b = !clean.is_empty() && b_set.contains(&clean);
        let is_alias = !clean.is_empty() && alias_tokens.contains(&clean);

        let mut span = div().child(word.to_string());
        if is_q {
            span = span
                .px_1()
                .rounded_sm()
                .bg(rgb(0x1e3a5f))
                .text_color(theme::accent_blue());
        } else if is_b {
            span = span
                .px_1()
                .rounded_sm()
                .bg(rgb(0x452c0c))
                .text_color(theme::accent_amber());
        } else if is_alias {
            span = span
                .border_b_1()
                .border_color(theme::accent_teal())
                .text_color(theme::text_primary());
        } else {
            span = span.text_color(theme::text_secondary());
        }
        container = container.child(span);
    }
    container
}

fn pill(label: String, bg: Rgba, fg: Rgba) -> impl IntoElement {
    div()
        .px_1()
        .py(px(2.0))
        .rounded_sm()
        .bg(bg)
        .text_xs()
        .text_color(fg)
        .child(label)
}
