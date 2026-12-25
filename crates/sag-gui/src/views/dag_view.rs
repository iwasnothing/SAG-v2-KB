use crate::theme;
use gpui::*;
use sag_core::agentic::AgenticSearchTrace;
use sag_core::retrieval::{RetrievalTrace, TraceCandidate};
use std::collections::HashSet;

pub struct DagViewState {
    pub active_loop_idx: usize,
    pub active_inner_trace_idx: usize,
    pub active_round_filter: Option<usize>, // None = Final / All rounds
    pub min_jev_threshold: f64,
    pub answer_chain_only: bool,
    pub pinned_terms: Vec<String>,
    pub banned_terms: Vec<String>,
    pub export_status: Option<String>,
}

impl Default for DagViewState {
    fn default() -> Self {
        Self {
            active_loop_idx: 0,
            active_inner_trace_idx: 0,
            active_round_filter: None,
            min_jev_threshold: 0.0,
            answer_chain_only: false,
            pinned_terms: Vec::new(),
            banned_terms: Vec::new(),
            export_status: None,
        }
    }
}

pub enum DagAction {
    SelectPassage(i64, f64, f64, bool, Option<String>),
    SelectLoop(usize),
    SelectInnerTrace(usize),
    SetRoundFilter(Option<usize>),
    ToggleAnswerChainOnly,
    StepJevThreshold(f64),
    TogglePinTerm(String),
    ToggleBanTerm(String),
    ExportTrace,
}

/// Render Mode 1: Agentic Loop Stepper + Multi-Hop Evidence DAG.
pub fn render_dag_view<V: 'static>(
    trace: Option<&AgenticSearchTrace>,
    state: &DagViewState,
    selected_passage_id: Option<i64>,
    on_action: impl Fn(&mut V, DagAction, &mut Context<V>) + Clone + 'static,
    cx: &mut Context<V>,
) -> impl IntoElement {
    let mut root = div()
        .flex_1()
        .h_full()
        .flex()
        .flex_col()
        .gap_2()
        .p_3()
        .bg(theme::bg_root())
        .overflow_hidden();

    let Some(agent_trace) = trace else {
        return root.child(
            div()
                .flex_1()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap_2()
                .child(
                    div()
                        .text_base()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(theme::text_primary())
                        .child("Mode 1: Agentic Search & Multi-Hop Evidence DAG"),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(theme::text_muted())
                        .child("Enter a query in the Top Omnibar and click Run to visualize intent planning, synonym rewrites, lexical bridges, and heading_lineage hops."),
                ),
        );
    };

    let loop_idx = state
        .active_loop_idx
        .min(agent_trace.agent_loops.len().saturating_sub(1));
    let active_loop = &agent_trace.agent_loops[loop_idx];

    // Top Answer & Agentic Completeness Banner
    let mut verdict_row = div().flex().items_center().gap_2();
    verdict_row = verdict_row
        .child(badge(
            format!("Loop {}/{}", active_loop.loop_index, agent_trace.max_loop_count),
            theme::accent_blue(),
            theme::bg_root(),
        ))
        .child(badge(
            format!("Stop: {}", agent_trace.stop_reason),
            theme::bg_card_hover(),
            theme::text_secondary(),
        ))
        .child(badge(
            if active_loop.evaluation.is_relevant {
                "Relevant: YES"
            } else {
                "Relevant: NO"
            },
            if active_loop.evaluation.is_relevant {
                theme::accent_green()
            } else {
                theme::accent_red()
            },
            theme::bg_root(),
        ))
        .child(badge(
            if active_loop.evaluation.is_complete {
                "Complete: YES"
            } else {
                "Complete: NO"
            },
            if active_loop.evaluation.is_complete {
                theme::accent_green()
            } else {
                theme::accent_amber()
            },
            theme::bg_root(),
        ));

    let mut answer_box = div()
        .flex()
        .flex_col()
        .gap_1()
        .p_2()
        .rounded_md()
        .bg(theme::bg_card())
        .border_1()
        .border_color(theme::border_subtle())
        .child(verdict_row)
        .child(
            div()
                .text_xs()
                .text_color(theme::accent_teal())
                .child(format!("Inferred Intent: {}", active_loop.inferred_intent)),
        );

    if !active_loop.candidate_answer.is_empty() {
        answer_box = answer_box.child(
            div()
                .text_xs()
                .text_color(theme::text_primary())
                .child(active_loop.candidate_answer.clone()),
        );
    }
    if !active_loop.evaluation.missing_gaps.is_empty() {
        answer_box = answer_box.child(
            div()
                .text_xs()
                .text_color(theme::accent_amber())
                .child(format!(
                    "Missing Gaps: {}",
                    active_loop.evaluation.missing_gaps.join(" • ")
                )),
        );
    }
    root = root.child(answer_box);

    // Main Horizontal Columnar DAG Canvas
    let inner_idx = state
        .active_inner_trace_idx
        .min(active_loop.inner_search_traces.len().saturating_sub(1));
    let inner_trace: Option<&RetrievalTrace> = active_loop.inner_search_traces.get(inner_idx);

    let mut dag_row = div()
        .id("dag-columns-scroll")
        .flex_1()
        .flex()
        .flex_row()
        .gap_3()
        .overflow_x_scroll()
        .overflow_y_scroll();

    // Column 0: Query & Agentic Plan Node
    let mut col0 = dag_column("Col 0: Query & Agentic Plan", 230.0);
    col0 = col0.child(
        div()
            .p_2()
            .rounded_md()
            .bg(theme::bg_card())
            .border_1()
            .border_color(theme::accent_blue())
            .text_xs()
            .text_color(theme::text_primary())
            .child(agent_trace.original_query.clone()),
    );
    col0 = col0.child(
        div()
            .text_xs()
            .text_color(theme::text_muted())
            .child("Synonym-Rewritten Queries:"),
    );
    for (qi, rq) in active_loop.rewritten_queries.iter().enumerate() {
        let cb = on_action.clone();
        let active = qi == inner_idx;
        col0 = col0.child(
            div()
                .id(SharedString::from(format!("rewrite-q-{}", qi)))
                .cursor_pointer()
                .p_2()
                .rounded_sm()
                .bg(if active {
                    theme::bg_card_hover()
                } else {
                    theme::bg_card()
                })
                .border_1()
                .border_color(if active {
                    theme::accent_blue()
                } else {
                    theme::border_subtle()
                })
                .text_xs()
                .text_color(theme::text_primary())
                .on_click(cx.listener(move |this, _, _, cx| {
                    cb(this, DagAction::SelectInnerTrace(qi), cx);
                }))
                .child(format!("Q{}: {}", qi + 1, rq)),
        );
    }
    if let Some(it) = inner_trace {
        let mut term_wrap = div().flex().flex_wrap().gap_1();
        for t in it.query_terms.iter().take(20) {
            term_wrap = term_wrap.child(badge(t.clone(), theme::bg_input(), theme::accent_blue()));
        }
        col0 = col0.child(term_wrap);
    }
    dag_row = dag_row.child(col0);

    if let Some(it) = inner_trace {
        let final_set: HashSet<i64> = it.final_top_k.iter().copied().collect();

        // Columns 1..5: Rounds + Bridging Terms & Lineage Anchors
        for r in &it.rounds {
            if let Some(filter_r) = state.active_round_filter {
                if r.round > filter_r {
                    continue;
                }
            }
            let col_title = match r.round {
                0 => "Col 1: Round 0 BM25 Recall",
                1 => "Col 3: Round 1 Expanded",
                _ => "Col 5: Round 2 Expanded (body+leaf)",
            };
            let mut r_col = dag_column(col_title, 250.0);
            if r.round >= 2 {
                r_col = r_col.child(badge(
                    "Hop 1→2: body + leaf heading only",
                    theme::accent_purple(),
                    theme::bg_root(),
                ));
            }

            for c in &r.candidates {
                if c.jev_score_after < state.min_jev_threshold {
                    continue;
                }
                if state.answer_chain_only && !final_set.contains(&c.passage_id) && !c.selected_as_seed {
                    continue;
                }
                r_col = r_col.child(render_candidate_card(
                    c,
                    selected_passage_id == Some(c.passage_id),
                    on_action.clone(),
                    cx,
                ));
            }
            dag_row = dag_row.child(r_col);

            // Bridging Terms & Lineage Anchors Column (between rounds)
            if !r.bridging_terms.is_empty() || !r.lineage_anchors.is_empty() {
                let b_title = if r.round == 0 {
                    "Col 2: R1 Bridges & Lineage"
                } else {
                    "Col 4: R2 Bridges & Lineage"
                };
                let mut b_col = dag_column(b_title, 210.0);
                if !r.lineage_anchors.is_empty() {
                    b_col = b_col.child(
                        div()
                            .text_xs()
                            .text_color(theme::accent_teal())
                            .child("Heading Lineage Anchors:"),
                    );
                    for a in r.lineage_anchors.iter().take(8) {
                        b_col = b_col.child(
                            div()
                                .p_1()
                                .rounded_sm()
                                .bg(theme::bg_card())
                                .border_1()
                                .border_color(theme::accent_teal())
                                .text_xs()
                                .text_color(theme::accent_teal())
                                .child(format!("↳ {}", a.lineage_prefix)),
                        );
                    }
                }
                if !r.bridging_terms.is_empty() {
                    b_col = b_col.child(
                        div()
                            .text_xs()
                            .text_color(theme::accent_amber())
                            .child("Bridging Terms (click Pin / Ban):"),
                    );
                    for (bi, bt) in r.bridging_terms.iter().take(15).enumerate() {
                        let is_pinned = state.pinned_terms.contains(&bt.term);
                        let is_banned = state.banned_terms.contains(&bt.term);
                        let term_pin = bt.term.clone();
                        let term_ban = bt.term.clone();
                        let cb_pin = on_action.clone();
                        let cb_ban = on_action.clone();

                        b_col = b_col.child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .p_1()
                                .rounded_sm()
                                .bg(theme::bg_card())
                                .border_1()
                                .border_color(if is_pinned {
                                    theme::accent_green()
                                } else if is_banned {
                                    theme::accent_red()
                                } else {
                                    theme::accent_amber()
                                })
                                .text_xs()
                                .child(
                                    div()
                                        .text_color(theme::text_primary())
                                        .child(format!("{} (idf {:.1})", bt.term, bt.idf)),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .gap_1()
                                        .child(
                                            div()
                                                .id(SharedString::from(format!("pin-{}-{}", r.round, bi)))
                                                .cursor_pointer()
                                                .px_1()
                                                .rounded_sm()
                                                .bg(theme::bg_card_hover())
                                                .text_color(theme::accent_green())
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    cb_pin(this, DagAction::TogglePinTerm(term_pin.clone()), cx);
                                                }))
                                                .child("+"),
                                        )
                                        .child(
                                            div()
                                                .id(SharedString::from(format!("ban-{}-{}", r.round, bi)))
                                                .cursor_pointer()
                                                .px_1()
                                                .rounded_sm()
                                                .bg(theme::bg_card_hover())
                                                .text_color(theme::accent_red())
                                                .on_click(cx.listener(move |this, _, _, cx| {
                                                    cb_ban(this, DagAction::ToggleBanTerm(term_ban.clone()), cx);
                                                }))
                                                .child("×"),
                                        ),
                                ),
                        );
                    }
                }
                dag_row = dag_row.child(b_col);
            }
        }

        // Column 6: Final Top-K Output
        let mut col6 = dag_column("Col 6: Final Top-K Output", 230.0);
        for (rank, &pid) in it.final_top_k.iter().enumerate() {
            if let Some(cand) = it
                .rounds
                .iter()
                .flat_map(|r| r.candidates.iter())
                .find(|c| c.passage_id == pid)
            {
                let cb = on_action.clone();
                let score = cand.jev_score_after;
                let bm25 = cand.bm25_score;
                let prot = cand.protected;
                let hop = cand.hop_type.clone();
                col6 = col6.child(
                    div()
                        .id(SharedString::from(format!("final-topk-{}", pid)))
                        .cursor_pointer()
                        .p_2()
                        .rounded_md()
                        .bg(theme::bg_card())
                        .border_2()
                        .border_color(theme::accent_green())
                        .on_click(cx.listener(move |this, _, _, cx| {
                            cb(this, DagAction::SelectPassage(pid, score, bm25, prot, hop.clone()), cx);
                        }))
                        .child(
                            div()
                                .text_xs()
                                .font_weight(FontWeight::BOLD)
                                .text_color(theme::accent_green())
                                .child(format!("#{} • Passage {} (JEV {:.2})", rank + 1, pid, score)),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme::text_primary())
                                .child(cand.heading.clone()),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme::accent_teal())
                                .child(cand.heading_lineage.clone()),
                        ),
                );
            }
        }
        dag_row = dag_row.child(col6);
    }

    root = root.child(dag_row);

    // Bottom Floating Control Bar: Agent Loop Switcher + Round Scrubber + Filters + Export
    let mut bar = div()
        .flex()
        .flex_wrap()
        .items_center()
        .justify_between()
        .gap_2()
        .p_2()
        .rounded_md()
        .bg(theme::bg_panel())
        .border_1()
        .border_color(theme::border_subtle());

    let mut loop_switcher = div().flex().items_center().gap_1().child(
        div()
            .text_xs()
            .text_color(theme::text_muted())
            .child("Agent Loop:"),
    );
    for (idx, l) in agent_trace.agent_loops.iter().enumerate() {
        let cb = on_action.clone();
        loop_switcher = loop_switcher.child(ctrl_btn(
            format!("loop-btn-{}", idx),
            format!("L{}", l.loop_index),
            idx == loop_idx,
            move |this, _, _, cx| cb(this, DagAction::SelectLoop(idx), cx),
            cx,
        ));
    }

    let mut round_scrubber = div().flex().items_center().gap_1().child(
        div()
            .text_xs()
            .text_color(theme::text_muted())
            .child("Round:"),
    );
    for (lbl, val) in [
        ("R0", Some(0)),
        ("R1", Some(1)),
        ("R2", Some(2)),
        ("Final", None),
    ] {
        let cb = on_action.clone();
        round_scrubber = round_scrubber.child(ctrl_btn(
            format!("round-btn-{}", lbl),
            lbl.to_string(),
            state.active_round_filter == val,
            move |this, _, _, cx| cb(this, DagAction::SetRoundFilter(val), cx),
            cx,
        ));
    }

    let cb_chain = on_action.clone();
    let cb_minus = on_action.clone();
    let cb_plus = on_action.clone();
    let cb_export = on_action;

    let right_ctrls = div()
        .flex()
        .items_center()
        .gap_2()
        .child(ctrl_btn(
            "jev-minus".to_string(),
            format!("JEV >= {:.1} -", state.min_jev_threshold),
            false,
            move |this, _, _, cx| cb_minus(this, DagAction::StepJevThreshold(-0.1), cx),
            cx,
        ))
        .child(ctrl_btn(
            "jev-plus".to_string(),
            "+".to_string(),
            false,
            move |this, _, _, cx| cb_plus(this, DagAction::StepJevThreshold(0.1), cx),
            cx,
        ))
        .child(ctrl_btn(
            "answer-chain-toggle".to_string(),
            if state.answer_chain_only {
                "Answer Chain Only".to_string()
            } else {
                "Full Candidate Pool".to_string()
            },
            state.answer_chain_only,
            move |this, _, _, cx| cb_chain(this, DagAction::ToggleAnswerChainOnly, cx),
            cx,
        ))
        .child(ctrl_btn(
            "export-trace-btn".to_string(),
            state
                .export_status
                .clone()
                .unwrap_or_else(|| "Export Trace JSON".to_string()),
            false,
            move |this, _, _, cx| cb_export(this, DagAction::ExportTrace, cx),
            cx,
        ));

    bar = bar
        .child(loop_switcher)
        .child(round_scrubber)
        .child(right_ctrls);

    root.child(bar)
}

fn render_candidate_card<V: 'static>(
    c: &TraceCandidate,
    selected: bool,
    on_action: impl Fn(&mut V, DagAction, &mut Context<V>) + 'static,
    cx: &mut Context<V>,
) -> impl IntoElement {
    let delta = c.jev_score_after - c.jev_score_before;
    let delta_str = if delta > 0.005 {
        format!("+{:.2} ↑", delta)
    } else if delta < -0.005 {
        format!("{:.2} ↓", delta)
    } else {
        "0.00".to_string()
    };

    let pid = c.passage_id;
    let jev = c.jev_score_after;
    let bm25 = c.bm25_score;
    let prot = c.protected;
    let hop = c.hop_type.clone();
    let is_lineage_hop = hop
        .as_deref()
        .is_some_and(|h| h.contains("lineage"));

    let mut header = div().flex().items_center().justify_between().gap_1();
    header = header
        .child(
            div()
                .text_xs()
                .font_weight(FontWeight::BOLD)
                .text_color(theme::text_primary())
                .child(format!(
                    "{}P{}",
                    if c.selected_as_seed { "● " } else { "" },
                    c.passage_id
                )),
        )
        .child(
            div()
                .flex()
                .gap_1()
                .child(badge(
                    format!("JEV {:.2}", c.jev_score_after),
                    theme::score_border_color(c.jev_score_after),
                    theme::bg_root(),
                ))
                .child(badge(
                    delta_str,
                    theme::bg_input(),
                    if delta >= 0.0 {
                        theme::accent_green()
                    } else {
                        theme::accent_red()
                    },
                )),
        );

    let mut card = div()
        .id(SharedString::from(format!("cand-card-{}", c.passage_id)))
        .cursor_pointer()
        .flex()
        .flex_col()
        .gap_1()
        .p_2()
        .rounded_md()
        .bg(if selected {
            theme::bg_card_hover()
        } else {
            theme::bg_card()
        })
        .border_2()
        .border_color(if c.protected {
            theme::gold_shield()
        } else if is_lineage_hop {
            theme::accent_teal()
        } else {
            theme::score_border_color(c.jev_score_after)
        })
        .on_click(cx.listener(move |this, _, _, cx| {
            on_action(
                this,
                DagAction::SelectPassage(pid, jev, bm25, prot, hop.clone()),
                cx,
            );
        }))
        .child(header)
        .child(
            div()
                .text_xs()
                .text_color(theme::text_primary())
                .child(c.heading.clone()),
        )
        .child(
            div()
                .text_xs()
                .text_color(theme::accent_teal())
                .child(c.heading_lineage.clone()),
        );

    if c.protected || is_lineage_hop || !c.triggered_by_terms.is_empty() {
        let mut meta = div().flex().flex_wrap().gap_1();
        if c.protected {
            meta = meta.child(badge("🛡 Protected", theme::gold_shield(), theme::bg_root()));
        }
        if let Some(h) = &c.hop_type {
            if is_lineage_hop {
                meta = meta.child(badge(h.clone(), theme::accent_teal(), theme::bg_root()));
            }
        }
        if !c.triggered_by_terms.is_empty() {
            meta = meta.child(badge(
                format!("via: {}", c.triggered_by_terms.join(", ")),
                theme::bg_input(),
                theme::accent_amber(),
            ));
        }
        card = card.child(meta);
    }

    card
}

fn dag_column(title: &str, width_px: f32) -> Div {
    div()
        .w(px(width_px))
        .flex_shrink_0()
        .flex()
        .flex_col()
        .gap_2()
        .p_2()
        .rounded_md()
        .bg(theme::bg_panel())
        .border_1()
        .border_color(theme::border_subtle())
        .child(
            div()
                .text_xs()
                .font_weight(FontWeight::BOLD)
                .text_color(theme::text_secondary())
                .child(title.to_string()),
        )
}

fn badge(label: impl Into<SharedString>, bg: Rgba, fg: Rgba) -> impl IntoElement {
    div()
        .px_1()
        .py(px(1.0))
        .rounded_sm()
        .bg(bg)
        .text_xs()
        .text_color(fg)
        .child(label.into())
}

fn ctrl_btn<V: 'static>(
    id: String,
    label: String,
    active: bool,
    handler: impl Fn(&mut V, &ClickEvent, &mut Window, &mut Context<V>) + 'static,
    cx: &mut Context<V>,
) -> impl IntoElement {
    div()
        .id(SharedString::from(id))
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
        .child(label)
}
