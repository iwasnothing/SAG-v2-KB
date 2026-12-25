use crate::theme;
use gpui::*;
use sag_core::corpus_views::GoldenDiffReport;
use sag_core::eval::{Tier1Report, Tier2AggregateReport};

pub enum LabAction {
    RunTier1,
    RunTier2,
    RunGoldenDiff,
    SelectPassage(i64),
}

/// Render Mode 3: Ground Truth Lab (2-Tier Quality Gate Runner + Golden-Set Diff Overlay).
pub fn render_ground_truth_lab<V: 'static>(
    tier1: Option<&Tier1Report>,
    tier2: Option<&Tier2AggregateReport>,
    golden: Option<&GoldenDiffReport>,
    busy_label: Option<&str>,
    on_action: impl Fn(&mut V, LabAction, &mut Context<V>) + Clone + 'static,
    cx: &mut Context<V>,
) -> impl IntoElement {
    let cb1 = on_action.clone();
    let cb2 = on_action.clone();
    let cb3 = on_action.clone();

    let toolbar = div()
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
                .child(lab_btn(
                    "run-tier1-btn",
                    "Run Tier 1 Gate (6 SQL Audits)",
                    theme::accent_blue(),
                    move |this, _, _, cx| cb1(this, LabAction::RunTier1, cx),
                    cx,
                ))
                .child(lab_btn(
                    "run-tier2-btn",
                    "Run Tier 2 LLM-as-a-Judge",
                    theme::accent_purple(),
                    move |this, _, _, cx| cb2(this, LabAction::RunTier2, cx),
                    cx,
                ))
                .child(lab_btn(
                    "run-golden-btn",
                    "Run Golden-Set Diff on Last Query",
                    theme::accent_teal(),
                    move |this, _, _, cx| cb3(this, LabAction::RunGoldenDiff, cx),
                    cx,
                )),
        )
        .child(
            div()
                .text_xs()
                .text_color(theme::accent_amber())
                .child(busy_label.unwrap_or("Ready").to_string()),
        );

    let mut scroll = div()
        .id("lab-scroll")
        .flex_1()
        .flex()
        .flex_col()
        .gap_3()
        .overflow_y_scroll();

    // Tier 1 Scorecard
    if let Some(t1) = tier1 {
        let mut card = div()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .rounded_md()
            .bg(theme::bg_panel())
            .border_2()
            .border_color(if t1.passed {
                theme::accent_green()
            } else {
                theme::accent_red()
            })
            .child(
                div()
                    .text_sm()
                    .font_weight(FontWeight::BOLD)
                    .text_color(if t1.passed {
                        theme::accent_green()
                    } else {
                        theme::accent_red()
                    })
                    .child(format!(
                        "Tier 1 Deterministic Quality Gate [{}] — {}",
                        t1.run_id,
                        if t1.passed { "PASS" } else { "FAIL (P0)" }
                    )),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_2()
                    .child(metric_tile("Leaked [B#] Markers", format!("{}", t1.leaked_marker_count), t1.leaked_marker_count == 0))
                    .child(metric_tile("Orphaned Provisional", format!("{}", t1.orphaned_provisional_count), t1.orphaned_provisional_count == 0))
                    .child(metric_tile("Lineage Mismatches (Q6)", format!("{}", t1.lineage_mismatch_count), t1.lineage_mismatch_count == 0))
                    .child(metric_tile("FTS5 Parity Drift", format!("{}", t1.fts_drift), t1.fts_drift == 0))
                    .child(metric_tile("Guardrail Compliance", format!("{:.1}%", t1.guardrail_compliance_pct), t1.guardrail_compliance_pct >= 95.0))
                    .child(metric_tile("Structural Integrity", format!("{:.1}%", t1.structural_integrity_pct), t1.structural_integrity_pct >= 97.0))
                    .child(metric_tile("Queue Failure Rate", format!("{:.1}%", t1.queue_failure_rate_pct), t1.queue_failure_rate_pct < 1.0)),
            );

        for hint in &t1.remediation_hints {
            card = card.child(
                div()
                    .text_xs()
                    .text_color(theme::accent_amber())
                    .child(format!("⚠ Remediation: {}", hint)),
            );
        }
        scroll = scroll.child(card);
    }

    // Tier 2 Scorecard
    if let Some(t2) = tier2 {
        let mut card = div()
            .flex()
            .flex_col()
            .gap_2()
            .p_3()
            .rounded_md()
            .bg(theme::bg_panel())
            .border_2()
            .border_color(if t2.passed {
                theme::accent_green()
            } else {
                theme::accent_amber()
            })
            .child(
                div()
                    .text_sm()
                    .font_weight(FontWeight::BOLD)
                    .text_color(theme::text_primary())
                    .child(format!(
                        "Tier 2 LLM-as-a-Judge [{}] ({} docs, judge={}) — {}",
                        t2.run_id,
                        t2.docs_audited,
                        t2.judge_model,
                        if t2.passed { "PASS" } else { "REGRESSION" }
                    )),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_2()
                    .child(metric_tile("Severed Boundaries", format!("{:.1}%", t2.severed_boundary_rate_pct), t2.severed_boundary_rate_pct < 5.0))
                    .child(metric_tile("Heading & Lineage Acc", format!("{:.1}%", t2.heading_accuracy_pct), t2.heading_accuracy_pct >= 95.0))
                    .child(metric_tile("Intact Atomic Claims", format!("{:.1}%", t2.intact_claim_rate_pct), t2.intact_claim_rate_pct >= 92.0))
                    .child(metric_tile("Boilerplate Noise", format!("{:.1}%", t2.boilerplate_noise_rate_pct), t2.boilerplate_noise_rate_pct < 5.0))
                    .child(metric_tile("Topic Dilution", format!("{:.1}%", t2.topic_dilution_rate_pct), t2.topic_dilution_rate_pct < 8.0)),
            );

        for hint in &t2.remediation_hints {
            card = card.child(
                div()
                    .text_xs()
                    .text_color(theme::accent_amber())
                    .child(format!("⚠ Remediation: {}", hint)),
            );
        }
        scroll = scroll.child(card);
    }

    // Golden-Set Diff Overlay Results
    if let Some(g) = golden {
        let mut g_card = div()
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
                    .text_sm()
                    .font_weight(FontWeight::BOLD)
                    .text_color(theme::text_primary())
                    .child(format!(
                        "Golden-Set Diff: {} — HIT: {} | DISTRACTOR: {} | MISS: {}",
                        g.case_name, g.hits, g.distractors, g.misses
                    )),
            );
        for item in &g.items {
            let pid = item.passage_id;
            let cb = on_action.clone();
            let color = if item.badge == "HIT" {
                theme::accent_green()
            } else if item.badge == "DISTRACTOR" {
                theme::accent_amber()
            } else if item.badge.contains("Severed") {
                theme::accent_purple()
            } else {
                theme::accent_red()
            };
            g_card = g_card.child(
                div()
                    .id(SharedString::from(format!("golden-item-{}", pid)))
                    .cursor_pointer()
                    .flex()
                    .items_center()
                    .gap_2()
                    .p_2()
                    .rounded_sm()
                    .bg(theme::bg_card())
                    .border_1()
                    .border_color(color)
                    .on_click(cx.listener(move |this, _, _, cx| {
                        cb(this, LabAction::SelectPassage(pid), cx);
                    }))
                    .child(
                        div()
                            .px_1()
                            .rounded_sm()
                            .bg(color)
                            .text_xs()
                            .text_color(theme::bg_root())
                            .child(item.badge.clone()),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::text_primary())
                            .child(format!("P{}: {}", item.passage_id, item.diagnosis)),
                    ),
            );
        }
        scroll = scroll.child(g_card);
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
        .child(scroll)
}

fn metric_tile(label: &str, value: String, ok: bool) -> impl IntoElement {
    div()
        .w(px(160.0))
        .p_2()
        .rounded_sm()
        .bg(theme::bg_card())
        .border_1()
        .border_color(if ok {
            theme::accent_green()
        } else {
            theme::accent_red()
        })
        .child(
            div()
                .text_xs()
                .text_color(theme::text_muted())
                .child(label.to_string()),
        )
        .child(
            div()
                .text_sm()
                .font_weight(FontWeight::BOLD)
                .text_color(if ok {
                    theme::accent_green()
                } else {
                    theme::accent_red()
                })
                .child(value),
        )
}

fn lab_btn<V: 'static>(
    id: &'static str,
    label: &str,
    bg: Rgba,
    handler: impl Fn(&mut V, &ClickEvent, &mut Window, &mut Context<V>) + 'static,
    cx: &mut Context<V>,
) -> impl IntoElement {
    div()
        .id(id)
        .cursor_pointer()
        .px_2()
        .py_1()
        .rounded_sm()
        .bg(bg)
        .text_xs()
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(theme::bg_root())
        .on_click(cx.listener(handler))
        .child(label.to_string())
}
