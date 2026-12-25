use crate::components::text_input::TextInput;
use crate::theme;
use gpui::*;
use sag_core::config::SagConfig;

pub struct ConfigConsoleState {
    // OpenAI-Compatible LLM (Agentic Search & Tier 2 Judge)
    pub llm_base_url: Entity<TextInput>,
    pub llm_model_id: Entity<TextInput>,
    pub llm_api_key: Entity<TextInput>,
    pub show_llm_key: bool,
    pub llm_test_status: String,

    // Gemini Decision API (JEV Decision Model)
    pub gemini_api_key: Entity<TextInput>,
    pub gemini_model_id: Entity<TextInput>,
    pub gemini_base_url: Entity<TextInput>,
    pub show_gemini_key: bool,
    pub gemini_test_status: String,

    // Ingestion & Storage
    pub ingest_folder_path: Entity<TextInput>,
    pub db_path: Entity<TextInput>,
    pub max_loop_count: usize,
    pub save_status: String,
}

impl ConfigConsoleState {
    pub fn new(cfg: &SagConfig, cx: &mut App) -> Self {
        Self {
            llm_base_url: cx.new(|cx| {
                TextInput::new(
                    "cfg-llm-url",
                    cfg.llm_base_url.clone(),
                    "https://api.openai.com/v1",
                    false,
                    cx,
                )
            }),
            llm_model_id: cx.new(|cx| {
                TextInput::new(
                    "cfg-llm-model",
                    cfg.llm_model_id.clone(),
                    "gpt-4o-mini",
                    false,
                    cx,
                )
            }),
            llm_api_key: cx.new(|cx| {
                TextInput::new(
                    "cfg-llm-key",
                    cfg.llm_api_key.clone(),
                    "Optional for local Ollama/vLLM",
                    true,
                    cx,
                )
            }),
            show_llm_key: false,
            llm_test_status: "Not tested".to_string(),

            gemini_api_key: cx.new(|cx| {
                TextInput::new(
                    "cfg-gemini-key",
                    cfg.gemini_api_key.clone(),
                    "Enter Gemini API key (AIza...)",
                    true,
                    cx,
                )
            }),
            gemini_model_id: cx.new(|cx| {
                TextInput::new(
                    "cfg-gemini-model",
                    cfg.gemini_model_id.clone(),
                    "gemini-2.5-flash",
                    false,
                    cx,
                )
            }),
            gemini_base_url: cx.new(|cx| {
                TextInput::new(
                    "cfg-gemini-url",
                    cfg.gemini_base_url.clone(),
                    "https://generativelanguage.googleapis.com/v1beta",
                    false,
                    cx,
                )
            }),
            show_gemini_key: false,
            gemini_test_status: "Not tested".to_string(),

            ingest_folder_path: cx.new(|cx| {
                TextInput::new(
                    "cfg-ingest-folder",
                    cfg.ingest_folder_path.display().to_string(),
                    "./docs",
                    false,
                    cx,
                )
            }),
            db_path: cx.new(|cx| {
                TextInput::new(
                    "cfg-db-path",
                    cfg.db_path.display().to_string(),
                    "./data/sag_v2.db",
                    false,
                    cx,
                )
            }),
            max_loop_count: cfg.agentic_max_loop_count,
            save_status: String::new(),
        }
    }

    pub fn apply_to_config(&self, cfg: &mut SagConfig, cx: &App) {
        cfg.llm_base_url = self.llm_base_url.read(cx).value().trim().to_string();
        cfg.llm_model_id = self.llm_model_id.read(cx).value().trim().to_string();
        cfg.llm_api_key = self.llm_api_key.read(cx).value().trim().to_string();

        cfg.gemini_api_key = self.gemini_api_key.read(cx).value().trim().to_string();
        cfg.gemini_model_id = self.gemini_model_id.read(cx).value().trim().to_string();
        cfg.gemini_base_url = self.gemini_base_url.read(cx).value().trim().to_string();

        cfg.ingest_folder_path = self.ingest_folder_path.read(cx).value().trim().into();
        cfg.db_path = self.db_path.read(cx).value().trim().into();
        cfg.agentic_max_loop_count = self.max_loop_count;
    }
}

pub enum ConfigAction {
    ToggleShowLlmKey,
    ToggleShowGeminiKey,
    StepMaxLoops(isize),
    TestLlmConnection,
    TestGeminiConnection,
    SaveConfig,
    ResetDefaults,
}

/// Render the GUI Config Console for OpenAI-compatible LLM, Gemini Decision API (JEV),
/// default folder ingestion path, and max agentic loop count.
pub fn render_config_console<V: 'static>(
    state: &ConfigConsoleState,
    on_action: impl Fn(&mut V, ConfigAction, &mut Context<V>) + Clone + 'static,
    cx: &mut Context<V>,
) -> impl IntoElement {
    let cb_llm_mask = on_action.clone();
    let cb_llm_test = on_action.clone();
    let cb_gem_mask = on_action.clone();
    let cb_gem_test = on_action.clone();
    let cb_loop_m = on_action.clone();
    let cb_loop_p = on_action.clone();
    let cb_save = on_action.clone();
    let cb_reset = on_action;

    // Section 1: OpenAI-Compatible LLM (Agentic Search & Tier 2 Judge)
    let llm_section = section_card(
        "1. OpenAI-Compatible LLM (Agentic Search Loop & Tier 2 Judge)",
        "Used for query intent planning, synonym rewriting, answer synthesis, and completeness evaluation.",
    )
    .child(field_row("LLM Base URL (OpenAI-compatible)", state.llm_base_url.clone()))
    .child(field_row("LLM Model ID", state.llm_model_id.clone()))
    .child(
        div()
            .flex()
            .flex_col()
            .gap_1()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::text_secondary())
                            .child("LLM API Key (Bearer token, optional for local Ollama/vLLM)"),
                    )
                    .child(small_btn(
                        "toggle-llm-key",
                        if state.show_llm_key { "Hide" } else { "Show" },
                        theme::bg_card_hover(),
                        theme::text_primary(),
                        move |this, _, _, cx| cb_llm_mask(this, ConfigAction::ToggleShowLlmKey, cx),
                        cx,
                    )),
            )
            .child(state.llm_api_key.clone()),
    )
    .child(
        div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::text_secondary())
                            .child(format!("Default Max Agentic Loops: {}", state.max_loop_count)),
                    )
                    .child(small_btn(
                        "cfg-loop-minus",
                        "-",
                        theme::bg_card_hover(),
                        theme::text_primary(),
                        move |this, _, _, cx| cb_loop_m(this, ConfigAction::StepMaxLoops(-1), cx),
                        cx,
                    ))
                    .child(small_btn(
                        "cfg-loop-plus",
                        "+",
                        theme::bg_card_hover(),
                        theme::text_primary(),
                        move |this, _, _, cx| cb_loop_p(this, ConfigAction::StepMaxLoops(1), cx),
                        cx,
                    )),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::text_muted())
                            .child(state.llm_test_status.clone()),
                    )
                    .child(small_btn(
                        "test-llm-btn",
                        "Test LLM Connection",
                        theme::accent_blue(),
                        theme::bg_root(),
                        move |this, _, _, cx| cb_llm_test(this, ConfigAction::TestLlmConnection, cx),
                        cx,
                    )),
            ),
    );

    // Section 2: Gemini Decision API (JEV Decision Model)
    let gemini_section = section_card(
        "2. Gemini Decision API (JEV Decision Model)",
        "Used for Phase B batched boundary scoring (long flat unstructured blocks only) and Inner Retrieval evidence judgment.",
    )
    .child(
        div()
            .flex()
            .flex_col()
            .gap_1()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::text_secondary())
                            .child("Gemini API Key (stored locally with 0600 permissions, sent via x-goog-api-key header)"),
                    )
                    .child(small_btn(
                        "toggle-gemini-key",
                        if state.show_gemini_key { "Hide" } else { "Show" },
                        theme::bg_card_hover(),
                        theme::text_primary(),
                        move |this, _, _, cx| cb_gem_mask(this, ConfigAction::ToggleShowGeminiKey, cx),
                        cx,
                    )),
            )
            .child(state.gemini_api_key.clone()),
    )
    .child(field_row("Gemini Model ID", state.gemini_model_id.clone()))
    .child(field_row("Gemini Base URL", state.gemini_base_url.clone()))
    .child(
        div()
            .flex()
            .items_center()
            .justify_end()
            .gap_2()
            .child(
                div()
                    .text_xs()
                    .text_color(theme::text_muted())
                    .child(state.gemini_test_status.clone()),
            )
            .child(small_btn(
                "test-gemini-btn",
                "Test Gemini Connection",
                theme::accent_teal(),
                theme::bg_root(),
                move |this, _, _, cx| cb_gem_test(this, ConfigAction::TestGeminiConnection, cx),
                cx,
            )),
    );

    // Section 3: Ingestion & Storage
    let storage_section = section_card(
        "3. Ingestion Folder & SQLite WAL Storage",
        "Structure-first Phase A (Markdown/HTML/PDF) + Hop 1->2 body+leaf heading guardrail active.",
    )
    .child(field_row("Default Ingestion Folder Path", state.ingest_folder_path.clone()))
    .child(field_row("SQLite KM Database Path (WAL mode)", state.db_path.clone()));

    let footer = div()
        .flex()
        .items_center()
        .justify_between()
        .p_3()
        .rounded_md()
        .bg(theme::bg_panel())
        .border_1()
        .border_color(theme::border_subtle())
        .child(
            div()
                .text_xs()
                .text_color(theme::accent_green())
                .child(state.save_status.clone()),
        )
        .child(
            div()
                .flex()
                .gap_2()
                .child(small_btn(
                    "reset-cfg-btn",
                    "Reset Defaults",
                    theme::bg_card_hover(),
                    theme::text_secondary(),
                    move |this, _, _, cx| cb_reset(this, ConfigAction::ResetDefaults, cx),
                    cx,
                ))
                .child(small_btn(
                    "save-cfg-btn",
                    "Save Configuration",
                    theme::accent_green(),
                    theme::bg_root(),
                    move |this, _, _, cx| cb_save(this, ConfigAction::SaveConfig, cx),
                    cx,
                )),
        );

    div()
        .id("config-console-scroll")
        .flex_1()
        .h_full()
        .flex()
        .flex_col()
        .gap_3()
        .p_4()
        .bg(theme::bg_root())
        .overflow_y_scroll()
        .child(llm_section)
        .child(gemini_section)
        .child(storage_section)
        .child(footer)
}

fn section_card(title: &str, subtitle: &str) -> Div {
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
                .text_sm()
                .font_weight(FontWeight::BOLD)
                .text_color(theme::text_primary())
                .child(title.to_string()),
        )
        .child(
            div()
                .text_xs()
                .text_color(theme::text_muted())
                .child(subtitle.to_string()),
        )
}

fn field_row(label: &str, input: Entity<TextInput>) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(
            div()
                .text_xs()
                .text_color(theme::text_secondary())
                .child(label.to_string()),
        )
        .child(input)
}

fn small_btn<V: 'static>(
    id: &'static str,
    label: &str,
    bg: Rgba,
    fg: Rgba,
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
        .text_color(fg)
        .on_click(cx.listener(handler))
        .child(label.to_string())
}
