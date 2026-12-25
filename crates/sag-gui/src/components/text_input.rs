use crate::theme;
use gpui::*;

/// Emitted when the user presses Enter inside a TextInput.
pub struct TextInputSubmit(pub String);

/// Reusable keyboard-focused GPUI TextInput entity supporting typing, backspace,
/// clipboard paste (Ctrl/Cmd+V), clear (Ctrl+U), and optional password masking.
pub struct TextInput {
    id: SharedString,
    value: String,
    placeholder: String,
    masked: bool,
    focus_handle: FocusHandle,
}

impl EventEmitter<TextInputSubmit> for TextInput {}

impl TextInput {
    pub fn new(
        id: impl Into<SharedString>,
        initial: impl Into<String>,
        placeholder: impl Into<String>,
        masked: bool,
        cx: &mut Context<Self>,
    ) -> Self {
        Self {
            id: id.into(),
            value: initial.into(),
            placeholder: placeholder.into(),
            masked,
            focus_handle: cx.focus_handle(),
        }
    }

    pub fn value(&self) -> &str {
        &self.value
    }

    pub fn set_value(&mut self, val: impl Into<String>, cx: &mut Context<Self>) {
        self.value = val.into();
        cx.notify();
    }

    pub fn set_masked(&mut self, masked: bool, cx: &mut Context<Self>) {
        self.masked = masked;
        cx.notify();
    }

    fn handle_key_down(
        &mut self,
        event: &KeyDownEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let key = event.keystroke.key.as_str();
        let mods = &event.keystroke.modifiers;

        if (mods.control || mods.platform) && key.eq_ignore_ascii_case("v") {
            if let Some(item) = cx.read_from_clipboard() {
                if let Some(text) = item.text() {
                    let clean = text.replace(['\r', '\n'], "");
                    self.value.push_str(&clean);
                    cx.notify();
                }
            }
            return;
        }
        if (mods.control || mods.platform) && key.eq_ignore_ascii_case("u") {
            self.value.clear();
            cx.notify();
            return;
        }

        match key {
            "backspace" => {
                self.value.pop();
                cx.notify();
            }
            "enter" => {
                cx.emit(TextInputSubmit(self.value.clone()));
            }
            "space" => {
                self.value.push(' ');
                cx.notify();
            }
            _ => {
                if !mods.control && !mods.platform && !mods.alt {
                    if let Some(ch) = &event.keystroke.key_char {
                        if !ch.chars().any(|c| c.is_control()) {
                            self.value.push_str(ch);
                            cx.notify();
                        }
                    } else if key.chars().count() == 1 {
                        self.value.push_str(key);
                        cx.notify();
                    }
                }
            }
        }
    }
}

impl Focusable for TextInput {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl Render for TextInput {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let is_focused = self.focus_handle.is_focused(window);
        let display_text = if self.value.is_empty() {
            self.placeholder.clone()
        } else if self.masked {
            "•".repeat(self.value.chars().count().min(36))
        } else {
            self.value.clone()
        };
        let is_placeholder = self.value.is_empty();

        div()
            .id(self.id.clone())
            .track_focus(&self.focus_handle)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _ev, window, cx| {
                    this.focus_handle.focus(window, cx);
                    cx.notify();
                }),
            )
            .on_key_down(cx.listener(Self::handle_key_down))
            .flex()
            .items_center()
            .w_full()
            .min_h(px(30.0))
            .px_2()
            .py_1()
            .rounded_md()
            .bg(theme::bg_input())
            .border_1()
            .border_color(if is_focused {
                theme::border_focus()
            } else {
                theme::border_subtle()
            })
            .text_sm()
            .text_color(if is_placeholder {
                theme::text_muted()
            } else {
                theme::text_primary()
            })
            .overflow_hidden()
            .child(if is_focused && !is_placeholder {
                format!("{}|", display_text)
            } else {
                display_text
            })
    }
}
