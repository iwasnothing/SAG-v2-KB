use gpui::{rgb, Rgba};

pub fn bg_root() -> Rgba {
    rgb(0x0b101b)
}
pub fn bg_panel() -> Rgba {
    rgb(0x111827)
}
pub fn bg_card() -> Rgba {
    rgb(0x182234)
}
pub fn bg_card_hover() -> Rgba {
    rgb(0x1f2c44)
}
pub fn bg_input() -> Rgba {
    rgb(0x0d1422)
}
pub fn border_subtle() -> Rgba {
    rgb(0x273449)
}
pub fn border_focus() -> Rgba {
    rgb(0x38bdf8)
}
pub fn text_primary() -> Rgba {
    rgb(0xf1f5f9)
}
pub fn text_secondary() -> Rgba {
    rgb(0x94a3b8)
}
pub fn text_muted() -> Rgba {
    rgb(0x64748b)
}
pub fn accent_blue() -> Rgba {
    rgb(0x38bdf8)
}
pub fn accent_amber() -> Rgba {
    rgb(0xf59e0b)
}
pub fn accent_teal() -> Rgba {
    rgb(0x14b8a6)
}
pub fn accent_green() -> Rgba {
    rgb(0x22c55e)
}
pub fn accent_red() -> Rgba {
    rgb(0xef4444)
}
pub fn accent_purple() -> Rgba {
    rgb(0xa855f7)
}
pub fn gold_shield() -> Rgba {
    rgb(0xeab308)
}

/// Map a JEV probability score p in [0.0, 1.0] to a crisp border accent color.
pub fn score_border_color(prob_p: f64) -> Rgba {
    if prob_p >= 0.80 {
        accent_green()
    } else if prob_p >= 0.55 {
        accent_blue()
    } else if prob_p >= 0.35 {
        accent_amber()
    } else {
        border_subtle()
    }
}
