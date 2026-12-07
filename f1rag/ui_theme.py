"""
UI-only: the two app themes ("race broadcast" look). Nothing here touches data or logic.

  THEMES        palette tokens per theme (B2 light = default, B dark)
  apply_native  sets Streamlit's own theme options (widgets, dataframes, charts) to the chosen palette
  css           the stylesheet for both themes (targets data-testid and our .st-key-* containers)
  car_svg       the original race-car drawing (no livery, no branding)
"""
from __future__ import annotations

import base64
import html

LIGHT, DARK = "Light", "Dark"

THEMES = {
    LIGHT: dict(base="light", bg="#F4F4F1", header="#FFFFFF", panel="#FFFFFF", inner="#F8F8F5", input="#F8F8F5",
                subtle="#E9E9E4", border="#E1E1DB", strong="#CFCFC8", text="#1D1D22", muted="#5B5B63",
                accent="#E5532D", accent_text="#B8321A", strip_bg="#2B2B31", strip_fg="#FFFFFF", ok="#1F6FD1",
                warn_text="#9A5B00", warn_border="#C77D0A"),
    DARK: dict(base="dark", bg="#0B0B0D", header="#000000", panel="#16161A", inner="#111114", input="#0B0B0D",
               subtle="#1E1E24", border="#2A2A30", strong="#3A3A42", text="#F5F5F7", muted="#A1A1AA",
               accent="#FF3B1F", accent_text="#FF5A3D", strip_bg="#F5F5F7", strip_fg="#000000", ok="#4DA3FF",
               warn_text="#FFB020", warn_border="#FFB020"),
}
PODIUM = {1: "#E8C547", 2: "#C9CDD2", 3: "#C98A4B"}           # P1 / P2 / P3 chips, black text, both themes

FONT_CSS = ("https://fonts.googleapis.com/css2?family=Titillium+Web:ital,wght@0,400;0,600;0,700;0,900;1,700"
            "&family=JetBrains+Mono:wght@400;700&display=swap")
UI_FONT = "'Titillium Web', 'Segoe UI', sans-serif"
MONO_FONT = "'JetBrains Mono', Consolas, monospace"


def esc(v) -> str:
    return html.escape(str(v), quote=True)


def svg_img(svg: str, alt: str = "", style: str = "") -> str:
    """An inline SVG as <img src="data:...">. st.html sanitises with DOMPurify's HTML-only profile, which strips
    <svg> (and <style>); an <img> with a data URI passes."""
    uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
    return f'<img src="{uri}" alt="{esc(alt)}"' + (f' style="{style}"' if style else "") + (
        "" if alt else ' aria-hidden="true"') + ">"


# --------------------------------------------------------------------------- theme switch (sun / moon pill)
TOGGLE = {LIGHT: dict(track="#CFCFC8", knob="#FFFFFF", ring="#8A8A93", icon="#B8321A"),
          DARK: dict(track="#2A2A30", knob="#F5F5F7", ring="#F5F5F7", icon="#FF5A3D")}


def toggle_svg(name: str) -> str:
    """Light: knob left, sun right. Dark: moon left, knob right (like a phone's light/dark switch)."""
    c = TOGGLE[name]
    track = f'<rect x="1" y="1" width="94" height="42" rx="21" fill="{c["track"]}"/>'
    if name == LIGHT:
        knob = f'<circle cx="22" cy="22" r="16" fill="{c["knob"]}" stroke="{c["ring"]}" stroke-width="1.5"/>'
        rays = "".join(f'<line x1="72" y1="13" x2="72" y2="16.5" transform="rotate({a} 72 22)"/>'
                       for a in range(0, 360, 45))
        icon = (f'<circle cx="72" cy="22" r="5" fill="{c["icon"]}"/>'
                f'<g stroke="{c["icon"]}" stroke-width="2" stroke-linecap="round">{rays}</g>')
    else:
        knob = f'<circle cx="74" cy="22" r="16" fill="{c["knob"]}"/>'
        icon = ('<mask id="m"><rect width="96" height="44" fill="white"/>'
                '<circle cx="31" cy="18" r="7.5" fill="black"/></mask>'
                f'<circle cx="26" cy="22" r="9" fill="{c["icon"]}" mask="url(#m)"/>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 44">{track}{icon}{knob}</svg>'


def toggle_css(name: str) -> str:
    uri = "data:image/svg+xml;base64," + base64.b64encode(toggle_svg(name).encode()).decode()
    return f"""
.st-key-theme_toggle button {{ width: 96px; height: 44px; min-height: 44px; padding: 0 !important;
  border: none !important; border-radius: 22px !important; background: url("{uri}") center / 96px 44px no-repeat !important;
  box-shadow: none !important; }}
.st-key-theme_toggle button:hover {{ filter: brightness(1.08); }}
.st-key-theme_toggle button:focus-visible {{ outline: 2px solid {THEMES[name]['accent']} !important; outline-offset: 3px; }}
.st-key-theme_toggle button p, .st-key-theme_toggle button div {{ position: absolute; width: 1px; height: 1px;
  overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }}"""


# --------------------------------------------------------------------------- Streamlit's own theme
def native_options(name: str) -> dict:
    t = THEMES[name]
    return {"theme.base": t["base"], "theme.primaryColor": t["accent"], "theme.backgroundColor": t["bg"],
            "theme.secondaryBackgroundColor": t["inner"], "theme.textColor": t["text"],
            "theme.borderColor": t["border"], "theme.linkColor": t["accent_text"],
            "theme.codeBackgroundColor": t["inner"], "theme.dataframeHeaderBackgroundColor": t["subtle"],
            "theme.sidebar.backgroundColor": t["bg"], "theme.sidebar.secondaryBackgroundColor": t["inner"]}


def apply_native(name: str) -> bool:
    """Point Streamlit's theme options at the chosen palette, so built-in widgets (dataframes, inputs, charts)
    match. Returns True when something changed: the caller reruns once, because the browser receives the theme
    at the start of a run. (Options are per server process: fine for this single-user app.)"""
    from streamlit import config
    changed = False
    for k, v in native_options(name).items():
        if config.get_option(k) != v:
            config.set_option(k, v)
            changed = True
    return changed


# --------------------------------------------------------------------------- stylesheet
def css(name: str, gray_keys: list[str] | None = None, error_keys: list[str] | None = None) -> str:
    """error_keys: widget keys refused by the last Predict - red border (after the gray rule, so it wins)."""
    t = THEMES[name]
    error_rule = (", ".join(f".st-key-{k} [data-baseweb='input'], .st-key-{k} [data-baseweb='select'] > div"
                            for k in error_keys) + f" {{ border: 2px solid {t['accent_text']} !important; }}"
                  ) if error_keys else ""
    slant = "clip-path: polygon(0 0, 100% 0, calc(100% - 12px) 100%, 0 100%);"
    gray = ", ".join(f".st-key-{k} input" for k in gray_keys or [])
    gray_rule = (f"{gray} {{ color: {t['muted']} !important; }}\n"
                 + ", ".join(f".st-key-{k} [data-baseweb='input'], .st-key-{k} [data-baseweb='select'] > div"
                             for k in gray_keys) + f" {{ border: 1px dashed {t['strong']} !important; }}"
                 ) if gray_keys else ""
    return f"""
<style>
@import url('{FONT_CSS}');
:root {{ --bb-accent: {t['accent']}; }}
html, body, [data-testid="stApp"], [data-testid="stApp"] button, [data-testid="stApp"] input,
[data-testid="stApp"] textarea, [data-testid="stApp"] select {{ font-family: {UI_FONT}; }}
[data-testid="stApp"] {{ background: {t['bg']}; color: {t['text']}; }}
[data-testid="stHeader"] {{ background: {t['bg']}; }}
code, pre, kbd, .bb-mono, [data-testid="stCode"] *, [data-testid="stJson"] * {{ font-family: {MONO_FONT} !important; }}
h1, h2, h3 {{ font-family: {UI_FONT}; font-style: italic; font-weight: 900 !important; letter-spacing: .5px; }}
*:focus-visible {{ outline: 2px solid {t['accent']} !important; outline-offset: 2px; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: {t['muted']}; }}
a {{ color: {t['accent_text']}; }}

/* ---------- shared pieces ---------- */
.bb-strip {{ background: {t['strip_bg']}; color: {t['strip_fg']}; font-style: italic; font-weight: 900;
  text-transform: uppercase; letter-spacing: 1px; font-size: .82rem; padding: 6px 12px; margin: 0 -12px; }}
.bb-strip.accent {{ background: {t['accent']}; color: #000; }}
.bb-cap {{ font-size: .68rem; font-weight: 700; letter-spacing: 1.5px; text-transform: uppercase;
  color: {t['muted']}; margin: 0 0 2px 0; }}
.bb-cap.accent {{ color: {t['accent_text']}; }}
.bb-cap.warn {{ color: {t['warn_text']}; }}
.bb-badge {{ display: inline-block; background: {t['accent']}; color: #000; font-style: italic; font-weight: 900;
  letter-spacing: 1px; font-size: .72rem; padding: 2px 18px 2px 8px; {slant} }}
.bb-badge.dark {{ background: {t['text']}; color: {t['bg']}; }}
.bb-mono {{ font-family: {MONO_FONT}; }}
.bb-plain {{ text-transform: none; font-style: normal; font-weight: 700; letter-spacing: 0; }}
.bb-tag {{ display: inline-block; border: 1px solid {t['ok']}; color: {t['ok']}; font-size: .62rem;
  font-weight: 700; letter-spacing: 1px; padding: 0 5px; margin-left: 6px; vertical-align: middle; }}

/* panels = keyed containers whose key starts with bb_panel */
[class*="st-key-bb_panel"] {{ background: {t['panel']}; border: 1px solid {t['border']}; padding: 0 12px 12px;
  gap: .6rem; }}
[class*="st-key-bb_warnpanel"] {{ background: {t['panel']}; border: 1px solid {t['border']};
  border-top: 4px solid {t['warn_border']}; padding: 10px 14px; gap: .3rem; }}
[class*="st-key-bb_stewards"] {{ background: {t['panel']}; border: 1px solid {t['border']};
  border-left: 4px solid {t['warn_border']}; padding: 10px 14px; gap: .3rem; }}
[class*="st-key-bb_card"] {{ background: {t['panel']}; border: 1px solid {t['border']}; padding: 0 12px 10px;
  gap: .5rem; }}
[class*="st-key-bb_fs"] {{ border: 1px solid {t['border']}; background: {t['inner']}; padding: 4px 12px 10px;
  gap: .5rem; }}
[class*="st-key-bb_intent"] {{ background: {t['inner']}; border: 1px solid {t['border']};
  border-left: 4px solid {t['ok']}; padding: 8px 12px; }}

/* ---------- header bar ---------- */
.st-key-bb_header {{ background: {t['header']}; border-bottom: 4px solid {t['accent']}; padding: 10px 16px;
  margin-bottom: .5rem; }}
.bb-head {{ display: flex; align-items: center; gap: 18px; flex-wrap: wrap; }}
.bb-title {{ font-style: italic; font-weight: 900; font-size: 1.55rem; line-height: 1.1; color: {t['text']};
  text-transform: uppercase; letter-spacing: .5px; }}
.bb-sub {{ color: {t['muted']}; font-size: .9rem; }}
.st-key-view [data-testid="stWidgetLabel"] p {{ color: {t['muted']}; font-size: .72rem; letter-spacing: 1px;
  text-transform: uppercase; font-weight: 700; }}
[data-testid^="stBaseButton-segmented_control"] {{ border-radius: 0 !important; {slant} padding-right: 22px !important;
  min-height: 44px; font-weight: 900 !important; font-style: italic; text-transform: uppercase; letter-spacing: 1px;
  background: {t['subtle']} !important; color: {t['text']} !important; border: none !important; }}
[data-testid="stBaseButton-segmented_controlActive"] {{ background: {t['strip_bg']} !important;
  color: {t['strip_fg']} !important; }}
[data-testid^="stBaseButton-segmented_control"] p {{ font-weight: 900 !important; }}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {{ background: {t['bg']}; border-right: 1px solid {t['border']}; }}
.st-key-model_a [data-baseweb="select"] *, .st-key-model_b [data-baseweb="select"] * {{
  font-family: {MONO_FONT} !important; font-size: .8rem; }}
.bb-cache {{ width: 100%; border-collapse: collapse; font-size: .88rem; }}
.bb-cache th {{ text-align: left; font-size: .66rem; letter-spacing: 1px; text-transform: uppercase;
  color: {t['muted']}; border-bottom: 1px solid {t['strong']}; padding: 2px 0; }}
.bb-cache td {{ border-bottom: 1px solid {t['border']}; padding: 5px 0; vertical-align: top; }}
.bb-cache td.slot {{ color: {t['muted']}; width: 34%; }}
.bb-cache td.val {{ font-weight: 700; text-align: right; color: {t['text']}; }}

/* ---------- chat ---------- */
[data-testid="stChatMessage"] {{ background: transparent; padding: .4rem 0; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {{ flex-direction: row-reverse;
  margin-left: auto; max-width: 80%; }}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {{
  background: {t['subtle']}; border-left: 6px solid {t['text']}; padding: 8px 14px; }}
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarCustom"],
[data-testid="stChatMessageAvatarAssistant"] {{ border-radius: 0; }}
[data-testid="stChatMessageAvatarCustom"], [data-testid="stChatMessageAvatarAssistant"] {{
  background: {t['accent']}; color: #000; }}
.bb-cardhead {{ display: flex; align-items: center; gap: 10px; background: {t['header']}; margin: 0 -12px;
  padding: 7px 12px; border-bottom: 2px solid {t['accent']}; font-size: .8rem; color: {t['text']};
  overflow-wrap: anywhere; }}
.bb-cardhead.b {{ border-bottom-color: {t['text']}; }}
.bb-cardfoot {{ display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;
  border-top: 1px solid {t['border']}; padding-top: 6px; font-size: .8rem; color: {t['muted']}; }}
.bb-status {{ display: inline-flex; align-items: center; gap: 5px; font-weight: 700; }}
.bb-status.passed {{ color: {t['ok']}; }}
.bb-status.retried {{ color: {t['warn_text']}; }}
.bb-status.fallback {{ color: {t['accent_text']}; }}
.bb-tower {{ border: 1px solid {t['border']}; background: {t['inner']}; max-width: 560px; }}
.bb-tower .row {{ display: flex; align-items: center; gap: 10px; padding: 4px 8px;
  border-bottom: 1px solid {t['border']}; }}
.bb-chip {{ display: inline-block; min-width: 38px; text-align: center; font-weight: 900; font-style: italic;
  padding: 1px 6px; background: {t['subtle']}; color: {t['text']}; }}
.bb-chip.p1 {{ background: {PODIUM[1]}; color: #000; }} .bb-chip.p2 {{ background: {PODIUM[2]}; color: #000; }}
.bb-chip.p3 {{ background: {PODIUM[3]}; color: #000; }}
.bb-tower .drv {{ font-weight: 700; }} .bb-tower .team {{ color: {t['muted']}; margin-left: auto; }}
[data-testid="stChatInput"] {{ border: 2px solid {t['text']} !important; border-radius: 0 !important;
  background: {t['panel']}; }}
[data-testid="stChatInput"] > div {{ border-radius: 0 !important; }}
[data-testid="stChatInputSubmitButton"] {{ background: {t['accent']} !important; color: #000 !important;
  border-radius: 0 !important; min-width: 44px; min-height: 44px; }}
[data-testid="stChatInputSubmitButton"] svg {{ fill: #000 !important; color: #000 !important; }}
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {{ background: {t['bg']}; }}

/* ---------- trace ---------- */
[class*="st-key-bb_trace"] [data-testid="stExpander"] details {{ border: 1px solid {t['border']};
  border-radius: 0; background: {t['panel']}; }}
[class*="st-key-bb_trace"] [data-testid="stExpander"] summary {{ background: {t['strip_bg']};
  color: {t['strip_fg']}; border-radius: 0; }}
[class*="st-key-bb_trace"] [data-testid="stExpander"] summary p, [class*="st-key-bb_trace"] [data-testid="stExpander"] summary span {{
  color: {t['strip_fg']}; font-style: italic; font-weight: 900; text-transform: uppercase; letter-spacing: 1px; }}
[class*="st-key-bb_trace"] [data-testid="stExpander"] summary [data-testid="stMarkdownContainer"] p::before {{
  content: "TELEMETRY \\00B7  "; }}
[data-testid="stCode"] pre, [data-testid="stCode"] {{ border-radius: 0 !important; }}
[data-testid="stCode"] pre {{ border-left: 4px solid {t['accent']}; background: {t['inner']} !important; }}
.bb-stmts {{ font-family: {MONO_FONT}; font-size: .82rem; background: {t['inner']};
  border: 1px solid {t['border']}; padding: 6px 10px; }}
.bb-stmts div {{ padding: 2px 0; }}

/* ---------- generic widgets ---------- */
[data-testid="stExpander"] details {{ border-radius: 0; border-color: {t['border']}; background: {t['panel']}; }}
[data-testid="stAlertContainer"] {{ border-radius: 0; }}
[data-testid="stMetric"] {{ background: {t['inner']}; border: 1px solid {t['border']}; padding: 6px 10px; }}
[data-testid="stMetricLabel"] p {{ text-transform: uppercase; letter-spacing: 1px; font-size: .7rem;
  color: {t['muted']}; font-weight: 700; }}
[data-testid="stMetricValue"] {{ font-style: italic; font-weight: 900; }}
[data-testid="stDataFrame"] {{ border: 1px solid {t['border']}; }}
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondaryFormSubmit"] {{ border-radius: 0;
  min-height: 44px; }}

/* ---------- prediction ---------- */
.bb-banner {{ display: flex; align-items: stretch; flex-wrap: wrap; border: 1px solid {t['border']};
  background: {t['panel']}; }}
.bb-banner .code {{ background: {t['accent']}; color: #000; font-weight: 900; font-style: italic;
  font-size: 1.6rem; padding: 4px 30px 4px 14px; letter-spacing: 2px; {slant} }}
.bb-banner .who {{ padding: 8px 14px; align-self: center; }}
.bb-tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px; }}
.bb-tile {{ background: {t['panel']}; border: 1px solid {t['border']}; border-top: 3px solid {t['strip_bg']};
  padding: 8px 12px; }}
.bb-tile .lab {{ font-size: .7rem; letter-spacing: 1px; text-transform: uppercase; color: {t['muted']};
  font-weight: 700; }}
.bb-tile .val {{ font-size: 2rem; font-weight: 900; font-style: italic; color: {t['text']}; line-height: 1.2; }}
.bb-revs {{ display: flex; gap: 3px; margin-top: 4px; }}
.bb-revs span {{ flex: 1; height: 8px; border: 1px solid {t['strong']}; }}
.bb-revs .on.g {{ background: {t['ok']}; border-color: {t['ok']}; }}
.bb-revs .on.a {{ background: {t['accent']}; border-color: {t['accent']}; }}
.bb-revs .on.n {{ background: {t['muted']}; border-color: {t['muted']}; }}
.bb-class {{ display: inline-block; font-weight: 900; font-style: italic; font-size: 1.3rem; padding: 2px 22px 2px 10px;
  margin-top: 6px; {slant} background: {t['subtle']}; color: {t['text']}; }}
.bb-class.podium {{ background: {PODIUM[1]}; color: #000; }}
.bb-legend {{ font-style: italic; font-weight: 900; text-transform: uppercase; letter-spacing: 1px;
  font-size: .78rem; color: {t['text']}; padding-top: 6px; }}
.bb-keyline {{ font-size: .8rem; color: {t['muted']}; }}
.bb-keyline b {{ color: {t['text']}; }}
.bb-keyline .gray {{ color: {t['muted']}; border: 1px dashed {t['strong']}; padding: 0 5px; }}
[data-testid="stForm"], .st-key-bb_pred_form {{ border-radius: 0; border-color: {t['border']}; background: {t['panel']}; }}
.bb-ferr {{ color: {t['accent_text']}; font-size: .8rem; font-weight: 700; line-height: 1.25; margin-top: -8px; }}
[data-testid="stBaseButton-primaryFormSubmit"], [data-testid="stBaseButton-primary"] {{
  background: {t['accent']} !important; color: #000 !important; border: none !important; border-radius: 0 !important;
  font-style: italic; font-weight: 900 !important; min-height: 52px; padding-right: 34px !important;
  text-transform: uppercase; letter-spacing: 1px; {slant} }}
[data-testid="stBaseButton-primaryFormSubmit"] p, [data-testid="stBaseButton-primary"] p,
[data-testid="stBaseButton-primaryFormSubmit"] span, [data-testid="stBaseButton-primary"] span {{
  color: #000 !important; font-weight: 900 !important; }}
{gray_rule}
{error_rule}
{toggle_css(name)}
/* the element that carries this stylesheet takes no space */
[data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] style) {{ display: none; }}
</style>"""


# --------------------------------------------------------------------------- small pieces of markup
def flag_svg(color: str) -> str:
    return svg_img(f'<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 14 14">'
                   f'<path d="M2 1v12" stroke="{color}" stroke-width="1.6"/>'
                   f'<path d="M3 2h8l-2 2.5 2 2.5H3z" fill="{color}"/></svg>', style="width:14px;height:14px")


def graph_style(name: str) -> dict:
    """Graphviz colours: Result = accent fill / black text; Driver, Race, Constructor outlined; others muted."""
    t = THEMES[name]
    outline = {"Driver": t["text"], "Race": t["ok"], "Constructor": t["warn_border"]}
    return {"bg": t["panel"], "text": t["text"], "muted": t["muted"], "accent": t["accent"], "outline": outline,
            "fill": t["panel"]}


_CAR = """<svg viewBox="0 0 450 110" style="width: 250px; height: auto; flex: none" role="img" aria-label="Race car illustration">
<line x1="0" y1="40" x2="26" y2="40" stroke="{SPEED}" stroke-width="3" stroke-linecap="round"></line>
<line x1="6" y1="54" x2="30" y2="54" stroke="{SPEED}" stroke-width="3" stroke-linecap="round"></line>
<line x1="2" y1="68" x2="22" y2="68" stroke="{SPEED}" stroke-width="3" stroke-linecap="round"></line>
<g transform="translate(34 0)">
<ellipse cx="210" cy="99" rx="190" ry="4" fill="{SHADOW}"></ellipse>
<rect x="24" y="60" width="30" height="4" rx="1" fill="{BODY}"></rect>
<path d="M50 30 L57 56" stroke="{BODY}" stroke-width="3"></path>
<rect x="14" y="14" width="60" height="7" rx="2" fill="{BODY}"></rect>
<rect x="18" y="23" width="52" height="5" rx="2" fill="{FILL}"></rect>
<rect x="14" y="14" width="8" height="50" rx="1" fill="{BODY}"></rect>
<path d="M40 88 L372 88 L374 92 L42 92 Z" fill="{FLOOR}"></path>
<path d="M130 70 L95 74 M128 78 L95 80" stroke="{SUSP}" stroke-width="2"></path>
<path d="M300 66 L330 74 M296 76 L330 80" stroke="{SUSP}" stroke-width="2"></path>
<path d="M38 70 L46 58 L70 52 L104 50 C120 32 150 24 178 24 L196 22 L204 34 L214 36 L246 40 L262 46 L300 56 L368 68 L396 74 L396 78 L300 80 L262 82 L180 84 L120 84 L60 80 Z" fill="{BODY}"></path>
<path d="M96 50 L150 27 L160 27 L122 50 Z" fill="{FILL}"></path>
<path d="M150 54 C175 50 215 52 238 58 L246 76 L160 80 C150 72 148 62 150 54 Z" fill="{FILL}"></path>
<path d="M236 60 L244 76" stroke="#1D1D22" stroke-width="4" stroke-linecap="round"></path>
<path d="M106 50 C124 34 150 27 178 27" fill="none" stroke="{HIGHLIGHT}" stroke-width="1.5"></path>
<path d="M112 60 L368 71" stroke="{ACCENT}" stroke-width="3" stroke-linecap="round"></path>
<circle cx="226" cy="32" r="7" fill="{ACCENT}"></circle>
<rect x="226" y="29" width="8" height="4" rx="1" fill="#1D1D22"></rect>
<path d="M206 37 Q232 18 258 41" fill="none" stroke="{HALO}" stroke-width="4" stroke-linecap="round"></path>
<path d="M246 28 L249 40" stroke="{HALO}" stroke-width="3"></path>
<rect x="352" y="86" width="58" height="4" rx="1" fill="{BODY}"></rect>
<path d="M358 82 L406 78 L406 82 L358 85 Z" fill="{FILL}"></path>
<rect x="404" y="74" width="5" height="18" rx="1" fill="{BODY}"></rect>
<circle cx="95" cy="76" r="22" fill="{TYRE}"></circle>
<circle cx="95" cy="76" r="16" fill="none" stroke="{SUSP}" stroke-width="2"></circle>
<circle cx="95" cy="76" r="11" fill="{RIM}"></circle>
<circle cx="95" cy="76" r="4" fill="{HUB}"></circle>
<circle cx="330" cy="78" r="19" fill="{TYRE}"></circle>
<circle cx="330" cy="78" r="13.5" fill="none" stroke="{SUSP}" stroke-width="2"></circle>
<circle cx="330" cy="78" r="9.5" fill="{RIM}"></circle>
<circle cx="330" cy="78" r="3.5" fill="{HUB}"></circle>
</g>
</svg>"""

# light values are the original drawing; dark values follow the recolour table. Fixed in both: the visor and the
# sidepod line (#1D1D22), which the table does not recolour.
_CAR_COLORS = {
    LIGHT: dict(SPEED="#CFCFC8", SHADOW="#E1E1DB", BODY="#2B2B31", FILL="#3A3A42", SUSP="#3A3A42", FLOOR="#1D1D22",
                HALO="#1D1D22", HIGHLIGHT="#55555E", TYRE="#16161A", RIM="#5B5B63", HUB="#CFCFC8"),
    DARK: dict(SPEED="#4A4A52", SHADOW="#1E1E24", BODY="#D4D4D8", FILL="#A1A1AA", SUSP="#8A8A93", FLOOR="#71717A",
               HALO="#F5F5F7", HIGHLIGHT="#FFFFFF", TYRE="#2A2A30", RIM="#A1A1AA", HUB="#F5F5F7"),
}


def car_svg(name: str) -> str:
    svg = _CAR.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)   # needed when used as an image
    for k, v in {**_CAR_COLORS[name], "ACCENT": THEMES[name]["accent"]}.items():
        svg = svg.replace("{" + k + "}", v)
    return svg


def car_img(name: str) -> str:
    """The car as an <img> (survives st.html's sanitiser), 250px wide, alt text as the drawing's aria-label."""
    return svg_img(car_svg(name), alt="Race car illustration", style="width:250px;height:auto;flex:none")
