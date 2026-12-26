"""The palette and the one stylesheet."""

CANVAS = "#0B0D10"
SURFACE = "#14181D"
BORDER = "#262C34"
TEXT = "#E8EAED"
MUTED = "#8B949E"
ACCENT = "#4C8DFF"
NEGATIVE = "#FF6B5A"  # the score falls when fixed
POSITIVE = "#3FBF7F"  # the score rises when fixed
NOISE = "#4A525C"

CSS = """
<style>
#MainMenu, footer, header, [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stAppDeployButton"], [data-testid="stElementToolbar"] { display: none !important; }
*, *::before, *::after { animation: none !important; transition: none !important; box-shadow: none !important; }
[data-stale="true"] { opacity: 1 !important; }

[data-testid="stMainBlockContainer"] { max-width: 820px; padding: 40px 16px; }
.stApp { font-size: 14px; font-weight: 400; line-height: 1.55; font-variant-numeric: tabular-nums; }
.stApp p, .stApp button, .stApp input { font-size: 14px; line-height: 1.55; }

.pf-title { font-size: 24px; font-weight: 600; line-height: 1.3; }
.pf-headline { font-size: 20px; line-height: 1.4; }
.pf-muted { color: #8B949E; }
.pf-evidence { font-size: 11px; color: #8B949E; }
.pf-label, [data-testid="stWidgetLabel"] p {
  font-size: 11px !important; font-weight: 500; text-transform: uppercase; letter-spacing: 0.06em; color: #8B949E; }

.pf-log { font-family: monospace; font-size: 14px; white-space: pre-wrap; color: #8B949E; }
.pf-log .active { color: #4C8DFF; }
.pf-log .drawn { color: #E8EAED; }
.pf-receipt { font-family: monospace; font-size: 11px; color: #8B949E; overflow-wrap: anywhere;
  border-top: 1px solid #262C34; padding-top: 16px; }

.st-key-upload { max-width: 560px; margin: 0 auto; }
.st-key-controls { align-items: center; }
.st-key-inject button { border: 1px solid #4C8DFF; color: #4C8DFF; background: transparent; }

[class*="st-key-card-"] { background: #14181D; border: 1px solid #262C34; border-left-width: 3px; padding: 20px; gap: 16px; }
[class*="st-key-card-negative"] { border-left-color: #FF6B5A; }
[class*="st-key-card-positive"] { border-left-color: #3FBF7F; }
[class*="st-key-card-noise"] { border-left-color: #4A525C; }
[class*="st-key-card-"] [data-testid="stCode"] pre { background: #0B0D10; }

.pf-card { display: flex; flex-direction: column; gap: 16px; }
.pf-row { display: flex; justify-content: space-between; gap: 16px; }
.pf-column { text-align: right; overflow-wrap: anywhere; }
.pf-delta { font-size: 34px; font-weight: 600; line-height: 1.1; }
.pf-delta.pf-noise { color: #8B949E; }
.pf-delta .sd { font-size: 60%; color: #8B949E; }
.pf-track { height: 6px; background: #262C34; }
.pf-fill { height: 6px; }
.pf-negative { color: #FF6B5A; } .pf-fill.pf-negative { background: #FF6B5A; }
.pf-positive { color: #3FBF7F; } .pf-fill.pf-positive { background: #3FBF7F; }
.pf-noise { color: #4A525C; } .pf-fill.pf-noise { background: #4A525C; }
</style>
"""
