"""Compact toolbar icons for the viewer.

Icons are 24 × 24 stroke drawings used as CSS masks, so they take the text
colour (including hover, checked and disabled states) and need no image files.
Every icon carries a tooltip and screen-reader text.
"""

from urllib.parse import quote

_STROKE = 'fill="none" stroke="#000" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'
ICONS = {
    "ortho": '<rect x="2" y="6" width="6" height="12" rx="1"/><rect x="9" y="6" width="6" height="12" rx="1"/>'
             '<rect x="16" y="6" width="6" height="12" rx="1"/><path d="M5 12h0M12 12h0M19 12h0"/>',
    "lightbox": '<rect x="3" y="3" width="5" height="5" rx="1"/><rect x="10" y="3" width="5" height="5" rx="1"/>'
                '<rect x="17" y="3" width="4" height="5" rx="1"/><rect x="3" y="10" width="5" height="5" rx="1"/>'
                '<rect x="10" y="10" width="5" height="5" rx="1"/><rect x="17" y="10" width="4" height="5" rx="1"/>'
                '<rect x="3" y="17" width="5" height="4" rx="1"/><rect x="10" y="17" width="5" height="4" rx="1"/>',
    "single": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M12 7v10M7 12h10"/>',
    "cube": '<path d="M12 2 3 7v10l9 5 9-5V7z"/><path d="M3 7l9 5 9-5M12 12v10"/>',
    "cube-plus": '<path d="M10 4 3 8v8l7 4 7-4V8z"/><path d="M3 8l7 4 7-4M10 12v8"/><path d="M20 2v5M17.5 4.5h5"/>',
    "row": '<rect x="2" y="5" width="6" height="14" rx="1"/><rect x="9" y="5" width="6" height="14" rx="1"/>'
           '<rect x="16" y="5" width="6" height="14" rx="1"/>',
    "column": '<rect x="5" y="2" width="14" height="6" rx="1"/><rect x="5" y="9" width="14" height="6" rx="1"/>'
              '<rect x="5" y="16" width="14" height="6" rx="1"/>',
    "grid": '<rect x="3" y="3" width="8" height="8" rx="1"/><rect x="13" y="3" width="8" height="8" rx="1"/>'
            '<rect x="3" y="13" width="8" height="8" rx="1"/><rect x="13" y="13" width="8" height="8" rx="1"/>',
    "hero": '<rect x="2" y="3" width="13" height="18" rx="1"/><rect x="17" y="3" width="5" height="5" rx="1"/>'
            '<rect x="17" y="9.5" width="5" height="5" rx="1"/><rect x="17" y="16" width="5" height="5" rx="1"/>',
    "cursor": '<circle cx="12" cy="12" r="3"/><path d="M12 2v6M12 16v6M2 12h6M16 12h6"/>',
    "pan": '<path d="M12 2v20M2 12h20M12 2l-3 3M12 2l3 3M12 22l-3-3M12 22l3-3M2 12l3-3M2 12l3 3M22 12l-3-3M22 12l-3 3"/>',
    "zoom": '<circle cx="10" cy="10" r="6"/><path d="M15 15l6 6"/><rect x="7" y="7" width="6" height="6" rx=".5"/>',
    "ruler": '<path d="M3 17 17 3l4 4L7 21z"/><path d="M7 13l2 2M10 10l2 2M13 7l2 2"/>',
    "pencil": '<path d="M4 20l1-5L16 4l4 4L9 19z"/><path d="M14 6l4 4"/>',
    "fill": '<path d="M5 10l7-7 7 7-7 7z"/><path d="M5 10h14"/><path d="M20 15s2 2.5 2 4a2 2 0 0 1-4 0c0-1.5 2-4 2-4z"/>',
    "eraser": '<path d="M8 20h12"/><path d="M4 15 14 5l6 6-9 9H8z"/><path d="M9 10l6 6"/>',
    "undo": '<path d="M9 14 4 9l5-5"/><path d="M4 9h10a6 6 0 0 1 0 12h-3"/>',
    "trash": '<path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3"/>',
    "save": '<path d="M5 3h11l4 4v13a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1z"/><path d="M8 3v5h7V3M8 21v-7h8v7"/>',
    "target": '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="1.5"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/>',
    "zoom-in": '<circle cx="10" cy="10" r="6"/><path d="M15 15l6 6M7.5 10h5M10 7.5v5"/>',
    "zoom-out": '<circle cx="10" cy="10" r="6"/><path d="M15 15l6 6M7.5 10h5"/>',
    "fit": '<path d="M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6"/>',
    "camera": '<path d="M3 8h4l2-3h6l2 3h4v12H3z"/><circle cx="12" cy="13" r="4"/>',
    "crosshair": '<path d="M12 3v18M3 12h18"/>',
    "labels": '<path d="M3 6v12h5"/><path d="M13 18V6h4a3 3 0 0 1 0 6h-4M17 12l4 6"/>',
    "sidebar": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M15 4v16"/>',
    "bottom": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 15h18"/>',
    "focus": '<path d="M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5M9 9h6v6H9z"/>',
    "help": '<circle cx="12" cy="12" r="9"/><path d="M9.5 9a2.5 2.5 0 1 1 3.5 2.3c-.6.3-1 .9-1 1.6V14M12 17h0"/>',
    "folder": '<path d="M3 6a1 1 0 0 1 1-1h5l2 2h9a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1z"/>',
    "sliders": '<path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0"/><circle cx="16" cy="6" r="2"/>'
               '<circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/>',
    "prev": '<path d="M15 5l-7 7 7 7"/>',
    "next": '<path d="M9 5l7 7-7 7"/>',
}


def icon_css():
    rules = [
        ".ico{display:inline-block;width:16px;height:16px;flex:none;vertical-align:-3px;background:currentColor;"
        "-webkit-mask:var(--icon) center/contain no-repeat;mask:var(--icon) center/contain no-repeat}",
        ".sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}",
        ".fsl-icon{display:inline-flex;align-items:center;gap:5px}",
    ]
    for name, body in ICONS.items():
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" {_STROKE}>{body}</svg>'
        rules.append(f'.ico-{name}{{--icon:url("data:image/svg+xml,{quote(svg)}")}}')
    return "\n".join(rules) + "\n"


def icon(name, text, *, shortcut=None, show_text=False):
    """An icon with a tooltip; the text stays available to screen readers."""
    from dash import html

    tip = f"{text} ({shortcut})" if shortcut else text
    return html.Span([html.Span(className=f"ico ico-{name}", **{"aria-hidden": "true"}),
                      html.Span(text, className="" if show_text else "sr")], className="fsl-icon", title=tip)


def icon_options(entries):
    """RadioItems/Checklist options from ``(value, icon, text, shortcut)`` tuples."""
    return [{"label": icon(name, text, shortcut=shortcut), "value": value}
            for value, name, text, shortcut in entries]
