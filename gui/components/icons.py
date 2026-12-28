"""Iconen in Npuls-stijl: Font Awesome in plaats van Material.

NiceGUI en Quasar gebruiken overal Material-namen (``play_arrow``). Die namen blijven
in de code staan; hier worden ze op één plek vertaald naar Font Awesome. Dat vangt ook
de iconen die Quasar zelf tekent, zoals pijltjes in keuzelijsten.

De huisstijl vraagt *solid sharp*, maar die variant zit alleen in Font Awesome Pro. De
GUI levert daarom de gratis *solid* mee, zodat iconen ook zonder internet werken.
"""

from __future__ import annotations

import json

from nicegui import ui

#: Material-naam → teken in Font Awesome Free Solid.
ICONS: dict[str, str] = {
    "account_balance": "\uf19c",  # building-columns
    "account_circle": "\uf2bd",  # circle-user
    "add": "\u002b",  # plus
    "arrow_back": "\uf060",  # arrow-left
    "arrow_drop_down": "\uf0d7",  # caret-down
    "arrow_forward": "\uf061",  # arrow-right
    "arrow_upward": "\uf062",  # arrow-up
    "block": "\uf05e",  # ban
    "bug_report": "\uf188",  # bug
    "calendar_month": "\uf073",  # calendar-days
    "cancel": "\uf057",  # circle-xmark
    "casino": "\uf522",  # dice
    "chat": "\uf075",  # comment
    "check": "\uf00c",  # check
    "check_circle": "\uf058",  # circle-check
    "chevron_left": "\uf053",  # chevron-left
    "chevron_right": "\uf054",  # chevron-right
    "close": "\uf00d",  # xmark
    "cloud_upload": "\uf0ee",  # cloud-arrow-up
    "content_copy": "\uf0c5",  # copy
    "dashboard": "\uf625",  # gauge-high
    "delete": "\uf1f8",  # trash
    "delete_forever": "\uf2ed",  # trash-can
    "delete_outline": "\uf2ed",  # trash-can
    "description": "\uf15c",  # file-lines
    "done": "\uf00c",  # check
    "download": "\uf019",  # download
    "drag_indicator": "\uf58e",  # grip-vertical
    "drive_folder_upload": "\uf07c",  # folder-open
    "edit": "\uf304",  # pen
    "emoji_events": "\uf091",  # trophy
    "error": "\uf06a",  # circle-exclamation
    "error_outline": "\uf06a",  # circle-exclamation
    "event_busy": "\uf273",  # calendar-xmark
    "expand_less": "\uf077",  # chevron-up
    "expand_more": "\uf078",  # chevron-down
    "fact_check": "\uf46c",  # clipboard-check
    "feedback": "\uf4ad",  # comment-dots
    "filter_alt": "\uf0b0",  # filter
    "filter_list": "\uf0b0",  # filter
    "first_page": "\uf100",  # angles-left
    "folder": "\uf07b",  # folder
    "folder_off": "\uf07c",  # folder-open
    "folder_open": "\uf07c",  # folder-open
    "fullscreen": "\uf065",  # expand
    "fullscreen_exit": "\uf066",  # compress
    "groups": "\uf0c0",  # users
    "help": "\uf059",  # circle-question
    "history": "\uf1da",  # clock-rotate-left
    "home": "\uf015",  # house
    "hourglass_top": "\uf251",  # hourglass-start
    "info": "\uf05a",  # circle-info
    "info_outline": "\uf05a",  # circle-info
    "insert_drive_file": "\uf15b",  # file
    "insights": "\uf201",  # chart-line
    "keyboard_arrow_down": "\uf078",  # chevron-down
    "keyboard_arrow_left": "\uf053",  # chevron-left
    "keyboard_arrow_right": "\uf054",  # chevron-right
    "keyboard_arrow_up": "\uf077",  # chevron-up
    "last_page": "\uf101",  # angles-right
    "leaderboard": "\ue561",  # ranking-star
    "lightbulb": "\uf0eb",  # lightbulb
    "lock": "\uf023",  # lock
    "logout": "\uf2f5",  # right-from-bracket
    "mail": "\uf0e0",  # envelope
    "menu": "\uf0c9",  # bars
    "merge_type": "\uf387",  # code-merge
    "open_in_new": "\uf08e",  # arrow-up-right-from-square
    "pause": "\uf04c",  # pause
    "pending": "\uf110",  # spinner
    "play_arrow": "\uf04b",  # play
    "print": "\uf02f",  # print
    "query_stats": "\ue522",  # magnifying-glass-chart
    "question_mark": "\u003f",  # question
    "radio_button_unchecked": "\uf111",  # circle
    "remove": "\uf068",  # minus
    "replay": "\uf2ea",  # rotate-left
    "restart_alt": "\uf2ea",  # rotate-left
    "restore": "\uf1da",  # clock-rotate-left
    "rule": "\uf0ae",  # list-check
    "save": "\uf0c7",  # floppy-disk
    "schedule": "\uf017",  # clock
    "schema": "\uf542",  # diagram-project
    "school": "\uf19d",  # graduation-cap
    "science": "\uf0c3",  # flask
    "search": "\uf002",  # magnifying-glass
    "send": "\uf1d8",  # paper-plane
    "sentiment_dissatisfied": "\uf119",  # face-frown
    "sentiment_neutral": "\uf11a",  # face-meh
    "sentiment_satisfied": "\uf118",  # face-smile
    "settings": "\uf013",  # gear
    "slideshow": "\ue53d",  # person-chalkboard
    "speed": "\uf625",  # gauge-high
    "sports_esports": "\uf11b",  # gamepad
    "star": "\uf005",  # star
    "stop": "\uf04d",  # stop
    "stop_circle": "\uf28d",  # circle-stop
    "sync": "\uf021",  # arrows-rotate
    "table_chart": "\uf0ce",  # table
    "task_alt": "\uf058",  # circle-check
    "terminal": "\uf120",  # terminal
    "timeline": "\ue29c",  # timeline
    "tour": "\uf277",  # signs-post
    "trending_down": "\ue097",  # arrow-trend-down
    "trending_up": "\ue098",  # arrow-trend-up
    "tune": "\uf1de",  # sliders
    "unfold_less": "\uf422",  # down-left-and-up-right-to-center
    "unfold_more": "\uf424",  # up-right-and-down-left-from-center
    "update": "\uf271",  # calendar-plus
    "upload": "\uf093",  # upload
    "upload_file": "\uf574",  # file-arrow-up
    "verified": "\uf0a3",  # certificate
    "visibility": "\uf06e",  # eye
    "warning": "\uf071",  # triangle-exclamation
    "warning_amber": "\uf071",  # triangle-exclamation
}

CSS = """
@font-face {
  font-family: 'Font Awesome 6 Free'; font-weight: 900; font-display: block;
  src: url('/gui-assets/fonts/fa-solid-900.woff2') format('woff2');
}
.sp-fa { font-family: 'Font Awesome 6 Free' !important; font-weight: 900; font-style: normal;
  line-height: 1; text-rendering: auto; -webkit-font-smoothing: antialiased; }
/* Font Awesome vult zijn vlak meer dan Material: iets kleiner, tenzij een klasse de maat zet. */
:where(i.sp-fa) { font-size: .86em; }
"""


def script() -> str:
    """Script dat Quasar de vertaling geeft, vóórdat de pagina wordt getekend."""
    # Een module draait na de (uitgestelde) Quasar-scripts en vóór het tekenen.
    return (
        "<script type=\"module\">const m = "
        + json.dumps(ICONS)
        + "; Quasar.IconSet.iconMapFn = n => m[n] ? {cls: 'sp-fa', content: m[n]} : undefined;"
        "</script>"
    )


def add_assets() -> None:
    """Zet het lettertype en de vertaling op de huidige pagina."""
    ui.add_css(CSS)
    ui.add_body_html(script())
