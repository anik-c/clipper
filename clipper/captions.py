"""Burned-in captions: short word groups with the spoken word highlighted (ASS format)."""

from __future__ import annotations

import re

from .models import CaptionStyle, EditDecision, Segment, TitleStyle, Word, kept_ranges, source_to_output

WIDTH, HEIGHT = 1080, 1920


def ass_color(hex_color: str, alpha: int = 0) -> str:
    """#RRGGBB -> ASS &HAABBGGRR (ASS stores blue first)."""
    r, g, b = hex_color[1:3], hex_color[3:5], hex_color[5:7]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def _inline(hex_color: str) -> str:
    return ass_color(hex_color)[4:].join(("&H", "&"))


def _header(cap: CaptionStyle, title: TitleStyle) -> str:
    def style(name, font, size, color, outline_color, outline, shadow):
        font = re.sub(r"[,\n]", " ", font)
        return (f"Style: {name},{font},{size},{ass_color(color)},{ass_color(color)},{ass_color(outline_color)},"
                f"&H96000000,-1,0,0,0,100,100,0,0,1,{outline},{shadow},5,70,70,0,1")
    return "\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {WIDTH}", f"PlayResY: {HEIGHT}",
        "WrapStyle: 0", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        style("Caption", cap.font, cap.size, cap.color, cap.outline_color, cap.outline, cap.shadow),
        style("Title", title.font, title.size, title.color, title.outline_color, title.outline, 2),
        "", "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text", "",
    ])


def _time(seconds: float) -> str:
    cs = max(0, round(seconds * 100))
    h, rest = divmod(cs, 360000)
    m, rest = divmod(rest, 6000)
    s, cs = divmod(rest, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def clean_word(text: str) -> str:
    """Caption-style word: no edge punctuation, nothing libass treats as markup."""
    text = re.sub(r"[{}\\\n\r]", "", text)
    return text.strip(" \t.,;:!?\"“”()[]-–—…")


# Masked wherever they appear inside a word ("bullshit", "motherfucker").
_PROFANE_ANYWHERE = ("fuck", "shit", "cunt", "nigger", "nigga", "faggot")
# Masked when the word starts with them ("bitches", "dickhead"); kept out of the "anywhere"
# list so ordinary words such as "class", "Dickens" or "cockpit" are left alone.
_PROFANE_PREFIX = ("bitch", "asshole", "bastard", "dickhead", "cocksucker", "pussy", "whore",
                   "slut", "twat", "wank", "fag", "retard", "jackass", "dumbass", "goddamn")
# Masked only as the whole word.
_PROFANE_EXACT = {"ass", "asses", "arse", "dick", "dicks", "cock", "cocks", "piss", "pissed",
                  "crap", "damn", "tits", "titties", "prick", "bollocks", "wtf", "stfu", "fk", "fck", "sht"}


def is_profane(text: str) -> bool:
    w = re.sub(r"[^a-z]", "", text.lower())
    return bool(w) and (w in _PROFANE_EXACT or w.startswith(_PROFANE_PREFIX)
                        or any(bad in w for bad in _PROFANE_ANYWHERE))


def censor_word(text: str) -> str:
    """'fuck' -> 'f***', 'Shitty' -> 'S*****': first letter kept, the other letters starred."""
    if not is_profane(text):
        return text
    seen = False
    out = []
    for ch in text:
        if ch.isalpha():
            out.append(ch if not seen else "*")
            seen = True
        else:
            out.append(ch)
    return "".join(out)


def _escape(text: str) -> str:
    return re.sub(r"[{}\\]", "", text).replace("\n", " ").strip()


def edit_words(segments: list[Segment], ed: EditDecision) -> list[Word]:
    """Words that survive the edit's trim and cuts, re-timed to clip time."""
    ranges = kept_ranges(ed)
    out = []
    for seg in segments:
        if seg.end < ed.start or seg.start > ed.end:
            continue
        for w in seg.words:
            begin = source_to_output(w.start, ranges)
            text = clean_word(w.text)
            if begin is None or not text:
                continue
            finish = source_to_output(min(w.end, ed.end) - 1e-3, ranges)
            if finish is None or finish < begin:  # word runs into a cut: end it at the cut
                finish = begin + 0.15
            out.append(Word(round(begin, 3), round(finish, 3), text))
    return out


def group_words(words: list[Word], max_words: int = 3) -> list[list[Word]]:
    max_chars = max(10, 6 * max_words)
    groups: list[list[Word]] = []
    current: list[Word] = []
    for w in words:
        chars = sum(len(x.text) + 1 for x in current) + len(w.text)
        gap = w.start - current[-1].end if current else 0.0
        if current and (len(current) >= max_words or chars > max_chars or gap > 0.6):
            groups.append(current)
            current = []
        current.append(w)
    if current:
        groups.append(current)
    return groups


def build_ass(words: list[Word], duration: float, cap: CaptionStyle | None = None,
              title: TitleStyle | None = None) -> str:
    """ASS subtitle file for one clip, laid out on the 1080x1920 canvas."""
    cap = cap or CaptionStyle()
    title = title or TitleStyle(enabled=False)
    lines = [_header(cap, title)]
    if title.enabled and _escape(title.text):
        shown = duration if title.seconds is None else min(duration, title.seconds)
        pos = f"\\an5\\pos({WIDTH // 2},{round(title.y * HEIGHT)})"
        lines.append(f"Dialogue: 1,{_time(0)},{_time(shown)},Title,,0,0,0,,{{{pos}\\fad(150,200)}}{_escape(title.text)}\n")
    if not cap.enabled:
        return "".join(lines)

    pos = f"\\an5\\pos({WIDTH // 2},{round(cap.y * HEIGHT)})"
    hi, base = _inline(cap.highlight), _inline(cap.color)
    pop = "\\fscx85\\fscy85\\t(0,90,\\fscx100\\fscy100)"
    groups = group_words(words, cap.max_words)
    for gi, group in enumerate(groups):
        next_start = groups[gi + 1][0].start if gi + 1 < len(groups) else duration
        group_end = min(max(group[-1].end, group[-1].start + 0.2) + 0.25, next_start, duration)
        for wi, word in enumerate(group):
            begin = word.start
            finish = group[wi + 1].start if wi + 1 < len(group) else group_end
            if finish <= begin:
                continue
            texts = [censor_word(w.text) if cap.censor else w.text for w in group]
            texts = [t.upper() if cap.uppercase else t for t in texts]
            parts = [f"{{\\c{hi}}}{t}{{\\c{base}}}" if i == wi else t for i, t in enumerate(texts)]
            animate = pop if cap.animation == "bounce" or (cap.animation == "pop" and wi == 0) else ""
            lines.append(f"Dialogue: 0,{_time(begin)},{_time(finish)},Caption,,0,0,0,,{{{pos}{animate}}}{' '.join(parts)}\n")
    return "".join(lines)
