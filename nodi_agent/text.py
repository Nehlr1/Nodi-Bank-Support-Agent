"""Local text helpers: digits, credentials, redaction, language and yes/no detection."""

import re
import unicodedata
from dataclasses import dataclass, field

# Digit groups joined by spaces, dashes, dots, slashes, brackets or invisible characters.
# Commas are left out when parsing: they separate thousands in amounts and items in lists.
_SEP = r"[\s().\-‐-―/_\u200b-\u200d\u2060\ufeff]"
_RUN = re.compile(rf"[+(]*\d+(?:{_SEP}+\d+)*")
_MIN_SENSITIVE_DIGITS = 6
_MAX_GROUPS = 20  # bounds the search in _readings
_LOOKBACK = 40  # characters checked for a currency before a number; keeps parsing linear

# Currency markers can sit across comma-separated thousands groups from a digit run.
_AMOUNT_BEFORE = re.compile(r"(?:\b(?:bdt|tk|taka)\.?|৳|টাকা)\s*(?:\d{1,3},)*$", re.I)
_AMOUNT_AFTER = re.compile(r"(?:,\d{2,3}){0,5}(?:\.\d+)?\s*(?:(?:bdt|tk|taka)\b|৳|টাকা)", re.I)
# A lone number right before the marker, as in "5000 taka 1234567890".
_NUMBER_BEFORE_MARKER = re.compile(
    rf"(?<![\d,.])(?<!\d{_SEP})(\d[\d,.]*)\s*(?:(?:bdt|tk|taka)\b\.?|৳|টাকা)\s*$", re.I
)
_LEADING_AMOUNT = re.compile(r"\d+(?:\.\d+)?(?:\s+(?=\d)|$)")
_TRAILING_AMOUNT = re.compile(r"(?:^|(?<=\d)\s+)\d+(?:\.\d+)?$")

# Redaction also joins comma groups, except thousands-grouped amounts with a currency.
_GROUPED = rf"\d{{1,3}}(?:,\d{{2,3}})+(?:\.\d{{1,2}})?(?!{_SEP}*,?\d)"
_NUMBER_OR_OTP_BEFORE = re.compile(r"(?:\d|\b(?:otp|ওটিপি)\s*[:=]?)\s*$", re.I)
_REDACT_RUN = re.compile(
    rf"(?P<amount>(?:\b(?:bdt|tk|taka)\.?|৳|টাকা)\s*{_GROUPED}"
    # A currency marker between two numbers can label the second number.
    rf"|{_GROUPED}\s*(?:(?:bdt|tk|taka)\b|৳|টাকা)(?!\.?\s*\d))"
    rf"|[+(]*\d+(?:(?:{_SEP}+|,|(?<=\b\d),\s+(?=\d\b))\d+)*",
    re.I,
)

_DAY, _MONTH, _YEAR = r"(?:0?[1-9]|[12]\d|3[01])", r"(?:0?[1-9]|1[0-2])", r"(?:19|20)\d\d"
_DATE = re.compile(
    rf"(?<!\d)(?<!\d[-/.])(?:{_DAY}([-/.]){_MONTH}\1{_YEAR}|{_YEAR}([-/.]){_MONTH}\2{_DAY}"
    rf"|{_DAY}/{_MONTH}/\d\d)(?![-/.]?\d)"
)


@dataclass(frozen=True)
class Credentials:
    account: str | None = None
    otp: str | None = None
    ambiguous: bool = False  # ask the customer to clarify; do not count an attempt
    # Ambiguous only because of several 6-digit numbers, with no account number in the message.
    only_otps: bool = field(default=False, compare=False)


def normalize_digits(text: str) -> str:
    """Turn digits of any script into ASCII, keeping the text length unchanged."""
    return re.sub(r"\d", lambda m: str(int(m[0])), text)


def _kind(digits: str) -> str | None:
    if len(digits) == 10:
        return "ACCOUNT"
    if len(digits) == 6:
        return "OTP"
    if (len(digits) == 11 and digits[0] == "0") or (len(digits) == 13 and digits.startswith("880")):
        return "PHONE"
    return None


def _readings(groups: list[str]) -> list[list[tuple[str, str]]]:
    """Every way to join whole neighbouring groups into accounts, OTPs and phone numbers."""
    if not groups:
        return [[]]
    found = []
    for end in range(1, len(groups) + 1):
        digits = "".join(groups[:end])
        if len(digits) > 13:
            break
        if kind := _kind(digits):
            found += [[(kind, digits), *rest] for rest in _readings(groups[end:])]
    return found


def _labels_next(text: str, start: int, amount: str) -> bool:
    """Whether the currency marker before start describes the amount that follows it."""
    if not (previous := _NUMBER_BEFORE_MARKER.search(text, max(0, start - _LOOKBACK), start)):
        return True
    # After another number, a marker describes that one, unless that one could be an OTP.
    return len(re.sub(r"\D", "", amount)) != 10 and bool(re.fullmatch(r"\d{6}", previous[1]))


def _sensitive_runs(text: str, pattern: re.Pattern = _RUN, *, ignore_amounts: bool = False):
    """Yield (match, reading) per long digit run; reading is None unless exactly one fits."""
    for match in pattern.finditer(text):
        before = max(0, match.start() - _LOOKBACK)
        # An earlier number may own the currency marker. An OTP label takes precedence.
        if match.lastgroup == "amount" and not _NUMBER_OR_OTP_BEFORE.search(text[before : match.start()]):
            continue
        run = match[0]
        # Currency labels identify an amount at the edge of a run. Split it only at whitespace.
        if ignore_amounts and _AMOUNT_BEFORE.search(text, before, match.start()):
            amount = _LEADING_AMOUNT.match(run)
            if not amount or _labels_next(text, match.start(), amount[0]):
                run = run[amount.end() :] if amount else ""
        if ignore_amounts and _AMOUNT_AFTER.match(text, match.end()):
            amount = _TRAILING_AMOUNT.search(run)
            run = run[: amount.start()] if amount else ""
        groups = re.findall(r"\d+", run)
        if sum(map(len, groups)) < _MIN_SENSITIVE_DIGITS:
            continue
        readings = _readings(groups) if len(groups) <= _MAX_GROUPS else []
        yield match, readings[0] if len(readings) == 1 else None


def parse_credentials(text: str) -> Credentials:
    """Find the account number and OTP in a raw customer message."""
    text = _DATE.sub(lambda m: "x" * len(m[0]), normalize_digits(text))
    found = {"ACCOUNT": set(), "OTP": set(), "PHONE": set()}
    for _, reading in _sensitive_runs(text, ignore_amounts=True):
        if reading is None:
            return Credentials(ambiguous=True)
        for kind, digits in reading:
            found[kind].add(digits)
    if len(found["ACCOUNT"]) > 1 or len(found["OTP"]) > 1:
        return Credentials(ambiguous=True, only_otps=not found["ACCOUNT"])
    return Credentials(next(iter(found["ACCOUNT"]), None), next(iter(found["OTP"]), None))


_OTP_LABEL = re.compile(
    r"(?:\botp|ওটিপি)(?:\s|[:=\-]|\b(?:is|number|code|holo|hocche)\b|হলো|হচ্ছে|নম্বর)*\d"
    r"|\d\s+(?:(?:is|my|the|amar|আমার)\s+){0,3}(?:otp\b|ওটিপি)",
    re.I,
)


def offers_otp(text: str) -> bool:
    """Whether a 6-digit number in text is clearly an OTP: labelled as one, or sent without any words."""
    return bool(_OTP_LABEL.search(text)) or not _words(text)


def redact(text: str) -> str:
    """Replace every digit run long enough to be a credential, including 6-digit amounts."""
    parts, last = [], 0
    for match, reading in _sensitive_runs(normalize_digits(text), _REDACT_RUN):
        label = " ".join(f"[{kind}]" for kind, _ in reading) if reading else "[NUMBER]"
        parts += [text[last : match.start()], label]
        last = match.end()
    return "".join(parts) + text[last:]


# ponytail: word lists, not a classifier. Extend them when evaluation shows misses.
_BANGLISH = frozenset(
    """amar amake ami amra amader apni apnar apnara apnader tumi tomar eta ota ei oi ekta
    ki keno kibhabe kivabe kemne kobe kothay koto kon ke kake
    korbo korte kori koro korun koren kore kortese kortesi korteche kaj na korci korchi korsi korechi korlam korben hobe hoy hoyeche hoise hocche
    geche gese gelo hariye harai chai lagbe lage parbo pari parchi parsi paren dorkar jante bolun bolen
    din diye dite dibo diben nite nai nei ache ase asen achen chilo theke jonno sathe shathe kintu ebong
    er ta ji haan haa hae hya taka khulte khulbo bondho somossa shomossha dhonnobad bhai apu koyta kokhon porjonto khola""".split()
)
_ENGLISH = frozenset(
    """a an the i me my mine we our you your he she it its this that these those there
    is am are was were be been do does did have has had can could will would shall should may must
    what when where which who whom whose why how
    to of in on at for from with without by about into if and or but not don't can't i'm
    want need tell show give please stolen""".split()
)
_BANGLA_LETTER = re.compile(r"[\u0980-\u09e3]")


def _words(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).lower().replace("’", "'")
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[\u0980-\u09e3]+", text)


def detect_language(text: str, previous: str = "english") -> str:
    """Return the language of text, or previous when nothing in it signals one."""
    if _BANGLA_LETTER.search(text):
        return "bangla"
    words = _words(text)
    banglish = sum(w in _BANGLISH for w in words)
    english = sum(w in _ENGLISH for w in words)
    if not banglish and not english:
        return previous
    return "banglish" if banglish >= english else "english"


_THANKS = frozenset(_words("thanks thank thankyou thx dhonnobad dhonnobaad ধন্যবাদ থ্যাংকস"))
_GOODBYE = frozenset(_words("bye goodbye hafez বিদায় হাফেজ বাই"))


def closing_kind(text: str) -> str | None:
    """Whether a message already routed as a greeting says "thanks" or "goodbye". Thanks wins when it says both."""
    words = _words(text)
    if not _THANKS.isdisjoint(words):
        return "thanks"
    return None if _GOODBYE.isdisjoint(words) else "goodbye"


_YES = frozenset(_words("yes yeah yep yup sure ji haan haa han hae hya hyan হ্যাঁ হ্যা হাঁ জি জ্বি জী জ্বী"))
_NO = frozenset(
    _words("no nope not don't dont never cancel stop na nah naa না নাহ নয় নাই বাতিল")
)
# Words that may accompany a yes without changing it. Anything else makes the reply unclear.
_YES_FILLER = frozenset(
    _words(
        """ok okay please thanks go ahead confirm do block it the my card is account number otp and i now
        korun koren kore din den amar ta eta
        ব্লক করুন করেন করে দিন দেন কার্ড কার্ডটি আমার এটা ঠিক আছে অ্যাকাউন্ট নম্বর ওটিপি"""
    )
)


_AGREE = frozenset({"confirm", "confirmed", "agree", "i confirm", "i agree", "go ahead", "ok go ahead", "okay go ahead"})
# These agree only to a question about blocking the card.
_AGREE_BLOCK = frozenset(
    " ".join(_words(phrase))
    for phrase in """block it|block it now|ok block it|okay block it|please block it|block the card|block my card
    |block korun|block koren|block kore din|card block korun|ব্লক করুন|ব্লক করেন|ব্লক করে দিন|কার্ড ব্লক করুন
    |কার্ডটি ব্লক করুন|এখনই ব্লক করুন""".split("|")
)


def yes_no(text: str, *, about_block: bool = False) -> str:
    """Classify a reply to a yes/no question as yes, no, mixed or unclear. Only plain agreement counts as yes."""
    tokens = _words(text)
    if " ".join(tokens) in (_AGREE | _AGREE_BLOCK if about_block else _AGREE) and "?" not in text:
        return "yes"
    words = set(tokens)
    if words & _YES and words & _NO:
        return "mixed"
    if words & _YES:
        plain = words <= _YES | _YES_FILLER and "?" not in text
        return "yes" if plain else "unclear"
    return "no" if words & _NO else "unclear"
