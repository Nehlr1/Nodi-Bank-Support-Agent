import json
import re
import time
from pathlib import Path

import pytest

from nodi_agent.text import (
    Credentials,
    detect_language,
    normalize_digits,
    parse_credentials,
    redact,
    yes_no,
)

FAQ = json.loads((Path(__file__).parent.parent / "nodi_agent/faq.json").read_text(encoding="utf-8"))


def numbers(text):
    return sorted(re.findall(r"\d+(?:[.:/-]\d+)*", normalize_digits(text).replace(",", "")))


def test_faq_is_complete():
    assert [f["id"] for f in FAQ] == [f"F{i:02}" for i in range(1, 16)]
    for f in FAQ:
        assert set(f["localized_answers"]) == {"english", "bangla", "banglish"}
        assert f["answer"] in f["localized_answers"].values()


@pytest.mark.parametrize("faq", FAQ, ids=lambda f: f["id"])
def test_translations_keep_every_number(faq):
    for answer in faq["localized_answers"].values():
        assert numbers(answer) == numbers(faq["answer"])


@pytest.mark.parametrize("lang", ["english", "bangla", "banglish"])
def test_f05_limits_stay_with_their_network(lang):
    text = normalize_digits(FAQ[4]["localized_answers"][lang]).replace(",", "")
    # English puts the amount before the network, the other two put it after.
    order = r"300000.*NPSB.*500000.*BEFTN" if lang == "english" else r"NPSB.*300000.*BEFTN.*500000"
    assert re.search(order, text)


def test_language():
    assert detect_language("amar card hariye geche, ki korbo?") == "banglish"
    assert detect_language("আমার card হারিয়ে গেছে") == "bangla"
    assert detect_language("BDT 5,000 was deducted twice") == "english"
    for text in ("482916", "OTP 482916", "account 1234567890 OTP 482916", "ok", "yes"):
        assert detect_language(text, previous="bangla") == "bangla"
        assert detect_language(text, previous="banglish") == "banglish"
    assert detect_language("What is my balance?", previous="bangla") == "english"
    assert detect_language("Card stolen", previous="banglish") == "english"
    assert detect_language("branch koyta porjonto khola") == "banglish"


def test_bangla_digits_alone_are_not_a_language_signal():
    assert detect_language("৪৮২৯১৬") == "english"
    assert detect_language("৪৮২৯১৬", previous="banglish") == "banglish"


def test_yes_no():
    assert [yes_no(t) for t in ("Yes, block it", "হ্যাঁ", "ji, korun")] == ["yes"] * 3
    assert [yes_no(t) for t in ("no", "na", "ব্লক করবেন না")] == ["no"] * 3
    assert yes_no("yes but not now") != "yes"
    assert yes_no("what is my balance?") == "unclear"
    assert yes_no("I confirm") == "yes"
    assert yes_no("Please confirm my card") == "unclear"
    assert yes_no("Please agree") == "unclear"


@pytest.mark.parametrize("text", ["ok", "", "yes, what is my balance?", "yes?", "yes, but later", "yes, no", "yes don’t"])
def test_only_plain_agreement_is_yes(text):
    assert yes_no(text) != "yes"


@pytest.mark.parametrize(
    "text, account, otp",
    [
        ("account 1234567890 OTP 482916", "1234567890", "482916"),
        ("1234567890 482916", "1234567890", "482916"),
        ("482916 1234567890", "1234567890", "482916"),
        ("OTP 482916", None, "482916"),
        ("OTP 482    916", None, "482916"),
        ("account 1234    567    890", "1234567890", None),
        ("অ্যাকাউন্ট ১২৩৪৫৬৭৮৯০ ওটিপি ৪৮২৯১৬", "1234567890", "482916"),
        ("1234 567 890, 482-916", "1234567890", "482916"),
        ("1234-567-890 482 916", "1234567890", "482916"),
        ("1234567890, again 1234567890", "1234567890", None),
        ("call me on 01711-123456", None, None),
        ("+880 (1711) 123456 and OTP 482916", None, "482916"),
        ("can I send 300000 taka or BDT 500000?", None, None),
        ("BDT 5,000 deducted twice", None, None),
        ("OTP 482916 300000 taka", None, "482916"),
        ("OTP 482916 300,000 taka", None, "482916"),
        ("BDT 300000 482916", None, "482916"),
        ("BDT 3,00,000.00 482916", None, "482916"),
        ("OTP 482916 - 300000 taka", None, None),
    ],
)
def test_parse_credentials(text, account, otp):
    assert parse_credentials(text) == Credentials(account, otp)


@pytest.mark.parametrize(
    "text",
    [
        "482916 or 482917",
        "1234567890 or 2233445566",
        "account 12345678901234",  # never cut 10 digits out of a longer group
        "OTP 4829167",
        "1 2 3 4 5 6 7 8 9 0 4 8 2 9 1 6",  # reads as account+OTP or OTP+account
        "1 " * 5000,
    ],
)
def test_ambiguous_credentials_yield_nothing_to_verify(text):
    assert parse_credentials(text) == Credentials(None, None, ambiguous=True)


def test_redact():
    assert redact("account ১২৩৪৫৬৭৮৯০ OTP 482-916") == "account [ACCOUNT] OTP [OTP]"
    assert redact("1234567890 482916") == "[ACCOUNT] [OTP]"
    assert redact("call +880 (1711) 123456 now") == "call [PHONE] now"
    assert redact("OTP 4829167") == "OTP [NUMBER]"
    assert redact("OTP ৪৮২    ৯১৬") == "OTP [OTP]"
    assert redact("account 1234    567    890") == "account [ACCOUNT]"
    assert redact("300000 taka") == "[OTP] taka"  # over-redacts on purpose
    assert redact("BDT 5,000 deducted twice, ৩ দিন") == "BDT 5,000 deducted twice, ৩ দিন"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("account 123,456,7890 please", "account [ACCOUNT] please"),
        ("OTP 482,916", "OTP [OTP]"),
        ("OTP 4, 8, 2, 9, 1, 6", "OTP [OTP]"),
        ("1234567890,482916", "[ACCOUNT] [OTP]"),
        ("1234567890, 482916", "[ACCOUNT], [OTP]"),
        ("৪৮২,৯১৬", "[OTP]"),
        ("BDT 123,456,7890", "BDT [ACCOUNT]"),
        ("5000 taka 123,456 7890", "5000 taka [ACCOUNT]"),
        ("5000 taka 482,916", "5000 [OTP]"),
        ("5000 taka    482,916", "5000 [OTP]"),
        ("OTP 482,916 BDT 5,000 deducted twice", "OTP [OTP] BDT 5,000 deducted twice"),
        ("ওটিপি ৪৮২,৯১৬ টাকা ৫,০০০ কেটেছে", "ওটিপি [OTP] টাকা ৫,০০০ কেটেছে"),
        ("482,916 Tk. 5,000 deducted twice", "[OTP] Tk. 5,000 deducted twice"),
        ("OTP: 482,916 taka", "OTP: [OTP]"),
        # Amounts with a currency stay readable.
        ("BDT 300,000 via NPSB", "BDT 300,000 via NPSB"),
        ("3,00,000.00 taka", "3,00,000.00 taka"),
        ("৩,০০,০০০ টাকা", "৩,০০,০০০ টাকা"),
    ],
)
def test_redact_comma_groups(text, expected):
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text, account, otp",
    [
        ("5000 taka 1234567890 482916", "1234567890", "482916"),
        ("5,000 tk 1234567890", "1234567890", None),
        ("300000 taka 1234567890 482916", "1234567890", "482916"),
        ("৫০০০ টাকা ৪৮২৯১৬", None, "482916"),
        # The label could belong to either number, so neither may be tried as an OTP.
        ("482916 BDT 300000", None, None),
        ("482 916 BDT 300000", None, None),
        ("BDT 1234567890", None, None),
    ],
)
def test_currency_after_an_amount_does_not_hide_credentials(text, account, otp):
    assert parse_credentials(text) == Credentials(account, otp)


@pytest.mark.parametrize(
    "text, account, otp",
    [
        ("account 1234567890, 29/12/2026", "1234567890", None),
        ("29-12-2026 1234567890 482916", "1234567890", "482916"),
        ("2026-12-29 e taka kete niyeche", None, None),
        ("২৯/১২/২০২৬ OTP ৪৮২৯১৬", None, "482916"),
        ("29/12/26", None, None),  # not an OTP attempt
        ("12-12-2026-34", "1212202634", None),  # longer group, not a date
    ],
)
def test_dates_are_not_credentials(text, account, otp):
    assert parse_credentials(text) == Credentials(account, otp)


@pytest.mark.parametrize("text", ["card block koro", "card kaj kortese na", "app kaj korteche na"])
def test_common_banglish_verbs(text):
    assert detect_language(text) == "banglish"


@pytest.mark.parametrize("text", ["haa", "haa block kore den", "জ্বী", "confirm", "Go ahead", "yes, confirm"])
def test_more_plain_agreement(text):
    assert yes_no(text) == "yes"


@pytest.mark.parametrize("text", ["confirm?", "go ahead?", "don't go ahead", "confirm my balance", "go ahead tomorrow"])
def test_agreement_phrases_must_stand_alone(text):
    assert yes_no(text) != "yes"


def test_long_messages_parse_in_linear_time():
    start = time.perf_counter()
    for text in ("111," * 10000, "5000 taka " * 5000, "BDT 1" + ",11" * 10000):
        parse_credentials(text)
        redact(text)
    assert time.perf_counter() - start < 2
