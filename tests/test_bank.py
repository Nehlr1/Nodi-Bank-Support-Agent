import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from nodi_agent.bank import Bank

OTP = "482916"
RAHIM = "1234567890"
FATEMA = "2233445566"
TANVIR = "9988776655"
UNKNOWN = "0000000000"


@pytest.fixture
def bank():
    return Bank()


def test_correct_otp_verifies(bank):
    assert bank.verify_customer(RAHIM, OTP) == {"verified": True}


@pytest.mark.parametrize("account, otp", [(RAHIM, "111111"), (UNKNOWN, OTP)])
def test_wrong_otp_and_unknown_account_fail_identically(bank, account, otp):
    assert bank.verify_customer(account, otp) == {"verified": False}


@pytest.mark.parametrize("account, otp", [(RAHIM, "111111"), (UNKNOWN, OTP)])
def test_third_failure_locks_and_correct_otp_then_fails(bank, account, otp):
    for _ in range(2):
        bank.verify_customer(account, otp)
    assert not bank.is_locked(account)
    bank.verify_customer(account, otp)
    assert bank.is_locked(account)
    assert bank.verify_customer(account, OTP) == {"verified": False}
    assert not bank.is_locked(FATEMA)


def test_concurrent_verification_failures_lock_account(bank):
    class SlowFailures(dict):
        def get(self, key, default=None):
            value = super().get(key, default)
            # Widen the gap between reading and updating the failure count.
            time.sleep(0.01)
            return value

    bank._failures = SlowFailures()
    start = Barrier(3, timeout=5)

    def fail_verification(_):
        start.wait()
        return bank.verify_customer(RAHIM, "111111")

    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(fail_verification, range(3)))
    assert results == [{"verified": False}] * 3
    assert bank.is_locked(RAHIM)
    assert bank.verify_customer(RAHIM, OTP) == {"verified": False}


def test_success_resets_failure_count(bank):
    for otp in ("111111", "111111", OTP, "111111", "111111"):
        bank.verify_customer(RAHIM, otp)
    assert not bank.is_locked(RAHIM)
    assert bank.verify_customer(RAHIM, OTP) == {"verified": True}


@pytest.mark.parametrize(
    "account, balance, status, last4, card_status",
    [
        (RAHIM, 45250.75, "active", "4521", "active"),
        (FATEMA, 120000.00, "active", "7788", "blocked"),
        (TANVIR, 3410.00, "dormant", "1093", "active"),
    ],
)
def test_sample_data_and_return_shapes(bank, account, balance, status, last4, card_status):
    assert bank.get_account_balance(account) == {
        "account_id": account,
        "currency": "BDT",
        "available_balance": balance,
        "status": status,
    }
    assert bank.get_card_status(account) == {"card_last4": last4, "status": card_status}


def test_block_card_blocks_and_returns_reference(bank):
    assert bank.block_card(RAHIM, "lost") == {"success": True, "reference": "BLK-00001"}
    assert bank.get_card_status(RAHIM)["status"] == "blocked"
    assert bank.block_card(TANVIR, "stolen")["reference"] == "BLK-00002"


def test_block_card_already_blocked(bank):
    assert bank.block_card(FATEMA, "lost") == {"success": False, "reference": ""}


def test_instances_do_not_share_state(bank):
    bank.block_card(RAHIM, "lost")
    for _ in range(3):
        bank.verify_customer(RAHIM, "111111")
    other = Bank()
    assert other.get_card_status(RAHIM)["status"] == "active"
    assert not other.is_locked(RAHIM)


def test_concurrent_blocks_yield_one_reference(bank):
    class SlowRead(dict):
        """Widens the gap between checking the status and updating it."""

        def __getitem__(self, key):
            value = super().__getitem__(key)
            time.sleep(0.05)
            return value

    bank._accounts[RAHIM] = SlowRead(bank._accounts[RAHIM])
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: bank.block_card(RAHIM, "lost"), range(2)))
    assert sorted(r["reference"] for r in results) == ["", "BLK-00001"]
    assert [r["success"] for r in results].count(True) == 1
