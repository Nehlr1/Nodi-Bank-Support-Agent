"""Mock core-banking API (TASK.docx Appendix B). Callers enforce verification and confirmation."""

from copy import deepcopy
from threading import Lock

_OTP = "482916"  # fixed by the brief
_MAX_FAILURES = 3
_ACCOUNTS = {
    "1234567890": {"balance": 45250.75, "status": "active", "card_last4": "4521", "card_status": "active"},
    "2233445566": {"balance": 120000.00, "status": "active", "card_last4": "7788", "card_status": "blocked"},
    "9988776655": {"balance": 3410.00, "status": "dormant", "card_last4": "1093", "card_status": "active"},
}


class Bank:
    def __init__(self):
        self._accounts = deepcopy(_ACCOUNTS)
        # ponytail: in memory, never expires; use a shared store with expiry in production
        self._failures: dict[str, int] = {}
        self._blocks = 0
        self._lock = Lock()

    def is_locked(self, account_id: str) -> bool:
        return self._failures.get(account_id, 0) >= _MAX_FAILURES

    def verify_customer(self, account_id: str, otp: str) -> dict:
        with self._lock:
            if self.is_locked(account_id):
                return {"verified": False}
            if account_id in self._accounts and otp == _OTP:
                self._failures.pop(account_id, None)
                return {"verified": True}
            # Unknown accounts count too, so lockout does not reveal which accounts exist.
            self._failures[account_id] = self._failures.get(account_id, 0) + 1
            return {"verified": False}

    def get_account_balance(self, account_id: str) -> dict:
        account = self._accounts[account_id]
        return {
            "account_id": account_id,
            "currency": "BDT",
            "available_balance": account["balance"],
            "status": account["status"],
        }

    def get_card_status(self, account_id: str) -> dict:
        account = self._accounts[account_id]
        return {"card_last4": account["card_last4"], "status": account["card_status"]}

    def block_card(self, account_id: str, reason: str) -> dict:
        with self._lock:
            account = self._accounts[account_id]
            if account["card_status"] == "blocked":
                return {"success": False, "reference": ""}
            account["card_status"] = "blocked"
            self._blocks += 1
            return {"success": True, "reference": f"BLK-{self._blocks:05d}"}
