# Production design for 50 banks

The prototype's main rule stays: the model chooses a route, and code controls data, actions and wording.

## 1. Tenant isolation

Each request gets its `tenant_id` from the authenticated channel (web chat key or WhatsApp number), never from the message or the model.

| Layer | Isolation |
|---|---|
| Customer data | One database per bank, with its own encryption key and credentials |
| Sessions, lockouts | Redis with a tenant prefix, per-tenant access rules and expiry |
| Knowledge base | Versioned FAQ set per bank, and a separate search index if one is needed |
| Configuration | Versioned file per bank: actions, models, limits, handoff queue, reply text, retention |
| Bank API | One connector per bank, with its own credentials and network route |

Automated tests try to read one tenant's data as another, and any success blocks the release. FAQ and configuration changes need the bank's approval and can be rolled back on their own.

## 2. On-premises and Bangladesh hosting

The same containers run in three setups:

- **Shared cloud, hosted model API:** for banks that allow redacted text to leave the country.
- **Bangladesh data centre, self-hosted model:** for banks that must keep data in the country.
- **Bank's own site and GPUs:** for full control. The bank installs signed updates, with no remote access.

The prototype sends redacted text to Groq, outside Bangladesh. Redaction misses names, addresses, and numbers that are spelled out or split up, so it does not meet a data residency rule by itself. In local setups the fallback model, logs and backups also stay local. GPT-OSS 120B has open weights, so it is the first candidate for self-hosting, after passing the full evaluation on the actual hardware.

## 3. Voice in under 1.5 seconds

The p95 is measured at the caller's end under expected load, from the end of speech to the first audio of the real reply. Filler does not count.

| Stage | Budget (p95) |
|---|---|
| Detect end of speech, finish speech-to-text | 450 ms |
| Model routing | 500 ms |
| Rules and bank API | 150 ms |
| First text-to-speech audio | 150 ms |
| Network and telephony | 150 ms |
| **Sum of stage budgets** | **1,400 ms** |

**The prototype does not show that it can meet the routing budget.** Whole chat turns, which are mostly model time, took 601 ms (p50) and 1,150 ms (p95) on Qwen, and 506 ms and 897 ms on GPT-OSS. Voice therefore requires a smaller, fine-tuned routing model that meets the budget and passes the evaluation before launch.

To save time, start routing on the partial transcript (bank calls wait for the final text) and cache the audio of fixed replies. Cut the 15-second chat timeout to about 600 ms, then play "one moment" and use the fallback model. That turn counts as a miss.

Customers enter the account number and OTP on the keypad. Keypad tones can be decoded from call audio, so tones must be suppressed or recording paused during entry, and the digits kept out of telephony logs. This is tested with each bank's phone provider. Card blocks need a clear spoken "yes" or a key press.

## 4. Cost control

A conversation cost $0.00279 on Qwen and $0.00102 on GPT-OSS in the evaluation. For 50 banks with 100,000 conversations a month each (an assumption to confirm), that is about $13,950 or $5,080 a month. Real conversations will probably be longer than the evaluation's 1.4 messages, and cost more. Each bank gets a monthly budget and rate limits, with alerts at 50%, 80% and 100%. At the limit, use the cheaper model or hand over to a human.

## 5. Monitoring

The prototype's logs have no tenant, language, handoff reason or FAQ gap. Production adds these as allowlisted fields, plus a trace ID, so dashboards can be split by bank and language. Masked conversations go to a separate store per bank, with audited access and a set retention period.

- **Page on-call for any single case:** unverified account access (also disables account actions), or raw private data in logs or conversations.
- **Alert on a clear change from normal:** latency, provider errors, fallbacks, handoffs, FAQ gaps, invalid routes, failed OTPs.

## 6. Quality evaluation

- **Before release:** every change runs a shared safety set and each affected bank's own set. A safety failure or a clear drop in any one language blocks the release.
- **Rollout:** copied traffic with no replies or bank calls, then 5% of one bank's traffic, then wider.
- **In production:** bank staff review a weekly sample of masked conversations, with fluent speakers for Bangla and Banglish. Confirmed failures become test cases; a separate set is never used for tuning.
