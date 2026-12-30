# Nodi Bank support agent

A customer support agent for a fictional bank. It answers in English, Bangla or Banglish, using only the bank's 15 FAQs. It shows account data and blocks cards only after verification, and hands over to a human when it should.

## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and a [Groq API key](https://console.groq.com/keys). The free plan is enough.

```bash
git clone https://github.com/Nehlr1/Nodi-Bank-Support-Agent.git
cd Nodi-Bank-Support-Agent
uv sync
cp .env.example .env          # then put your key after GROQ_API_KEY= in .env
uv run --env-file .env python -m nodi_agent.cli
```

Sample account: `1234567890`, OTP `482916`. Some messages to try:

- `What is the daily NPSB transfer limit?`
- `amar card hariye geche, ki korbo?`
- `আমার ব্যালেন্স কত?`

### Run it in your browser

After setup, start the local API server from the project folder.

```bash
uv run --env-file .env uvicorn --factory nodi_agent.api:create_app
```

Open the [interactive API docs](http://127.0.0.1:8000/docs), expand **POST /chat**, and click **Try it out**. Replace the example request body with the JSON below, then click **Execute**.

```json
{
  "message": "What is my balance?"
}
```

The API returns `session_id`, `reply`, `citations` and `handoff`. Copy the returned `session_id` into your next request to continue the conversation. Omit `session_id` to start a new conversation. Restarting the server clears existing sessions.

You can also send a message from a second terminal.

```bash
curl localhost:8000/chat -H 'Content-Type: application/json' -d '{"message": "What is my balance?"}'
```

### Other commands

```bash
uv run pytest -q                                                            # offline tests, no key needed
uv run python -m evals.run --report                                         # evaluation table from stored results, no key needed
uv run --env-file .env python -m evals.run                                  # evaluation: runs any case without a stored result
uv run --env-file .env python -m nodi_agent.cli --simulate-primary-failure  # force the fallback model
```

The repository includes stored results for all 45 cases, so the evaluation command makes no model calls at first. To run it live, move `evals/results/*.jsonl` to another folder first.

Logs go to `logs/agent.jsonl`. After a forced primary failure, look for the `fallback` event there.

## Architecture

```text
message ─► redact private values ─► model picks a route ─► validate route ─► code: gates, bank calls, reply
                 │                  (primary, then                               │
                 │                   secondary)                                  ├─► reply + FAQ citations
                 └─► credentials stay in code, for verification only             └─► structured handoff
```

1. Code extracts any account number and OTP, and replaces private values with labels such as `[ACCOUNT]`.
2. The model sees the redacted message, up to eight earlier turns and all 15 FAQs. It returns one `route_turn` tool call containing the intent, FAQ IDs, requested account action and any reason to escalate. An invalid route gets one retry, then a handoff.
3. Code applies the rules in a fixed order. Fraud, complaints and requests for a human come before any bank call.
4. Code calls the bank functions and builds the reply from FAQ answers and fixed text in the customer's language.

| File | Role |
|---|---|
| `nodi_agent/agent.py` | Routing prompt, conversation rules, replies and handoffs |
| `nodi_agent/bank.py` | Mock core-banking API and account lockout |
| `nodi_agent/llm.py` | Groq calls, timeout, fallback and cost |
| `nodi_agent/text.py` | Redaction, credential parsing, language and yes/no detection |
| `nodi_agent/log.py` | JSON logs with allowlisted fields and masking |
| `nodi_agent/faq.json` | FAQ answers in all three languages |
| `nodi_agent/cli.py`, `nodi_agent/api.py` | Command line and REST API |
| `evals/` | 45 cases, runner, stored results and review sheet |

## Key decisions and trade-offs

**The model calls one routing tool, and code calls the four bank functions.** Code never passes bank results to the model, and it redacts account numbers and OTPs in the formats it recognizes. The model cannot skip verification or card-block confirmation. In earlier evaluation runs, prompt injections sometimes changed the route. The worst result was a request for credentials, because the checks are in code. The cost is less flexibility: each new account action needs code.

**Replies are pre-written.** The model chooses FAQ IDs but does not write the answer, so it cannot invent a rate or fee. It can still choose the wrong FAQ, so we measure that separately. Replies can also feel indirect. "I earn 25,000, can I get a loan?" gets the full loan rule, not a "no".

**All 15 FAQs are in the prompt.** At this size, search would add another way to fail. A larger knowledge base would need retrieval.

**Qwen 3.8 27B is the primary model and GPT-OSS 120B is the fallback.** Both passed all 45 cases in the final run. Over eight runs, Qwen passed 360 of 360 and GPT-OSS 354 of 360. Qwen costs about 2.7 times as much per conversation and has a higher p95 latency. [EVAL.md](EVAL.md) has the full comparison.

**Both models run on Groq.** This needs only one key and one client. It covers a model failure or timeout, but not a Groq outage. If both models fail, the customer is handed to a human.

**Three wrong OTPs lock the account, not just the session.** Starting a new chat does not give more attempts. Unknown accounts lock in the same way, so the lockout does not reveal which accounts exist. The downside is that anyone who knows an account number can lock it.

## Known limitations

- **Routing can be wrong.** The 45 cases are a small set that we wrote and also used to fix the agent. Expect lower scores on real traffic.
- **Bangla and Banglish wording has had no independent human review.** Language and yes/no detection use word lists and rules, so unusual spellings can be missed.
- **State is in memory.** Sessions, lockouts and card blocks are lost on restart. Sessions and lockouts never expire, and the API must run as one process.
- **The API has no authentication or rate limit.** Anyone with a `session_id` can continue that session, including a verified one.
- **A handoff only returns an object.** There is no human queue behind it, and the session then only replies that a human will take over.
- **Partial answers are vague.** If the FAQs cover only part of a question, the agent does not name the missing part.
- **Redaction is based on patterns.** It covers account numbers, phone numbers and OTPs written as digits. It misses names, addresses, balances that the customer types, and numbers that are spelled out (`four eight two...`) or split up (`12345 then 67890`). These can reach the model provider.

With more time, I would first test on real, anonymized messages with a Bangla-speaking reviewer. Next would be a shared session store with expiry, API authentication and rate limits, and a fallback on a second provider. [DESIGN.md](DESIGN.md) covers production for 50 banks.

## Use of AI coding assistants

I used Claude Code throughout this project. It drafted the implementation plan, and wrote most of the code, tests, evaluation cases and documents. I decided the design, decided when each task started, and asked for code reviews and fixes.

Claude Code also ran the live evaluation and did the blind review of its results. That review is therefore not independent, as [EVAL.md](EVAL.md) explains.
