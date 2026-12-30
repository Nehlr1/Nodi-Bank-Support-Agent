"""REST wrapper. Run: uv run --env-file .env uvicorn --factory nodi_agent.api:create_app"""

from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, StringConstraints, field_validator

from nodi_agent.agent import build_agent


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: Annotated[str, StringConstraints(min_length=1, max_length=2000)]

    @field_validator("message")
    @classmethod
    def strip_message(cls, message: str) -> str:
        message = message.strip()
        if not message:
            raise ValueError("Message must not be blank")
        return message


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    citations: list[str]
    handoff: dict | None


def create_app(agent=None) -> FastAPI:
    agent = agent or build_agent()
    # ponytail: in memory, never expires, one worker process; use a shared store with expiry in production
    sessions = {}
    app = FastAPI(title="Nodi Bank support agent")

    @app.exception_handler(RequestValidationError)
    def invalid_request(request, error) -> JSONResponse:
        # The default handler echoes the input, which may hold credentials or text that cannot be encoded.
        return JSONResponse({"detail": [{key: e[key] for key in ("type", "loc", "msg")} for e in error.errors()]}, 422)

    @app.post("/chat")
    def chat(request: ChatRequest) -> ChatResponse:  # Not async: handle() blocks, so it needs a worker thread.
        if request.session_id is None:
            session = agent.new_session()
            sessions[session.id] = session
        elif not (session := sessions.get(request.session_id)):
            raise HTTPException(404, "Unknown session_id")
        reply = agent.handle(session, request.message)
        return ChatResponse(
            session_id=session.id, reply=reply.text, citations=reply.citations, handoff=reply.handoff
        )

    return app
