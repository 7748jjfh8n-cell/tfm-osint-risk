"""Web wrapper around the post-run cybersecurity adviser.

Reuses the bottom-half helpers in ``adviser.py`` (context loading, system
prompt construction, LLM client) without modifying them.  Adds:

  * In-memory persistence of system prompt + message history, per Job.
  * The initial AI assessment is generated lazily on the first call; after
    that the user can ask an unlimited number of follow-up questions.
"""

from __future__ import annotations

import threading

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import adviser
import config


class AdviserSession:
    """Adviser chat state for a single completed Job.

    The session is created lazily by the FastAPI handler the first time the
    user opens the chat for a finished job.  The constructor performs the
    LLM call that produces the initial personalised assessment.
    """

    def __init__(self, debug_dir: str) -> None:
        config.validate_config()
        self._debug_dir = debug_dir
        self._lock = threading.Lock()
        self._questions_used = 0
        self._llm = adviser._new_llm()

        ctx = adviser._load_context(debug_dir)
        self._system_prompt = adviser._build_system_prompt(ctx)

        # Generate the initial assessment immediately so the user has
        # something to read on first open.
        initial_text = adviser._generate_initial_assessment(self._llm, self._system_prompt)

        # Internal LangChain history (used for follow-up turns).
        self._history: list = [
            HumanMessage(content="Give me my personalised risk assessment."),
            AIMessage(content=initial_text),
        ]
        # Public-facing history with labelled roles.  The first AI message
        # is tagged "initial" so the frontend can style it differently.
        self._public_history: list[dict] = [
            {"role": "initial", "content": initial_text},
        ]

    # ----------------------------------------------------------- query
    def ask(self, question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("Empty question.")
        with self._lock:
            self._history.append(HumanMessage(content=question))
            try:
                response = self._llm.invoke(
                    [
                        SystemMessage(content=self._system_prompt),
                        *adviser._truncate_history(self._history),
                    ]
                )
            except Exception:
                # Roll back so the user can retry without consuming a turn.
                self._history.pop()
                raise

            answer = adviser._extract_text(response.content)
            self._history.append(AIMessage(content=answer))
            self._public_history.append({"role": "user", "content": question})
            self._public_history.append({"role": "assistant", "content": answer})
            self._questions_used += 1
            return answer

    # ----------------------------------------------------------- state
    def snapshot(self) -> dict:
        with self._lock:
            return {
                "history": list(self._public_history),
                "questions_used": self._questions_used,
            }
