import inspect
from just_agents.interfaces.agent import *
from typing import ClassVar, Any

# New TypeVar for Thought
THOUGHT_TYPE = TypeVar('THOUGHT_TYPE', bound='IThought')


class IThought(BaseModel):
    content: Any #

    @abstractmethod
    def is_final(self) -> bool:
        raise NotImplementedError("You need to implement is_final() abstract method first!")


def _extract_json_from_text(text: str) -> Optional[Union[dict[str, Any], list[Any]]]:
    """Extract the first structured JSON object or array embedded in a text string.

    Prefers JSON objects (``{...}``) and arrays containing objects/arrays over
    scalar or empty bracketed lists such as ``[429]`` or ``[]``.
    """
    decoder = json.JSONDecoder()
    fallback: Optional[list[Any]] = None
    idx = 0
    while idx < len(text):
        next_obj = text.find("{", idx)
        next_arr = text.find("[", idx)
        candidates = [pos for pos in (next_obj, next_arr) if pos != -1]
        if not candidates:
            return fallback
        start = min(candidates)
        try:
            parsed, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue
        if isinstance(parsed, dict) or (
            isinstance(parsed, list)
            and any(isinstance(item, (dict, list)) for item in parsed)
        ):
            return parsed
        if isinstance(parsed, list) and fallback is None:
            fallback = parsed
        idx = end
    return fallback


def _extract_single_error_json(error: BaseException) -> Optional[Union[dict[str, Any], list[Any]]]:
    """Extract a structured JSON payload from a single exception object."""
    body = getattr(error, "body", None)
    if isinstance(body, (dict, list)) and body:
        return body
    if isinstance(body, (str, bytes)):
        decoded = body.decode("utf-8", errors="replace") if isinstance(body, bytes) else body
        parsed = _extract_json_from_text(decoded)
        if parsed is not None:
            return parsed

    response = getattr(error, "response", None)
    if response is not None:
        response_json = getattr(response, "json", None)
        if callable(response_json) and not inspect.iscoroutinefunction(response_json):
            try:
                parsed = response_json()
                if isinstance(parsed, (dict, list)) and parsed:
                    return parsed
            except Exception:
                pass
        response_text = getattr(response, "text", None)
        if isinstance(response_text, str):
            parsed = _extract_json_from_text(response_text)
            if parsed is not None:
                return parsed

    return _extract_json_from_text(str(error))


def _extract_error_json(error: BaseException) -> Optional[Union[dict[str, Any], list[Any]]]:
    """Extract a structured JSON payload from an exception chain (e.g., litellm errors)."""
    seen: set[int] = set()
    current: Optional[BaseException] = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parsed = _extract_single_error_json(current)
        if parsed is not None:
            return parsed
        current = current.__cause__ if current.__cause__ is not None else current.__context__
    return None


class ErrorThought(IThought):
    error_json: Optional[Union[dict[str, Any], list[Any]]] = None

    def is_final(self) -> bool:
        # Define logic to determine if this thought is final
        return True  # For error thoughts, consider them final

class IThinkingAgent(
    IAgent[AbstractQueryInputType, AbstractQueryResponseType, AbstractStreamingChunkType],
    Generic[AbstractQueryInputType, AbstractQueryResponseType, AbstractStreamingChunkType, THOUGHT_TYPE]
):
    MAX_STEPS: ClassVar[int] = 8

    @abstractmethod
    def thought_query(self, response: AbstractQueryInputType, **kwargs) -> THOUGHT_TYPE:
        raise NotImplementedError("You need to implement thought_query abstract method first!")

    def think(self, 
              query: AbstractQueryInputType, 
              max_iter: Optional[int] = None,
              chain: Optional[list[THOUGHT_TYPE]] = None,
              **kwargs  ) -> tuple[Optional[THOUGHT_TYPE], Optional[list[THOUGHT_TYPE]]]:
        """
        This method will continue to query the agent until the final thought is not None or the max_iter is reached.
        Returns a tuple of (final_thought, thought_chain)
        """
        if not max_iter:
            max_iter = IThinkingAgent.MAX_STEPS
        if max_iter < 1:
            return (None,None)
        current_chain = list(chain) if chain else [] #shallow copy chain rather than modifying mutable instance
        for step in range(max_iter):
            try:
                thought = self.thought_query(query, **kwargs) # queries itself with thought as expected output
            except Exception as e:
                return (
                    ErrorThought(
                        content=f"Error during thought_query at step {step + 1}: {e}",
                        error_json=_extract_error_json(e),
                    ),
                    current_chain
                )

            current_chain.append(thought) # updates chain with the new thought
            if thought.is_final() or step == max_iter-1:
                return (
                    thought,
                    current_chain
                ) #returns the final thought and the chain that preceded it

