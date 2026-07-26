# claude-code-model

> **Warning: This is an experimental hack. It is unreliable and should not be used for anything beyond testing or curiosity. If you need to build AI agents, use the [Anthropic API](https://docs.anthropic.com/en/docs/initial-setup) directly with [Pydantic AI's built-in AnthropicModel](https://ai.pydantic.dev/models/anthropic/).**

A Pydantic AI model adapter that routes requests through Claude Code CLI instead of the Anthropic API. It lets Max subscribers experiment with Pydantic AI's agent framework without API costs - but with significant reliability trade-offs.

## Why You Probably Shouldn't Use This

This adapter works by shelling out to the Claude Code CLI as a subprocess and parsing text responses. This is fundamentally fragile:

- **Tool calling is fake** - Claude is instructed to output `TOOL_CALL: name({args})` as text, then the adapter parses it. This breaks regularly.
- **Structured output is unreliable** - JSON extraction from free-text CLI output fails often. Expect retries.
- **Each request takes 2-10 seconds** - subprocess overhead makes multi-step agents painfully slow.
- **No concurrent requests** - one request at a time, sequentially.
- **CLI behavior changes without warning** - Claude Code CLI updates can (and do) break this adapter.
- **Image/vision support is fragile** - requires stream-json stdin/stdout dance that's easy to break.
- **No streaming, no token counting** - you get none of the API niceties.

**Use the Anthropic API instead.** It's faster, reliable, has native tool calling, structured output, streaming, and costs a few dollars for most use cases.

## If You Still Want to Try It

### Installation

```bash
# 1. Install Claude Code CLI (requires Node.js)
npm install -g @anthropic-ai/claude-code

# 2. Login to Claude
claude auth

# 3. Install this package
pip install claude-code-model
```

### Basic Example

```python
from pydantic import BaseModel
from pydantic_ai import Agent
from claude_code_model import ClaudeCodeModel

class MovieReview(BaseModel):
    title: str
    rating: int  # 1-10
    summary: str

agent = Agent(
    ClaudeCodeModel(),
    output_type=MovieReview,
    system_prompt="You are a film critic. Review movies concisely.",
    retries=5,  # You'll need retries — output parsing is unreliable
)

result = agent.run_sync("Review: The Matrix (1999)")
print(f"{result.output.title}: {result.output.rating}/10")
```

### Configuration

```python
model = ClaudeCodeModel(
    model="sonnet",    # "sonnet" (default), "opus", or "haiku"
    timeout=30,        # Seconds per CLI request (default: 30)
    verbose=True,      # Enable debug logging (recommended for debugging)
)
```

## How It Works

1. Converts Pydantic AI messages into a single prompt string
2. Adds tool definitions and JSON schema instructions as text
3. Calls `claude -p "prompt" --model sonnet` via subprocess
4. Parses the text response for tool calls or JSON output
5. Returns a typed `ModelResponse` to Pydantic AI

For images, it uses `--input-format stream-json` to pipe image data via stdin.

## Development

```bash
git clone https://github.com/aleksandr-bogdanov/claude-code-model.git
cd claude-code-model
uv sync
uv run pytest
uv run mypy src/
uv run ruff check src/ tests/
```

## Requirements

- Python 3.11+
- Claude Code CLI installed and authenticated
- Claude Max subscription
- pydantic-ai >= 0.1.0

## License

MIT - see [LICENSE](LICENSE).

---

**Disclaimer**: Unofficial adapter, not affiliated with Anthropic. Use in accordance with Claude's [Terms of Service](https://www.anthropic.com/legal/consumer-terms).

---

<img src=".github/mark.svg" height="15" alt=""> built by [bogdanov.wtf](https://bogdanov.wtf)
