# aerix.js

aerix.js runs Aerix's turn loop in the browser: an agent with tools, hooks and named limits, running on
a [caldrix.js](caldrix-js.md) engine. It is one npm package, `@caldrix-ai/aerix`. aerix.js loads nothing
itself: you load a model with caldrix.js and hand its `Engine` to an `Agent`. The loop asks the engine
for one turn at a time, runs the tools the turn calls, and feeds the results back until the model
answers with a final or a limit is reached.

`@caldrix-ai/caldrix` is a peer dependency (`^0.41.0 || ^0.42.0 || ^0.43.0 || ^0.44.0 || ^0.45.0 || ^0.46.0`, from the first caldrix.js whose constraint reads `minItems`, which the turn schema uses).
The newest part of that range comes with the next release of aerix.js, which is not yet published.

## Install and quick start

```sh
npm install @caldrix-ai/caldrix @caldrix-ai/aerix
```

Importing the package starts a WebAssembly module (the turn loop, inlined in the package's one file) and
waits for it: the import uses top-level await, so your bundler's target must support it, and a
page with a strict content security policy must allow `'wasm-unsafe-eval'` in `script-src`.

```ts
import { Caldrix } from "@caldrix-ai/caldrix";
import { Agent, tool } from "@caldrix-ai/aerix";

const engine = await Caldrix.load("smollm2-instruct");

const weather = tool({
  name: "weather",
  description: "Today's forecast for a city.",
  input: {
    city: { type: "string", description: "City name", required: true },
    unit: { type: "string", enum: ["c", "f"] },
  },
  run: async ({ city, unit }) => `Sunny in ${city}, 21°${unit ?? "c"}`,
});

const agent = new Agent({
  model: engine,
  instructions: "You are a travel helper. Use the tools to answer.",
  tools: [weather],
  limits: { turns: 8, retries: 2, maxTokens: 384, resultChars: 4000 },
  generation: { temperature: 0 },
  hooks: { beforeCall: (call) => (call.tool === "weather" ? undefined : { deny: "not allowed" }) },
});

const controller = new AbortController();
for await (const ev of agent.run("Should I pack an umbrella for Lisbon?", { signal: controller.signal })) {
  if (ev.type === "final") console.log(ev.text);
}
const { text } = await agent.ask("And for Porto?"); // the same conversation
console.log(text);
agent.reset();
```

`agent.run` yields the run's events; `agent.ask` runs to the end and resolves the final's text. Both
continue the agent's conversation; `agent.reset()` forgets it.

## The API

The package exports `Agent`, `tool` and `AerixError`, and the types `AgentOptions`, `Limits`, `Hooks`,
`AgentEvent`, `Call`, `EndReason`, `Model`, `Tool`, `ToolDef`, `Field` and `FieldType`. As the package's
sources have them:

```ts
class Agent {
  constructor(o: AgentOptions);
  get turns(): "native" | "text" | "json" | undefined;
  get messages(): readonly ChatMessage[];
  reset(): void;
  run(prompt: string, o?: { signal?: AbortSignal }): AsyncGenerator<AgentEvent, void, undefined>;
  ask(prompt: string, o?: { signal?: AbortSignal }): Promise<{ text: string; events: AgentEvent[] }>;
}
function tool<I = Record<string, unknown>>(def: ToolDef<I>): Tool;
```

`ChatMessage`, `Delta`, `GenerateOptions`, `GenerationOptions` and `ToolSupport` are caldrix.js's types; see
[its API](caldrix-js.md#the-api).

- **`agent.run(prompt, { signal })`** yields `AgentEvent`s and continues the agent's conversation.
- **`agent.ask(prompt, { signal })`** runs to the end and resolves `{ text, events }` on a final; any
  other ending rejects with `AerixError` kind `end`, carrying `reason` and `events`.
- **`agent.reset()`** forgets the conversation, `history` included. **`agent.messages`** is the conversation so far.
- **`agent.turns`** is the path in use: `"native"`, `"text"` or `"json"`, or `undefined` on an agent with
  tools and `turns: "auto"` that has not run yet (until then its system message is the instructions
  alone). `reset()` keeps the path.

One run at a time: a second concurrent `run` throws `AerixError` kind `busy`, and bad options throw
kind `options`.

### The model

```ts
interface Model {
  chat(messages: ChatMessage[], opts?: GenerateOptions): AsyncIterable<Delta>;
  toolSupport?(): Promise<ToolSupport>;
}
```

`Model` is what the loop generates with, over caldrix.js's types. A caldrix.js `Engine` satisfies it.
`toolSupport` is optional: a model without it runs text turns.

### Tools

```ts
interface ToolDef<I> {
  name: string;
  description: string;
  input: Record<string, Field>;
  run(input: I, cx: { signal: AbortSignal; callId: string }): unknown | Promise<unknown>;
}

interface Field {
  type: FieldType;
  description?: string;
  required?: boolean;
  enum?: readonly (string | number | boolean)[];
}

type FieldType = "string" | "number" | "integer" | "boolean";

/** A defined tool: the frozen definition and its compiled input schema. */
interface Tool extends Readonly<ToolDef<any>> {
  readonly schema: object;
}
```

`tool(def)` defines a tool:

- `name` matches `^[a-z][a-z0-9_]{0,63}$` and is unique in the agent (a duplicate is refused when the
  agent is built).
- `description` is the text the model sees.
- `input` is a flat field map. Each field has a `type` (`string`, `number`, `integer` or `boolean`)
  and an optional `description`, `required` and `enum`. An empty map means no input.
- `run(input, { signal, callId })` returns a string, or a value that goes through `JSON.stringify`.
  The input is checked against the fields before `run`; a failed check or a throw becomes the result
  `error: …`, and a tool error never ends the run.

### Events

```ts
/** Why a run ended without a final. */
type EndReason = "turns" | "retries" | "abort" | "error" | "unanswered";

/** One tool call of a turn. */
interface Call {
  id: string;
  tool: string;
  input: Record<string, unknown>;
}

/** One event of a run. Every run ends with exactly one `final` or `end`. */
type AgentEvent =
  | { type: "text"; text: string }
  | { type: "reasoning"; text: string }
  | { type: "usage"; promptTokens: number; completionTokens: number }
  | { type: "turn"; turn: number; thought?: string; calls: Call[] }
  | { type: "call"; id: string; tool: string; input: Record<string, unknown> }
  | { type: "result"; id: string; tool: string; text: string; error: boolean }
  | { type: "retry"; turn: number; reason: string }
  | { type: "final"; text: string; thought?: string }
  | { type: "end"; reason: EndReason; message?: string };
```

- `{ type: "text", text }`: raw streamed model text.
- `{ type: "reasoning", text }`: the model's streamed reasoning, where the model gives it apart from its
  text (a delta's `reasoning`); it is not part of the answer and is never stored.
- `{ type: "usage", promptTokens, completionTokens }`: one per generation.
- `{ type: "turn", turn, thought?, calls }`, then per call `{ type: "call", id, tool, input }` and
  `{ type: "result", id, tool, text, error }`.
- `{ type: "retry", turn, reason }`: a cut or bad turn is asked again.
- Exactly one ending: `{ type: "final", text, thought? }` (a text turn's final has no `thought`), or
  `{ type: "end", reason, message? }`
  where `reason` is `"turns"`, `"retries"`, `"abort"`, `"error"` (an engine failure or a throwing
  hook, with its message) or `"unanswered"` (the model reasoned and stopped before answering, by
  `maxTokens` say; the turn is not retried). An engine failure is this event, never a throw.

The `reasoning` event and the `unanswered` reason come with the next release of aerix.js, which is not yet published.

## Options

`new Agent(options)` takes `AgentOptions`:

```ts
interface AgentOptions {
  model: Model;
  instructions?: string;
  tools?: Tool[];
  limits?: Limits;
  generation?: Omit<GenerationOptions, "maxTokens" | "constraint" | "tools" | "toolChoice" | "toolConstraint">;
  /** How a turn is written (default `"auto"`); see the turn contract. */
  turns?: "auto" | "native" | "text" | "json";
  /** JSON turns only: send the turn schema as `constraint.json` on each generation (default `true`). */
  constrain?: boolean;
  hooks?: Hooks;
  /** Saved messages to continue from: `agent.messages` without its first, system, message. */
  history?: readonly ChatMessage[];
}

interface Limits {
  /** Generations per run, retries and cut turns included. */
  turns?: number;
  /** Extra attempts after a bad or cut turn, per turn. */
  retries?: number;
  /** Tokens per generation. */
  maxTokens?: number;
  /** Characters of one tool result; the rest is cut with a note. */
  resultChars?: number;
}

interface Hooks {
  /** A deny becomes the result `refused: <reason>`; `input` replaces the call's input. */
  beforeCall?(c: Call): Awaitable<BeforeCall>;
  /** `result` replaces the tool's result. */
  afterCall?(c: Call, result: string): Awaitable<AfterCall>;
  /** `continue` gives the agent another turn with that text as a user message (bounded by `turns`). */
  onFinal?(text: string): Awaitable<OnFinal>;
}

// Not exported: the types Hooks is written with.
type Awaitable<T> = T | Promise<T>;
type BeforeCall = void | { deny: string } | { input: Record<string, unknown> };
type AfterCall = void | { result: string };
type OnFinal = void | { continue: string };
```

- **`model`** (required): the `Model` to generate with, such as a caldrix.js `Engine`.
- **`instructions`** (default `""`).
- **`tools`** (default none).
- **`turns`** (default `"auto"`): how a turn is written: `"native"`, `"text"` or `"json"`, or `"auto"`,
  which picks native turns when the agent has tools and the model's `toolSupport()` says it takes
  them, and text turns otherwise; see the turn contract below. An agent on `"auto"` with tools asks its
  model at its first run and keeps the answer (a run aborted while asking leaves it to the next). `"native"` with tools on a model that does not take them ends every
  run with `error` (`the model does not take tools: …`).
- **`limits`**, each a named bound: `turns` (8, generations per run, retries included), `retries` (2,
  extra attempts after a bad or cut turn), `maxTokens` (512, per generation) and `resultChars` (4000,
  one tool result is cut to this with a note).
- **`generation`**: caldrix.js's `GenerationOptions` without `maxTokens` and `constraint`, which aerix.js
  sets, and without `tools`, `toolChoice` and `toolConstraint`, which are refused: the agent sends its
  own tools on the native path and the engine's defaults beside them.
- **`constrain`** (JSON turns only; default `true` there): send the turn schema as the `constraint` of every
  generation. Set `false` for a `Model` without constrained decoding; then only parse-and-retry applies.
  With any other `turns` it is refused: aerix.js constrains no text or native turn.
- **`hooks`**, each optional and awaited: `beforeCall(call)` may return `{ deny: reason }` (the result
  becomes `refused: <reason>`) or `{ input }` (replaces the call's input); `afterCall(call, result)`
  may return `{ result }`; `onFinal(text)` may return `{ continue: text }`, which gives the agent
  another turn with that text as a user message, within `turns`.
- **`history`** (default none): saved messages to continue from (`agent.messages` without its first, system, message),
  each a user or assistant message with text content, an assistant message with `toolCalls`, or a
  `tool` result (the two shapes native turns store). They follow the system message, and call ids
  continue after the highest id their tool results carry. A `system` role, content that is not a string
  or any other key is refused. On text and JSON turns a native call is rewritten as a `<tool_call>`
  block and a `tool` result as the user message text turns store, so a conversation saved on the
  native path continues on a model that takes no tools. Nothing else is converted: a text-turn history
  is passed as written on the native path, and JSON turns and text turns are not converted into each
  other.

## The turn contract

A turn is written in one of three ways, chosen by `turns`. On text and JSON turns the system message
states the contract and lists the tools; on native turns it is the instructions alone.

**Native turns** (`turns: "native"`, and what `"auto"` picks where the model takes tools). The tools go
to the model as the `tools` of every generation (each tool's name, description and input schema), the
model's chat template writes them into the prompt in the model's own format, and the engine reads the
calls out of the reply: they arrive on the `done` delta as `toolCalls`, with the call text already
taken out of the streamed text. aerix.js sends no `constraint`, `toolChoice` or `toolConstraint`, so
the engine's defaults apply. A reply with calls is a turn of calls and the text beside them is its
`thought`; a reply with none is the answer, trimmed. aerix.js still checks what it is given: an
unknown tool, arguments that are not an object, an empty answer, or a block the engine could not
read as a call (`toolCallErrors`) makes the turn bad, and a bad turn is asked again as a retry. The
turn is stored as `{ role: "assistant", content, toolCalls: [{ id, name, arguments }] }` and each
result as `{ role: "tool", content, toolCallId, name }`, under aerix.js's own ids (`c1`, `c2`, …); an
app that saves `agent.messages` must keep those fields. One known limit: the engine gives a call cut
by `maxTokens` back as plain text, and aerix.js cannot tell that from an answer, so a cut call can be
delivered as the final.

**Text turns** (`turns: "text"`, and what `"auto"` picks otherwise). The model answers in plain text. A reply with no call is
the answer: it ends the run as the final, trimmed. To use a tool the model writes a call block,
`<tool_call>{"name":"…","arguments":{…}}</tool_call>`; a reply with one or more blocks is a turn of
calls, and the text outside the blocks is its `thought`. Nothing constrains the generation and nothing
is repaired: an empty reply, or a block that is not closed, is not one JSON object, names no known tool
or has `arguments` that are not an object, makes the turn bad, and so does a `</tool_call>` with no
`<tool_call>` before it; a bad turn is asked again as a retry.
An answer cut by `maxTokens` is delivered as it stands; a reply cut inside a call block is dropped and
asked again, shorter. The tags are fixed, so with tools present an answer that quotes `<tool_call>` is a
bad turn. An agent with no tools reads no call blocks: every reply is the answer as written. Reasoning
that the model gives as part of its text is part of the reply and is not removed.

**JSON turns** (`turns: "json"`). Every turn is one JSON object, either
`{"calls":[{"tool":"…","input":{…}}]}` or `{"final":"…"}`, with an optional `thought`; it is the same
contract and the same tool rendering as Aerix's. Every turn is constrained (unless `constrain: false`):
the engine decodes under a schema built from the tools, so a turn that ends on its own is a valid turn
with a known tool and an input of the right shape, with one exception: an empty `calls` list passes the
constraint, and parsing refuses it and retries. A turn cut by `maxTokens` before its JSON closes is
dropped and asked again, shorter, as a retry.

At most 8 calls of one turn are kept, a `thought` is cut at 600 characters, and calls run in order,
one at a time; this holds for every kind of turn. On text and JSON turns each result goes back to the
model as a user message headed `[<tool> c<n>]`.

Reasoning that the model gives apart from its text is passed on as `reasoning` events. It is in no
message and no `thought`, and no call is read from it. A turn that is constrained from its first token
gives none: caldrix.js renders such a chat with thinking off, where its template has the switch, and
returns the reply as text alone. That is JSON turns as aerix.js runs them by default (with `constrain:
false` they can reason), any turn your own `Model` constrains, and native turns on a model whose tool
constraint holds the reply from its first token. `generation.thinking` is caldrix.js's switch for
reasoning; aerix.js passes it on unchanged and sets none itself.

Reasoning counts toward `maxTokens`, so a small limit can stop a model before it answers. A run ends with
`unanswered` when a generation finishes with reasoning, no text, no tool call and no tool-call error
(`toolCallErrors`); white space alone counts as no text, and as no reasoning. A reply with reasoning and
only a tool-call error is a bad turn and is retried, as is an empty reply with no reasoning; a run that
was aborted ends with `abort`. After `unanswered` the prompt stays in `agent.messages` and nothing is stored
for the reply, so sending the prompt again on the same agent would put it there twice: to try again with a
larger `limits.maxTokens`, which is set when an agent is built, make a new `Agent` whose `history` is
`agent.messages` without the system message and without that prompt and whatever follows it, and run the
prompt on that one.

The three kinds of turn have not been measured against each other on any model; nothing here says
which a model follows better, or that a model calls a tool more often on the native path.

Each turn's prompt is the system message plus every earlier turn and result. The engine keeps what the
previous generation processed, so a turn that only appends to the conversation prefills the new part;
the done delta's `usage.cachedTokens` (caldrix.js's field) says how much was reused; aerix.js's own
`usage` event does not carry it.

## What has run

- The unit tests, against a scripted fake `Model`: the parsing of each kind of turn, the choice of the
  path, the system rendering and the turn schema (golden), the JSON turn contract pinned to Aerix's,
  the history in both shapes, input checks, each hook, each ending and each limit.
- Three end-to-end tests in Playwright's headless Chromium on the wasm tier: an `Agent` with one tool
  on the built caldrix.js, loading a tiny test model whose output is noise, from a loopback server.
  With JSON turns: the engine receives the turn schema on every generation, every retry follows a
  cut turn, and the run ends with a named outcome. With the default, on that model and on the same
  model under a chat template that takes tools: the agent runs the path the engine's `toolSupport()`
  names (native on the second), the tools reach the engine on the native path only, no generation
  carries a constraint, and the run ends with a named outcome.

Nothing more is claimed: no real model, no other browser or tier, and no quality or speed figure.

## License

aerix.js (the npm package `@caldrix-ai/aerix`) is under Apache-2.0; the package carries `LICENSE` and
`NOTICE`.
