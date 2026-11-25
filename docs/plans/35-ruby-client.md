# Ruby Client Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Ruby gem, `record_similarity`, that calls every gRPC endpoint the server offers (the ten calls of
`RecordSimilarity` and `Quantities`, and the health service) through an idiomatic, thoroughly configurable, fully
documented API, so that the owner's Ruby applications can check edits and new products without touching protobuf.

**Architecture:** The gem lives in this repository at `clients/ruby/`, beside the `.proto` it is generated from, so
that a change to the API and a change to the client land in one commit and a test fails when the generated code is
stale. Generated protobuf classes stay private behind four layers, each in its own file: immutable value objects
(`Data`) for what a caller sends and receives, a `Wire` module that is the only code to touch protobuf, an `Invoker`
that owns deadlines, metadata, retries, and instrumentation for every call, and a `Transport` that owns channels,
credentials, and fork safety. `Client` is a thin facade over those, with `client.quantities` and `client.health` for
the two other services.

**Tech Stack:** Ruby 3.4 (3.4.13 in development, the version the owner's applications use), the `grpc` and
`google-protobuf` gems, `grpc-tools` for code generation, RSpec, RuboCop, and YARD.

**Spec:** The owner's request of 2026-11-25 ("a ruby client that can call the various gRPC endpoints ... very
configurable, well written with yarddoc comments, no weird short line breaks, us-english only and no em-dashes"),
and the API it wraps: `crates/similarity-proto/proto/recordsimilarity/v1/similarity.proto` (the source of truth for
every call, field, enum, and error), the README's "Errors" table (what each status means and whether to retry), and
the README's "Health and shutdown" section (the three health service names).

## Global Constraints

- Two-space indentation in every file, and lines up to 120 characters, code and comments alike (`.editorconfig`).
- Comments and YARD text fill their lines toward 120 characters; a comment that fits on one line stays on one line,
  and no comment is broken early into short lines.
- Every public class, module, constant, and method has a YARD comment with `@param` and `@return` types, `@raise`
  wherever it can raise, and `@example` on every method of `Client`, `Quantities`, and `Health`. `yard stats
  --list-undoc` reports 100.00% documented.
- US English spelling only, and no em-dash or en-dash anywhere (code, comments, README, specs): `rake lint:prose`
  enforces both.
- No `# frozen_string_literal: true` comment (the owner's decision, 2026-11-25: not needed from Ruby 3.4, which makes
  string literals "chilled", so that mutating one warns, on the way to freezing them), so
  `Style/FrozenStringLiteralComment` is disabled; otherwise RuboCop clean with the gem's `.rubocop.yml`. The client
  never mutates a string literal, so nothing depends on whether one is frozen.
- `required_ruby_version = ">= 3.4"`, and `clients/ruby/.ruby-version` holds `3.4.13`.
- Runtime dependencies are `grpc` and `google-protobuf` and nothing else. OpenTelemetry and ActiveSupport are used
  when the application has loaded them and never required by the gem.
- The `.proto` is never copied or edited for the client: code is generated from
  `crates/similarity-proto/proto/recordsimilarity/v1/similarity.proto` in place.
- Nothing the client logs or reports to instrumentation carries a record's text, its brand id, or a score, the same
  rule the server keeps for its spans (D40).
- The client never decides what the server decides: no schema rules (required fields, `min` not above `max`, known
  units) are copied into Ruby. It checks Ruby types only, and leaves every rule of judging to the server.
- Test names are sentences that state the behavior, as in the Rust crates.

## Review Focus

1. **A process that forks after the client was used** (Puma, Unicorn, Sidekiq Enterprise, Resque) would share a
   gRPC channel across processes, which hangs or crashes. The transport must build its channel lazily and build a
   new one in a process whose pid differs from the one that built it. Test in Task 6.
2. **A retry that outlives the caller's deadline.** Retries must spend one budget: the deadline is an absolute time
   fixed before the first attempt, no attempt starts after it, and no backoff sleeps past it. Test in Task 7.
3. **A server newer than the client** sends an enum value the client does not know (a new `ReasonCode`, `Verdict`,
   or `AmountProblem`). It must decode to `:unknown` with the raw number kept, and a reason must keep its sentence,
   as the proto asks ("never treat an unknown reason as no reason"). Test in Task 4.
4. **Fields given the way Ruby code naturally gives them**: symbol keys, `nil` values, and non-ASCII text. Symbols
   become strings, `nil` is left out (protobuf maps refuse it, and the server treats a missing field and a blank one
   alike), and UTF-8 text arrives byte for byte. A non-string value is an `ArgumentError` naming the field, before
   anything is sent. Test in Task 3.
5. **An import file with a bad line in the middle.** A line that is not an export line at all must stop the import
   before anything is sent, as the Rust client does, while a record the server refuses is one failure in the
   summary and the stream goes on. Test in Task 9.

---

## File Structure

All paths are under `clients/ruby/` unless they start at the repository root.

| File | Responsibility |
|---|---|
| `record_similarity.gemspec`, `Gemfile`, `Rakefile`, `.rubocop.yml`, `.yardopts`, `README.md` | The gem, its tasks, its lint and documentation settings |
| `lib/record_similarity.rb` | Entry point: requires, `RecordSimilarity.configure`, `.configuration`, `.client`, `.reset!` |
| `lib/record_similarity/version.rb` | `VERSION` |
| `lib/record_similarity/proto.rb` | Puts `generated/` on the load path and requires the generated files and the health stubs |
| `lib/record_similarity/generated/recordsimilarity/v1/*.rb` | Generated by `rake proto:generate`, checked in, never edited |
| `lib/record_similarity/configuration.rb` | `Configuration`, `Deadlines`, `RetryPolicy`, `TLS`, environment variables, validation |
| `lib/record_similarity/errors.rb` | The error hierarchy and the mapping from a gRPC status |
| `lib/record_similarity/values.rb` | What a caller sends: `Quantity`, `Record`, `Original`, `ImportRecord` |
| `lib/record_similarity/results.rb` | What a caller receives: `Evaluation`, `Reason`, `FieldScore`, and the rest |
| `lib/record_similarity/wire.rb` | The only code that builds or reads protobuf messages |
| `lib/record_similarity/transport.rb` | Channels, credentials, channel arguments, interceptors, fork safety |
| `lib/record_similarity/trace_propagation.rb` | The interceptor that sends the W3C `traceparent` |
| `lib/record_similarity/instrumentation.rb` | `CallEvent`, subscriber dispatch, the ActiveSupport adapter |
| `lib/record_similarity/invoker.rb` | One call: deadline, metadata, attempts, backoff, events, error mapping |
| `lib/record_similarity/client.rb` | `Client`: the six `RecordSimilarity` calls and `import_file` |
| `lib/record_similarity/import_summary.rb` | Tallying an import's answers as they arrive |
| `lib/record_similarity/quantities.rb` | `Quantities`: `compare`, `convert`, `units`, `parse` |
| `lib/record_similarity/health.rb` | `Health`: `live?`, `ready?`, `status` |
| `lib/record_similarity/tasks/prose.rb` | The `lint:prose` check, as a class the Rakefile and a spec both call |
| `spec/support/fake_server.rb` | An in-process gRPC server implementing both services from scripts, for every transport-level spec |
| `spec/**/*_spec.rb` | One spec file per library file; `spec/integration/` for the real server |
| Root: `justfile`, `README.md`, `CLAUDE.md`, `docs/decisions.md`, `docs/plans/README.md` | Recipes, the "From Ruby" section, conventions, D49, the index row |

---

### Task 1: The gem, its generated code, and its checks

**Files:**
- Create: `clients/ruby/record_similarity.gemspec`, `Gemfile`, `Rakefile`, `.rubocop.yml`, `.yardopts`,
  `lib/record_similarity.rb`, `lib/record_similarity/version.rb`, `lib/record_similarity/proto.rb`,
  `lib/record_similarity/tasks/prose.rb`, `lib/record_similarity/generated/` (generated)
- Create: `clients/ruby/.ruby-version` holding `3.4.13`, the Ruby that development and CI use
- Modify: `justfile` (recipes `ruby-ci`, `ruby-proto`), `.github/workflows/ci.yml` (the `ruby-client` job)
- Test: `spec/proto_spec.rb`, `spec/tasks/prose_spec.rb`

**Interfaces:**
- Produces: `RecordSimilarity::VERSION = "0.1.0"`; after `require "record_similarity"`, the generated constants
  `Recordsimilarity::V1::RecordSimilarity::Stub`, `Recordsimilarity::V1::Quantities::Stub`, every message class
  under `Recordsimilarity::V1`, and `Grpc::Health::V1::Health::Stub` from the `grpc` gem.
- Produces: `RecordSimilarity::Tasks::Prose.check(paths) -> Array<String>` returning `"path:line: problem"` lines,
  and `RecordSimilarity::Tasks::Proto.generate(into:) -> nil` and `.stale_files -> Array<String>`.
- Produces: rake tasks `proto:generate`, `proto:check`, `lint:prose` (which also checks any paths given in `PATHS`,
  separated by commas), and `default` (RuboCop, `rspec --tag ~integration`, `yard stats` at 100%, `proto:check`,
  `lint:prose`, stopping at the first that fails).
- Produces (tests only): `spec/spec_helper.rb` with `write_tmp(text) -> String`, a path to a temporary file holding
  `text` that is removed after the example.

- [ ] **Step 1: Write the failing tests**

```ruby
RSpec.describe "the generated code" do
  it "loads both services and the health service" do
    expect(Recordsimilarity::V1::RecordSimilarity::Stub.instance_methods).to include(:evaluate, :find_similar,
      :delete, :import, :match, :describe)
    expect(Recordsimilarity::V1::Quantities::Stub.instance_methods).to include(:compare, :convert, :list_units, :parse)
    expect(defined?(Grpc::Health::V1::Health::Stub)).to eq("constant")
  end

  it "matches what the proto generates today" do
    expect(RecordSimilarity::Tasks::Proto.stale_files).to be_empty
  end
end

RSpec.describe RecordSimilarity::Tasks::Prose do
  it "reports an em dash, an en dash, their entities, and a British spelling with file and line" do
    # The forbidden text is built from escapes and pieces, so that this spec passes its own check.
    file = write_tmp("ok line\nbad \u2014 one\nbad \u2013 two\n&" + "mdash; &" + "ndash;\nits behav" + "iour\n")
    expect(described_class.check([file]).size).to eq(4)
    expect(described_class.check([file]).first).to start_with("#{file}:2:")
  end
end
```

- [ ] **Step 2: Run them and see them fail**

Run: `cd clients/ruby && bundle exec rspec spec/proto_spec.rb spec/tasks/prose_spec.rb`
Expected: FAIL with `uninitialized constant Recordsimilarity` (nothing is generated yet).

- [ ] **Step 3: Write the gem and generate the code**

- `record_similarity.gemspec`: `required_ruby_version ">= 3.4"`; runtime `grpc` and `google-protobuf`, and
  development `grpc-tools`, `rspec`, `rubocop`, `yard`, each pinned with `~> MAJOR.MINOR` of the newest release
  that is at least two weeks old on the day of implementation (record the versions in the commit message);
  `spec.files` from `git ls-files`; `metadata["allowed_push_host"] = "https://rubygems.pkg.github.com/OWNER"` and
  `metadata["github_repo"] = "ssh://github.com/OWNER/product-similarity"`, where `OWNER` is the account or
  organization that owns the repository (the gem is published to GitHub Packages, and never to rubygems.org, since
  it names internal services; GitHub Packages uses `github_repo` to tie the package to its repository).
- `RecordSimilarity::Tasks::Proto` in `lib/record_similarity/tasks/proto.rb`: `generate(into:)` runs
  `grpc_tools_ruby_protoc -I ../../crates/similarity-proto/proto --ruby_out=DIR --grpc_out=DIR
  recordsimilarity/v1/similarity.proto`; `stale_files` generates into a temporary directory and returns the paths
  whose bytes differ from `lib/record_similarity/generated/`.
- `proto.rb` appends `generated/` to `$LOAD_PATH` (the generated services file requires its message file by that
  relative path) and requires the two generated files and `grpc/health/v1/health_services_pb`.
- `Tasks::Prose.check` looks for U+2014, U+2013, `&mdash;`, `&ndash;`, and the British spellings `behaviour`,
  `colour`, `favour`, `honour`, `labelled`, `cancelled`, `modelling`, `travelled`, `catalogue`, `centre`, `licence`,
  `organis`, `recognis`, `analys(e|ing)` (whole words, case-insensitive, except a word written entirely in capitals
  or prefixed by `GRPC::`, which are gRPC's own names such as `CANCELLED`), over `lib/` (excluding `generated/` and
  the checker's own file, which has to name what it looks for),
  `spec/`, `README.md`, and the gemspec.
- `.rubocop.yml`: `Layout/LineLength: Max: 120`, `Style/StringLiterals: double_quotes`,
  `Style/Documentation: Enabled: true`, `Style/FrozenStringLiteralComment: Enabled: false`, generated code excluded.
- `.github/workflows/ci.yml`: a `ruby-client` job beside the Rust jobs, running `ruby/setup-ruby` with the Ruby
  version in `clients/ruby/.ruby-version` and `bundler-cache: true`, then `bundle exec rake` in `clients/ruby`. It
  runs on every push and pull request like the rest, so a `.proto` change that leaves the generated code stale fails
  CI. `.yardopts`: `--markup markdown --no-private
  --exclude lib/record_similarity/generated lib/**/*.rb - README.md`.
- `justfile`: `ruby-proto` runs `rake proto:generate` in `clients/ruby`; `ruby-ci` runs `bundle install` and
  `bundle exec rake` there.

- [ ] **Step 4: Run the checks and see them pass**

Run: `just ruby-proto && just ruby-ci`
Expected: both specs pass, RuboCop reports no offenses, `yard stats` prints `100.00% documented`.

- [ ] **Step 5: Commit**

```bash
git add clients/ruby justfile .github/workflows/ci.yml
git commit -m "A Ruby client gem, generated from the proto, with its lint and documentation checks"
```

---

### Task 2: Configuration

**Files:**
- Create: `lib/record_similarity/configuration.rb`, `lib/record_similarity/errors.rb` (the two base classes)
- Modify: `lib/record_similarity.rb` (`configure`, `configuration`, `reset!`)
- Test: `spec/configuration_spec.rb`

**Interfaces:**
- Produces: `RecordSimilarity::Configuration` with these attributes and defaults:

| Attribute | Default | Environment variable | Notes |
|---|---|---|---|
| `address` | `"127.0.0.1:50051"` | `RECORD_SIMILARITY_ADDRESS` | Any gRPC target (`host:port`, `dns:///`, `unix:`) |
| `tls` | `:insecure` | `RECORD_SIMILARITY_TLS` (`insecure`, `system`) | Or a `TLS` value; the server itself speaks plaintext |
| `authority` | `nil` | | Sent as `grpc.default_authority`, for a mesh or proxy |
| `deadlines` | `Deadlines` below | `RECORD_SIMILARITY_DEADLINE` sets `default` | Seconds |
| `retry_policy` | `RetryPolicy` below | `RECORD_SIMILARITY_MAX_ATTEMPTS` | |
| `metadata` | `{}` | | Sent with every call |
| `metadata_provider` | `nil` | | `->(method) { Hash }`, called per call (a request id, say) |
| `channel_args` | `{}` | | Merged over the transport's defaults |
| `interceptors` | `[]` | | `GRPC::ClientInterceptor` instances, after trace propagation |
| `trace_propagation` | `:auto` | | `:auto` (when OpenTelemetry is loaded), `:always`, `:never` |
| `instrumentation` | `[]` | | Callables that receive a `CallEvent` |
| `logger` | `nil` | | A `Logger`; retries are logged at `warn` |
| `user_agent` | `nil` | | Appended to `record_similarity-ruby/VERSION` |
| `parse_batch_size` | `1000` | | Texts per `Parse` call, 1 to 1000 (the server's limit) |

- Produces: `Deadlines` with `default` 5.0 and per-call overrides `evaluate`, `find_similar`, `delete`, `match`,
  `describe` (each 2.0), `compare`, `convert`, `list_units`, `parse`, `health` (each 1.0), and `import` (`nil`, no
  deadline, since one stream can carry a whole catalog); `Deadlines#for(method) -> Float, nil`.
- Produces: `RetryPolicy` with `max_attempts` 3, `initial_backoff` 0.05, `max_backoff` 1.0, `multiplier` 2.0,
  `jitter` `:full` (`:full`, `:equal`, `:none`), `retryable_codes` `%i[resource_exhausted unavailable aborted
  deadline_exceeded]`, `disabled_for` `[]`; `RetryPolicy#retries?(method) -> Boolean` is always false for `:import`.
- Produces: `TLS = Data.define(:root_certificates, :private_key, :certificate_chain)`, each PEM text or `nil`.
- Produces: `Configuration.from_env(env = ENV) -> Configuration`, `#with(**overrides) -> Configuration` (a frozen
  copy), `#validate! -> self`; `RecordSimilarity.configure { |config| } -> Configuration` (builds from the
  environment first, then yields, then validates and freezes); `RecordSimilarity.configuration`;
  `RecordSimilarity.reset!`. Precedence: per-client overrides, then the `configure` block, then the environment,
  then the defaults.
- Produces: `lib/record_similarity/errors.rb` with `RecordSimilarity::Error < StandardError` and
  `RecordSimilarity::ConfigurationError < Error`; Task 5 adds the call errors to the same file.

- [ ] **Step 1: Write the failing tests**

```ruby
it "reads the address, the transport security, the default deadline, and the attempts from the environment" do
  config = described_class.from_env("RECORD_SIMILARITY_ADDRESS" => "sim:50051", "RECORD_SIMILARITY_TLS" => "system",
    "RECORD_SIMILARITY_DEADLINE" => "0.75", "RECORD_SIMILARITY_MAX_ATTEMPTS" => "5")
  expect([config.address, config.tls, config.deadlines.default, config.retry_policy.max_attempts])
    .to eq(["sim:50051", :system, 0.75, 5])
end

it "lets a configure block win over the environment and an override win over both" do ... end
it "is frozen once built, and with returns a changed copy without touching the original" do ... end
it "never retries an import, whatever the policy says" do
  expect(described_class.new.retry_policy.with(disabled_for: []).retries?(:import)).to be(false)
end
it "refuses a deadline that is not a positive finite number, naming the call" do
  expect { described_class.new.with(deadlines: { evaluate: 0 }).validate! }
    .to raise_error(RecordSimilarity::ConfigurationError, /deadlines.evaluate/)
end
it "refuses metadata keys gRPC would refuse: upper case, a grpc- prefix, or characters outside a-z 0-9 - _ ." do ... end
it "refuses a parse batch size above the server's limit of 1000" do ... end
it "refuses trace propagation :always when OpenTelemetry is not loaded" do ... end
it "refuses an unknown transport security setting from the environment, naming the variable" do ... end
```

- [ ] **Step 2: Run and see them fail**

Run: `bundle exec rspec spec/configuration_spec.rb` Expected: FAIL with `uninitialized constant
RecordSimilarity::Configuration`.

- [ ] **Step 3: Implement the classes and the module methods listed under Interfaces**

`Deadlines`, `RetryPolicy`, and `TLS` are `Data` classes with keyword defaults; `Configuration` is a plain class
whose `freeze` freezes every nested hash and array. `with(deadlines: { evaluate: 1.0 })` merges into the existing
`Deadlines` rather than replacing it, and likewise for `retry_policy:`. Every message of `ConfigurationError` names
the attribute path (`retry_policy.multiplier`) and the value it refused.

- [ ] **Step 4: Run and see them pass**

Run: `bundle exec rspec spec/configuration_spec.rb` Expected: PASS.

- [ ] **Step 5: Commit** `git commit -m "Ruby client: configuration from the environment, a block, and overrides"`

---

### Task 3: What a caller sends

**Files:**
- Create: `lib/record_similarity/values.rb`, `lib/record_similarity/wire.rb` (the encoding half)
- Test: `spec/values_spec.rb`, `spec/wire_encode_spec.rb`

**Interfaces:**
- Produces: `Quantity = Data.define(:min, :max, :unit)` with `Quantity.single(value, unit)`, `Quantity.range(min,
  max, unit)`, `Quantity.coerce(value) -> Quantity` (accepts a `Quantity`, or a hash in the export format,
  `{value:, unit:}` or `{min:, max:, unit:}`, with string or symbol keys), and `#single? -> Boolean`.
- Produces: `Record = Data.define(:id, :brand_id, :fields, :quantities)` with keyword defaults `nil`, `nil`, `{}`,
  `{}`; the constructor turns keys into strings, leaves out `nil` values, coerces quantities, and freezes both
  hashes. `Original = Data.define(:fields, :quantities)` likewise. `ImportRecord = Data.define(:record, :anchor)`,
  `anchor` defaulting to `nil`.
- Produces: `Wire.record(record) -> Recordsimilarity::V1::Record`, `Wire.quantity(quantity) ->
  Recordsimilarity::V1::Quantity`, `Wire.original(original) -> Recordsimilarity::V1::Original`,
  `Wire.write_mode(symbol) -> Integer` for `:enforce`, `:dry_run`, `:force`.

- [ ] **Step 1: Write the failing tests**

```ruby
it "turns symbol keys into strings and leaves out nil values" do
  record = RecordSimilarity::Record.new(id: "1", fields: { name: "Blueberry Gummies", description: nil })
  expect(record.fields).to eq("name" => "Blueberry Gummies")
end

it "refuses a field whose value is not a string, naming the field, before anything is sent" do
  expect { RecordSimilarity::Record.new(fields: { name: 42 }) }.to raise_error(ArgumentError, /field `name`/)
end

it "sends non-ASCII text byte for byte" do
  wire = RecordSimilarity::Wire.record(RecordSimilarity::Record.new(fields: { name: "Café ™ \u{1F36C}" }))
  expect(wire.fields["name"].bytes).to eq("Café ™ \u{1F36C}".bytes)
end

it "reads a quantity in either form the export file uses" do
  quantity = RecordSimilarity::Quantity
  expect(quantity.coerce({ "value" => 3.5, "unit" => "g" })).to eq(quantity.single(3.5, "g"))
  expect(quantity.coerce({ min: 18, max: 22, unit: "%" })).to eq(quantity.range(18, 22, "%"))
end

it "refuses a quantity amount that is not a number, but leaves a negative or backwards one for the server to judge" do
  expect { RecordSimilarity::Quantity.single("3.5", "g") }.to raise_error(ArgumentError, /number/)
  expect(RecordSimilarity::Quantity.range(5, 1, "g").min).to eq(5.0)
end

it "refuses a write mode it does not know, listing the ones it does" do ... end
```

- [ ] **Step 2: Run and see them fail.** Run: `bundle exec rspec spec/values_spec.rb spec/wire_encode_spec.rb`
  Expected: FAIL with `uninitialized constant RecordSimilarity::Record`.

- [ ] **Step 3: Implement the value classes and the encoding half of `Wire` listed under Interfaces.** Amounts are
  stored as `Float`; an `Integer` or `Rational` is accepted and converted, anything else is refused.

- [ ] **Step 4: Run and see them pass.** Same command. Expected: PASS.

- [ ] **Step 5: Commit** `git commit -m "Ruby client: records and quantities, and their encoding"`

---

### Task 4: What a caller receives

**Files:**
- Create: `lib/record_similarity/results.rb`, `spec/support/messages.rb`
- Modify: `lib/record_similarity/wire.rb` (the decoding half)
- Test: `spec/results_spec.rb`, `spec/wire_decode_spec.rb`

`spec/support/messages.rb` holds the protobuf builders every later spec uses, each taking keyword overrides:
`accepted_pb(similarity:)`, `pb_rejection(codes: nil, raw_codes: nil, subjects: [], messages: nil)` (with
`reason_details` left out when `codes` and `raw_codes` are both `nil`), `description_pb`, and `describe_request`.

**Interfaces:**
- Produces, all `Data` classes, every optional proto field `nil` when absent (read with the generated `has_*?`), and
  every enum a symbol named by its proto name without the prefix, in lower case (`VERDICT_ACCEPTED` is `:accepted`,
  `REASON_CODE_BELOW_THRESHOLD` is `:below_threshold`), or `:unknown` for a number the client does not know, with
  that number kept in a `*_value` attribute:
  - `Evaluation(verdict, verdict_value, similarity, threshold, fields, anchor_similarity, stored, reasons, vector,
    revision, quantities, measure_changed)` with `#accepted?`, `#rejected?`, `#created?`, `#embedded?`, `#stored?`,
    `#field(name) -> FieldScore, nil`, `#quantity(name) -> QuantityScore, nil`.
  - `Reason(code, code_value, message, subject, value, limit)`, one per entry of `reasons`, zipped with
    `reason_details` by index; a reason with no detail (a server older than `reason_details`) has `code :unknown`.
  - `FieldScore(field, change, change_value, similarity, weight, below_floor)`,
    `QuantityScore(field, change, change_value, factor, zero_crossing, incomparable, previous_unit, unit,
    beyond_limit)`, `Neighbor(id, brand_id, similarity)`,
    `MatchResult(candidates, decision, decision_value, threshold)` with `#matched?`,
    `MatchCandidate(id, brand_id, similarity, search_similarity, fields, quantities)`,
    `ImportResult(index, id, outcome, outcome_value, status, message)` where `status` is a gRPC code symbol or
    `nil`, with `#created?`, `#exists?`, `#failed?`,
    `Description(model_fingerprint, dimension, composite_dimension, fields, threshold, anchor_threshold, quantities,
    reject_on_measure_change, match_threshold, match_overfetch, judging_digest)`,
    `FieldDescription(name, weight, required, reject_below)`,
    `QuantityDescription(name, reject_above_factor, reject_incomparable)`,
    `Conversion(dimension, to_dimension, converted)` with `#converted?`,
    `Unit(spellings, dimension, base_unit, factor)`,
    `ParsedAmount(text, quantity, problem, problem_value, dimension, normalized)` with `#amount?`.
- Produces: `Wire.evaluation(pb)`, `Wire.neighbors(pb)`, `Wire.match_result(pb)`, `Wire.import_result(pb)`,
  `Wire.description(pb)`, `Wire.quantity_scores(pb)`, `Wire.conversion(pb)`, `Wire.units(pb)`,
  `Wire.parsed_amounts(texts, pb)`, and `Wire.enum(value, prefix) -> [Symbol, Integer]`.

- [ ] **Step 1: Write the failing tests**

```ruby
it "decodes a rejection with its reasons as data, in the server's order" do
  evaluation = RecordSimilarity::Wire.evaluation(pb_rejection(codes: [:REASON_CODE_BELOW_THRESHOLD,
    :REASON_CODE_FIELD_BELOW_FLOOR], subjects: [nil, "name"]))
  expect(evaluation).to be_rejected
  expect(evaluation.reasons.map(&:code)).to eq(%i[below_threshold field_below_floor])
  expect(evaluation.reasons.last.subject).to eq("name")
end

it "keeps a reason code it does not know as unknown, with its number and its sentence" do
  reason = RecordSimilarity::Wire.evaluation(pb_rejection(raw_codes: [99], messages: ["a new rule"])).reasons.first
  expect([reason.code, reason.code_value, reason.message]).to eq([:unknown, 99, "a new rule"])
end

it "reads a rejection from a server older than reason_details as reasons with unknown codes" do ... end
it "leaves an optional number nil when the server did not send it, and keeps a zero it did send" do ... end
it "names the gRPC status of a failed import record and leaves it nil for one that was created" do ... end
it "pairs each parsed amount with the text it was read from" do ... end
```

- [ ] **Step 2: Run and see them fail.** Run: `bundle exec rspec spec/results_spec.rb spec/wire_decode_spec.rb`
  Expected: FAIL with `uninitialized constant RecordSimilarity::Evaluation`.

- [ ] **Step 3: Implement the result classes and the decoding half of `Wire` listed under Interfaces.** The
  generated Ruby code returns a known enum value as a symbol (`:VERDICT_ACCEPTED`) and an unknown one as an
  `Integer`; `Wire.enum` turns the first into `[:accepted, number]` by looking the number up with the enum module's
  `resolve`, and the second into `[:unknown, number]`. A `float` field is widened to a Ruby `Float` as it is, never
  rounded.

- [ ] **Step 4: Run and see them pass.** Expected: PASS.

- [ ] **Step 5: Commit** `git commit -m "Ruby client: results as plain values, and unknown enum values kept"`

---

### Task 5: Errors

**Files:**
- Modify: `lib/record_similarity/errors.rb`
- Test: `spec/errors_spec.rb`

**Interfaces:**
- Consumes: `Error` and `ConfigurationError` (Task 2).
- Produces: `CallError < Error` with
  `#code -> Symbol`, `#details -> String`, `#metadata -> Hash`, `#attempts -> Integer`, `#retryable? -> Boolean`;
  and one subclass of `CallError` per status, with the README's meaning in its YARD comment:
  `InvalidArgument` (3), `NotFound` (5), `FailedPrecondition` (9: a brand the request does not name, or a record
  written under another model or field set), `Overloaded` (8, `RESOURCE_EXHAUSTED`), `DeadlineExceeded` (4),
  `Conflict` (10, `ABORTED`), `Unavailable` (14), `Canceled` (1, `CANCELLED`), `Unimplemented` (12), `Internal` (13),
  and `UnknownStatus` for any other code. `retryable?` is true for `Overloaded`, `DeadlineExceeded`, `Conflict`,
  and `Unavailable`, as the README's "What to do" column says.
- Produces: `Errors.from_grpc(error, attempts:) -> CallError` from a `GRPC::BadStatus`, and
  `Errors.code_symbol(number) -> Symbol` (`:resource_exhausted`), used by `ImportResult#status` and `CallEvent`.

- [ ] **Step 1: Write the failing tests**

```ruby
it "maps each status the server documents to its own class, keeping the details and the attempts" do
  error = RecordSimilarity::Errors.from_grpc(GRPC::FailedPrecondition.new("belongs to brand 7"), attempts: 1)
  expect(error).to be_a(RecordSimilarity::FailedPrecondition)
  expect([error.code, error.details, error.attempts]).to eq([:failed_precondition, "belongs to brand 7", 1])
end

it "says only a full queue, a missed deadline, a conflict, and an unreachable store are worth retrying" do ... end
it "maps a status code it does not know to UnknownStatus rather than raising" do ... end
```

- [ ] **Step 2: Run and see them fail.** Expected: FAIL with `uninitialized constant RecordSimilarity::Errors`.
- [ ] **Step 3: Implement the hierarchy and the two module functions listed under Interfaces.**
- [ ] **Step 4: Run and see them pass.** Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "Ruby client: one error class for each status the server documents"`

---

### Task 6: Transport, trace propagation, and the fake server

**Files:**
- Create: `lib/record_similarity/transport.rb`, `lib/record_similarity/trace_propagation.rb`,
  `spec/support/fake_server.rb`
- Test: `spec/transport_spec.rb`, `spec/trace_propagation_spec.rb`

**Interfaces:**
- Consumes: `Configuration` (Task 2).
- Produces: `Transport.new(config, pid: -> { Process.pid })`, `#stub(service) -> GRPC::ClientStub` for `:records`,
  `:quantities`, and `:health`, and `#close -> nil`. Channel arguments are the defaults
  `{"grpc.enable_retries" => 0, "grpc.primary_user_agent" => "record_similarity-ruby/VERSION[ user_agent]",
  "grpc.max_receive_message_length" => 16_777_216}`, then `grpc.default_authority` when `authority` is set, then
  `config.channel_args` over all of them. `grpc.enable_retries` is off because the `Invoker` retries, and two layers
  of retries would multiply attempts.
- Produces: `TracePropagation < GRPC::ClientInterceptor`, which for all four call shapes injects the current
  OpenTelemetry context into the call's metadata with `OpenTelemetry.propagation.inject(metadata)`. The server
  reads the W3C `traceparent` (`crates/similarity-server/src/telemetry.rs:155`), so a request joins the caller's
  trace.
- Produces (tests only): `FakeServer.start { |script| } -> FakeServer` with `#address`, `#received -> Array<[method,
  request, metadata]>`, `#stop`; a script answers a call with a response, raises `GRPC::BadStatus` subclasses in
  sequence (`script.evaluate.fail_with(GRPC::Unavailable, times: 2).then_answer(response)`), or sleeps. The same
  file defines `client_for(server, **overrides) -> Client` and `invoker_for(server, sleeper:, jitter:) -> Invoker`
  for Tasks 7 to 10, each building a configuration whose `address` is the fake server's.

- [ ] **Step 1: Write the failing tests**

```ruby
it "builds its channel lazily and builds a new one in a forked process" do
  pid = 100
  transport = RecordSimilarity::Transport.new(config, pid: -> { pid })
  first = transport.stub(:records)
  expect(transport.stub(:records)).to equal(first)
  pid = 101
  expect(transport.stub(:records)).not_to equal(first)
end

it "sends the user agent and the authority it was configured with" do ... end   # via FakeServer metadata
it "lets configured channel arguments override its defaults" do ... end
it "uses the system's trusted roots for tls :system and the given certificates for a TLS value" do ... end
it "sends the caller's traceparent when OpenTelemetry has a current span" do ... end   # stubbed OpenTelemetry
it "sends no traceparent when trace propagation is :never" do ... end
it "runs configured interceptors after trace propagation, in the order given" do ... end
```

- [ ] **Step 2: Run and see them fail.** Expected: FAIL with `uninitialized constant RecordSimilarity::Transport`.
- [ ] **Step 3: Implement `Transport`, `TracePropagation`, and `FakeServer` as listed under Interfaces.** Guard the
  stub table with a `Mutex` and key it by pid. The fake server is a `GRPC::RpcServer` on `127.0.0.1:0` serving
  subclasses of the generated `Service` classes, started on a thread and stopped in an `after` hook.
- [ ] **Step 4: Run and see them pass.** Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "Ruby client: channels that survive a fork, and the caller's trace sent along"`

---

### Task 7: One call: deadlines, metadata, retries, and instrumentation

**Files:**
- Create: `lib/record_similarity/invoker.rb`, `lib/record_similarity/instrumentation.rb`
- Test: `spec/invoker_spec.rb`, `spec/instrumentation_spec.rb`

**Interfaces:**
- Consumes: `Configuration`, `Transport`, `Errors`.
- Produces: `CallEvent = Data.define(:service, :method, :attempt, :duration_s, :status, :retrying)`, where `status`
  is `:ok` or a code symbol and `retrying` says whether another attempt follows. It carries nothing a request held.
- Produces: `Instrumentation.publish(subscribers, event, logger:) -> nil`, which calls each subscriber and logs and
  swallows anything one raises, so that no subscriber can fail or delay a call beyond its own run time; and
  `Instrumentation::ActiveSupportNotifications`, a subscriber that publishes `call.record_similarity` with the event's
  attributes when `ActiveSupport::Notifications` is defined.
- Produces: `Invoker.new(config, transport, clock: Process.method(:clock_gettime), sleeper: Kernel.method(:sleep))`
  and `#unary(service, method, request, deadline: :default, metadata: {}, retries: true) -> protobuf response`,
  which raises `CallError`. `deadline:` is `:default` (from `Deadlines`), a number of seconds, a `Time`, or `nil`
  for none. The keyword is `retries:` because `retry` is a reserved word in Ruby.
- Produces: `#stream(service, method, requests, deadline:, metadata:) -> Enumerator` for `Import`, never retried.

- [ ] **Step 1: Write the failing tests**

```ruby
it "retries a status the policy names, with growing backoff, and returns the answer that finally came" do
  server = FakeServer.start { |s| s.describe.fail_with(GRPC::Unavailable, times: 2).then_answer(description_pb) }
  sleeps = []
  invoker = invoker_for(server, sleeper: ->(seconds) { sleeps << seconds }, jitter: :none)
  expect(invoker.unary(:records, :describe, describe_request)).to eq(description_pb)
  expect(sleeps).to eq([0.05, 0.1])
end

it "never starts an attempt or sleeps past the call's deadline, and raises the last error with its attempts" do
  server = FakeServer.start { |s| s.describe.fail_with(GRPC::Unavailable, times: 5) }
  invoker = invoker_for(server, sleeper: ->(seconds) { sleep(seconds) }, jitter: :none, max_attempts: 5,
    initial_backoff: 0.25, multiplier: 1.0)
  expect { invoker.unary(:records, :describe, describe_request, deadline: 0.3) }
    .to raise_error(RecordSimilarity::Unavailable) { |error| expect(error.attempts).to eq(2) }
end

it "does not retry a status the policy leaves out, such as INVALID_ARGUMENT" do ... end
it "does not retry a call given retries: false, or a call the policy disables" do ... end
it "merges static, provided, and per-call metadata, the call winning, with keys in lower case" do ... end
it "publishes one event per attempt, saying which will be retried, and none carries the request" do ... end
it "keeps calling when a subscriber raises, and logs the subscriber's error once" do ... end
it "logs a retry at warn with the method, attempt, status, and wait, and nothing from the request" do ... end
```

- [ ] **Step 2: Run and see them fail.** Expected: FAIL with `uninitialized constant RecordSimilarity::Invoker`.

- [ ] **Step 3: Implement `Invoker` and `Instrumentation` as listed under Interfaces.** The deadline is turned into
  an absolute monotonic time once, before the first attempt; each attempt is given what is left of it. Backoff for
  attempt `n` (from 1) is `min(max_backoff, initial_backoff * multiplier ** (n - 1))`, then jittered: `:full` draws
  uniformly from `0` to that, `:equal` from half of it to all of it, `:none` uses it as it is. A wait that would end
  past the deadline is not taken, and the last error is raised. Metadata keys are lowered before they are merged.

- [ ] **Step 4: Run and see them pass.** Expected: PASS.

- [ ] **Step 5: Commit** `git commit -m "Ruby client: one deadline across retries, and an event per attempt"`

---

### Task 8: The client: evaluate, find similar, delete, match, describe

**Files:**
- Create: `lib/record_similarity/client.rb`
- Modify: `lib/record_similarity.rb` (`RecordSimilarity.client`, memoized for the current configuration)
- Test: `spec/client_spec.rb`

**Interfaces:**
- Consumes: everything above.
- Produces: `Client.new(config = RecordSimilarity.configuration, **overrides)`, thread-safe, one per process
  recommended, and these methods, each also taking `deadline:`, `metadata:`, and `retries:` as in Task 7:
  - `#evaluate(record, mode: :enforce, threshold: nil, return_vector: false) -> Evaluation`
  - `#find_similar(id: nil, record: nil, brand_id: nil, limit: nil, min_similarity: nil) -> Array<Neighbor>`;
    exactly one of `id:` and `record:` (an `ArgumentError` otherwise, before anything is sent)
  - `#delete(id, brand_id: nil) -> Boolean`
  - `#match(menu_item, limit: nil, brand_id: nil, threshold: nil) -> MatchResult`
  - `#describe -> Description`
  - `#quantities -> Quantities` and `#health -> Health` (Task 10), `#close -> nil`
- Each method accepts a `Record` or anything `Record.new(**hash)` accepts, so `client.evaluate(id: "1",
  fields: { name: "..." })` works.

- [ ] **Step 1: Write the failing tests**, one per method against `FakeServer`, asserting both the request the
  server received and the value returned:

```ruby
it "sends a dry run with its record and returns the verdict as a value" do
  server = FakeServer.start { |s| s.evaluate.answer(accepted_pb(similarity: 0.97)) }
  evaluation = client_for(server).evaluate({ id: "8841207", brand_id: "5512", fields: { name: "Gummies" } },
    mode: :dry_run)
  expect(evaluation).to be_accepted
  expect(server.received.last[1].mode).to eq(:WRITE_MODE_DRY_RUN)
end

it "searches around a stored id or around a record, within a brand, and refuses both or neither" do ... end
it "says whether a delete removed anything" do ... end
it "sends a menu item under menu_item and reads the decision" do ... end
it "raises FailedPrecondition, not a generic error, for a record stored under another brand" do ... end
```

- [ ] **Step 2: Run and see them fail.** Expected: FAIL with `uninitialized constant RecordSimilarity::Client`.
- [ ] **Step 3: Implement the methods listed under Interfaces**, each one line of `Wire` encoding, one
  `Invoker#unary`, and one line of `Wire` decoding. Each carries a YARD `@example` and a `@raise` for every
  `CallError` the proto lists for that call.
- [ ] **Step 4: Run and see them pass.** Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "Ruby client: evaluate, find similar, delete, match, and describe"`

---

### Task 9: Import, from records or from an export file

**Files:**
- Create: `lib/record_similarity/import_summary.rb`
- Modify: `lib/record_similarity/client.rb` (`#import`, `#import_file`)
- Test: `spec/import_spec.rb`

**Interfaces:**
- Produces: `#import(records, deadline: :default, metadata: {}) { |result| } -> ImportSummary`, where `records` is
  any `Enumerable` of `ImportRecord`, `Record`, or export-format hashes, consumed lazily so that a catalog is never
  held in memory, and the block, when given, receives each `ImportResult` as it arrives.
- Produces: `#import_file(path, ...) -> ImportSummary` reading the export format of `docs/import-prompt.md` (one
  `{"id", "brand_id", "record", "anchor"}` object per line), which first reads every line and raises
  `ArgumentError` naming the line for one that is not valid JSON or has a top-level key outside those four, sending
  nothing, and then streams the file a second time.
- Produces: `ImportSummary(sent, created, exists, failed, failures, elapsed_s)` with `failures` an array of the
  failed `ImportResult`s, and `#ok? -> Boolean` (no failures).

- [ ] **Step 1: Write the failing tests**

```ruby
it "streams every record and tallies created, already stored, and failed, in the order they were sent" do ... end
it "yields each result as it arrives, before the stream ends" do ... end
it "keeps going after a record the server refuses, and names its status and sentence" do ... end
it "reads an enumerable lazily, taking no record before the stream asks for it" do ... end
it "refuses an export file with an unknown top-level key, naming the line, and sends nothing" do
  path = write_tmp(%({"id": "1", "record": {"name": "A"}}\n{"id": "2", "recrod": {"name": "B"}}\n))
  expect { client_for(server).import_file(path) }.to raise_error(ArgumentError, /line 2.*recrod/)
  expect(server.received).to be_empty
end
it "never retries an import, even for a status the policy would retry" do ... end
```

- [ ] **Step 2: Run and see them fail.** Expected: FAIL with `undefined method 'import'`.
- [ ] **Step 3: Implement `#import`, `#import_file`, and `ImportSummary` as listed under Interfaces**, through
  `Invoker#stream`.
- [ ] **Step 4: Run and see them pass.** Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "Ruby client: streaming import, from records or from an export file"`

---

### Task 10: Quantities and health

**Files:**
- Create: `lib/record_similarity/quantities.rb`, `lib/record_similarity/health.rb`
- Test: `spec/quantities_spec.rb`, `spec/health_spec.rb`

**Interfaces:**
- Produces: `Quantities` (from `client.quantities`) with `#compare(before:, after:, original: {}) ->
  Array<QuantityScore>`, `#convert(quantity, to: nil) -> Conversion`, `#units -> Array<Unit>`, and
  `#parse(*texts) -> Array<ParsedAmount>`, which splits the texts into calls of `parse_batch_size` and returns the
  answers in the order of the texts. A quantity argument is anything `Quantity.coerce` accepts.
- Produces: `Health` (from `client.health`) with `#status(service = :readiness) -> Symbol` (`:serving`,
  `:not_serving`, `:service_unknown`, or `:unknown`), where the service is `:liveness` (the empty name),
  `:readiness` (`recordsimilarity.v1.RecordSimilarity`), `:quantities` (`recordsimilarity.v1.Quantities`), or a
  string; `#live? -> Boolean`; `#ready? -> Boolean`. Health checks are never retried and default to a 1 second
  deadline, since a probe that waits is a wrong probe.

- [ ] **Step 1: Write the failing tests**

```ruby
it "splits 2,500 texts into calls of 1000, 1000, and 500 and returns the answers in the order given" do ... end
it "returns a conversion between units that do not convert as an answer, not an error" do ... end
it "asks the empty service name for liveness and the RecordSimilarity name for readiness" do ... end
it "reports not ready, rather than raising, when the server answers NOT_SERVING" do ... end
it "reports not live when the server cannot be reached within the deadline" do ... end
```

- [ ] **Step 2: Run and see them fail.** Expected: FAIL with `uninitialized constant RecordSimilarity::Quantities`.
- [ ] **Step 3: Implement both classes as listed under Interfaces.** `#live?` and `#ready?` return `false` for any
  `CallError` and never raise, so that they can be used directly in a probe or a circuit breaker.
- [ ] **Step 4: Run and see them pass.** Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "Ruby client: the Quantities service and the health service"`

---

### Task 11: Against the real server, and the documents

**Files:**
- Create: `spec/integration/server_spec.rb`, `clients/ruby/README.md`
- Modify: `justfile` (recipe `ruby-integration`), root `README.md` ("From Ruby" under "Making requests", and a row
  in "Project layout"), `CLAUDE.md` ("Workspace layout" and "Commands"), `docs/decisions.md` (D49),
  `docs/plans/README.md` (a row for this plan)

**Interfaces:**
- Consumes: the whole client, and a running `record-similarity serve --in-memory`.

- [ ] **Step 1: Write the integration spec**, tagged `integration`, reading the server's address from
  `RECORD_SIMILARITY_ADDRESS` and skipped when it is unset. It walks the API the way `tools/demo.py` does: `describe`
  returns the fingerprint and the four fields of `config.example.toml`; an `evaluate` creates `sku-1` under
  `brand-1`; the same record is accepted with `stored: false` at similarity 1.0; a different product is rejected with
  `:below_threshold` among its reason codes; `find_similar(record:, brand_id: "brand-1")` finds `sku-1` first; an
  `evaluate` naming `brand-2` raises `FailedPrecondition`; `import` of three records reports two created and one
  that exists; `quantities.parse("3.5g", "1/8 oz", "3,5 g")` gives two amounts and `:ambiguous_separator`;
  `health.ready?` is true; `delete("sku-1", brand_id: "brand-1")` is true and then false.

- [ ] **Step 2: Add `just ruby-integration`**, which starts `cargo run --release -q -p similarity-server -- serve
  --in-memory --config config.example.toml --listen 127.0.0.1:50061` in the background, waits until
  `health.ready?` is true (at most 60 seconds), runs `bundle exec rspec --tag integration` with
  `RECORD_SIMILARITY_ADDRESS=127.0.0.1:50061`, and stops the server whether or not the specs passed. Like the
  repository's other slow tests, it needs the model (`just fetch-model`, `just export-onnx`).

- [ ] **Step 3: Run it and see it pass.** Run: `just ruby-integration` Expected: every example passes.

- [ ] **Step 4: Write the documents.**
  - `clients/ruby/README.md`: installing from GitHub Packages (a `source "https://rubygems.pkg.github.com/OWNER" do
    gem "record_similarity", "~> 0.1" end` block in the Gemfile, and credentials given to Bundler with
    `bundle config set --global rubygems.pkg.github.com USERNAME:TOKEN` on a workstation or
    `BUNDLE_RUBYGEMS__PKG__GITHUB__COM` in CI, from a token with `read:packages`), configuring it in a Rails
    initializer, one example per call, the configuration table from Task 2, the error table from Task 5 with what to
    do about each, instrumentation, trace propagation, and forking servers. On forking: the client builds a new
    channel in a child process by itself, which is enough when the parent made no call before forking (the usual case
    for a Rails app that preloads); a parent that did make calls also needs the `grpc` gem's own fork support
    (`GRPC_ENABLE_FORK_SUPPORT=1` and its prefork and postfork hooks), whose names and behavior are checked against
    the installed gem's documentation before they are written down. Every example in the README is one the
    integration spec ran.
  - Root `README.md`: a "From Ruby" section after "From other languages" with one `evaluate` example and a link.
  - `CLAUDE.md`: `clients/ruby` in "Workspace layout" (what it is, that it is generated from the `.proto`, that it
    decides nothing the server decides), and `just ruby-ci`, `just ruby-proto`, `just ruby-integration` in
    "Commands", with the rule that a change to the `.proto` runs `just ruby-proto` in the same commit.
  - `docs/decisions.md`, D49: why a Ruby client lives in this repository (the callers are Ruby; the `.proto` is the
    source of truth and the drift check keeps the two together), why the generated code is checked in (the published
    gem carries it, and a review of a `.proto` change shows what it does to the client), why the client retries and
    gRPC's own retries are off, and why it copies no rule of judging. Note that this is a second language in a
    Rust-first repository (D13, D34), justified because a client belongs in its caller's language, and that nothing
    at run time of the server depends on it.
  - `docs/plans/README.md`: a row for plan 35.

- [ ] **Step 5: Run every check.** Run: `just ruby-ci && just ci`, then in `clients/ruby`
  `PATHS=../../README.md,../../docs/decisions.md,../../CLAUDE.md bundle exec rake lint:prose`. Expected: all pass,
  and the prose check finds nothing in the root documents either.

- [ ] **Step 6: Commit** `git commit -m "Ruby client: checked against the real server, and documented (D49)"`

---

### Task 12: Publishing to GitHub Packages

**Files:**
- Create: `.github/workflows/ruby-client-release.yml`, `lib/record_similarity/tasks/release.rb`
- Modify: `clients/ruby/Rakefile` (task `release:check_tag`), `clients/ruby/README.md` (a "Releasing" section)
- Test: `spec/tasks/release_spec.rb`

**Interfaces:**
- Consumes: `RecordSimilarity::VERSION` (Task 1).
- Produces: `RecordSimilarity::Tasks::Release.check_tag(tag) -> nil`, raising `ArgumentError` unless `tag` is
  `ruby-client-v` followed by exactly `VERSION`, and the rake task `release:check_tag[TAG]` that calls it.
- Produces: a workflow that runs on a pushed tag matching `ruby-client-v*`, and only then.

- [ ] **Step 1: Write the failing tests**

```ruby
it "accepts the tag of the version being released" do
  expect { described_class.check_tag("ruby-client-v#{RecordSimilarity::VERSION}") }.not_to raise_error
end

it "refuses a tag for another version or another component, naming both versions" do
  expect { described_class.check_tag("ruby-client-v9.9.9") }.to raise_error(ArgumentError, /9\.9\.9.*0\.1\.0/)
  expect { described_class.check_tag("v0.1.0") }.to raise_error(ArgumentError, /ruby-client-v/)
end
```

- [ ] **Step 2: Run them and see them fail.** Run: `bundle exec rspec spec/tasks/release_spec.rb` Expected: FAIL
  with `uninitialized constant RecordSimilarity::Tasks::Release`.

- [ ] **Step 3: Implement `Release.check_tag` and the workflow.** The workflow's job has `permissions: contents:
  read, packages: write`, sets up Ruby from `.ruby-version`, runs `bundle exec rake` and
  `bundle exec rake "release:check_tag[${{ github.ref_name }}]"` in `clients/ruby`, builds the gem with
  `gem build record_similarity.gemspec`, and pushes it with `gem push --key github --host
  https://rubygems.pkg.github.com/${{ github.repository_owner }} record_similarity-*.gem`, after writing
  `~/.gem/credentials` (mode `0600`) with `:github: Bearer ${{ secrets.GITHUB_TOKEN }}`. The host comes from
  `github.repository_owner` so that the workflow keeps working if the repository moves to another owner; the
  gemspec's `allowed_push_host` and `github_repo` then change with it, and a push to a host the gemspec does not
  allow fails loudly rather than publishing somewhere unintended.

- [ ] **Step 4: Run the tests and lint the workflow.** Run: `bundle exec rspec spec/tasks/release_spec.rb` and, if
  `actionlint` is installed, `actionlint .github/workflows/ruby-client-release.yml`. Expected: PASS, and no findings.
  The first real publish is the check of the push itself: tag `ruby-client-v0.1.0`, push the tag, and confirm the
  package appears under the owner's Packages with the repository linked.

- [ ] **Step 5: Commit** `git commit -m "Ruby client: published to GitHub Packages from a version tag"`

---

## Open questions for the owner

1. **Which GitHub owner publishes the gem.** The repository is `nater540/product-similarity`, a personal account,
   and a GitHub Packages gem belongs to the owner of the repository that publishes it. Applications in a company
   organization can read a package from a personal account only with a token that the account's owner grants, which
   is awkward in CI. If the company's gems live in its organization, the repository (or a mirror of `clients/ruby`)
   should move there before the first publish; `OWNER` in Task 1 is whichever it is.
2. **The default deadlines.** Two seconds for the calls that embed and one second for the rest are guesses that are
   easy to change per application; the README's `just load` figures (a median of 2 ms alone, 18 ms beside an import)
   say they are generous. If production measurements exist by then, use them.
