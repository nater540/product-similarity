# record_similarity

A Ruby client for the record-similarity gRPC server: every call of the `RecordSimilarity` and `Quantities` services
and the health service, with typed values in and out, deadlines, retries, instrumentation, and trace propagation, so
that a Ruby application can check edits and new products without touching protobuf. It decides nothing the server
decides: it checks that a value has the right Ruby type and leaves every rule of judging (which fields exist, which
are required, which units convert) to the server, so an answer from this client is always the server's answer.

The code under `lib/record_similarity/generated` is generated from the server's `.proto`
(`crates/similarity-proto/proto/recordsimilarity/v1/similarity.proto`) with `rake proto:generate`, and is checked in.
The server's [README](../../README.md) is where the behavior of each call is described; this file is about calling it
from Ruby.

## Installing

The gem is published to GitHub Packages and never to rubygems.org. In the application's `Gemfile`:

```ruby
source "https://rubygems.pkg.github.com/nater540" do
  gem "record_similarity", "~> 0.1"
end
```

Bundler needs a GitHub token with the `read:packages` scope to read the package. On a workstation, give it once:

```sh
bundle config set --global rubygems.pkg.github.com USERNAME:TOKEN
```

In CI, set the environment variable `BUNDLE_RUBYGEMS__PKG__GITHUB__COM` to `USERNAME:TOKEN` instead. The gem needs Ruby
3.4 or later, and depends on `grpc` and `google-protobuf` and nothing else.

## Configuring

`RecordSimilarity.configure` builds a configuration from the `RECORD_SIMILARITY_*` environment variables, hands it to
the block for changes, and then validates and freezes it, so a mistake fails when the application boots and not on its
first call. In a Rails application this is an initializer:

```ruby
# config/initializers/record_similarity.rb
RecordSimilarity.configure do |config|
  config.instrumentation << RecordSimilarity::Instrumentation::ActiveSupportNotifications
end
```

`RecordSimilarity.client` then returns one client for the process, made on first use and thread-safe, which is all an
application needs. A client of its own, for a second server or with other settings, is
`RecordSimilarity::Client.new(address: "...", deadlines: { default: 10 })`: its keywords are settings changed over the
configured ones, and `deadlines` and `retry_policy` given as a Hash are merged into the current values.
`RecordSimilarity.reset!` forgets the configuration and closes the process's client.

The environment variables are read first, so the block and a client's own settings win over them:

| Variable | Setting |
|---|---|
| `RECORD_SIMILARITY_ADDRESS` | `address` |
| `RECORD_SIMILARITY_TLS` | `tls`: `insecure` or `system` |
| `RECORD_SIMILARITY_DEADLINE` | `deadlines.default`, in seconds |
| `RECORD_SIMILARITY_MAX_ATTEMPTS` | `retry_policy.max_attempts` |

### Settings

| Setting | Default | What it is |
|---|---|---|
| `address` | `"127.0.0.1:50051"` | Any gRPC target: `host:port`, `dns:///host:port`, or `unix:/path`. |
| `tls` | `:insecure` | `:insecure`, `:system` (the system's roots), or a `RecordSimilarity::TLS` with PEM text for roots and, for mutual TLS, a key and a certificate chain. The server itself speaks plaintext, so TLS is for a proxy or a mesh in front of it. |
| `authority` | `nil` | Sent as `grpc.default_authority`, for a mesh or a proxy that routes by it. |
| `deadlines` | below | How long each call may take, in seconds. |
| `retry_policy` | below | When and how a failed call is tried again, including which status codes (`retryable_codes`) and which calls (`disabled_for`), by the names below. |
| `metadata` | `{}` | Headers sent with every call. Keys are lower case (`a-z`, `0-9`, `-`, `_`, `.`) and never start with `grpc-`, and values are Strings or Arrays of Strings; anything else is refused when the configuration is validated. A `metadata:` key given to `client.with` that starts with `grpc-` raises `ArgumentError` there, before anything is sent. |
| `metadata_provider` | `nil` | `->(method) { Hash }`, called for each call to add headers such as a request id. |
| `channel_args` | `{}` | Merged over the client's own channel arguments. |
| `interceptors` | `[]` | `GRPC::ClientInterceptor` instances, run after trace propagation. |
| `trace_propagation` | `:auto` | `:auto` (when OpenTelemetry is loaded), `:always`, or `:never`; see [Trace propagation](#trace-propagation). |
| `instrumentation` | `[]` | Callables that receive a `RecordSimilarity::CallEvent` for each attempt of each call. |
| `logger` | `nil` | A `Logger`, which is told about each retry at `warn` and about a subscriber that raised. |
| `user_agent` | `nil` | Appended to `record_similarity-ruby/VERSION` in the user agent the server sees. |
| `parse_batch_size` | `1000` | Texts in one `Parse` call, from 1 to 1000 (the server's limit). |

The deadlines are 2 seconds for the calls that embed or write (`evaluate`, `find_similar`, `delete`, `match`) and for
`describe`, 1 second for the `Quantities` calls (`compare`, `convert`, `list_units`, `parse`) and for `health`, and 5
seconds (`default`) for a call given none of its own. `import` has none, because one stream can carry a whole catalog.

The retry policy sends a call at most 3 times (`max_attempts`), waiting a random time up to 0.05 seconds before the
second attempt and up to twice as long before each attempt after that, never more than 1 second (`initial_backoff`,
`multiplier`, `max_backoff`, and `jitter: :full`; `:equal` and `:none` are the other jitters). Only
`resource_exhausted`, `unavailable`, `aborted`, and `deadline_exceeded` are tried again (`retryable_codes`), and only
while the call's deadline leaves time for another attempt. An import and a health check are never retried, and
`disabled_for: [:evaluate]` turns retries off for the calls it names. `retryable_codes` are Symbols of gRPC's
lower-case status names (`:unavailable`, never the String `"unavailable"`), and `disabled_for` takes the names the
deadlines use: `:evaluate`, `:find_similar`, `:delete`, `:import`, `:match`, `:describe`, `:compare`, `:convert`,
`:list_units` (the `units` call), `:parse`, and `:health`. Any other value of either is refused when the
configuration is validated, since it would silently match nothing. A deadline covers a whole call, its retries
included, except that `parse` with more texts than `parse_batch_size` sends them in several calls and gives each call
the deadline.

A call's deadline, its own headers, and whether it may be retried are not keywords of the call. Instead, `client.with`
returns a client that applies them, as `deadline:`, `metadata:`, and `retries:`, to every call made through it, its
`quantities` and `health` included, and that shares the receiver's channel, so it opens no connection of its own and is
cheap to make for a single call. `deadline:` is `:default` for the configured deadline, a number of seconds from now, a
`Time`, or `nil` for none; `metadata:` is headers sent over the configured ones; and `retries: false` sends each call
once. Calling `with` on a client that `with` returned keeps every option it is not given and merges `metadata:` key by
key, the new keys winning. A value of the wrong Ruby type raises `ArgumentError` at the `with`, naming the keyword,
before anything is sent. `retries:` is ignored by the calls that are never retried, which are `import`, `import_file`,
and those of the health service. A client that `with` returned shares its channel with the client it came from, so
closing either closes it for both, and a client made by `new` or `RecordSimilarity.client` uses the defaults, which are
the configured deadlines and retry policy.

## Calls

Each example here is a call that `spec/integration/server_spec.rb` makes against a real server (`just
ruby-integration` from the repository's root), which starts empty and serves `config.example.toml`. Where `evaluate`,
`find_similar`, or `match` takes a record or a menu item, it is a `RecordSimilarity::Record` or a Hash with the keys
`Record.new` takes (`id`, `brand_id`, `fields`, `quantities`); `import` reads a Hash differently, as below. A
quantity is a `RecordSimilarity::Quantity` or a Hash with `value` and `unit`, or `min`, `max`, and `unit`. Every
answer is an immutable value (`Data`) with predicates such as `accepted?`.

```ruby
client = RecordSimilarity.client

client.describe.fields.map(&:name) # => ["brand", "category", "description", "name"]
```

A deadline, headers, or no retries for some calls come from `with`, as under [Configuring](#configuring):

```ruby
client.with(deadline: 1, retries: false).describe.fields.size      # => 4
client.with(metadata: { "x-request-id" => "req-1" }).health.ready? # => true
```

`evaluate` judges a record against its stored baseline. The first time it sees an id it stores the record as that
baseline; the same record again is accepted at similarity 1.0 and not stored, since nothing changed; and another
product under the same id is rejected, and the baseline is left as it was.

```ruby
cartridge = {
  id: "sku-1",
  brand_id: "brand-1",
  fields: {
    name: "Blue Dream Live Resin Cartridge 1g",
    category: "Vape Pens > Cartridges",
    brand: "Tidewater Extracts",
    description: "A one gram 510-thread cartridge of Blue Dream live resin, a sativa with notes of blueberry and sweet herbs."
  },
  quantities: { weight_per_item: { value: 1, unit: "g" } }
}

client.evaluate(cartridge).verdict # => :created
client.evaluate(cartridge).verdict # => :accepted

gummies = {
  fields: {
    name: "Watermelon Gummies 100mg",
    category: "Edibles > Gummies",
    brand: "Tidewater Extracts",
    description: "20 vegan fruit gummies with a ripe watermelon flavor. 5mg THC per piece."
  }
}

verdict = client.evaluate(cartridge.merge(gummies))
verdict.rejected?                                      # => true
verdict.reasons.map(&:code).include?(:below_threshold) # => true
verdict.stored?                                        # => false

client.evaluate(cartridge, mode: :dry_run).revision # => 1
```

`mode:` is `:enforce` (the default), `:dry_run` (never writes), or `:force` (always writes, and makes this revision
the new anchor). A record that names a brand other than the one it is stored under is refused:

```ruby
client.evaluate(cartridge.merge(brand_id: "brand-2")) # raises RecordSimilarity::FailedPrecondition
```

`find_similar` searches around a stored id (`id:`) or a record that is embedded and not stored (`record:`), most
similar first:

```ruby
client.find_similar(record: cartridge.slice(:fields, :quantities), brand_id: "brand-1").first.id # => "sku-1"
```

`import` creates the records the server does not hold yet, as one stream, and leaves one that is stored exactly as it
is, so it is safe to run twice. It reads the records lazily, hands each answer to the block as it arrives, and returns
the counts. It is never retried, because a stream cannot be replayed. It takes a `RecordSimilarity::Record`, a
`RecordSimilarity::ImportRecord` (a record with the anchor to store with it), or a Hash that is one line of the export
format (`id`, `brand_id`, `record`, and optionally `anchor`, as `import_file` reads below). A Hash shaped like a record
is refused, because `fields` is not a key of an export line, so records held as Hashes are made into `Record`s first,
as here. An error that the records themselves raise while they are read, such as an `IOError` from a database cursor,
ends the stream and is raised unchanged once the server has answered the records sent before it.

```ruby
records = %w[sku-1 sku-2 sku-3].map { |id| RecordSimilarity::Record.new(**cartridge, id:) }
results = []
summary = client.import(records) { |result| results << result }
[summary.created, summary.exists, summary.failed] # => [2, 1, 0]
results.map(&:outcome)                            # => [:exists, :created, :created]
```

`import_file` streams a file of the server's export format, one JSON object to a line with the keys `id`, `brand_id`,
`record`, and optionally `anchor`, after checking every line first, so that nothing is sent if one is refused:

```ruby
# export.ndjson holds the line
# {"id":"sku-4","brand_id":"brand-1","record":{"name":"Blue Dream Distillate Cartridge 0.5g","category":"Vape Pens > Cartridges","weight_per_item":{"value":0.5,"unit":"g"}}}
client.import_file("export.ndjson").created # => 1
```

`match` ranks the stored records a menu item describes, best first, and stores nothing. The menu item carries no `id`
and no `brand_id`. With no match threshold configured, as in `config.example.toml`, it ranks and decides nothing:

```ruby
result = client.match({ fields: { name: "Blue Dream Live Resin Cart 1g", category: "Vape Pens > Cartridges" } },
                      limit: 3)
result.candidates.size # => 3
result.decision        # => :not_judged
```

The `Quantities` service compares, converts, and reads amounts. It touches no record and no model, so it answers while
the rest of the API is not ready. `parse` reads each text whole or refuses it with a reason, and never guesses:

```ruby
parsed = client.quantities.parse("3.5g", "1/8 oz", "3,5 g")
parsed.map(&:amount?)  # => [true, true, false]
parsed.last.problem    # => :ambiguous_separator

scores = client.quantities.compare(before: { weight_per_item: { value: 3.5, unit: "g" } },
                                   after: { weight_per_item: { value: 7, unit: "g" } })
scores.map { |score| [score.field, score.change, score.factor] } # => [["weight_per_item", :modified, 2.0]]

ounces = client.quantities.convert({ value: 28, unit: "g" }, to: "oz")
ounces.converted.unit                                                    # => "oz"
client.quantities.convert({ value: 28, unit: "g" }, to: "ml").converted? # => false

client.quantities.units.find { |unit| unit.spellings.include?("g") }.base_unit # => "mg"
```

Units that do not measure the same thing are an answer, a `Conversion` with no `converted`, and not an error.

The health service answers liveness (the process runs) and readiness (the model and the store are working). `live?`
and `ready?` return `false` for any call that fails, such as one the server does not answer, rather than raising (an
error before the call, such as `RecordSimilarity::ForkError`, is still raised); `status` returns `:serving`,
`:not_serving`, `:service_unknown`, or `:unknown`.

```ruby
client.health.live?               # => true
client.health.ready?              # => true
client.health.status(:quantities) # => :serving
```

`delete` forgets a record, so that its next evaluation starts a new baseline, and says whether there was one:

```ruby
client.delete("sku-1", brand_id: "brand-1") # => true
client.delete("sku-1", brand_id: "brand-1") # => false
```

`client.close` closes the channel, and a later call opens a new one.

## Errors

Every error the gem raises on purpose is a `RecordSimilarity::Error`. An error the server answered with is a
`RecordSimilarity::CallError`, which keeps the status's `code` (such as `:resource_exhausted`), the server's
`details`, its trailing `metadata`, and how many `attempts` were made, and says whether the same request may succeed
when it is sent again (`retryable?`). Nothing is written when the server answers with an error. A deadline that ran
out on the caller's side is the exception: the request may have been written before it was given up, as the
`DeadlineExceeded` and `Canceled` rows say.

| Class | Status | When | What to do |
|---|---|---|---|
| `InvalidArgument` | `INVALID_ARGUMENT` | The record does not fit the schema, a parameter is out of range, or the server does not know the `mode`. | Fix the request. Retrying will not help. |
| `NotFound` | `NOT_FOUND` | `find_similar` was given an id that is not stored. | |
| `FailedPrecondition` | `FAILED_PRECONDITION` | The stored record belongs to a brand the request does not name (another, or none), or was written under another model or field set. | Send the record's brand, or re-index. |
| `Overloaded` | `RESOURCE_EXHAUSTED` | The server's embedding queue is full. | Retried with backoff; if it is raised, the attempts ran out. |
| `DeadlineExceeded` | `DEADLINE_EXCEEDED` | Either the server could tell the deadline would not be met, and embedded nothing for the request, or the deadline ran out while the client waited, which `grpc` reports in the same way; then a write may already have been stored. | Retried with backoff, as for a full queue, while the deadline leaves time. When it is raised, send the same request again: a write that was stored is judged against itself and not stored twice. |
| `Conflict` | `ABORTED` | Another writer changed the record each time the request judged it and went to write. | Retried; send the request again as it is. |
| `Unavailable` | `UNAVAILABLE` | The server or its vector store cannot be reached. | Retried with backoff. |
| `Canceled` | `CANCELLED` | The call ended before it was answered, because its deadline ran out or the caller hung up. A write may or may not have been stored. | Send the same request again; it is not retried for you. |
| `Unimplemented` | `UNIMPLEMENTED` | The server does not know the call, which usually means a client newer than the server. | Upgrade the server. |
| `Internal` | `INTERNAL` | The server failed in a way the API does not document. | Report it with the details. |
| `UnknownStatus` | any other | A status the client has no class for, such as one a newer server adds. | Read its `code`. |

Three errors are raised before anything is sent. `ArgumentError` is a value of the wrong Ruby type, such as a Hash
with an unknown key or `find_similar` given both `id:` and `record:`. `RecordSimilarity::ConfigurationError` is a
setting that was refused, and names the setting and its value. `RecordSimilarity::ForkError` is described under
[Forking servers](#forking-servers).

## Instrumentation

Each callable in `instrumentation` is called with a `RecordSimilarity::CallEvent` for every attempt of every call: its
`service` (`:records`, `:quantities`, or `:health`), its `method` (such as `:evaluate`, or `:check` for health), the
`attempt` from 1, `duration_s`, the `status` (`:ok` or the error's code), and whether another attempt follows
(`retrying`). An event carries nothing a request held: no record text, no brand id, and no score. A subscriber that
raises is logged once to `logger` and stops neither the other subscribers nor the call.

```ruby
events = []
RecordSimilarity.configure do |config|
  config.instrumentation << RecordSimilarity::Instrumentation::ActiveSupportNotifications
  config.instrumentation << ->(event) { events << event }
end
```

`RecordSimilarity::Instrumentation::ActiveSupportNotifications` publishes each event to `ActiveSupport::Notifications`
as `call.record_similarity`, with the event's attributes as the payload, and does nothing when ActiveSupport is not
loaded. The gem never requires ActiveSupport itself.

## Trace propagation

When the application has loaded OpenTelemetry, the client sends the current trace context with every call as W3C
`traceparent` metadata, so that the server's span for the request joins the caller's trace (the server's traces are
described in its README, under "Telemetry"). That is `trace_propagation: :auto`, the default. `:always` refuses a
configuration when OpenTelemetry is not loaded, and `:never` sends nothing. The gem never requires OpenTelemetry
itself.

## Forking servers

A gRPC channel does not survive a fork, so the client builds its channel lazily, on the first call in a process, and
a child process builds a channel of its own. That is enough when the parent made no call before forking, which is the
usual case for a Rails application under Puma or Unicorn that preloads: the initializer configures the client, and
the first call happens in a worker.

A process that did make a call and then forks gets `RecordSimilarity::ForkError` in the child, because the `grpc` gem
refuses to build a channel in the child of a process that had one, unless its own fork support is set up. That needs
`GRPC_ENABLE_FORK_SUPPORT=1` in the environment (it works on Linux only), with `GRPC.prefork` called in the parent
just before the fork, then `GRPC.postfork_child` in the child and `GRPC.postfork_parent` in the parent. `grpc`
requires `GRPC.prefork` and the fork to happen on the thread that first used gRPC, and refuses them while a thread is
in a bidirectional stream (an import is one). Making the first call after the fork is simpler.

## Development

The gem is developed in this directory with Ruby 3.4.13 (`.ruby-version`). From the repository's root:

- `just ruby-ci` runs everything the client's CI job runs: RuboCop, the specs, the check that YARD documents every
  public class and method, the check that the generated code is current, and the prose check (US English, and no em
  or en dashes).
- `just ruby-proto` generates the code again after a change to the `.proto`, and belongs in the same commit as that
  change.
- `just ruby-integration` starts a server with `serve --in-memory`, which keeps its records in memory and needs no
  Qdrant, runs the specs tagged `integration` against it, and stops it. It needs the model: `just fetch-model`, then `just export-onnx`.

## Releasing

A release is a version tag. Raise `VERSION` in `lib/record_similarity/version.rb`, commit it, tag that commit
`ruby-client-vX.Y.Z` (the version with the prefix), and push the tag. The workflow `ruby-client-release.yml` runs only
for tags that start with `ruby-client-v`, so the other components' tags never trigger it. It runs the same checks as
CI (`bundle exec rake`), then `rake "release:check_tag[TAG]"`, which fails the run unless the tag is exactly
`ruby-client-v` plus `VERSION`, so a tag cannot publish a gem that says another version. Only then does it build the
gem and push it to `https://rubygems.pkg.github.com/<repository owner>`, with the workflow's own `GITHUB_TOKEN`
(`packages: write`); the gemspec's `allowed_push_host` makes a push to any other host fail instead of publishing
somewhere unintended. A version that was already published cannot be pushed again, so a mistake is fixed with a new
version.
