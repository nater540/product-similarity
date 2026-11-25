require "json"

require_relative "call_options"
require_relative "configuration"
require_relative "import_summary"
require_relative "health"
require_relative "invoker"
require_relative "quantities"
require_relative "transport"
require_relative "values"
require_relative "wire"

module RecordSimilarity
  # The record-similarity API. One client per process is enough: it builds its transport and invoker when it is made
  # (the channel itself connects on first use), and both are thread-safe, so the client is too.
  #
  # A call's deadline, its own headers, and whether it may be retried are not keywords of the call: {#with} returns a
  # client that applies them to every call made through it and shares this client's channel. Wherever a method takes a
  # record or a menu item, it accepts a {Record} or a Hash with the keys `Record.new` takes, written as symbols or
  # strings at the top level.
  class Client
    # @example A client for one server, with a longer default deadline
    #   client = RecordSimilarity::Client.new(address: "similarity.internal:50051", deadlines: { default: 10 })
    # @param config [Configuration] the configuration to start from
    # @param overrides [Hash{Symbol => Object}] settings to change for this client, as for {Configuration#with}
    # @raise [ConfigurationError] when an override is not a setting or the result is refused
    def initialize(config = RecordSimilarity.configuration, **overrides)
      @config = config.with(**overrides).validate!
      @transport = Transport.new(@config)
      @invoker = Invoker.new(@config, @transport)
      @options = CallOptions.new
    end

    # Returns a client that applies these options to every call made through it, its {#quantities} and {#health}
    # included. It shares this client's transport and invoker, so it opens no channel of its own and is cheap to make
    # for a single call. On a client that `with` returned, a keyword that is given replaces that option, one that is not
    # keeps it, and `metadata:` merges key by key with the new keys winning. `retries:` is ignored by the calls that are
    # never retried: {#import}, {#import_file}, and those of {#health}.
    #
    # @example A short deadline, and no retry
    #   client.with(deadline: 0.5, retries: false).evaluate(record)
    # @example A request id on every call made through one scope
    #   scoped = client.with(metadata: { "x-request-id" => request_id })
    #   scoped.quantities.parse("3.5 g")
    # @param deadline [:default, Numeric, Time, nil] `:default` for the configured deadline of each call, seconds from
    #   now, an instant, or `nil` for none; when not given, the receiver's (`:default` on a client made by `new`)
    # @param metadata [Hash{String, Symbol => String, Array<String>}] headers for every call, over those of the
    #   configuration and its provider, merged over the receiver's; keys are written in lower case
    # @param retries [Boolean] `false` to send each call once; when not given, the receiver's (`true` on a client made
    #   by `new`)
    # @return [Client] a client with these options that shares this one's transport and invoker
    # @raise [ArgumentError] naming the keyword, for a value of the wrong Ruby type or a metadata key that starts with
    #   `grpc-`, before anything is sent
    def with(deadline: CallOptions::KEEP, metadata: {}, retries: CallOptions::KEEP)
      dup.scope(@options.merge(deadline:, metadata:, retries:))
    end

    # Judges a record against its stored baseline, as the `Evaluate` call does.
    #
    # @example Check an edit without storing it
    #   verdict = client.evaluate({ id: "8841207", brand_id: "5512", fields: { name: "Gummies" } }, mode: :dry_run)
    #   verdict.accepted?
    # @param record [Record, Hash] the record
    # @param mode [Symbol] `:enforce`, `:dry_run`, or `:force`
    # @param threshold [Float, nil] replaces the server's similarity threshold for this call, sent only when given
    # @param return_vector [Boolean] whether the response carries the record's composite vector
    # @return [Evaluation] the verdict
    # @raise [ArgumentError] for an unknown mode or a Hash with an unknown key
    # @raise [InvalidArgument] for a record that does not fit the schema, or a mode the server does not know
    # @raise [FailedPrecondition] when the stored baseline is under another brand or another model or layout
    # @raise [Overloaded] when the embedding queue is full
    # @raise [Unavailable] when the vector store cannot be reached
    # @raise [Conflict] when another writer kept changing the record; nothing was written, and it may be sent again
    # @raise [DeadlineExceeded] when the deadline could not be met
    def evaluate(record, mode: :enforce, threshold: nil, return_vector: false)
      request = Recordsimilarity::V1::EvaluateRequest.new(record: Wire.record(record_from(record)),
                                                          mode: Wire.write_mode(mode), return_vector:)
      request.threshold = threshold if threshold
      Wire.evaluation(unary(:evaluate, request))
    end

    # Finds stored records similar to a stored id or to a record, most similar first.
    #
    # @example Around a stored record, within its brand
    #   client.find_similar(id: "8841207", brand_id: "5512", limit: 5)
    # @param id [String, nil] a stored record to search around
    # @param record [Record, Hash, nil] a record to search around, which is embedded and not stored
    # @param brand_id [String, nil] only records of this brand, sent only when given
    # @param limit [Integer, nil] how many neighbors, sent only when given (the server defaults to 10)
    # @param min_similarity [Float, nil] the lowest similarity returned, sent only when given
    # @return [Array<Neighbor>] the neighbors
    # @raise [ArgumentError] unless exactly one of `id:` and `record:` is given, before anything is sent
    # @raise [NotFound] when `id:` names no stored record
    # @raise [InvalidArgument] for a record that does not fit the schema, a `limit` above 100, or a `min_similarity`
    #   outside [-1, 1]
    # @raise [Overloaded] when the embedding queue is full
    # @raise [Unavailable] when the vector store cannot be reached
    # @raise [DeadlineExceeded] when the deadline could not be met
    def find_similar(id: nil, record: nil, brand_id: nil, limit: nil, min_similarity: nil)
      raise ArgumentError, "give exactly one of id: and record:" if id.nil? == record.nil?

      request = Recordsimilarity::V1::FindSimilarRequest.new
      id ? request.id = id : request.record = Wire.record(record_from(record))
      request.limit = limit if limit
      request.brand_id = brand_id if brand_id
      request.min_similarity = min_similarity if min_similarity
      Wire.neighbors(unary(:find_similar, request))
    end

    # Forgets a record, so that its next evaluation starts a new baseline.
    #
    # @example
    #   client.delete("8841207", brand_id: "5512") # => true
    # @param id [String] the record's id
    # @param brand_id [String, nil] the record's brand, which a record stored under one requires
    # @return [Boolean] whether there was a record to delete
    # @raise [FailedPrecondition] when the record is stored under a brand the request does not name
    # @raise [Conflict] when another writer kept changing the record
    # @raise [Unavailable] when the vector store cannot be reached
    # @raise [DeadlineExceeded] when the deadline could not be met
    def delete(id, brand_id: nil)
      request = Recordsimilarity::V1::DeleteRequest.new(id:)
      request.brand_id = brand_id if brand_id
      unary(:delete, request).deleted
    end

    # Finds the stored records a menu item describes, best first, and says whether the best is the same product. Nothing
    # is stored. The menu item must not carry an `id` or a `brand_id`; the server refuses one that does.
    #
    # @example
    #   result = client.match({ fields: { name: "Gummies 10pk" } }, limit: 3)
    #   result.decision
    # @param menu_item [Record, Hash] the menu item, under the schema's field and quantity names
    # @param limit [Integer, nil] how many candidates, sent only when given (the server defaults to 5)
    # @param brand_id [String, nil] only consider records of this brand, sent only when given
    # @param threshold [Float, nil] replaces the server's match threshold, sent only when given
    # @return [MatchResult] the candidates and the decision
    # @raise [ArgumentError] for a Hash with an unknown key
    # @raise [InvalidArgument] for a menu item that does not fit the schema or carries an id or brand, a limit above
    #   100, or a threshold outside [-1, 1]
    # @raise [Overloaded] when the embedding queue is full
    # @raise [Unavailable] when the vector store cannot be reached
    # @raise [DeadlineExceeded] when the deadline could not be met
    def match(menu_item, limit: nil, brand_id: nil, threshold: nil)
      request = Recordsimilarity::V1::MatchRequest.new(menu_item: Wire.record(record_from(menu_item)))
      request.limit = limit if limit
      request.brand_id = brand_id if brand_id
      request.threshold = threshold if threshold
      Wire.match_result(unary(:match, request))
    end

    # Reports the model, schema, and thresholds the server runs with.
    #
    # @example
    #   client.describe.model_fingerprint
    # @return [Description] the server's description
    # @raise [Unavailable] when the server cannot be reached
    # @raise [DeadlineExceeded] when the deadline could not be met
    def describe
      Wire.description(unary(:describe, Recordsimilarity::V1::DescribeRequest.new))
    end

    # Creates records the server does not hold yet, as one stream. A record already stored is left exactly as it is, so
    # an import is safe to run twice. The records are read lazily, one at a time as the stream asks, so a catalog is
    # never held in memory. An import is never retried, because a stream cannot be replayed, so it ignores the
    # `retries:` of {#with}. Its deadline is the configured `import` deadline, which is none unless one is set, or the
    # one given to {#with}.
    #
    # @example Load records and report what was refused
    #   summary = client.import(records) { |result| warn result.message if result.failed? }
    #   summary.ok?
    # @param records [Enumerable<ImportRecord, Record, Hash>] what to create; a Hash is one line of the export file
    #   (`id`, `brand_id`, `record`, and optionally `anchor`, written as symbols or strings)
    # @yieldparam result [ImportResult] each record's answer, as it arrives
    # @return [ImportSummary] the counts
    # @raise [ArgumentError] for an item of another kind, or a Hash that is not an export line, when the stream reaches
    #   it; the stream ends there, and the server keeps what it was already given
    # @raise [StandardError] whatever the Enumerable raises while it is read (an `IOError` from a database cursor, say),
    #   unchanged; the stream ends there too, and the server keeps what it was already given
    # @raise [Unavailable] when the server or its vector store cannot be reached
    # @raise [DeadlineExceeded] when the deadline could not be met
    def import(records, &)
      state = { stopped: false, refusal: nil }
      requests = import_requests(records, state)
      begin
        summary = tally(@invoker.stream(:records, :import, requests, **@options.to_h.except(:retries)), &)
      rescue CallError => e
        raise state[:refusal] || e
      ensure
        # shortcut: Invoker#stream has no way to cancel the call, so a caller that leaves early stops the request side
        # (the call then half-closes and ends); cancel the operation too if #stream ever exposes it.
        state[:stopped] = true
      end
      raise state[:refusal] if state[:refusal]

      summary
    end

    # Imports a file of the export format: one JSON object per line with the keys `id`, `brand_id`, `record`, and
    # optionally `anchor`. Blank lines are skipped. Every line is checked first, and nothing is sent if one is refused;
    # the file is then streamed, so it is never held in memory. Its deadline is the one {#import} has.
    #
    # @example
    #   client.import_file("export.ndjson").ok?
    # @param path [String] the file
    # @yieldparam result [ImportResult] each record's answer, as it arrives
    # @return [ImportSummary] the counts
    # @raise [ArgumentError] naming the line, for one that is not a JSON object, has no `record`, has a key other than
    #   the four, or holds a record the client refuses
    # @raise [Unavailable] when the server or its vector store cannot be reached
    # @raise [DeadlineExceeded] when the deadline could not be met
    def import_file(path, &)
      export_lines(path) { |line, number| export_entry(line, number) }
      lines = Enumerator.new { |out| export_lines(path) { |line, number| out << export_entry(line, number) } }
      import(lines, &)
    end

    # The `Quantities` service: comparing, converting, and reading amounts. It shares this client's channel and makes
    # its calls with this client's options (see {#with}).
    #
    # @example
    #   client.quantities.units
    # @return [Quantities] the same object on every call
    def quantities
      @quantities ||= Quantities.new(@invoker, @config, @options)
    end

    # The health service: liveness and readiness probes. It shares this client's channel and makes its calls with this
    # client's deadline and metadata (see {#with}); a check is never retried.
    #
    # @example
    #   client.health.ready?
    # @return [Health] the same object on every call
    def health
      @health ||= Health.new(@invoker, @options)
    end

    # Closes the channel. A client and every client that {#with} made from it share one transport, so closing any of
    # them closes it for all, the same as closing the original. A later call through any of them opens a new channel.
    #
    # @example
    #   client.close
    # @return [nil]
    def close
      @transport.close
      nil
    end

    protected

    # Gives a copy made by {#with} its options, and forgets the services the receiver memoized with its own.
    #
    # @param options [CallOptions] the copy's options
    # @return [Client] self
    def scope(options)
      @options = options
      @quantities = @health = nil
      self
    end

    private

    EXPORT_KEYS = %w[id brand_id record anchor].freeze
    private_constant :EXPORT_KEYS

    # The request side of an import. gRPC reads it on its own thread and would bury any error raised there (a refusal,
    # or one from the caller's Enumerable) as UnknownStatus, so the error ends the stream and is kept in `state` to be
    # raised unchanged on the caller's thread; `state[:stopped]` ends it early.
    def import_requests(records, state)
      Enumerator.new do |out|
        records.each_with_index do |item, index|
          break if state[:stopped]

          out << import_request(item, index)
        end
      rescue StandardError => e
        state[:refusal] = e
      end
    end

    # Reads the stream's answers once, which is the one call, counting them and handing each to the block.
    def tally(responses)
      started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      counts = Hash.new(0)
      failures = []
      responses.each do |response|
        result = Wire.import_result(response)
        counts[result.outcome] += 1
        failures << result if result.failed?
        yield result if block_given?
      end
      ImportSummary.new(sent: counts.values.sum, created: counts[:created], exists: counts[:exists],
                        failed: failures.size, failures: failures.freeze,
                        elapsed_s: Process.clock_gettime(Process::CLOCK_MONOTONIC) - started)
    end

    def import_request(item, index)
      import = case item
               when ImportRecord then item
               when Record then ImportRecord.new(record: item)
               when Hash then export_record(item)
               else
                 kinds = "an ImportRecord, a Record, or a Hash"
                 raise ArgumentError, "import item #{index} must be #{kinds}, got #{Normalize.a(item)}"
               end
      request = Recordsimilarity::V1::ImportRequest.new(record: Wire.record(import.record))
      request.anchor = Wire.original(import.anchor) if import.anchor
      request
    end

    # One export line as an ImportRecord. The line's `record` and `anchor` hold field values (strings) and quantities
    # (objects) side by side; the id and brand are the line's own.
    def export_record(line)
      line = line.transform_keys(&:to_s)
      unknown = line.keys - EXPORT_KEYS
      unless unknown.empty?
        raise ArgumentError, "unknown key `#{unknown.first}`; an export line has #{EXPORT_KEYS.join(', ')}"
      end
      raise ArgumentError, "an export line needs a `record` object" unless line["record"].is_a?(Hash)

      fields, quantities = split_values(line["record"])
      record = Record.new(id: line["id"], brand_id: line["brand_id"], fields:, quantities:)
      ImportRecord.new(record:, anchor: export_anchor(line["anchor"]))
    end

    def export_anchor(anchor)
      return if anchor.nil?
      raise ArgumentError, "`anchor` must be an object" unless anchor.is_a?(Hash)

      fields, quantities = split_values(anchor)
      Original.new(fields:, quantities:)
    end

    def split_values(values)
      quantities, fields = values.partition { |_name, value| value.is_a?(Hash) }.map(&:to_h)
      [fields, quantities]
    end

    # Yields each non-blank line of the file with its 1-based number.
    def export_lines(path)
      File.foreach(path).with_index(1) { |line, number| yield line, number unless line.strip.empty? }
    end

    def export_entry(line, number)
      parsed = JSON.parse(line)
      raise ArgumentError, "an export line must be a JSON object" unless parsed.is_a?(Hash)

      export_record(parsed)
    rescue JSON::ParserError
      raise ArgumentError, "line #{number}: not valid JSON"
    rescue ArgumentError => e
      raise ArgumentError, "line #{number}: #{e.message}"
    end

    def unary(method, request) = @invoker.unary(:records, method, request, **@options.to_h)

    # The one place a Hash becomes a Record, so string keys at the top level work everywhere.
    def record_from(value)
      case value
      when Record then value
      when Hash then Record.new(**value.transform_keys(&:to_sym))
      else raise ArgumentError, "a record must be a RecordSimilarity::Record or a Hash, got #{Normalize.a(value)}"
      end
    end
  end
end
