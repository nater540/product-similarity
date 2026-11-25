require_relative "configuration"
require_relative "invoker"
require_relative "transport"
require_relative "values"
require_relative "wire"

module RecordSimilarity
  # The record-similarity API. One client per process is enough: it builds its transport and invoker when it is made
  # (the channel itself connects on first use), and both are thread-safe, so the client is too.
  #
  # Every call takes the keywords `deadline:`, `metadata:`, and `retries:`, as {Invoker#unary} does. Wherever a method
  # takes a record or a menu item, it accepts a {Record} or a Hash with the keys `Record.new` takes, written as symbols
  # or strings at the top level.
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
    # @param deadline [:default, Numeric, Time, nil] the configured default, seconds from now, an instant, or none
    # @param metadata [Hash] headers for this call, over those of the configuration and its provider
    # @param retries [Boolean] whether this call may be retried at all
    # @return [Evaluation] the verdict
    # @raise [ArgumentError] for an unknown mode or a Hash with an unknown key
    # @raise [InvalidArgument] for a record that does not fit the schema, or a mode the server does not know
    # @raise [FailedPrecondition] when the stored baseline is under another brand or another model or layout
    # @raise [Overloaded] when the embedding queue is full
    # @raise [Unavailable] when the vector store cannot be reached
    # @raise [Conflict] when another writer kept changing the record; nothing was written, and it may be sent again
    # @raise [DeadlineExceeded] when the deadline could not be met
    def evaluate(record, mode: :enforce, threshold: nil, return_vector: false,
                 deadline: :default, metadata: {}, retries: true)
      request = Recordsimilarity::V1::EvaluateRequest.new(record: Wire.record(record_from(record)),
                                                          mode: Wire.write_mode(mode), return_vector:)
      request.threshold = threshold if threshold
      Wire.evaluation(@invoker.unary(:records, :evaluate, request, deadline:, metadata:, retries:))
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
    # @param deadline [:default, Numeric, Time, nil] the configured default, seconds from now, an instant, or none
    # @param metadata [Hash] headers for this call, over those of the configuration and its provider
    # @param retries [Boolean] whether this call may be retried at all
    # @return [Array<Neighbor>] the neighbors
    # @raise [ArgumentError] unless exactly one of `id:` and `record:` is given, before anything is sent
    # @raise [NotFound] when `id:` names no stored record
    # @raise [InvalidArgument] for a record that does not fit the schema, a `limit` above 100, or a `min_similarity`
    #   outside [-1, 1]
    # @raise [Overloaded] when the embedding queue is full
    # @raise [Unavailable] when the vector store cannot be reached
    # @raise [DeadlineExceeded] when the deadline could not be met
    def find_similar(id: nil, record: nil, brand_id: nil, limit: nil, min_similarity: nil,
                     deadline: :default, metadata: {}, retries: true)
      raise ArgumentError, "give exactly one of id: and record:" if id.nil? == record.nil?

      request = Recordsimilarity::V1::FindSimilarRequest.new
      id ? request.id = id : request.record = Wire.record(record_from(record))
      request.limit = limit if limit
      request.brand_id = brand_id if brand_id
      request.min_similarity = min_similarity if min_similarity
      Wire.neighbors(@invoker.unary(:records, :find_similar, request, deadline:, metadata:, retries:))
    end

    # Forgets a record, so that its next evaluation starts a new baseline.
    #
    # @example
    #   client.delete("8841207", brand_id: "5512") # => true
    # @param id [String] the record's id
    # @param brand_id [String, nil] the record's brand, which a record stored under one requires
    # @param deadline [:default, Numeric, Time, nil] the configured default, seconds from now, an instant, or none
    # @param metadata [Hash] headers for this call, over those of the configuration and its provider
    # @param retries [Boolean] whether this call may be retried at all
    # @return [Boolean] whether there was a record to delete
    # @raise [FailedPrecondition] when the record is stored under a brand the request does not name
    # @raise [Conflict] when another writer kept changing the record
    # @raise [Unavailable] when the vector store cannot be reached
    # @raise [DeadlineExceeded] when the deadline could not be met
    def delete(id, brand_id: nil, deadline: :default, metadata: {}, retries: true)
      request = Recordsimilarity::V1::DeleteRequest.new(id:)
      request.brand_id = brand_id if brand_id
      @invoker.unary(:records, :delete, request, deadline:, metadata:, retries:).deleted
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
    # @param deadline [:default, Numeric, Time, nil] the configured default, seconds from now, an instant, or none
    # @param metadata [Hash] headers for this call, over those of the configuration and its provider
    # @param retries [Boolean] whether this call may be retried at all
    # @return [MatchResult] the candidates and the decision
    # @raise [ArgumentError] for a Hash with an unknown key
    # @raise [InvalidArgument] for a menu item that does not fit the schema or carries an id or brand, a limit above
    #   100, or a threshold outside [-1, 1]
    # @raise [Overloaded] when the embedding queue is full
    # @raise [Unavailable] when the vector store cannot be reached
    # @raise [DeadlineExceeded] when the deadline could not be met
    def match(menu_item, limit: nil, brand_id: nil, threshold: nil, deadline: :default, metadata: {}, retries: true)
      request = Recordsimilarity::V1::MatchRequest.new(menu_item: Wire.record(record_from(menu_item)))
      request.limit = limit if limit
      request.brand_id = brand_id if brand_id
      request.threshold = threshold if threshold
      Wire.match_result(@invoker.unary(:records, :match, request, deadline:, metadata:, retries:))
    end

    # Reports the model, schema, and thresholds the server runs with.
    #
    # @example
    #   client.describe.model_fingerprint
    # @param deadline [:default, Numeric, Time, nil] the configured default, seconds from now, an instant, or none
    # @param metadata [Hash] headers for this call, over those of the configuration and its provider
    # @param retries [Boolean] whether this call may be retried at all
    # @return [Description] the server's description
    # @raise [Unavailable] when the server cannot be reached
    # @raise [DeadlineExceeded] when the deadline could not be met
    def describe(deadline: :default, metadata: {}, retries: true)
      request = Recordsimilarity::V1::DescribeRequest.new
      Wire.description(@invoker.unary(:records, :describe, request, deadline:, metadata:, retries:))
    end

    # Closes the channel. A later call opens a new one.
    #
    # @example
    #   client.close
    # @return [nil]
    def close
      @transport.close
      nil
    end

    private

    # The one place a Hash becomes a Record, so string keys at the top level work everywhere.
    def record_from(value)
      value.is_a?(Hash) ? Record.new(**value.transform_keys(&:to_sym)) : value
    end
  end
end
