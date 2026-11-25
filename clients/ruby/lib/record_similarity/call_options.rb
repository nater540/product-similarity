require_relative "values"

module RecordSimilarity
  # What {Client#with} applies to every call made through the client it returns: the deadline, the call's own headers,
  # and whether a call may be retried. A plain client holds the defaults, which defer to the configuration. Every value
  # is checked by its Ruby type when it is made, so that a bad option fails where it is given and not at a later call.
  #
  # @!attribute [r] deadline
  #   @return [:default, Numeric, Time, nil] the configured default, seconds from now, an instant, or none
  # @!attribute [r] metadata
  #   @return [Hash{String => String, Array<String>}] headers over those of the configuration and its provider, under
  #     lower-case String keys
  # @!attribute [r] retries
  #   @return [Boolean] whether a call may be retried at all; the calls that are never retried ignore it
  CallOptions = Data.define(:deadline, :metadata, :retries) do
    # @param deadline [:default, Numeric, Time, nil] the configured default, seconds from now, an instant, or none
    # @param metadata [Hash{String, Symbol => String, Array<String>}] headers, whose keys are written in lower case
    # @param retries [Boolean] whether a call may be retried at all
    # @raise [ArgumentError] naming the keyword, for a value of the wrong type or a metadata key that starts with
    #   `grpc-`
    def initialize(deadline: :default, metadata: {}, retries: true)
      valid = case deadline
              when nil, :default, Time then true
              when Numeric then deadline.finite?
              end
      unless valid
        kinds = ":default, a finite number of seconds, a Time, or nil"
        raise ArgumentError, "deadline: must be #{kinds}, got #{Normalize.a(deadline)}"
      end
      unless [true, false].include?(retries)
        raise ArgumentError, "retries: must be true or false, got #{Normalize.a(retries)}"
      end

      super(deadline:, metadata: CallOptions.headers(metadata).freeze, retries:)
    end

    # Merges changes onto these options, as {Client#with} does: a deadline or a `retries` that is given replaces this
    # one, and metadata merges key by key with the new keys winning.
    #
    # @param deadline [:default, Numeric, Time, nil, Object] the new deadline, or {CallOptions::KEEP} for this one
    # @param metadata [Hash{String, Symbol => String, Array<String>}] headers to add or replace
    # @param retries [Boolean, Object] the new setting, or {CallOptions::KEEP} for this one
    # @return [CallOptions] the merged options
    # @raise [ArgumentError] naming the keyword, for a value of the wrong type or a metadata key that starts with
    #   `grpc-`
    def merge(deadline:, metadata:, retries:)
      deadline = self.deadline if CallOptions::KEEP.equal?(deadline)
      retries = self.retries if CallOptions::KEEP.equal?(retries)
      CallOptions.new(deadline:, metadata: self.metadata.merge(CallOptions.headers(metadata)), retries:)
    end

    # A call's own headers under lower-case String keys. A `grpc-` key is refused here, as the configuration refuses
    # one, because gRPC would otherwise fail the call with a status that hides the cause.
    #
    # @param metadata [Hash{String, Symbol => String, Array<String>}] the headers
    # @return [Hash{String => String, Array<String>}] the same headers under lower-case String keys
    # @raise [ArgumentError] for something other than a Hash, a key that starts with `grpc-`, or a value that is not a
    #   String or an Array of Strings
    def self.headers(metadata)
      raise ArgumentError, "metadata: must be a Hash, got #{Normalize.a(metadata)}" unless metadata.is_a?(Hash)

      metadata.transform_keys { |key| key.to_s.downcase }.each { |key, value| header!(key, value) }
    end

    # Refuses one header: a key that starts with `grpc-`, or a value that is not a String or an Array of Strings.
    def self.header!(key, value)
      raise ArgumentError, "metadata key #{key.inspect} is reserved by gRPC" if key.start_with?("grpc-")
      return if value.is_a?(String) || (value.is_a?(Array) && value.all?(String))

      # The value is named by its class only, since a header can hold a credential.
      why = "must be a String or an Array of Strings, got #{Normalize.a(value)}"
      raise ArgumentError, "metadata: the value of #{key.inspect} #{why}"
    end
    private_class_method :header!
  end

  # Stands for a keyword of {Client#with} that was not given, so that the receiver's value is kept.
  CallOptions::KEEP = Object.new.freeze
end
