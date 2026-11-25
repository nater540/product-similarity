require_relative "errors"
require_relative "values"

module RecordSimilarity
  # Transport security material, each part PEM text or `nil`.
  #
  # @!attribute [r] root_certificates
  #   @return [String, nil] the PEM roots that verify the server, or `nil` for the system roots
  # @!attribute [r] private_key
  #   @return [String, nil] the client's PEM private key, for mutual TLS
  # @!attribute [r] certificate_chain
  #   @return [String, nil] the client's PEM certificate chain, for mutual TLS
  TLS = Data.define(:root_certificates, :private_key, :certificate_chain) do
    # @param root_certificates [String, nil] PEM roots
    # @param private_key [String, nil] PEM private key
    # @param certificate_chain [String, nil] PEM certificate chain
    def initialize(root_certificates: nil, private_key: nil, certificate_chain: nil) = super
  end

  # How long each call may take, in seconds. A per-call value of `nil` means the call uses `default`, except `import`,
  # whose `nil` means no deadline at all because one stream can carry a whole catalog.
  #
  # @!attribute [r] default
  #   @return [Float] the deadline of a call with no value of its own
  # @!attribute [r] evaluate
  #   @return [Float, nil] the deadline of `Evaluate`
  # @!attribute [r] find_similar
  #   @return [Float, nil] the deadline of `FindSimilar`
  # @!attribute [r] delete
  #   @return [Float, nil] the deadline of `Delete`
  # @!attribute [r] import
  #   @return [Float, nil] the deadline of `Import`, `nil` for none
  # @!attribute [r] match
  #   @return [Float, nil] the deadline of `Match`
  # @!attribute [r] describe
  #   @return [Float, nil] the deadline of `Describe`
  # @!attribute [r] compare
  #   @return [Float, nil] the deadline of `Compare`
  # @!attribute [r] convert
  #   @return [Float, nil] the deadline of `Convert`
  # @!attribute [r] list_units
  #   @return [Float, nil] the deadline of `ListUnits`
  # @!attribute [r] parse
  #   @return [Float, nil] the deadline of `Parse`
  # @!attribute [r] health
  #   @return [Float, nil] the deadline of the health check
  Deadlines = Data.define(:default, :evaluate, :find_similar, :delete, :import, :match, :describe, :compare, :convert,
                          :list_units, :parse, :health) do
    # @param default [Float] the deadline of a call with no value of its own
    # @param overrides [Hash{Symbol => Float, nil}] per-call deadlines, by method name
    def initialize(default: 5.0, import: nil, **overrides)
      per_call = { evaluate: 2.0, find_similar: 2.0, delete: 2.0, match: 2.0, describe: 2.0, compare: 1.0,
                   convert: 1.0, list_units: 1.0, parse: 1.0, health: 1.0 }
      super(default:, import:, **per_call, **overrides)
    end

    # The deadline for a call.
    #
    # @param method [Symbol] the call's name, such as `:evaluate`
    # @return [Float, nil] the call's own deadline, else `default`; `nil` for an `import` with no deadline
    # @raise [ArgumentError] when the name is not a call
    def for(method)
      raise ArgumentError, "unknown call #{method.inspect}" unless members.include?(method) && method != :default

      value = public_send(method)
      value.nil? && method != :import ? default : value
    end
  end

  # When and how a failed call is tried again.
  #
  # @!attribute [r] max_attempts
  #   @return [Integer] the most times one call is sent, the first try included
  # @!attribute [r] initial_backoff
  #   @return [Float] the wait before the first retry, in seconds
  # @!attribute [r] max_backoff
  #   @return [Float] the longest wait between tries, in seconds
  # @!attribute [r] multiplier
  #   @return [Float] how much each wait grows over the one before
  # @!attribute [r] jitter
  #   @return [Symbol] `:full`, `:equal`, or `:none`
  # @!attribute [r] retryable_codes
  #   @return [Array<Symbol>] the status codes worth another try, as gRPC's lower-case names such as `:unavailable`
  # @!attribute [r] disabled_for
  #   @return [Array<Symbol>] calls that are never retried, by the names {Deadlines} uses: `:evaluate`, `:find_similar`,
  #     `:delete`, `:import`, `:match`, `:describe`, `:compare`, `:convert`, `:list_units` (for `units`), `:parse`, and
  #     `:health`
  RetryPolicy = Data.define(:max_attempts, :initial_backoff, :max_backoff, :multiplier, :jitter, :retryable_codes,
                            :disabled_for) do
    # @param settings [Hash{Symbol => Object}] the settings to change from the defaults; any other name raises
    #   `ArgumentError`
    # @option settings [Integer] :max_attempts (3) the most times one call is sent
    # @option settings [Float] :initial_backoff (0.05) the wait before the first retry, in seconds
    # @option settings [Float] :max_backoff (1.0) the longest wait between tries, in seconds
    # @option settings [Float] :multiplier (2.0) how much each wait grows
    # @option settings [Symbol] :jitter (:full) `:full`, `:equal`, or `:none`
    # @option settings [Array<Symbol>] :retryable_codes (%i[resource_exhausted unavailable aborted deadline_exceeded])
    #   the status codes worth another try, such as `:unavailable`; a String is refused when the configuration is
    #   validated
    # @option settings [Array<Symbol>] :disabled_for ([]) calls that are never retried, by the names {Deadlines} uses
    #   (`:list_units` for `units`); any other name is refused when the configuration is validated
    # @raise [ArgumentError] for a setting that is not a member
    def initialize(**settings)
      defaults = { max_attempts: 3, initial_backoff: 0.05, max_backoff: 1.0, multiplier: 2.0, jitter: :full,
                   retryable_codes: %i[resource_exhausted unavailable aborted deadline_exceeded], disabled_for: [] }
      merged = defaults.merge(settings)
      retryable_codes, disabled_for = merged.values_at(:retryable_codes, :disabled_for).map { |list| list.dup.freeze }
      super(**merged, retryable_codes:, disabled_for:)
    end

    # Whether a failed call may be sent again. An import is never retried, because a stream cannot be replayed.
    #
    # @param method [Symbol] the call's name, such as `:evaluate`
    # @return [Boolean] `true` when the policy allows another attempt
    def retries?(method)
      method != :import && max_attempts > 1 && !disabled_for.include?(method)
    end
  end

  # The settings of a client. Precedence, highest first: per-client overrides (`#with`), the
  # `RecordSimilarity.configure` block, the environment (`.from_env`), and the defaults (`.new`).
  class Configuration
    # The most texts the server takes in one `Parse` call.
    MAX_PARSE_BATCH = 1000

    ATTRIBUTES = %i[address tls authority deadlines retry_policy metadata metadata_provider channel_args interceptors
                    trace_propagation instrumentation logger user_agent parse_batch_size].freeze
    private_constant :ATTRIBUTES

    # @return [String] any gRPC target: `host:port`, `dns:///...`, or `unix:...`
    attr_accessor :address
    # @return [Symbol, TLS] `:insecure`, `:system`, or a {TLS} value
    attr_accessor :tls
    # @return [String, nil] sent as `grpc.default_authority`, for a mesh or proxy
    attr_accessor :authority
    # @return [Deadlines] the per-call deadlines; assigning a Hash merges it into the current ones
    attr_reader :deadlines
    # @return [RetryPolicy] the retry policy; assigning a Hash merges it into the current one
    attr_reader :retry_policy
    # @return [Hash{String, Symbol => String}] sent with every call
    attr_accessor :metadata
    # @return [#call, nil] `->(method) { Hash }`, called for each call to add metadata such as a request id
    attr_accessor :metadata_provider
    # @return [Hash] merged over the transport's default channel arguments
    attr_accessor :channel_args
    # @return [Array<GRPC::ClientInterceptor>] interceptors that run after trace propagation
    attr_accessor :interceptors
    # @return [Symbol] `:auto` (when OpenTelemetry is loaded), `:always`, or `:never`
    attr_accessor :trace_propagation
    # @return [Array<#call>] callables that receive a call event
    attr_accessor :instrumentation
    # @return [Logger, nil] where retries are logged at `warn`
    attr_accessor :logger
    # @return [String, nil] appended to `record_similarity-ruby/VERSION` in the user agent
    attr_accessor :user_agent
    # @return [Integer] texts per `Parse` call, 1 to 1000
    attr_accessor :parse_batch_size

    # Builds the pure defaults, reading nothing from the environment.
    def initialize
      @address = "127.0.0.1:50051"
      @tls = :insecure
      @deadlines = Deadlines.new
      @retry_policy = RetryPolicy.new
      @metadata = {}
      @channel_args = {}
      @interceptors = []
      @trace_propagation = :auto
      @instrumentation = []
      @parse_batch_size = MAX_PARSE_BATCH
    end

    # Builds a configuration from the defaults and then the `RECORD_SIMILARITY_*` environment variables.
    #
    # @param env [Hash{String => String}] the environment to read
    # @return [Configuration] an unfrozen configuration
    # @raise [ConfigurationError] when a variable's value cannot be read
    def self.from_env(env = ENV)
      config = new
      config.address = env["RECORD_SIMILARITY_ADDRESS"] if env["RECORD_SIMILARITY_ADDRESS"]
      config.tls = tls_from(env["RECORD_SIMILARITY_TLS"]) if env["RECORD_SIMILARITY_TLS"]
      deadline = number(env, "RECORD_SIMILARITY_DEADLINE", :Float)
      config.deadlines = { default: deadline } if deadline
      attempts = number(env, "RECORD_SIMILARITY_MAX_ATTEMPTS", :Integer)
      config.retry_policy = { max_attempts: attempts } if attempts
      config
    end

    # @param text [String] the value of `RECORD_SIMILARITY_TLS`
    # @return [Symbol] `:insecure` or `:system`
    # @raise [ConfigurationError] for any other value
    def self.tls_from(text)
      return text.to_sym if %w[insecure system].include?(text)

      raise ConfigurationError, "RECORD_SIMILARITY_TLS: #{text.inspect} is not one of insecure, system"
    end

    # @param env [Hash{String => String}] the environment
    # @param name [String] the variable to read
    # @param kind [Symbol] `:Float` or `:Integer`, the `Kernel` conversion to apply
    # @return [Float, Integer, nil] the number, or `nil` when the variable is not set
    # @raise [ConfigurationError] when the value is not a number of that kind
    def self.number(env, name, kind)
      return nil unless env[name]

      Kernel.public_send(kind, env[name])
    rescue ArgumentError
      raise ConfigurationError, "#{name}: #{env[name].inspect} is not a valid #{kind.to_s.downcase}"
    end
    private_class_method :tls_from, :number

    # @param value [Deadlines, Hash{Symbol => Float, nil}] new deadlines, or changes merged into the current ones
    # @return [void]
    def deadlines=(value)
      @deadlines = value.is_a?(Hash) ? merged(@deadlines, value, "deadlines") : value
    end

    # @param value [RetryPolicy, Hash{Symbol => Object}] a new policy, or changes merged into the current one
    # @return [void]
    def retry_policy=(value)
      @retry_policy = value.is_a?(Hash) ? merged(@retry_policy, value, "retry_policy") : value
    end

    # Returns a frozen copy with some settings changed, leaving the original alone. `deadlines:` and `retry_policy:`
    # Hashes merge into the existing values.
    #
    # @param overrides [Hash{Symbol => Object}] attribute names and their new values
    # @return [Configuration] the frozen copy
    # @raise [ConfigurationError] for a name that is not a setting
    def with(**overrides)
      copy = dup
      overrides.each do |name, value|
        raise ConfigurationError, "#{name}: is not a setting" unless ATTRIBUTES.include?(name)

        copy.public_send(:"#{name}=", value)
      end
      copy.freeze
    end

    # Freezes the configuration and the collections it holds.
    #
    # @return [Configuration] self
    def freeze
      [metadata, channel_args, interceptors, instrumentation].each(&:freeze)
      super
    end

    # Checks every setting.
    #
    # @return [Configuration] self
    # @raise [ConfigurationError] naming the first setting that is refused and its value
    def validate!
      validate_types!
      validate_target!
      validate_deadlines!
      validate_retry_policy!
      validate_metadata!
      validate_extras!
      self
    end

    private

    def initialize_copy(source)
      super
      @metadata = source.metadata.dup
      @channel_args = source.channel_args.dup
      @interceptors = source.interceptors.dup
      @instrumentation = source.instrumentation.dup
    end

    def merged(current, changes, path)
      current.with(**changes)
    rescue ArgumentError => e
      raise ConfigurationError, "#{path}: #{e.message}"
    end

    def refuse(path, value, why)
      raise ConfigurationError, "#{path}: #{value.inspect} #{why}"
    end

    def validate_types!
      refuse("deadlines", deadlines, "must be a Deadlines") unless deadlines.is_a?(Deadlines)
      refuse("retry_policy", retry_policy, "must be a RetryPolicy") unless retry_policy.is_a?(RetryPolicy)
      { metadata:, channel_args: }.each { |name, value| refuse(name, value, "must be a Hash") unless value.is_a?(Hash) }
      { interceptors:, instrumentation: }.each do |name, value|
        refuse(name, value, "must be an Array") unless value.is_a?(Array)
      end
      validate_callables!
    end

    def validate_callables!
      refuse("metadata_provider", metadata_provider, "must respond to call") unless
        metadata_provider.nil? || metadata_provider.respond_to?(:call)
      instrumentation.each_with_index do |entry, i|
        refuse("instrumentation[#{i}]", entry, "must respond to call") unless entry.respond_to?(:call)
      end
      interceptors.each_with_index do |entry, i|
        refuse("interceptors[#{i}]", entry, "must be a GRPC::ClientInterceptor") unless
          entry.is_a?(GRPC::ClientInterceptor)
      end
    end

    def validate_target!
      refuse("address", address, "must be a non-empty string") unless address.is_a?(String) && !address.empty?
      return if tls.is_a?(TLS) || %i[insecure system].include?(tls)

      refuse("tls", tls, "must be :insecure, :system, or a TLS")
    end

    def validate_deadlines!
      deadlines.to_h.each do |name, value|
        next if value.nil? && name != :default
        next if value.is_a?(Numeric) && value.to_f.finite? && value.positive?

        refuse("deadlines.#{name}", value, "must be a positive finite number of seconds")
      end
    end

    def validate_retry_policy!
      policy = retry_policy
      refuse("retry_policy.max_attempts", policy.max_attempts, "must be an integer of 1 or more") unless
        policy.max_attempts.is_a?(Integer) && policy.max_attempts >= 1
      validate_backoffs!(policy)
      validate_retry_names!(policy)
    end

    # A name that matches nothing would turn a retry on or off silently, so each one must be a name the client uses.
    def validate_retry_names!(policy)
      policy.retryable_codes.each do |code|
        why = code.is_a?(String) ? "is a String: use the Symbol" : "is not a gRPC status code"
        refuse("retry_policy.retryable_codes", code, "#{why}, such as :unavailable") unless
          Errors::CODE_SYMBOLS.include?(code)
      end
      calls = Deadlines.members - [:default]
      policy.disabled_for.each do |call|
        refuse("retry_policy.disabled_for", call, "is not a call: use one of #{calls.map(&:inspect).join(', ')}") unless
          calls.include?(call)
      end
    end

    def validate_backoffs!(policy)
      %i[initial_backoff max_backoff].each do |name|
        value = policy.public_send(name)
        refuse("retry_policy.#{name}", value, "must be a positive finite number") unless positive_number?(value)
      end
      refuse("retry_policy.multiplier", policy.multiplier, "must be a number of 1 or more") unless
        policy.multiplier.is_a?(Numeric) && policy.multiplier >= 1
      refuse("retry_policy.jitter", policy.jitter, "must be :full, :equal, or :none") unless
        %i[full equal none].include?(policy.jitter)
    end

    def validate_metadata!
      metadata.each do |key, value|
        text = key.to_s
        unless text.match?(/\A[a-z0-9_.-]+\z/) && !text.start_with?("grpc-")
          refuse("metadata", key, "is not a valid key: use lower case a-z 0-9 - _ . and no grpc- prefix")
        end
        next if value.is_a?(String) || (value.is_a?(Array) && value.all?(String))

        # The value is named by its class only, since a header can hold a credential.
        raise ConfigurationError, "metadata.#{text}: #{Normalize.a(value)} is not a String or an Array of Strings"
      end
    end

    def validate_extras!
      refuse("trace_propagation", trace_propagation, "must be :auto, :always, or :never") unless
        %i[auto always never].include?(trace_propagation)
      refuse("trace_propagation", :always, "needs OpenTelemetry to be loaded") if
        trace_propagation == :always && !defined?(OpenTelemetry)
      refuse("parse_batch_size", parse_batch_size, "must be an integer from 1 to #{MAX_PARSE_BATCH}") unless
        parse_batch_size.is_a?(Integer) && parse_batch_size.between?(1, MAX_PARSE_BATCH)
    end

    def positive_number?(value)
      value.is_a?(Numeric) && value.to_f.finite? && value.positive?
    end
  end
end
