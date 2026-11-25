require_relative "record_similarity/version"
require_relative "record_similarity/proto"
require_relative "record_similarity/errors"
require_relative "record_similarity/configuration"
require_relative "record_similarity/values"
require_relative "record_similarity/results"
require_relative "record_similarity/wire"
require_relative "record_similarity/instrumentation"
require_relative "record_similarity/transport"
require_relative "record_similarity/invoker"
require_relative "record_similarity/client"

# A client for the record-similarity gRPC server.
module RecordSimilarity
  # Guards the memoized client.
  CLIENT_LOCK = Mutex.new
  private_constant :CLIENT_LOCK

  class << self
    # Builds the configuration from the environment, yields it for changes, then validates and freezes it.
    #
    # @yieldparam config [Configuration] the unfrozen configuration
    # @return [Configuration] the frozen configuration, also what {.configuration} returns afterwards
    # @raise [ConfigurationError] when a setting is refused
    def configure
      config = Configuration.from_env
      yield config if block_given?
      @configuration = config.validate!.freeze
    end

    # @return [Configuration] the configuration from {.configure}, or one built from the environment alone
    # @raise [ConfigurationError] when the environment holds a refused value
    def configuration
      @configuration ||= Configuration.from_env.validate!.freeze
    end

    # Returns the process's client, made on first use from the current configuration and made again when the
    # configuration object changes. Safe to call from any thread.
    #
    # @example
    #   RecordSimilarity.client.describe
    # @return [Client] one client for the current configuration
    # @raise [ConfigurationError] when the configuration, or an environment variable it reads, is refused
    def client
      config = configuration
      CLIENT_LOCK.synchronize do
        @client = nil if @client_config && !@client_config.equal?(config)
        @client_config = config
        @client ||= Client.new(config)
      end
    end

    # Forgets the configuration, and closes the client built from it, so the next use starts again from the environment.
    #
    # @return [void]
    def reset!
      CLIENT_LOCK.synchronize do
        @client&.close
        @client = @client_config = nil
      end
      @configuration = nil
    end
  end
end
