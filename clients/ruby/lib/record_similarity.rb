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

# A client for the record-similarity gRPC server.
module RecordSimilarity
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

    # Forgets the configuration, and the client built from it, so the next use starts again from the environment.
    #
    # @return [void]
    def reset!
      @configuration = nil
    end
  end
end
