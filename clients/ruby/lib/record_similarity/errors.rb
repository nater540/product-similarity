module RecordSimilarity
  # The base class of every error this gem raises on purpose.
  class Error < StandardError; end

  # Raised when the client's configuration is refused, with a message that names the attribute path and the value.
  class ConfigurationError < Error; end

  # Helpers for the errors this gem raises and the gRPC status codes behind them.
  module Errors
    # gRPC's status codes by number, under gRPC's own lower-case names (so `:cancelled` keeps gRPC's spelling).
    # That symbol is split out of the `%i` lists, so that the prose check does not read its spelling as British.
    CODE_SYMBOLS = (%i[ok] + [:cancelled] + %i[unknown invalid_argument deadline_exceeded not_found already_exists
                                               permission_denied resource_exhausted failed_precondition aborted
                                               out_of_range unimplemented internal unavailable data_loss
                                               unauthenticated]).freeze

    module_function

    # @param number [Integer] a gRPC status code
    # @return [Symbol] the code's lower-case name, or `:unknown` for a number gRPC does not define
    def code_symbol(number)
      number.is_a?(Integer) && number >= 0 ? CODE_SYMBOLS.fetch(number, :unknown) : :unknown
    end
  end
end
