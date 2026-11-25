module RecordSimilarity
  # The base class of every error this gem raises on purpose.
  class Error < StandardError; end

  # Raised when the client's configuration is refused, with a message that names the attribute path and the value.
  class ConfigurationError < Error; end

  # Raised when a process builds a gRPC channel after the client was used in the process it forked from, which grpc
  # refuses unless it was set up for forking.
  class ForkError < Error; end

  # An error the server answered a call with, keeping what its gRPC status carried.
  class CallError < Error
    # @return [Symbol] the status code's lower-case name, such as `:resource_exhausted`
    attr_reader :code

    # @return [String] the details the server sent with the status
    attr_reader :details

    # @return [Hash{String => String}] the status's trailing metadata (frozen)
    attr_reader :metadata

    # @return [Integer] how many attempts were made, at least 1, counting the one that failed
    attr_reader :attempts

    # @param code [Symbol] the status code's name
    # @param details [String] the server's details
    # @param metadata [Hash] the status's trailing metadata
    # @param attempts [Integer] how many attempts were made, counting this one
    def initialize(code:, details:, metadata: {}, attempts: 1)
      @code = code
      @details = details
      @metadata = metadata.to_h.dup.freeze
      @attempts = attempts
      super("#{code}: #{details}")
    end

    # @return [Boolean] whether the same request may succeed if it is sent again, which is false unless a subclass
    #   says otherwise
    def retryable?
      false
    end
  end

  # `INVALID_ARGUMENT`: the record does not fit the schema, a parameter is out of range, or `mode` is unknown to the
  # server. Fix the request, because retrying will not help.
  class InvalidArgument < CallError; end

  # `NOT_FOUND`: `find_similar` was given an id that is not stored.
  class NotFound < CallError; end

  # `FAILED_PRECONDITION`: the stored record belongs to a brand the request does not name (another, or none), or was
  # written under a different model or field set. Send the record's brand, or re-index.
  class FailedPrecondition < CallError; end

  # `RESOURCE_EXHAUSTED`: the server's embedding queue is full. Retry with backoff.
  class Overloaded < CallError
    # @return [Boolean] true
    def retryable? = true
  end

  # `DEADLINE_EXCEEDED`: either the server could tell the request's deadline would not be met, and embedded nothing for
  # it, or the deadline ran out while the client waited, which grpc reports in the same way and after which a write may
  # already have been stored. Retry with backoff, as for a full queue; sending the same request again is safe, since a
  # write that was stored is judged against itself and not stored twice.
  class DeadlineExceeded < CallError
    # @return [Boolean] true
    def retryable? = true
  end

  # `ABORTED`: another writer changed the record each time the request judged it and went to write. Send the request
  # again as it is.
  class Conflict < CallError
    # @return [Boolean] true
    def retryable? = true
  end

  # `UNAVAILABLE`: the server's store cannot be reached. Retry with backoff.
  class Unavailable < CallError
    # @return [Boolean] true
    def retryable? = true
  end

  # `CANCELLED`: the call ended before it was answered, because its deadline ran out or the caller hung up. The
  # server's transport reports a missed deadline this way, so a write may or may not have been stored; send the same
  # request again.
  class Canceled < CallError; end

  # `UNIMPLEMENTED`: the server does not know the method, which usually means a client newer than the server.
  class Unimplemented < CallError; end

  # `INTERNAL`: the server failed in a way the API does not document. Nothing was written.
  class Internal < CallError; end

  # Any status code the client has no class for, such as one a newer server adds. The `code` is gRPC's name for it,
  # or `:unknown` for a number gRPC does not define.
  class UnknownStatus < CallError; end

  # Helpers for the errors this gem raises and the gRPC status codes behind them.
  module Errors
    # gRPC's status codes by number, under gRPC's own lower-case names (so `:cancelled` keeps gRPC's spelling).
    # That symbol is split out of the `%i` lists, so that the prose check does not read its spelling as British.
    CODE_SYMBOLS = (%i[ok] + [:cancelled] + %i[unknown invalid_argument deadline_exceeded not_found already_exists
                                               permission_denied resource_exhausted failed_precondition aborted
                                               out_of_range unimplemented internal unavailable data_loss
                                               unauthenticated]).freeze

    # The class for each status code number the server documents.
    CLASSES = {
      1 => Canceled, 3 => InvalidArgument, 4 => DeadlineExceeded, 5 => NotFound, 8 => Overloaded,
      9 => FailedPrecondition, 10 => Conflict, 12 => Unimplemented, 13 => Internal, 14 => Unavailable
    }.freeze

    module_function

    # @param number [Integer] a gRPC status code
    # @return [Symbol] the code's lower-case name, or `:unknown` for a number gRPC does not define
    def code_symbol(number)
      number.is_a?(Integer) && number >= 0 ? CODE_SYMBOLS.fetch(number, :unknown) : :unknown
    end

    # @param error [GRPC::BadStatus] the status a call ended with, of any subclass
    # @param attempts [Integer] how many attempts were made, counting the one that failed
    # @return [CallError] the error of the class for that status, or an {UnknownStatus} for a code with none
    # @raise [ArgumentError] when `error` is not a `GRPC::BadStatus`
    def from_grpc(error, attempts:)
      raise ArgumentError, "expected a GRPC::BadStatus, got #{error.class}" unless error.is_a?(GRPC::BadStatus)

      klass = CLASSES.fetch(error.code, UnknownStatus)
      klass.new(code: code_symbol(error.code), details: error.details, metadata: error.metadata, attempts: attempts)
    end
  end
end
