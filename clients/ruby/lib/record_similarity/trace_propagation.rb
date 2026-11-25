module RecordSimilarity
  # Sends the caller's OpenTelemetry context with every call as W3C `traceparent` metadata, so the server's span for a
  # request joins the caller's trace. It does nothing when OpenTelemetry has no propagation API.
  class TracePropagation < GRPC::ClientInterceptor
    # @return [Boolean] whether the application has loaded OpenTelemetry with its propagation API
    def self.available?
      Object.const_defined?(:OpenTelemetry) && ::OpenTelemetry.respond_to?(:propagation)
    end

    # @param metadata [Hash] the metadata about to be sent, changed in place
    # @return [Object] the response
    def request_response(metadata: nil, **, &)
      inject(metadata, &)
    end

    # @param metadata [Hash] the metadata about to be sent, changed in place
    # @return [Object] the response
    def client_streamer(metadata: nil, **, &)
      inject(metadata, &)
    end

    # @param metadata [Hash] the metadata about to be sent, changed in place
    # @return [Enumerator] the responses
    def server_streamer(metadata: nil, **, &)
      inject(metadata, &)
    end

    # @param metadata [Hash] the metadata about to be sent, changed in place
    # @return [Enumerator] the responses
    def bidi_streamer(metadata: nil, **, &)
      inject(metadata, &)
    end

    private

    def inject(metadata)
      ::OpenTelemetry.propagation.inject(metadata) if metadata && self.class.available?
      yield
    end
  end
end
