require_relative "errors"

module RecordSimilarity
  # The standard gRPC health service, in the two answers the server gives: liveness (the process is running) and
  # readiness (the embedding thread is alive and the store answered). Get one from {Client#health}. A check is never
  # retried and has a short default deadline, since a probe that waits is a wrong probe.
  class Health
    # The service name each symbol asks about; the empty name is liveness.
    SERVICES = { liveness: "", readiness: "recordsimilarity.v1.RecordSimilarity",
                 quantities: "recordsimilarity.v1.Quantities" }.freeze

    # @param invoker [Invoker] the client's invoker
    def initialize(invoker)
      @invoker = invoker
    end

    # Asks the server how a service is doing.
    #
    # @example
    #   client.health.status(:quantities) # => :serving
    # @param service [Symbol, String] `:liveness`, `:readiness`, `:quantities`, or a service name sent as given
    # @param deadline [:default, Numeric, Time, nil] the configured health deadline, seconds from now, an instant, or
    #   none
    # @param metadata [Hash] headers for this call, over those of the configuration and its provider
    # @return [Symbol] `:serving`, `:not_serving`, `:service_unknown`, or `:unknown`
    # @raise [ArgumentError] for a Symbol that names no service
    # @raise [CallError] when the call fails, such as {Unavailable} or {DeadlineExceeded}
    def status(service = :readiness, deadline: :default, metadata: {})
      request = Grpc::Health::V1::HealthCheckRequest.new(service: name_for(service))
      response = @invoker.unary(:health, :check, request, deadline:, metadata:, retries: false)
      status_symbol(response.status)
    end

    # @example A liveness probe
    #   client.health.live?(deadline: 0.5)
    # @param deadline [:default, Numeric, Time, nil] as for {#status}
    # @param metadata [Hash] headers for this call
    # @return [Boolean] whether the process answers as serving; `false` for any call that fails, such as one the server
    #   does not answer
    # @raise [ArgumentError] for a metadata key that starts with `grpc-`, before the call
    # @raise [ForkError] when the process forked after a channel was built and grpc is not set up for that
    def live?(deadline: :default, metadata: {}) = serving?(:liveness, deadline, metadata)

    # @example A readiness probe
    #   client.health.ready?
    # @param deadline [:default, Numeric, Time, nil] as for {#status}
    # @param metadata [Hash] headers for this call
    # @return [Boolean] whether the API is ready; `false` for any call that fails, such as one the server does not
    #   answer
    # @raise [ArgumentError] for a metadata key that starts with `grpc-`, before the call
    # @raise [ForkError] when the process forked after a channel was built and grpc is not set up for that
    def ready?(deadline: :default, metadata: {}) = serving?(:readiness, deadline, metadata)

    private

    def serving?(service, deadline, metadata)
      status(service, deadline:, metadata:) == :serving
    rescue CallError
      false
    end

    def name_for(service)
      return service if service.is_a?(String)

      SERVICES.fetch(service) { raise ArgumentError, "unknown service #{service.inspect}; use #{SERVICES.keys}" }
    end

    # An enum number the generated code does not know arrives as an Integer.
    def status_symbol(status)
      status.is_a?(Symbol) ? status.downcase : :unknown
    end
  end
end
