require_relative "call_options"
require_relative "errors"

module RecordSimilarity
  # The standard gRPC health service, in the two answers the server gives: liveness (the process is running) and
  # readiness (the embedding thread is alive and the store answered). Get one from {Client#health}, which makes its
  # checks with the deadline and metadata of the client it came from (see {Client#with}). A check is never retried,
  # whatever `retries:` that client was given, and has a short default deadline, since a probe that waits is a wrong
  # probe.
  class Health
    # The service name each symbol asks about; the empty name is liveness.
    SERVICES = { liveness: "", readiness: "recordsimilarity.v1.RecordSimilarity",
                 quantities: "recordsimilarity.v1.Quantities" }.freeze

    # @param invoker [Invoker] the client's invoker
    # @param options [CallOptions] the client's deadline and metadata, applied to every check; its `retries` is ignored
    def initialize(invoker, options = CallOptions.new)
      @invoker = invoker
      @options = options
    end

    # Asks the server how a service is doing.
    #
    # @example
    #   client.health.status(:quantities) # => :serving
    # @param service [Symbol, String] `:liveness`, `:readiness`, `:quantities`, or a service name sent as given
    # @return [Symbol] `:serving`, `:not_serving`, `:service_unknown`, or `:unknown`
    # @raise [ArgumentError] for a Symbol that names no service
    # @raise [CallError] when the call fails, such as {Unavailable} or {DeadlineExceeded}
    def status(service = :readiness)
      request = Grpc::Health::V1::HealthCheckRequest.new(service: name_for(service))
      response = @invoker.unary(:health, :check, request, **@options.to_h, retries: false)
      status_symbol(response.status)
    end

    # @example A liveness probe with a shorter deadline than the configured one
    #   client.with(deadline: 0.5).health.live?
    # @return [Boolean] whether the process answers as serving; `false` for any call that fails, such as one the server
    #   does not answer
    # @raise [ForkError] when the process forked after a channel was built and grpc is not set up for that
    def live? = serving?(:liveness)

    # @example A readiness probe
    #   client.health.ready?
    # @return [Boolean] whether the API is ready; `false` for any call that fails, such as one the server does not
    #   answer
    # @raise [ForkError] when the process forked after a channel was built and grpc is not set up for that
    def ready? = serving?(:readiness)

    private

    def serving?(service)
      status(service) == :serving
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
