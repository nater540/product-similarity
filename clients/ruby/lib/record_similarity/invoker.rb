require_relative "configuration"
require_relative "errors"
require_relative "instrumentation"
require_relative "transport"

module RecordSimilarity
  # Makes one logical call: the deadline across attempts, the metadata, the retries, and an event for each attempt.
  class Invoker
    # @param config [Configuration] the frozen configuration
    # @param transport [Transport] where the stubs come from
    # @param clock [#call] called with a clock id, answers monotonic seconds
    # @param sleeper [#call] called with the seconds to wait between attempts
    # @param random [Random] the source of jitter
    def initialize(config, transport, clock: Process.method(:clock_gettime), sleeper: Kernel.method(:sleep),
                   random: Random.new)
      @config = config
      @transport = transport
      @clock = clock
      @sleeper = sleeper
      @random = random
    end

    # Calls a unary method, retrying what the policy allows within one deadline.
    #
    # An attempt's event is published after the wait that follows it, so that `retrying` is true only when another
    # attempt really starts; its `duration_s` still covers the attempt alone.
    #
    # @param service [Symbol] `:records`, `:quantities`, or `:health`
    # @param method [Symbol] the stub's method, such as `:describe`
    # @param request [Object] the protobuf request
    # @param deadline [:default, Numeric, Time, nil] the default for the call, seconds from now, an instant, or none
    # @param metadata [Hash] headers for this call, over those of the configuration and its provider
    # @param retries [Boolean] whether this call may be retried at all
    # @return [Object] the protobuf response
    # @raise [ArgumentError] for a per-call metadata key that starts with `grpc-`, before anything is sent
    # @raise [CallError] when the call fails for good
    def unary(service, method, request, deadline: :default, metadata: {}, retries: true)
      stub, headers, limit = prepare(service, method, deadline, metadata)
      attempt = 0
      loop do
        attempt += 1
        started = now
        begin
          response = stub.public_send(method, request, deadline: grpc_deadline(limit), metadata: headers)
        rescue GRPC::BadStatus => e
          error = Errors.from_grpc(e, attempts: attempt)
          ended = now
          wait = retry_wait(method, error, attempt, limit, retries)
          retrying = wait_then_retry?(wait, method, attempt, error.code, limit)
          publish(service:, method:, attempt:, started:, ended:, status: error.code, retrying:)
          raise error unless retrying
        else
          publish(service:, method:, attempt:, started:, status: :ok, retrying: false)
          return response
        end
      end
    end

    # Starts a bidirectional call, which is never retried. Errors surface while the caller reads the responses.
    #
    # @param service [Symbol] the service
    # @param method [Symbol] the stub's streaming method
    # @param requests [Enumerable] the protobuf requests
    # @param deadline [:default, Numeric, Time, nil] as for {#unary}
    # @param metadata [Hash] headers for this call
    # @return [Enumerator] the responses
    # @raise [ArgumentError] for a per-call metadata key that starts with `grpc-`, before anything is sent
    def stream(service, method, requests, deadline: :default, metadata: {})
      stub, headers, limit = prepare(service, method, deadline, metadata)
      Enumerator.new do |out|
        started = now
        status = :ok
        begin
          stub.public_send(method, requests, deadline: grpc_deadline(limit), metadata: headers).each { |r| out << r }
        rescue GRPC::BadStatus => e
          error = Errors.from_grpc(e, attempts: 1)
          status = error.code
          raise error
        ensure
          publish(service:, method:, attempt: 1, started:, status:, retrying: false)
        end
      end
    end

    private

    def prepare(service, method, deadline, metadata)
      [@transport.stub(service), headers_for(method, metadata), limit_for(method, deadline)]
    end

    # Sleeps the wait, then decides: after the sleep, so an overshoot past the deadline never claims a retry.
    def wait_then_retry?(wait, method, attempt, status, limit)
      return false unless wait

      log_retry(method, attempt, status, wait)
      @sleeper.call(wait)
      !(limit && now >= limit)
    end

    def now = @clock.call(Process::CLOCK_MONOTONIC)

    def headers_for(method, call_metadata)
      provided = @config.metadata_provider&.call(method) || {}
      [@config.metadata, provided].map { |h| h.transform_keys { |k| k.to_s.downcase } }.push(own(call_metadata))
                                  .reduce(:merge)
    end

    # The call's own headers, in lower case. A `grpc-` key is refused here, as the configuration refuses one, because
    # gRPC would otherwise fail the call with a status that hides the cause.
    def own(call_metadata)
      headers = call_metadata.transform_keys { |k| k.to_s.downcase }
      reserved = headers.keys.find { |key| key.start_with?("grpc-") }
      raise ArgumentError, "metadata key #{reserved.inspect} is reserved by gRPC" if reserved

      headers
    end

    # The name a call has in {Deadlines} and `RetryPolicy#disabled_for`: health calls are the stub's `check`.
    def call_name(method) = method == :check ? :health : method

    def limit_for(method, deadline)
      seconds = case deadline
                when :default then @config.deadlines.for(call_name(method))
                when Time then deadline - Time.now
                else deadline
                end
      seconds && (now + seconds)
    end

    def grpc_deadline(limit) = limit && (Time.now + (limit - now))

    # @return [Float, nil] the seconds to wait before another attempt, nil when there will be none
    def retry_wait(method, error, attempt, limit, retries)
      policy = @config.retry_policy
      return unless retries && policy.retries?(call_name(method)) && policy.retryable_codes.include?(error.code) &&
                    attempt < policy.max_attempts

      wait = jittered(policy, [policy.max_backoff, policy.initial_backoff * (policy.multiplier**(attempt - 1))].min)
      wait unless limit && now + wait >= limit
    end

    def jittered(policy, backoff)
      case policy.jitter
      when :full then @random.rand(0.0..backoff)
      when :equal then @random.rand((backoff / 2.0)..backoff)
      else backoff
      end
    end

    def publish(service:, method:, attempt:, started:, status:, retrying:, ended: now)
      event = CallEvent.new(service:, method:, attempt:, duration_s: (ended - started).to_f, status:, retrying:)
      Instrumentation.publish(@config.instrumentation, event, logger: @config.logger)
    end

    def log_retry(method, attempt, status, wait)
      fields = ["method=#{method}", "attempt=#{attempt}", "status=#{status}", "wait_s=#{wait.round(4)}"]
      @config.logger&.warn("record_similarity retry #{fields.join(' ')}")
    end
  end
end
