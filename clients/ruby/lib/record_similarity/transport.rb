require "grpc"

require_relative "version"
require_relative "configuration"
require_relative "trace_propagation"

module RecordSimilarity
  # Owns the gRPC channel and the three stubs built on it. Nothing connects until a stub is first asked for, and a
  # process that forks gets a channel of its own, because a channel's sockets and threads do not survive a fork. That
  # holds when no channel was built before the fork (a pre-forking server such as Puma or Unicorn that first uses the
  # client in a worker). grpc itself refuses to create a channel in a child of a process that had created one, unless
  # `GRPC_ENABLE_FORK_SUPPORT=1` is set (Linux only) and the `GRPC.prefork` and `GRPC.postfork_*` hooks are called; the
  # transport then raises {ForkError} saying so.
  class Transport
    # The stub class of each service name.
    STUBS = {
      records: -> { Recordsimilarity::V1::RecordSimilarity::Stub },
      quantities: -> { Recordsimilarity::V1::Quantities::Stub },
      health: -> { Grpc::Health::V1::Health::Stub }
    }.freeze
    private_constant :STUBS

    # @param config [Configuration] the settings to build the channel from
    # @param pid [#call] returns the current process id; replaced in tests to stand in for a fork
    def initialize(config, pid: -> { Process.pid })
      @config = config
      @pid = pid
      @mutex = Mutex.new
      @owner = nil
      @channel = nil
      @stubs = {}
    end

    # Returns the stub for a service, building it (and the channel all three share) on first use in this process.
    #
    # @param service [Symbol] `:records`, `:quantities`, or `:health`
    # @return [GRPC::ClientStub] the stub, the same object on every call until the process id changes
    # @raise [ArgumentError] for any other service
    # @raise [ForkError] when the process forked after a channel was built and grpc is not set up for that
    def stub(service)
      builder = STUBS.fetch(service) { raise ArgumentError, "unknown service #{service.inspect}" }
      @mutex.synchronize do
        forget_inherited_channel
        @stubs[service] ||= builder.call.new(@config.address, credentials, channel_override: channel,
                                                                           interceptors: interceptors)
      end
    end

    # Closes the channel of this process, and every stub built on it; a later {#stub} builds new ones.
    #
    # @return [nil]
    def close
      @mutex.synchronize do
        forget_inherited_channel
        @channel&.close
        @channel = nil
        @stubs = {}
      end
      nil
    end

    # @return [Symbol, GRPC::Core::ChannelCredentials] what the channel is built with, from the configured `tls`
    def credentials
      case (tls = @config.tls)
      when :insecure then :this_channel_is_insecure
      when :system then GRPC::Core::ChannelCredentials.new
      else GRPC::Core::ChannelCredentials.new(tls.root_certificates, tls.private_key, tls.certificate_chain)
      end
    end

    # @return [Hash{String => Object}] the channel arguments: the defaults, the authority, then the configured ones
    def channel_args
      agent = ["record_similarity-ruby/#{VERSION}", @config.user_agent].compact.join(" ")
      # Retries are off in gRPC because the Invoker retries, and two layers would multiply the attempts.
      args = { "grpc.enable_retries" => 0, "grpc.primary_user_agent" => agent,
               "grpc.max_receive_message_length" => 16_777_216 }
      args["grpc.default_authority"] = @config.authority if @config.authority
      args.merge(@config.channel_args)
    end

    # Older grpc releases (1.81 among them) run a stub's interceptors last one first, and newer ones in the order
    # given, so the installed grpc is asked once which it does, to keep trace propagation first on both.
    #
    # @return [Boolean] whether grpc runs the first interceptor of a stub's list first
    def self.grpc_runs_interceptors_in_order?
      return @grpc_runs_interceptors_in_order unless @grpc_runs_interceptors_in_order.nil?

      seen = []
      probes = %i[first second].map do |name|
        Object.new.tap do |probe|
          probe.define_singleton_method(:request_response) do |**, &call|
            seen << name
            call.call
          end
        end
      end
      GRPC::InterceptionContext.new(probes).intercept!(:request_response) { nil }
      @grpc_runs_interceptors_in_order = seen.first == :first
    end

    private

    # One channel serves all three stubs, so there is one connection and one set of keepalives to the server.
    def channel
      @channel ||= GRPC::ClientStub.setup_channel(nil, @config.address, credentials, channel_args)
    rescue RuntimeError => e
      raise unless e.message.include?("GRPC_ENABLE_FORK_SUPPORT")

      advice = ["the client was used before this process forked, and grpc then refuses to open a channel:",
                "set GRPC_ENABLE_FORK_SUPPORT=1 (Linux only) and call GRPC.prefork, GRPC.postfork_child and",
                "GRPC.postfork_parent around the fork, or make the first call after the fork (#{e.message})"]
      raise ForkError, advice.join(" ")
    end

    def interceptors
      own = TracePropagation.new if @config.trace_propagation == :always ||
                                    (@config.trace_propagation == :auto && TracePropagation.available?)
      ordered = [own, *@config.interceptors].compact
      self.class.grpc_runs_interceptors_in_order? ? ordered : ordered.reverse
    end

    # In a child process the inherited channel is dropped and never closed, because closing a channel that the parent
    # still uses can disturb the parent's connection, and the child's copy of its threads does not exist.
    def forget_inherited_channel
      current = @pid.call
      return if @owner == current

      @owner = current
      @channel = nil
      @stubs = {}
    end
  end
end
