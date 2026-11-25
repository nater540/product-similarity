require "grpc"
require "grpc/health/v1/health_services_pb"

# A real gRPC server on a free local port that answers each call as a spec scripted it, and records what it received.
class FakeServer
  # What one scripted call does: fail some times, then answer (or sleep and answer).
  class Behavior
    def initialize
      @failures = []
      @answer = nil
    end

    # @param error [Class] a `GRPC::BadStatus` subclass
    # @param times [Integer] how many calls fail with it
    # @return [Behavior] self
    def fail_with(error, times: 1)
      @failures.concat([error] * times)
      self
    end

    # @param response [Object, nil] the message to answer with
    # @param sleep [Numeric, nil] seconds to wait before answering
    # @yieldparam request [Object] for a streaming call, each request read, to answer with the block's value
    # @return [Behavior] self
    def answer(response = nil, sleep: nil, &block)
      @answer = { response:, sleep:, block: }
      self
    end
    alias then_answer answer

    # @return [Hash, nil] the next step of the script, `nil` when nothing is scripted
    def next_step
      error = @failures.shift
      raise error, "scripted failure" if error

      @answer
    end
  end

  # The scripts of every call, by the method's snake-case name; reading one makes it.
  class Script
    def initialize
      @behaviors = Hash.new { |hash, key| hash[key] = Behavior.new }
    end

    # @return [Behavior, nil] the script of a call, `nil` when none was written
    def [](name) = @behaviors.fetch(name, nil)

    %i[evaluate find_similar delete import match describe compare convert list_units parse check].each do |name|
      define_method(name) { @behaviors[name] }
    end
  end

  # @return [String] `127.0.0.1:PORT`
  attr_reader :address

  # @return [Array<Array>] a copy of `[method, request, metadata]` for each call so far; a streaming call's request
  #   is an Array
  def received = @lock.synchronize { @received.dup }

  # @yieldparam script [Script] where the spec writes what each call does
  # @return [FakeServer] the running server
  def self.start(&)
    new(&).tap(&:start)
  end

  def initialize
    @script = Script.new
    @received = []
    @lock = Mutex.new
    yield @script if block_given?
  end

  # @return [void]
  def start
    @server = GRPC::RpcServer.new(pool_size: 4)
    port = @server.add_http2_port("127.0.0.1:0", :this_port_is_insecure)
    @address = "127.0.0.1:#{port}"
    [Recordsimilarity::V1::RecordSimilarity::Service, Recordsimilarity::V1::Quantities::Service,
     Grpc::Health::V1::Health::Service].each { |base| @server.handle(scripted(base)) }
    @thread = Thread.new { @server.run }
    return if @server.wait_till_running(5)

    stop
    raise "the fake server did not start within 5 seconds"
  end

  # Stops the server; safe to call twice.
  #
  # @return [void]
  def stop
    return unless @server

    @server.stop if @server.running_state == :running
    @thread&.join(5)
    @server = @thread = nil
  end

  private

  def record(name, request, call)
    @lock.synchronize { @received << [name, request, call.metadata.dup] }
  end

  def scripted(base)
    fake = self
    script = @script
    Class.new(base) do
      base.rpc_descs.each do |rpc_name, desc|
        name = GRPC::GenericService.underscore(rpc_name.to_s).to_sym
        define_method(name) { |request, call| fake.send(:respond, script, name, request, call, desc.bidi_streamer?) }
      end
    end.new
  end

  def respond(script, name, request, call, streaming)
    return respond_stream(script, name, request, call) if streaming

    record(name, request, call)
    step = script[name]&.next_step
    raise GRPC::Unimplemented, "#{name} is not scripted" unless step

    sleep(step[:sleep]) if step[:sleep]
    step[:block] ? step[:block].call(request) : step[:response]
  end

  def respond_stream(script, name, requests, call)
    items = []
    step = script[name]&.next_step
    raise GRPC::Unimplemented, "#{name} is not scripted" unless step

    Enumerator.new do |out|
      requests.each do |item|
        items << item
        out << (step[:block] ? step[:block].call(item) : step[:response])
      end
      record(name, items, call)
    end
  end
end

# Helpers that build a client or an invoker whose address is a fake server's.
module FakeServerClients
  # @param server [FakeServer] the server to talk to
  # @param overrides [Hash] configuration settings to change
  # @return [RecordSimilarity::Configuration] a frozen, validated configuration
  def config_for(server, **overrides)
    RecordSimilarity::Configuration.new.with(address: server.address, **overrides).validate!
  end

  # @return [RecordSimilarity::Client] a client of the fake server
  def client_for(server, **overrides)
    RecordSimilarity::Client.new(config_for(server, **overrides))
  end

  # @param sleeper [#call] receives each backoff in seconds instead of sleeping
  # @param settings [Hash] other configuration settings to change, such as `metadata:`
  # @param retry_overrides [Hash] changes merged into the `RetryPolicy`, such as `jitter: :none`
  # @return [RecordSimilarity::Invoker] an invoker of the fake server
  def invoker_for(server, sleeper:, settings: {}, **retry_overrides)
    config = config_for(server, retry_policy: retry_overrides, **settings)
    RecordSimilarity::Invoker.new(config, RecordSimilarity::Transport.new(config), sleeper:)
  end
end

RSpec.configure { |config| config.include FakeServerClients }
