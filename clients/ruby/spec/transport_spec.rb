require "record_similarity/transport"

RSpec.describe RecordSimilarity::Transport do
  let(:servers) { [] }
  let(:config) { RecordSimilarity::Configuration.new }

  after { servers.each(&:stop) }

  def serve(&)
    FakeServer.start(&).tap { |server| servers << server }
  end

  def describe_through(transport)
    transport.stub(:records).describe(Recordsimilarity::V1::DescribeRequest.new)
  end

  def configured(server, **overrides) = RecordSimilarity::Configuration.new.with(address: server.address, **overrides)

  it "builds its channel lazily and builds a new one in a forked process" do
    pid = 100
    transport = described_class.new(config, pid: -> { pid })
    first = transport.stub(:records)
    expect(transport.stub(:records)).to equal(first)
    pid = 101
    expect(transport.stub(:records)).not_to equal(first)
  end

  it "gives each service its own stub on one shared channel and refuses an unknown service" do
    transport = described_class.new(config)
    stubs = %i[records quantities health].map { |name| transport.stub(name) }
    expect(stubs.map(&:class).uniq.size).to eq(3)
    expect(stubs.map { |s| s.instance_variable_get(:@ch) }.uniq.size).to eq(1)
    expect { transport.stub(:nope) }.to raise_error(ArgumentError, /unknown service :nope/)
  end

  it "builds a new stub after it is closed" do
    transport = described_class.new(config)
    first = transport.stub(:health)
    expect(transport.close).to be_nil
    expect(transport.stub(:health)).not_to equal(first)
  end

  it "sends the user agent and the authority it was configured with" do
    server = serve { |script| script.describe.answer(description_pb) }
    transport = described_class.new(configured(server, user_agent: "shop/1.2", authority: "api.example.test"))
    describe_through(transport)
    metadata = server.received.first.last
    agent = "record_similarity-ruby/#{RecordSimilarity::VERSION} shop/1.2 grpc-ruby/"
    expect(metadata["user-agent"]).to start_with(agent)
    expect(transport.channel_args["grpc.default_authority"]).to eq("api.example.test")
  end

  it "has retries off, a 16 MiB receive limit, and no authority by default" do
    expect(described_class.new(config).channel_args).to eq(
      "grpc.enable_retries" => 0, "grpc.max_receive_message_length" => 16_777_216,
      "grpc.primary_user_agent" => "record_similarity-ruby/#{RecordSimilarity::VERSION}"
    )
  end

  it "lets configured channel arguments override its defaults" do
    args = described_class.new(config.with(channel_args: { "grpc.enable_retries" => 1, "grpc.x" => 2 })).channel_args
    expect(args).to include("grpc.enable_retries" => 1, "grpc.x" => 2)
  end

  it "uses the system's trusted roots for tls :system and the given certificates for a TLS value" do
    expect(described_class.new(config).credentials).to eq(:this_channel_is_insecure)
    expect(described_class.new(config.with(tls: :system)).credentials).to be_a(GRPC::Core::ChannelCredentials)
    built = instance_double(GRPC::Core::ChannelCredentials)
    allow(GRPC::Core::ChannelCredentials).to receive(:new).with("roots", "key", "chain").and_return(built)
    tls = RecordSimilarity::TLS.new(root_certificates: "roots", private_key: "key", certificate_chain: "chain")
    expect(described_class.new(config.with(tls:)).credentials).to equal(built)
  end

  it "sends the caller's traceparent when OpenTelemetry has a current span" do
    propagation = Class.new { def inject(carrier) = carrier["traceparent"] = "00-aaaa-bbbb-01" }.new
    stub_const("OpenTelemetry", double(propagation:))
    server = serve { |script| script.describe.answer(description_pb) }
    describe_through(described_class.new(configured(server)))
    expect(server.received.first.last).to include("traceparent" => "00-aaaa-bbbb-01")
  end

  it "sends no traceparent when trace propagation is :never" do
    propagation = Class.new { def inject(carrier) = carrier["traceparent"] = "00-aaaa-bbbb-01" }.new
    stub_const("OpenTelemetry", double(propagation:))
    server = serve { |script| script.describe.answer(description_pb) }
    describe_through(described_class.new(configured(server, trace_propagation: :never)))
    expect(server.received.first.last).not_to include("traceparent")
  end

  it "runs configured interceptors after trace propagation, in the order given" do
    seen = []
    propagation = Class.new { def inject(carrier) = carrier["traceparent"] = "00-aaaa-bbbb-01" }.new
    stub_const("OpenTelemetry", double(propagation:))
    recorder = lambda do |name|
      Class.new(GRPC::ClientInterceptor) do
        define_method(:request_response) do |metadata: nil, **, &block|
          seen << [name, metadata.key?("traceparent")]
          block.call
        end
      end.new
    end
    server = serve { |script| script.describe.answer(description_pb) }
    describe_through(described_class.new(configured(server, interceptors: [recorder.call(:a), recorder.call(:b)])))
    expect(seen).to eq([[:a, true], [:b, true]])
  end
end
