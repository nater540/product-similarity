RSpec.describe RecordSimilarity::Configuration do
  after { RecordSimilarity.reset! }

  def refused(**overrides)
    described_class.new.with(**overrides).validate!
  end

  it "has the documented defaults and reads nothing from the environment" do
    config = described_class.new
    expect([config.address, config.tls, config.deadlines.default, config.retry_policy.max_attempts,
            config.parse_batch_size, config.trace_propagation]).to eq(["127.0.0.1:50051", :insecure, 5.0, 3, 1000,
                                                                       :auto])
  end

  it "reads the address, the transport security, the default deadline, and the attempts from the environment" do
    config = described_class.from_env("RECORD_SIMILARITY_ADDRESS" => "sim:50051", "RECORD_SIMILARITY_TLS" => "system",
                                      "RECORD_SIMILARITY_DEADLINE" => "0.75", "RECORD_SIMILARITY_MAX_ATTEMPTS" => "5")
    expect([config.address, config.tls, config.deadlines.default, config.retry_policy.max_attempts])
      .to eq(["sim:50051", :system, 0.75, 5])
  end

  it "lets a configure block win over the environment and an override win over both" do
    env = { "RECORD_SIMILARITY_ADDRESS" => "env:1" }
    stub_const("ENV", env)
    configured = RecordSimilarity.configure { |config| config.address = "block:2" }
    expect([configured.address, configured.with(address: "client:3").address]).to eq(["block:2", "client:3"])
    expect(RecordSimilarity.configuration).to equal(configured)
  end

  it "is frozen once built, and with returns a changed copy without touching the original" do
    original = described_class.new.freeze
    changed = original.with(metadata: { "x-a" => "1" }, deadlines: { evaluate: 1.0 })
    expect([original.frozen?, changed.frozen?, changed.metadata.frozen?]).to eq([true, true, true])
    expect([original.metadata, original.deadlines.evaluate, changed.deadlines.evaluate, changed.deadlines.match])
      .to eq([{}, 2.0, 1.0, 2.0])
  end

  it "never retries an import, whatever the policy says" do
    expect(described_class.new.retry_policy.with(disabled_for: []).retries?(:import)).to be(false)
  end

  it "retries other calls unless the policy disables them" do
    policy = described_class.new.retry_policy
    expect([policy.retries?(:evaluate), policy.with(disabled_for: [:evaluate]).retries?(:evaluate)])
      .to eq([true, false])
  end

  it "gives a call its own deadline, else the default, and no deadline for an import" do
    deadlines = described_class.new.deadlines.with(default: 9.0, evaluate: nil)
    expect([deadlines.for(:evaluate), deadlines.for(:health), deadlines.for(:import)]).to eq([9.0, 1.0, nil])
    expect { deadlines.for(:bogus) }.to raise_error(ArgumentError, /bogus/)
  end

  it "refuses a deadline that is not a positive finite number, naming the call" do
    expect { refused(deadlines: { evaluate: 0 }) }
      .to raise_error(RecordSimilarity::ConfigurationError, /deadlines.evaluate/)
    expect { refused(deadlines: { default: Float::INFINITY }) }
      .to raise_error(RecordSimilarity::ConfigurationError, /deadlines.default/)
  end

  it "refuses retry settings that cannot work, naming the attribute" do
    expect { refused(retry_policy: { multiplier: 0.5 }) }
      .to raise_error(RecordSimilarity::ConfigurationError, /retry_policy.multiplier/)
    expect { refused(retry_policy: { max_attempts: 0 }) }
      .to raise_error(RecordSimilarity::ConfigurationError, /retry_policy.max_attempts/)
    expect { refused(retry_policy: { jitter: :some }) }
      .to raise_error(RecordSimilarity::ConfigurationError, /retry_policy.jitter/)
  end

  it "refuses a retryable code that is not a status code Symbol, saying to use a Symbol for a String" do
    expect { refused(retry_policy: { retryable_codes: ["unavailable"] }) }
      .to raise_error(RecordSimilarity::ConfigurationError, /retry_policy.retryable_codes: "unavailable" .*Symbol/)
    expect { refused(retry_policy: { retryable_codes: %i[unavailable busy] }) }
      .to raise_error(RecordSimilarity::ConfigurationError, /retry_policy.retryable_codes: :busy/)
    expect(refused(retry_policy: { retryable_codes: %i[unavailable internal] })).to be_a(described_class)
  end

  it "refuses a call in disabled_for that has no deadline of its own, and accepts every one that has" do
    expect { refused(retry_policy: { disabled_for: [:units] }) }
      .to raise_error(RecordSimilarity::ConfigurationError, /retry_policy.disabled_for: :units .*list_units/)
    expect { refused(retry_policy: { disabled_for: ["evaluate"] }) }
      .to raise_error(RecordSimilarity::ConfigurationError, /retry_policy.disabled_for: "evaluate"/)
    expect { refused(retry_policy: { disabled_for: [:default] }) }
      .to raise_error(RecordSimilarity::ConfigurationError, /retry_policy.disabled_for: :default/)
    calls = RecordSimilarity::Deadlines.members - [:default]
    expect(refused(retry_policy: { disabled_for: calls })).to be_a(described_class)
  end

  it "refuses a metadata value that is not a String or an Array of Strings, naming its key" do
    [1, nil, ["a", 2]].each do |value|
      expect { refused(metadata: { "x-a" => value }) }
        .to raise_error(RecordSimilarity::ConfigurationError, /metadata.x-a/)
    end
    expect(refused(metadata: { "x-a" => "v", "x-b" => %w[v w] })).to be_a(described_class)
  end

  it "refuses metadata keys gRPC would refuse: upper case, a grpc- prefix, or characters outside a-z 0-9 - _ ." do
    ["X-Id", "grpc-timeout", "a b", "a/b"].each do |key|
      expect { refused(metadata: { key => "v" }) }
        .to raise_error(RecordSimilarity::ConfigurationError, /metadata/)
    end
    expect(refused(metadata: { "x-request_id.1" => "v" })).to be_a(described_class)
  end

  it "refuses a parse batch size above the server's limit of 1000" do
    expect { refused(parse_batch_size: 1001) }.to raise_error(RecordSimilarity::ConfigurationError, /parse_batch_size/)
    expect { refused(parse_batch_size: 0) }.to raise_error(RecordSimilarity::ConfigurationError, /parse_batch_size/)
  end

  it "refuses trace propagation :always when OpenTelemetry is not loaded" do
    hide_const("OpenTelemetry")
    expect { refused(trace_propagation: :always) }
      .to raise_error(RecordSimilarity::ConfigurationError, /trace_propagation/)
  end

  it "accepts trace propagation :always when OpenTelemetry is loaded" do
    stub_const("OpenTelemetry", Module.new)
    expect(refused(trace_propagation: :always)).to be_a(described_class)
  end

  it "refuses an unknown transport security setting from the environment, naming the variable" do
    expect { described_class.from_env("RECORD_SIMILARITY_TLS" => "mtls") }
      .to raise_error(RecordSimilarity::ConfigurationError, /RECORD_SIMILARITY_TLS/)
  end

  it "refuses an environment number that cannot be read, naming the variable" do
    expect { described_class.from_env("RECORD_SIMILARITY_DEADLINE" => "soon") }
      .to raise_error(RecordSimilarity::ConfigurationError, /RECORD_SIMILARITY_DEADLINE/)
    expect { described_class.from_env("RECORD_SIMILARITY_MAX_ATTEMPTS" => "2.5") }
      .to raise_error(RecordSimilarity::ConfigurationError, /RECORD_SIMILARITY_MAX_ATTEMPTS/)
  end

  it "accepts a TLS value and refuses other transport security values" do
    tls = RecordSimilarity::TLS.new(root_certificates: "PEM")
    expect([refused(tls: tls).tls, tls.private_key]).to eq([tls, nil])
    expect { refused(tls: :mtls) }.to raise_error(RecordSimilarity::ConfigurationError, /tls/)
  end

  it "refuses a setting of the wrong Ruby type, naming the attribute, instead of failing later" do
    { deadlines: nil, retry_policy: 3, metadata: nil, channel_args: [], interceptors: {}, instrumentation: nil }
      .each do |name, value|
      expect { refused(name => value) }.to raise_error(RecordSimilarity::ConfigurationError, /\A#{name}: /)
    end
  end

  it "refuses a metadata provider or an instrumentation entry that cannot be called, naming it" do
    expect do
      refused(metadata_provider: :nope)
    end.to raise_error(RecordSimilarity::ConfigurationError, /metadata_provider/)
    expect { refused(instrumentation: [-> {}, "x"]) }
      .to raise_error(RecordSimilarity::ConfigurationError, /instrumentation\[1\]/)
    expect(refused(metadata_provider: ->(_method) { {} }, instrumentation: [-> {}])).to be_a(described_class)
  end

  it "refuses an interceptor that is not a GRPC::ClientInterceptor, naming its index" do
    expect { refused(interceptors: [GRPC::ClientInterceptor.new, Object.new]) }
      .to raise_error(RecordSimilarity::ConfigurationError, /interceptors\[1\]/)
    expect(refused(interceptors: [GRPC::ClientInterceptor.new])).to be_a(described_class)
  end

  it "refuses an unknown option to with" do
    expect { refused(bogus: 1) }.to raise_error(RecordSimilarity::ConfigurationError, /bogus/)
  end

  it "builds a fresh configuration after reset!" do
    first = RecordSimilarity.configuration
    RecordSimilarity.reset!
    expect(RecordSimilarity.configuration).not_to equal(first)
  end
end
