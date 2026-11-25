RSpec.describe RecordSimilarity::Invoker do
  let(:no_sleep) { ->(_seconds) {} }
  let(:servers) { [] }

  after { servers.each(&:stop) }

  def serve(&)
    FakeServer.start(&).tap { |server| servers << server }
  end

  it "retries a status the policy names, with growing backoff, and returns the answer that finally came" do
    server = serve { |s| s.describe.fail_with(GRPC::Unavailable, times: 2).then_answer(description_pb) }
    sleeps = []
    invoker = invoker_for(server, sleeper: ->(seconds) { sleeps << seconds }, jitter: :none)
    expect(invoker.unary(:records, :describe, describe_request)).to eq(description_pb)
    expect(sleeps).to eq([0.05, 0.1])
  end

  it "never starts an attempt or sleeps past the call's deadline, and raises the last error with its attempts" do
    server = serve { |s| s.describe.fail_with(GRPC::Unavailable, times: 5) }
    invoker = invoker_for(server, sleeper: ->(seconds) { sleep(seconds) }, jitter: :none, max_attempts: 5,
                                  initial_backoff: 0.25, multiplier: 1.0)
    expect { invoker.unary(:records, :describe, describe_request, deadline: 0.3) }
      .to raise_error(RecordSimilarity::Unavailable) { |error| expect(error.attempts).to eq(2) }
  end

  it "raises the error with the attempts made once max_attempts is spent" do
    server = serve { |s| s.describe.fail_with(GRPC::Unavailable, times: 5) }
    invoker = invoker_for(server, sleeper: no_sleep, jitter: :none)
    expect { invoker.unary(:records, :describe, describe_request) }
      .to raise_error(RecordSimilarity::Unavailable) { |error| expect(error.attempts).to eq(3) }
  end

  it "does not retry a status the policy leaves out, such as INVALID_ARGUMENT" do
    server = serve { |s| s.describe.fail_with(GRPC::InvalidArgument, times: 1).then_answer(description_pb) }
    invoker = invoker_for(server, sleeper: no_sleep)
    expect { invoker.unary(:records, :describe, describe_request) }
      .to raise_error(RecordSimilarity::InvalidArgument) { |error| expect(error.attempts).to eq(1) }
    expect(server.received.size).to eq(1)
  end

  it "does not retry a call given retries: false, or a call the policy disables" do
    server = serve { |s| s.describe.fail_with(GRPC::Unavailable, times: 3).then_answer(description_pb) }
    invoker = invoker_for(server, sleeper: no_sleep)
    expect { invoker.unary(:records, :describe, describe_request, retries: false) }
      .to raise_error(RecordSimilarity::Unavailable)
    disabled = invoker_for(server, sleeper: no_sleep, disabled_for: [:describe])
    expect { disabled.unary(:records, :describe, describe_request) }.to raise_error(RecordSimilarity::Unavailable)
    expect(server.received.size).to eq(2)
  end

  it "merges static, provided, and per-call metadata, the call winning, with keys in lower case" do
    server = serve { |s| s.describe.answer(description_pb) }
    asked = []
    provider = lambda { |method|
      asked << method
      { "X-Provided" => "p", "X-Both" => "provided", "X-Call" => "provided" }
    }
    invoker = invoker_for(server, sleeper: no_sleep,
                                  settings: { metadata: { "x-static" => "s", "x-both" => "static" },
                                              metadata_provider: provider })
    invoker.unary(:records, :describe, describe_request, metadata: { "X-Call" => "call" })
    received = server.received.first.last
    expect(received).to include("x-static" => "s", "x-provided" => "p", "x-both" => "provided", "x-call" => "call")
    expect(asked).to eq([:describe])
  end

  it "fails the call with a provider's own error, unwrapped, before any request is sent" do
    server = serve { |s| s.describe.answer(description_pb) }
    invoker = invoker_for(server, sleeper: no_sleep, settings: { metadata_provider: lambda { |_|
      raise KeyError, "no token"
    } })
    expect { invoker.unary(:records, :describe, describe_request) }.to raise_error(KeyError, "no token")
    expect(server.received).to be_empty
  end

  it "turns a number of seconds into a deadline the server sees, and no deadline into none" do
    server = serve { |s| s.describe.answer(description_pb, sleep: 0.5) }
    invoker = invoker_for(server, sleeper: no_sleep, max_attempts: 1)
    expect { invoker.unary(:records, :describe, describe_request, deadline: 0.1) }
      .to raise_error(RecordSimilarity::DeadlineExceeded)
    expect(invoker.unary(:records, :describe, describe_request, deadline: nil)).to eq(description_pb)
  end

  it "publishes one event per attempt, saying which will be retried, and none carries the request" do
    server = serve { |s| s.describe.fail_with(GRPC::Unavailable, times: 2).then_answer(description_pb) }
    events = []
    invoker = invoker_for(server, sleeper: no_sleep, settings: { instrumentation: [events.method(:push)] })
    invoker.unary(:records, :describe, describe_request)
    expect(events.map(&:attempt)).to eq([1, 2, 3])
    expect(events.map(&:status)).to eq(%i[unavailable unavailable ok])
    expect(events.map(&:retrying)).to eq([true, true, false])
    expect(events.map(&:method).uniq).to eq([:describe])
    expect(events.map(&:duration_s)).to all(be_a(Float))
    expect(events.first.to_h.keys).to eq(%i[service method attempt duration_s status retrying])
  end

  it "keeps calling when a subscriber raises, and logs the subscriber's error once" do
    server = serve { |s| s.describe.fail_with(GRPC::Unavailable, times: 2).then_answer(description_pb) }
    out = StringIO.new
    invoker = invoker_for(server, sleeper: no_sleep,
                                  settings: { instrumentation: [->(_) { raise "subscriber broke" }],
                                              logger: Logger.new(out) })
    expect(invoker.unary(:records, :describe, describe_request)).to eq(description_pb)
    expect(out.string.scan("subscriber broke").size).to eq(1)
  end

  it "logs a retry at warn with the method, attempt, status, and wait, and nothing from the request" do
    server = serve { |s| s.describe.fail_with(GRPC::Unavailable, times: 1).then_answer(description_pb) }
    out = StringIO.new
    invoker = invoker_for(server, sleeper: no_sleep, jitter: :none, settings: { logger: Logger.new(out) })
    invoker.unary(:records, :describe, describe_request)
    expect(out.string).to match(/WARN.*describe.*attempt=1.*unavailable.*wait_s=0\.05/)
    expect(out.string).not_to include("scripted failure")
  end

  describe "the deadline with an injected clock" do
    # A clock the sleeper advances: `sleeps` is what was asked, `overshoot` how much longer each sleep really took.
    def timed_invoker(server, overshoot: 0.0, **retry_overrides)
      time = 0.0
      sleeps = []
      events = []
      sleeper = lambda { |seconds|
        sleeps << seconds
        time += seconds + overshoot
      }
      config = config_for(server, retry_policy: { jitter: :none, max_attempts: 5, initial_backoff: 0.25,
                                                  multiplier: 1.0, **retry_overrides },
                                  instrumentation: [events.method(:push)])
      invoker = described_class.new(config, RecordSimilarity::Transport.new(config), clock: ->(_id) { time }, sleeper:)
      [invoker, sleeps, events]
    end

    it "does not take a wait that ends exactly at the deadline" do
      server = serve { |s| s.describe.fail_with(GRPC::Unavailable, times: 5) }
      invoker, sleeps, events = timed_invoker(server)
      expect { invoker.unary(:records, :describe, describe_request, deadline: 0.5) }
        .to raise_error(RecordSimilarity::Unavailable) { |error| expect(error.attempts).to eq(2) }
      expect(sleeps).to eq([0.25])
      expect(events.map(&:retrying)).to eq([true, false])
    end

    it "starts no attempt when the sleeper overshoots the deadline, and reports no retry that did not happen" do
      server = serve { |s| s.describe.fail_with(GRPC::Unavailable, times: 5) }
      invoker, sleeps, events = timed_invoker(server, overshoot: 0.2)
      expect { invoker.unary(:records, :describe, describe_request, deadline: 0.4) }
        .to raise_error(RecordSimilarity::Unavailable) { |error| expect(error.attempts).to eq(1) }
      expect(sleeps).to eq([0.25])
      expect(server.received.size).to eq(1)
      expect(events.map { |e| [e.attempt, e.retrying] }).to eq([[1, false]])
    end
  end

  describe "backoff jitter" do
    def waits(jitter, random)
      server = serve { |s| s.describe.fail_with(GRPC::Unavailable, times: 2).then_answer(description_pb) }
      sleeps = []
      config = config_for(server, retry_policy: { jitter:, max_backoff: 0.08 })
      invoker = described_class.new(config, RecordSimilarity::Transport.new(config),
                                    sleeper: ->(seconds) { sleeps << seconds }, random:)
      invoker.unary(:records, :describe, describe_request)
      sleeps
    end

    it "caps the backoff, then draws full jitter from zero and equal jitter from half" do
      high = instance_double(Random)
      allow(high).to receive(:rand, &:end)
      low = instance_double(Random)
      allow(low).to receive(:rand, &:begin)
      expect(waits(:full, high)).to eq([0.05, 0.08])
      expect(waits(:full, low)).to eq([0.0, 0.0])
      expect(waits(:equal, low)).to eq([0.025, 0.04])
    end
  end

  describe "#stream" do
    let(:imports) do
      %w[a b].map { |id| Recordsimilarity::V1::ImportRequest.new(record: Recordsimilarity::V1::Record.new(id:)) }
    end

    it "yields the responses, never retries, and publishes one event when the stream ends" do
      server = serve { |s| s.import.answer { |item| Recordsimilarity::V1::ImportResponse.new(id: item.record.id) } }
      events = []
      invoker = invoker_for(server, sleeper: no_sleep, settings: { instrumentation: [events.method(:push)] })
      responses = invoker.stream(:records, :import, imports.each, deadline: 5, metadata: {})
      expect(responses).to be_a(Enumerator)
      expect(responses.map(&:id)).to eq(%w[a b])
      expect(events.map(&:status)).to eq([:ok])
      expect(events.first.method).to eq(:import)
    end

    it "maps a status raised while the responses are read into a CallError with one attempt" do
      server = serve { |s| s.import.fail_with(GRPC::Unavailable) }
      events = []
      invoker = invoker_for(server, sleeper: no_sleep, settings: { instrumentation: [events.method(:push)] })
      responses = invoker.stream(:records, :import, [].each, deadline: 5, metadata: {})
      expect { responses.to_a }.to raise_error(RecordSimilarity::Unavailable) { |e| expect(e.attempts).to eq(1) }
      expect(events.map(&:status)).to eq([:unavailable])
    end
  end
end
