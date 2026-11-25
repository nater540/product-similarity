require "socket"

RSpec.describe RecordSimilarity::Health do
  let(:servers) { [] }

  after do
    servers.each(&:stop)
    RecordSimilarity.reset!
  end

  def serve(&) = FakeServer.start(&).tap { |server| servers << server }

  def reply(status) = Grpc::Health::V1::HealthCheckResponse.new(status:)

  it "asks the empty service name for liveness and the RecordSimilarity name for readiness" do
    server = serve { |s| s.check.answer(reply(:SERVING)) }
    health = client_for(server).health
    expect([health.status(:liveness), health.status, health.status(:quantities), health.status("x.Y")])
      .to eq(%i[serving serving serving serving])
    expect(server.received.map { |r| r[1].service })
      .to eq(["", "recordsimilarity.v1.RecordSimilarity", "recordsimilarity.v1.Quantities", "x.Y"])
  end

  it "refuses an unknown service symbol" do
    expect { client_for(serve).health.status(:other) }.to raise_error(ArgumentError)
  end

  it "reports not ready, rather than raising, when the server answers NOT_SERVING" do
    server = serve { |s| s.check.answer(reply(:NOT_SERVING)) }
    health = client_for(server).health
    expect(health.ready?).to be(false)
    expect(health.status).to eq(:not_serving)
    expect(health.live?).to be(false)
  end

  it "reports ready when the server is serving" do
    server = serve { |s| s.check.answer(reply(:SERVING)) }
    expect(client_for(server).health.ready?).to be(true)
  end

  it "never retries a failed check, raising from status and answering false from the probes" do
    server = serve { |s| s.check.fail_with(GRPC::Unavailable, times: 5).answer(reply(:SERVING)) }
    health = client_for(server).health
    expect { health.status }.to raise_error(RecordSimilarity::Unavailable)
    expect(health.ready?).to be(false)
    expect(server.received.size).to eq(2)
  end

  it "reports not live when the server cannot be reached within the deadline" do
    port = TCPServer.open("127.0.0.1", 0) { |s| s.addr[1] }
    client = RecordSimilarity::Client.new(RecordSimilarity::Configuration.new.with(address: "127.0.0.1:#{port}")
                                                                  .validate!)
    expect(client.with(deadline: 0.3).health.live?).to be(false)
    expect { client.with(deadline: 0.3).health.status }.to raise_error(RecordSimilarity::CallError)
  end
end
